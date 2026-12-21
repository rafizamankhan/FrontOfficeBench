"""Run tasks, grade them and report pass^k.

Two state modes, inspired from BackOfficeBench:
- reset (default, like tau2): every call starts from the clean database.
- kept: calls run in order on one database, like a shift. Each call is graded against the state the agent left
  behind, so an earlier mistake carries into later calls. Diff grading makes this work without new gold answers.
"""

from __future__ import annotations

import json
import time
from math import comb
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel

from frontoffice import CANARY
from frontoffice.agent.base import BASELINES, Agent
from frontoffice.data_model.message import Trajectory
from frontoffice.data_model.task import Task
from frontoffice.environment.environment import Environment
from frontoffice.evaluator import RewardInfo, evaluate
from frontoffice.orchestrator import run_call
from frontoffice.registry import get_domain
from frontoffice.user.base import Caller, LLMCaller, ScriptedCaller


class Result(BaseModel):
    task_id: str
    trial: int
    reward: float
    info: RewardInfo
    trajectory: Trajectory


def pass_hat_k(rewards_by_task: dict[str, list[float]], k: int) -> float:
    """tau-bench's pass^k: chance that k independent tries at a task all succeed, averaged over tasks."""
    vals = []
    for rewards in rewards_by_task.values():
        n, c = len(rewards), sum(r >= 1.0 for r in rewards)
        if n >= k:
            vals.append(comb(c, k) / comb(n, k))
    return sum(vals) / len(vals) if vals else float("nan")


def make_agent(name: str, env: Environment, task: Task, model: str | None) -> Agent:
    if name in BASELINES:
        return BASELINES[name](env, task)
    if name == "llm":
        from frontoffice.agent.llm_agent import LLMAgent

        if not model:
            raise ValueError("--agent llm needs --model")
        return LLMAgent(env, task, model)
    raise ValueError(f"Unknown agent {name}")


def make_caller(task: Task, caller_model: str | None) -> Caller:
    return LLMCaller(task, caller_model) if caller_model else ScriptedCaller(task)


def run(domain: str, agent: str, split: str = "public", trials: int = 1, state: str = "reset",
        model: str | None = None, caller_model: str | None = None, task_ids: list[str] | None = None,
        out_dir: str | Path | None = "runs", log: Callable[[str], None] = print) -> dict[str, Any]:
    dom = get_domain(domain)
    tasks = [t for t in dom.get_tasks(split) if not task_ids or t.id in task_ids]
    results: list[Result] = []
    for trial in range(trials):
        env = dom.get_environment()
        for task in tasks:
            if state == "reset":
                env = dom.get_environment()
            start = env.db.copy_db()
            traj = run_call(task, env, make_agent(agent, env, task, model), make_caller(task, caller_model))
            info = evaluate(task, start, env.toolkit_cls, env.db, traj)
            results.append(Result(task_id=task.id, trial=trial, reward=info.reward, info=info, trajectory=traj))
            log(f"  {'PASS' if info.reward >= 1 else 'FAIL'}  {task.id}  trial {trial}  {_why(info)}")

    by_task: dict[str, list[float]] = {}
    for r in results:
        by_task.setdefault(r.task_id, []).append(r.reward)
    summary = {
        "canary": CANARY, "domain": domain, "agent": agent, "model": model, "caller_model": caller_model,
        "split": split, "state": state, "trials": trials, "tasks": len(tasks),
        "avg_reward": sum(r.reward for r in results) / len(results) if results else float("nan"),
        "pass_hat_k": {k: pass_hat_k(by_task, k) for k in range(1, trials + 1)},
    }
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{time.strftime('%Y%m%d-%H%M%S')}_{domain}_{agent}_{split}_{state}.json"
        path.write_text(json.dumps({"summary": summary, "results": [r.model_dump() for r in results]}, indent=2))
        summary["saved_to"] = str(path)
    return summary


def _why(info: RewardInfo) -> str:
    if info.reward >= 1:
        return ""
    parts = [f"ended={info.termination}"] if info.termination not in ("caller_stop", "agent_transfer") else []
    if info.state and not info.state.ok:
        for kind in ("missing", "wrong", "extra"):
            paths = list(getattr(info.state, kind))
            if paths:
                parts.append(f"{kind}: {', '.join(paths[:3])}{' ...' if len(paths) > 3 else ''}")
    if info.failed_assertions:
        parts.append(f"assertions: {len(info.failed_assertions)} failed")
    if info.missing_actions:
        parts.append(f"missing calls: {', '.join(info.missing_actions)}")
    if info.forbidden_called:
        parts.append(f"forbidden calls: {', '.join(info.forbidden_called)}")
    if info.missing_communicate:
        parts.append(f"didn't say: {info.missing_communicate}")
    return "| " + "; ".join(parts)
