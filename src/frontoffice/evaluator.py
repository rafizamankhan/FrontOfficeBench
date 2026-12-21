"""Grading.

STATE is graded by differences and not by one hash: the correct solution is replayed on a copy of the starting state,
and every field it changed (required), every field the agent changed and every field the agent was allowed to change
are compared. Each mismatch is reported as missing, wrong or extra, so a failure says what went wrong.

The reward is the product of the components in the task's reward_basis. A call that ended abnormally scores 0.
"""

from __future__ import annotations

import fnmatch
import re
from typing import Any

from pydantic import BaseModel, Field

from frontoffice.data_model.message import Trajectory
from frontoffice.data_model.task import Task
from frontoffice.environment.db import DB, diff
from frontoffice.environment.environment import replay
from frontoffice.environment.toolkit import ToolKit

NORMAL_ENDINGS = {"caller_stop", "agent_transfer"}


class StateReport(BaseModel):
    missing: dict[str, Any] = Field(default_factory=dict)  # required change the agent didn't make: {path: expected}
    wrong: dict[str, Any] = Field(default_factory=dict)  # changed, but to the wrong value: {path: [expected, got]}
    extra: dict[str, Any] = Field(default_factory=dict)  # changed but shouldn't have been: {path: [start, got]}

    @property
    def ok(self) -> bool:
        return not (self.missing or self.wrong or self.extra)


class RewardInfo(BaseModel):
    reward: float
    components: dict[str, float] = Field(default_factory=dict)
    termination: str | None = None
    state: StateReport | None = None
    failed_assertions: list[str] = Field(default_factory=list)
    missing_actions: list[str] = Field(default_factory=list)
    forbidden_called: list[str] = Field(default_factory=list)
    missing_communicate: list[str] = Field(default_factory=list)
    nl_assertions: list[str] = Field(default_factory=list)


def grade_state(start: DB, gold_end: DB, agent_end: DB, allowed: list[str]) -> StateReport:
    s, g, a = start.flatten(), gold_end.flatten(), agent_end.flatten()
    required, done = diff(s, g), diff(s, a)
    report = StateReport()
    for path in sorted(set(required) | set(done)):
        if any(fnmatch.fnmatch(path, pat) for pat in allowed) and path not in required:
            continue
        expected, got = g.get(path), a.get(path)
        if expected == got:
            continue
        if path in required and path not in done:
            report.missing[path] = expected
        elif path in required:
            report.wrong[path] = [expected, got]
        else:
            report.extra[path] = [s.get(path), got]
    return report


def _norm(text: str) -> str:
    return re.sub(r"[\s,]+", " ", text.lower()).strip()


def evaluate(task: Task, start: DB, toolkit_cls: type[ToolKit], agent_end: DB, traj: Trajectory) -> RewardInfo:
    ev = task.evaluation
    if traj.termination not in NORMAL_ENDINGS:
        return RewardInfo(reward=0.0, termination=traj.termination, nl_assertions=list(ev.nl_assertions))

    info = RewardInfo(reward=1.0, termination=traj.termination, nl_assertions=list(ev.nl_assertions))
    gold_calls = [(a.name, a.arguments) for a in ev.actions]

    if "STATE" in ev.reward_basis:
        gold_end = replay(start, toolkit_cls, gold_calls)
        info.state = grade_state(start, gold_end, agent_end, ev.allowed)
        info.components["STATE"] = 1.0 if info.state.ok else 0.0

    if "ASSERTIONS" in ev.reward_basis:
        checker = toolkit_cls(agent_end.copy_db())
        for a in ev.assertions:
            if checker.run_assertion(a.name, a.arguments) != a.expected:
                info.failed_assertions.append(f"{a.name}({a.arguments})")
        info.components["ASSERTIONS"] = 0.0 if info.failed_assertions else 1.0

    if "ACTIONS" in ev.reward_basis:
        made = traj.tool_calls()
        for a in (x for x in ev.actions if x.graded):
            keys = a.arguments.keys() if a.compare_args is None else a.compare_args
            if not any(tc.name == a.name and all(tc.arguments.get(k) == a.arguments[k] for k in keys) for tc in made):
                info.missing_actions.append(a.name)
        info.forbidden_called = sorted({tc.name for tc in made if tc.name in ev.forbidden_actions})
        info.components["ACTIONS"] = 0.0 if (info.missing_actions or info.forbidden_called) else 1.0

    if "COMMUNICATE" in ev.reward_basis:
        said = _norm(traj.agent_text())
        info.missing_communicate = [c for c in ev.communicate if _norm(c) not in said]
        info.components["COMMUNICATE"] = 0.0 if info.missing_communicate else 1.0

    for v in info.components.values():
        info.reward *= v
    return info
