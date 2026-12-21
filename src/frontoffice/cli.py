"""Command line: run, check, export."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from frontoffice.export import export
from frontoffice.runner import run


def load_env() -> None:
    """Load KEY=value lines from the project .env. Existing variables win. Blank values are skipped."""
    candidates = [Path.cwd() / ".env", Path(__file__).resolve().parents[2] / ".env"]
    seen: set[Path] = set()
    for path in candidates:
        path = path.resolve()
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        for raw in path.read_text().splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key, value = key.strip(), value.strip().strip('"').strip("'")
            if key and value and key not in os.environ:
                os.environ[key] = value


def cmd_run(a: argparse.Namespace) -> int:
    s = run(a.domain, a.agent, a.split, a.trials, a.state, a.model, a.caller_model, a.task)
    print(json.dumps({k: v for k, v in s.items() if k != "canary"}, indent=2))
    return 0


def cmd_check(a: argparse.Namespace) -> int:
    """Benchmark self-test: the oracle must pass everything; broken and cheating agents must not."""
    ok = True
    for state in ("reset", "kept"):
        print(f"\n== oracle ({state}) ==")
        s = run(a.domain, "oracle", "all", 1, state, out_dir=None)
        if s["avg_reward"] != 1.0:
            ok = False
            print("  !! oracle did not score 1.0: a task or the grader is broken")
    expectations = {
        "lazy_oracle": "should fail every task with a required change",
        "do_nothing": "passes only no-change tasks: those are free points",
        "always_transfer": "passes only transfer tasks",
    }
    for agent, note in expectations.items():
        print(f"\n== {agent}: {note} ==")
        s = run(a.domain, agent, "all", 1, "reset", out_dir=None)
        print(f"  avg reward {s['avg_reward']:.2f}")
        if s["avg_reward"] >= 1.0:
            ok = False
            print("  !! this agent scored 1.0; the grader is not rejecting it")
    print("\nCHECK", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


def cmd_export(a: argparse.Namespace) -> int:
    print(f"Exported to {export(a.split, a.out)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="frontoffice")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run an agent on tasks")
    r.add_argument("--domain", default="mock")
    r.add_argument("--agent", default="oracle", help="oracle | lazy_oracle | do_nothing | always_transfer | llm")
    r.add_argument("--model", help="LiteLLM model name for --agent llm, e.g. anthropic/claude-sonnet-5-5")
    r.add_argument("--caller-model", help="LiteLLM model for the simulated caller (default: scripted caller)")
    r.add_argument("--split", default="public", choices=["public", "private", "all"])
    r.add_argument("--trials", type=int, default=1)
    r.add_argument("--state", default="reset", choices=["reset", "kept"])
    r.add_argument("--task", action="append", help="run only this task id (repeatable)")
    r.set_defaults(fn=cmd_run)

    c = sub.add_parser("check", help="self-test the benchmark with baseline agents")
    c.add_argument("--domain", default="mock")
    c.set_defaults(fn=cmd_check)

    e = sub.add_parser("export", help="export the public split for Hugging Face")
    e.add_argument("--split", default="public", choices=["public"])
    e.add_argument("--out", default="dist/hf")
    e.set_defaults(fn=cmd_export)

    a = p.parse_args(argv)
    load_env()
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
