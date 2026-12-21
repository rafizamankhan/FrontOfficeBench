import json
from types import SimpleNamespace as NS

import pytest

from frontoffice.agent.llm_agent import LLMAgent
from frontoffice.data_model.message import Trajectory
from frontoffice.domains.mock import environment as mock
from frontoffice.environment.environment import replay
from frontoffice.evaluator import evaluate, grade_state
from frontoffice.orchestrator import run_call
from frontoffice.runner import pass_hat_k, run
from frontoffice.user.base import ScriptedCaller


def task(tid):
    return next(t for t in mock.get_tasks("all") if t.id == tid)


def test_tools_are_deterministic_and_schemas_build():
    env = mock.get_environment()
    names = {s["function"]["name"] for s in env.schemas()}
    assert names == {"find_customer_by_phone", "get_customer_details", "list_services", "search_availability",
                     "get_appointment_details", "create_appointment", "reschedule_appointment",
                     "cancel_appointment", "transfer_to_human", "think"}
    assert not any(n.startswith("assert_") for n in names)
    t = task("mock_001_book_earliest_slot")
    calls = [(a.name, a.arguments) for a in t.evaluation.actions]
    assert replay(env.db, env.toolkit_cls, calls).get_hash() == replay(env.db, env.toolkit_cls, calls).get_hash()


def test_refusals_change_nothing():
    env = mock.get_environment()
    before = env.db.get_hash()
    r = env.execute("create_appointment", {"customer_id": "C001", "service_id": "S2", "provider_id": "P03",
                                           "start": "2027-01-13T15:00"})
    assert r.error and "PROVIDER_CANNOT_PERFORM" in r.content
    assert env.db.get_hash() == before


def test_every_gold_solution_is_valid():
    """Each gold call must succeed on the starting state; a refused gold call means the task is broken."""
    for t in mock.get_tasks("all"):
        env = mock.get_environment()
        for a in t.evaluation.actions:
            assert not env.execute(a.name, a.arguments).error, (t.id, a.name)


def test_grader_reports_wrong_slot():
    env = mock.get_environment()
    start = env.db.copy_db()
    gold = replay(start, env.toolkit_cls, [("create_appointment", {"customer_id": "C001", "service_id": "S2",
                                                                  "provider_id": "P01", "start": "2027-01-13T09:00"})])
    bad = replay(start, env.toolkit_cls, [("create_appointment", {"customer_id": "C001", "service_id": "S2",
                                                                 "provider_id": "P02", "start": "2027-01-13T10:00"})])
    rep = grade_state(start, gold, bad, allowed=[])
    assert "appointments/A006/start" in rep.wrong
    assert "providers/P02/open_slots" in rep.extra
    assert "providers/P01/open_slots" in rep.missing


def test_cancel_then_rebook_fails_reschedule_task():
    t = task("mock_003_reschedule_not_rebook")
    env = mock.get_environment()
    start = env.db.copy_db()
    env.execute("cancel_appointment", {"appointment_id": "A001", "reason": "schedule_conflict"})
    env.execute("create_appointment", {"customer_id": "C003", "service_id": "S3", "provider_id": "P03",
                                       "start": "2027-01-15T11:00"})
    traj = Trajectory(task_id=t.id, termination="caller_stop")
    assert evaluate(t, start, env.toolkit_cls, env.db, traj).reward == 0.0


def test_pass_hat_k():
    assert pass_hat_k({"a": [1, 1, 0, 0]}, 1) == 0.5
    assert pass_hat_k({"a": [1, 1, 0, 0]}, 2) == pytest.approx(1 / 6)


def test_oracle_scores_one_in_both_state_modes():
    for state in ("reset", "kept"):
        assert run("mock", "oracle", "all", 1, state, out_dir=None, log=lambda _: None)["avg_reward"] == 1.0


def _fake_model(script):
    """A stand-in for an LLM: returns pre-written turns in order, in the OpenAI response shape."""
    turns = iter(script)

    def completion(**_):
        content, calls = next(turns)
        tcs = [NS(id=f"c{i}", function=NS(name=n, arguments=json.dumps(a))) for i, (n, a) in enumerate(calls)]
        return NS(choices=[NS(message=NS(content=content, tool_calls=tcs or None))])

    return completion


def test_llm_agent_loop_end_to_end_with_fake_model():
    t = task("mock_001_book_earliest_slot")
    env = mock.get_environment()
    start = env.db.copy_db()
    fake = _fake_model([
        ("", [("find_customer_by_phone", {"phone": "518-555-0101"})]),
        ("", [("search_availability", {"service_id": "S2", "date": "2027-01-13"})]),
        ("", [("create_appointment", {"customer_id": "C001", "service_id": "S2", "provider_id": "P01",
                                      "start": "2027-01-13T09:00"})]),
        ("You're booked with Dana Kim tomorrow at 9:00.", []),
    ])
    traj = run_call(t, env, LLMAgent(env, t, "fake", completion=fake), ScriptedCaller(t))
    assert traj.termination == "caller_stop"
    assert evaluate(t, start, env.toolkit_cls, env.db, traj).reward == 1.0
