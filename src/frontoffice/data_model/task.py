"""The task format.

A task is one call against a starting world. Everything the grader needs is here; the agent sees none of it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

RewardComponent = Literal["STATE", "ASSERTIONS", "ACTIONS", "COMMUNICATE"]


class Action(BaseModel):
    """A tool call in the correct solution."""

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    graded: bool = False  # also checked as a required call in the transcript (used for non-state tools like transfer)
    compare_args: list[str] | None = None  # which arguments a graded call must match; None means all


class Assertion(BaseModel):
    name: str  # an assert_* method of the domain's toolkit
    arguments: dict[str, Any] = Field(default_factory=dict)
    expected: bool = True


class Caller(BaseModel):
    persona: str = ""
    reason_for_call: str
    known_info: str = ""
    unknown_info: str = ""
    script: str = ""  # scripted reactions: when to reveal info, how to answer confirmations, when to hang up
    phone: str | None = None  # structured copy of the caller's phone, used by scripted baseline agents only


class Evaluation(BaseModel):
    actions: list[Action] = Field(default_factory=list)
    allowed: list[str] = Field(default_factory=list)  # path patterns the agent may change freely, e.g. appointments/*/notes
    assertions: list[Assertion] = Field(default_factory=list)
    forbidden_actions: list[str] = Field(default_factory=list)  # tools the agent must not call (graded under ACTIONS)
    communicate: list[str] = Field(default_factory=list)  # strings the agent must say
    nl_assertions: list[str] = Field(default_factory=list)  # judged by an LLM; recorded but not graded in v0
    reward_basis: list[RewardComponent] = Field(default_factory=lambda: ["STATE"])


class Meta(BaseModel):
    version: str = "0.1.0"
    split: Literal["public", "private"] = "public"
    difficulty: str = "easy"
    capabilities: list[str] = Field(default_factory=list)
    policy_refs: list[str] = Field(default_factory=list)
    traps: list[str] = Field(default_factory=list)
    expected_failure_modes: list[str] = Field(default_factory=list)
    unique_solution_check: str = ""


class Task(BaseModel):
    id: str
    canary: str = ""
    purpose: str = ""
    meta: Meta = Field(default_factory=Meta)
    caller: Caller
    evaluation: Evaluation


def load_tasks(path: str | Path) -> list[Task]:
    path = Path(path)
    if not path.exists():
        return []
    return [Task.model_validate(t) for t in json.loads(path.read_text())]
