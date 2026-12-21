"""Mock domain loader: the only place the engine learns where the mock's data lives."""

from __future__ import annotations

from pathlib import Path

from frontoffice.data_model.task import Task, load_tasks
from frontoffice.domains.mock.data_model import MockDB
from frontoffice.domains.mock.tools import MockTools
from frontoffice.environment.environment import Environment

DATA = Path(__file__).resolve().parents[4] / "data" / "domains" / "mock"


def get_environment() -> Environment:
    return Environment("mock", MockDB.load(DATA / "db.json"), MockTools, (DATA / "policy.md").read_text())


def get_tasks(split: str = "public") -> list[Task]:
    public = load_tasks(DATA / "tasks.json")
    private = load_tasks(DATA / "private" / "tasks.json")
    return {"public": public, "private": private, "all": public + private}[split]
