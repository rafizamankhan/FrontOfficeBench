"""An environment: one domain's database, tools and policy, with replay for grading."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

from frontoffice.environment.db import DB
from frontoffice.environment.toolkit import ToolError, ToolKit, ToolType

# Tools that end the call when the agent uses them.
ENDING_TOOLS = {"transfer_to_human"}


@dataclass
class ToolResult:
    content: str
    error: bool


class Environment:
    def __init__(self, domain: str, db: DB, toolkit_cls: type[ToolKit], policy: str) -> None:
        self.domain = domain
        self.toolkit_cls = toolkit_cls
        self.policy = policy
        self.tools = toolkit_cls(db)

    @property
    def db(self) -> DB:
        return self.tools.db

    def schemas(self) -> list[dict[str, Any]]:
        return self.tools.schemas()

    def execute(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        """Run one tool call. Refusals come back as text; they never change the state."""
        try:
            result = self.tools.call(name, arguments)
            return ToolResult(json.dumps(result, sort_keys=True, default=str), False)
        except ToolError as e:
            return ToolResult(str(e), True)

    def is_write(self, name: str) -> bool:
        return self.tools.tool_type(name) == ToolType.WRITE


def replay(start: DB, toolkit_cls: type[ToolKit], calls: list[tuple[str, dict[str, Any]]]) -> DB:
    """Apply tool calls to a copy of ``start`` and return the resulting state. Refused calls change nothing."""
    tools = toolkit_cls(start.copy_db())
    for name, args in calls:
        try:
            tools.call(name, args)
        except ToolError:
            pass
    return tools.db


EnvFactory = Callable[[], Environment]
