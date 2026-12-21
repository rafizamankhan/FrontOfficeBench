"""Messages exchanged during a call, and the trajectory the grader receives."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

STOP = "###STOP###"


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class Message(BaseModel):
    role: Literal["caller", "agent", "tool"]
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    error: bool = False


Termination = Literal["caller_stop", "agent_transfer", "max_steps", "agent_error"]


class Trajectory(BaseModel):
    task_id: str
    messages: list[Message] = Field(default_factory=list)
    termination: Termination | None = None

    def tool_calls(self) -> list[ToolCall]:
        return [tc for m in self.messages if m.role == "agent" for tc in m.tool_calls]

    def agent_text(self) -> str:
        return "\n".join(m.content for m in self.messages if m.role == "agent" and m.content)
