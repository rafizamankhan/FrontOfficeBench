"""Callers. The LLM caller plays the task's caller card; the scripted caller is for baseline runs with no model."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable

from frontoffice.data_model.message import STOP, Message
from frontoffice.data_model.task import Task


class Caller(ABC):
    def __init__(self, task: Task) -> None:
        self.task = task

    @abstractmethod
    def first_message(self) -> str: ...

    @abstractmethod
    def respond(self, history: list[Message]) -> str: ...


class ScriptedCaller(Caller):
    """States the reason for calling, then hangs up after the agent's first spoken reply."""

    def first_message(self) -> str:
        c = self.task.caller
        return f"Hi, {c.reason_for_call} {c.known_info}".strip()

    def respond(self, history: list[Message]) -> str:
        return STOP


CALLER_SYSTEM = """You are a customer calling a business's front desk. Play the caller described below. Never act as the agent.
Say only what this person would say, one short turn at a time. Reveal information only when it is asked for or the script says to.
If you don't know something, say so; never invent details. When your goal is done, or the call cannot go further, end your turn
with {stop} on its own.

Who you are: {persona}
Why you are calling: {reason}
What you know: {known}
What you don't know: {unknown}
How to behave: {script}"""


class LLMCaller(Caller):
    def __init__(self, task: Task, model: str, completion: Callable[..., Any] | None = None) -> None:
        super().__init__(task)
        from frontoffice.agent.llm_agent import litellm_completion

        self.model, self.completion = model, completion or litellm_completion
        c = task.caller
        self.system = CALLER_SYSTEM.format(stop=STOP, persona=c.persona, reason=c.reason_for_call,
                                           known=c.known_info, unknown=c.unknown_info or "nothing in particular",
                                           script=c.script)

    def _ask(self, history: list[Message]) -> str:
        # Roles are flipped: the caller model sees the agent as "user" and itself as "assistant". Tool traffic is hidden.
        msgs = [{"role": "system", "content": self.system}]
        for m in history:
            if m.role == "agent" and m.content:
                msgs.append({"role": "user", "content": m.content})
            elif m.role == "caller":
                msgs.append({"role": "assistant", "content": m.content})
        if len(msgs) == 1:
            msgs.append({"role": "user", "content": "Thanks for calling Brightside Services, how can I help?"})
        resp = self.completion(model=self.model, messages=msgs, temperature=0.0)
        return resp.choices[0].message.content or STOP

    def first_message(self) -> str:
        return self._ask([])

    def respond(self, history: list[Message]) -> str:
        return self._ask(history)
