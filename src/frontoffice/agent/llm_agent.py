"""A tool-calling agent backed by any model LiteLLM supports (Anthropic, OpenAI, Grok, Gemini, local...)."""

from __future__ import annotations

import json
from typing import Any, Callable

from frontoffice.agent.base import Agent
from frontoffice.data_model.message import Message, ToolCall
from frontoffice.data_model.task import Task
from frontoffice.environment.environment import Environment

SYSTEM = """You are a front desk agent. Follow the policy below exactly. Use tools to look things up and make changes.
Speak to the caller in plain, short sentences. Make one tool call at a time.

<policy>
{policy}
</policy>"""


def to_openai(history: list[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in history:
        if m.role == "caller":
            out.append({"role": "user", "content": m.content})
        elif m.role == "agent":
            msg: dict[str, Any] = {"role": "assistant", "content": m.content or None}
            if m.tool_calls:
                msg["tool_calls"] = [{"id": tc.id, "type": "function",
                                      "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)}}
                                     for tc in m.tool_calls]
            out.append(msg)
        else:
            out.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content})
    return out


def litellm_completion(**kwargs: Any) -> Any:
    import litellm  # pyright: ignore[reportMissingImports]  # optional: pip install -e ".[llm]"
    return litellm.completion(**kwargs)


class LLMAgent(Agent):
    def __init__(self, env: Environment, task: Task, model: str, temperature: float = 0.0,
                 completion: Callable[..., Any] = litellm_completion) -> None:
        super().__init__(env, task)
        self.model, self.temperature, self.completion = model, temperature, completion

    def act(self, history: list[Message]) -> Message:
        messages = [{"role": "system", "content": SYSTEM.format(policy=self.env.policy)}] + to_openai(history)
        resp = self.completion(model=self.model, messages=messages, tools=self.env.schemas(),
                               temperature=self.temperature)
        choice = resp.choices[0].message
        calls = [ToolCall(id=tc.id, name=tc.function.name, arguments=json.loads(tc.function.arguments or "{}"))
                 for tc in (getattr(choice, "tool_calls", None) or [])]
        return Message(role="agent", content=choice.content or "", tool_calls=calls)
