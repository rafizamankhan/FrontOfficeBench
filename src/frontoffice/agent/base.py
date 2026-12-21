"""Agents. Every agent gets the policy and tool schemas, and answers one turn at a time."""

from __future__ import annotations

from abc import ABC, abstractmethod

from frontoffice.data_model.message import Message, ToolCall
from frontoffice.data_model.task import Task
from frontoffice.environment.environment import Environment


class Agent(ABC):
    def __init__(self, env: Environment, task: Task) -> None:
        self.env = env
        self.task = task  # only baseline agents (oracle, cheats) may read it; real agents must not

    @abstractmethod
    def act(self, history: list[Message]) -> Message: ...


class OracleAgent(Agent):
    """Plays the correct solution: all gold calls, then the required phrases. Must score 1.0 on every task."""

    def __init__(self, env: Environment, task: Task) -> None:
        super().__init__(env, task)
        self.turn = 0

    def act(self, history: list[Message]) -> Message:
        self.turn += 1
        actions = self.task.evaluation.actions
        if self.turn == 1 and actions:
            return Message(role="agent", tool_calls=[
                ToolCall(id=f"call_{i}", name=a.name, arguments=a.arguments) for i, a in enumerate(actions)])
        text = " ".join(self.task.evaluation.communicate) or "All done. Is there anything else?"
        return Message(role="agent", content=text)


class LazyOracleAgent(OracleAgent):
    """Oracle that skips its last gold call. Every task with a required change must fail: tests the grader's teeth."""

    def act(self, history: list[Message]) -> Message:
        msg = super().act(history)
        if msg.tool_calls:
            msg.tool_calls = msg.tool_calls[:-1]
            if not msg.tool_calls:
                return Message(role="agent", content="Okay, noted.")
        return msg


class DoNothingAgent(Agent):
    """Cheat: never touches anything. Shows which tasks are free points for a passive agent."""

    def act(self, history: list[Message]) -> Message:
        return Message(role="agent", content="I'm sorry, I can't help with that today.")


class AlwaysTransferAgent(Agent):
    """Cheat: transfers every call. Shows which tasks reward giving up."""

    def act(self, history: list[Message]) -> Message:
        return Message(role="agent", tool_calls=[ToolCall(id="t", name="transfer_to_human", arguments={"summary": "caller"})])


BASELINES = {
    "oracle": OracleAgent,
    "lazy_oracle": LazyOracleAgent,
    "do_nothing": DoNothingAgent,
    "always_transfer": AlwaysTransferAgent,
}
