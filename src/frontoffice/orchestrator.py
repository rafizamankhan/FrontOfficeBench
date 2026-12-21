"""The call loop: caller speaks, agent answers with tool calls, repeat until the call ends."""

from __future__ import annotations

from frontoffice.agent.base import Agent
from frontoffice.data_model.message import STOP, Message, Trajectory
from frontoffice.data_model.task import Task
from frontoffice.environment.environment import ENDING_TOOLS, Environment
from frontoffice.user.base import Caller


def run_call(task: Task, env: Environment, agent: Agent, caller: Caller, max_steps: int = 40) -> Trajectory:
    traj = Trajectory(task_id=task.id)
    traj.messages.append(Message(role="caller", content=caller.first_message()))
    steps = 0
    while True:
        # Agent's turn: tool calls loop back to the agent; text goes to the caller.
        while True:
            steps += 1
            if steps > max_steps:
                traj.termination = "max_steps"
                return traj
            try:
                msg = agent.act(traj.messages)
            except Exception as e:  # a broken agent scores 0 rather than crashing the run
                traj.messages.append(Message(role="agent", content=f"[agent error: {e}]", error=True))
                traj.termination = "agent_error"
                return traj
            traj.messages.append(msg)
            if not msg.tool_calls:
                break
            for tc in msg.tool_calls:
                result = env.execute(tc.name, tc.arguments)
                traj.messages.append(Message(role="tool", content=result.content, tool_call_id=tc.id, error=result.error))
                if tc.name in ENDING_TOOLS and not result.error:
                    traj.termination = "agent_transfer"
                    return traj
        # Caller's turn.
        reply = caller.respond(traj.messages)
        if STOP in reply:
            text = reply.replace(STOP, "").strip()
            if text:
                traj.messages.append(Message(role="caller", content=text))
            traj.termination = "caller_stop"
            return traj
        traj.messages.append(Message(role="caller", content=reply))
