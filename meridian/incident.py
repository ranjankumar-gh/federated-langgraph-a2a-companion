"""The opening incidents of Chapters 3 and 9, kept so their tests can reproduce them.

This node is deliberately wrong. It sends Risk a screening task and, when Risk asks
for a police report, calls interrupt() in the same node. LangGraph re-runs an
interrupted node from its first line on resume, so the send runs again: Risk receives a
second task in a fresh context, and the first one waits for an answer forever.
RemoteAgentNode is the fix.

LinkOnReturn is Chapter 3's RemoteAgentNode as Chapter 3 printed it, with its thread link.
The link reaches the checkpoint only when the node returns, so a task that comes back
unfinished raises TaskUnfinished and takes its ids with it. The task ledger is the fix.
"""

from collections.abc import Mapping
from typing import Any

from a2a.client import ClientCallContext
from a2a.helpers import get_data_parts, new_data_message
from a2a.types import Role, SendMessageRequest, Task, TaskState
from langgraph.types import interrupt

from seamkit.remote import PartnerConnection, RemoteAgentNode, question_of

RISK_FIELDS = ("claim_id", "amount", "days_to_report", "prior_claims")


async def _send(partner: PartnerConnection, data: dict[str, Any],
                context_id: str | None = None, task_id: str | None = None) -> Task:
    message = new_data_message(data, role=Role.ROLE_USER, context_id=context_id,
                               task_id=task_id)
    message.metadata.update({"skill": "screen_fraud"})
    task = Task()
    async for event in partner.client.send_message(
            SendMessageRequest(message=message), context=ClientCallContext(timeout=10)):
        task = event.task
    return task


def send_then_ask(partner: PartnerConnection) -> Any:
    async def fraud_screening(state: Mapping[str, Any]) -> dict[str, Any]:
        task = await _send(partner, {k: state[k] for k in RISK_FIELDS})  # re-runs
        if task.status.state == TaskState.TASK_STATE_INPUT_REQUIRED:
            reply = interrupt(question_of(task))
            task = await _send(partner, reply, task.context_id, task.id)
        answer = get_data_parts(task.artifacts[0].parts)[0]
        return {"fraud_score": answer["fraud_score"], "completed": ["fraud_screening"]}

    return fraud_screening


class LinkOnReturn(RemoteAgentNode):
    """Chapter 3's node: the thread link is written only on the paths that return."""

    async def __call__(self, state: Mapping[str, Any]) -> dict[str, Any]:
        links = dict(state.get("thread_links", {}))
        link = links.get(self.seam.name)
        if link is None:  # first entry: one new task, in a context the partner mints
            task = await self._send({k: state[k] for k in self.seam.sends})
        else:  # re-entry: read the task already sent, never send a second one
            task = await self._get(link["task_id"])
            if self._waits_for_us(task):
                reply = interrupt(question_of(task))  # Claims' own human answers
                task = await self._send(reply, link)  # same task, same context
        links[self.seam.name] = {"context_id": task.context_id, "task_id": task.id}
        if self._waits_for_us(task):
            return {"thread_links": links}  # checkpoint the link before interrupt()
        return {**self._outcome(task), "thread_links": links,
                "completed": [self.seam.name]}
