"""A11 (Chapter 7): Risk looks at the list, and at the clock, before a result leaves."""

import asyncio
from typing import Any

import pytest
from a2a.server.context import ServerCallContext
from a2a.types import TaskState
from langgraph.checkpoint.memory import InMemorySaver

from meridian.drill import MINUTE, T0
from meridian.federated import A2APartners
from meridian.finance_server import FinancePartner
from meridian.identity import ADJUSTER, MeridianIssuer, revocation_sources
from meridian.risk_server import RiskPartner
from meridian.samples import suspect_claim
from northgate.server import NorthgatePartner
from seamkit.delegation import Chain
from seamkit.drill import Clock
from seamkit.errors import TaskUnfinished
from tests.v11_access import claims_chain, data, message, refusal, result, rpc
from tests.wire import RETURNS_EARLY, Federation, thread

pytestmark = pytest.mark.anyio

CLAIM = {k: suspect_claim()[k] for k in (
    "claim_id", "amount", "days_to_report", "prior_claims")}


class Screening:
    """CLM-1002 at Risk, whose records search takes as long as the test says."""

    def __init__(self) -> None:
        self.clock = Clock(T0)
        self.issuer = MeridianIssuer(now=self.clock)
        self.found = asyncio.Event()
        self.risk = RiskPartner(release="2026.12", lookups=self.found, now=self.clock,
                                revocations=revocation_sources(self.issuer))
        self.chain = self.fresh()
        self.task = ""

    def fresh(self) -> Chain:
        return claims_chain("risk", "fraud_screening", issuer=self.issuer)

    async def call(self, method: str, params: dict[str, Any],
                   chain: Chain | None = None) -> Any:
        return await rpc(self.risk.app, "claims", chain or self.chain, method, params)

    async def start(self) -> None:
        sent = {**message("screen_fraud", data(**CLAIM, police_report="PR-5521")),
                "configuration": {"returnImmediately": True}}
        self.task = result(await self.call("SendMessage", sent))["task"]["id"]

    async def stored(self, state: str) -> Any:
        """The task as Risk holds it, once its run has ended."""
        served: Any = self.risk.guard.app
        store = served.state.handler.task_store
        for _ in range(400):
            task = await store.get(self.task, ServerCallContext())
            if task and TaskState.Name(task.status.state) == state:
                return task
            await asyncio.sleep(0.005)
        raise AssertionError(f"never {state}: "
                             f"{TaskState.Name(task.status.state) if task else None}")

    def runs(self) -> int:
        return len(self.risk.executor.received)


async def test_a_result_does_not_leave_on_a_revoked_chain() -> None:
    at = Screening()
    await at.start()
    at.clock.advance(3 * MINUTE)
    at.issuer.revoke(ADJUSTER, at.clock())
    at.clock.advance(61)
    at.found.set()  # the screening finishes after she is suspended
    task = await at.stored("TASK_STATE_CANCELED")
    assert not task.artifacts and "revoked" in str(task.status.message)


async def test_a_result_waits_for_a_fresh_chain_when_this_one_has_run_out() -> None:
    at = Screening()
    await at.start()
    at.clock.advance(16 * MINUTE)  # her root lived 15
    at.found.set()
    task = await at.stored("TASK_STATE_AUTH_REQUIRED")
    assert not task.artifacts
    context = {"taskId": at.task, "contextId": task.context_id}
    stale = await at.call("SendMessage", message("screen_fraud", data(), **context))
    assert "expired" in refusal(stale)
    renewed = await at.call("SendMessage", message("screen_fraud", data(), **context),
                            at.fresh())
    assert not refusal(renewed)
    # Read from the store: an answer to a renewal that comes this soon after the pause
    # can still show the pause.
    [artifact] = (await at.stored("TASK_STATE_COMPLETED")).artifacts
    assert "fraud_score" in str(artifact.parts[0].data)
    assert at.runs() == 2  # the order and the renewal: the screening ran once


async def test_no_result_leaves_while_the_list_cannot_be_checked() -> None:
    at = Screening()
    await at.start()
    at.issuer.serving = False
    at.clock.advance(3 * MINUTE)  # past the copy's life and its grace
    at.found.set()
    task = await at.stored("TASK_STATE_AUTH_REQUIRED")
    assert not task.artifacts


async def test_a_held_result_dies_with_a_cancel() -> None:
    at = Screening()
    await at.start()
    at.clock.advance(16 * MINUTE)
    at.found.set()
    await at.stored("TASK_STATE_AUTH_REQUIRED")
    ended = await at.call("CancelTask", {"id": at.task}, at.fresh())
    assert result(ended)["status"]["state"] == "TASK_STATE_CANCELED"
    assert at.risk.executor.undelivered == {}


async def test_claims_renews_a_screening_that_outlived_its_chain() -> None:
    # Claims' own graph, unchanged: what it does for Northgate's kept estimate.
    at = Screening()
    fed = Federation(A2APartners(
        risk=at.risk, northgate=NorthgatePartner(now=at.clock),
        finance=FinancePartner(now=at.clock)), issuer=at.issuer, seams=RETURNS_EARLY)
    graph = await fed.graph(checkpointer=InMemorySaver())
    with pytest.raises(TaskUnfinished):
        await graph.ainvoke(suspect_claim(), thread("late"))
    at.clock.advance(16 * MINUTE)
    at.found.set()
    [sent] = at.risk.executor.received
    at.task = sent["task_id"]
    await at.stored("TASK_STATE_AUTH_REQUIRED")
    out = await graph.ainvoke(suspect_claim(), thread("late"))
    assert out["fraud_score"] == 82 and out["decision"] == "refer"
    assert out["ledger"]["fraud_screening"]["state"] == "completed"
    assert at.runs() == 2 and at.risk.executor.undelivered == {}
