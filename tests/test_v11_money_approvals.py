"""v1.1, the approval repairs: a signed no is a no, Finance checks its own people, a
refused answer leaves the question open, a called-off payment cannot be approved, and a
suspended manager's yes no longer counts. Every test counts the payments Finance made."""

from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import pytest
from langgraph.types import Command

import seamkit.ledger
from meridian.drill import T0
from meridian.identity import ISSUER, KEYS, MANAGER_SESSION, MERIDIAN
from meridian.inprocess import ClaimGraph
from meridian.samples import clean_claim
from seamkit.approval import decode_approval, encode_approval, refuse_approval
from seamkit.drill import Clock
from seamkit.errors import PartnerFailed
from tests.test_ch10_resume import TwoParty, asked_of, context
from tests.wire import thread

pytestmark = pytest.mark.anyio

FA_12 = "finance:fa-12"


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> Iterator[Clock]:
    """One clock for every owner: Meridian's issuer, Finance, and Claims' ledger."""
    shared = Clock(T0)
    monkeypatch.setattr(seamkit.ledger, "CLOCK", shared)
    yield shared


async def asked_on(meridian: TwoParty, tid: str) -> tuple[ClaimGraph, dict[str, Any]]:
    """The claim runs up to Finance's question for Claims' manager."""
    graph = await meridian.graph()
    return graph, asked_of(await graph.ainvoke(clean_claim(), thread(tid)))


def answered(meridian: TwoParty, asked: dict[str, Any], *, yes: bool,
             session: str = MANAGER_SESSION) -> dict[str, Any]:
    """What the approver's screen sends: her decision, signed by Meridian's issuer."""
    signed = meridian.issuer.approve(session, str(asked["task_id"]),
                                     str(asked["claim_id"]), float(asked["amount"]),
                                     str(asked["asked"]), approved=yes)
    return {"approved": yes, "approval": encode_approval(signed)}


async def state_at_finance(meridian: TwoParty, task_id: str) -> str:
    task = await meridian.finance.executor.store.get(task_id, context())
    assert task is not None
    return seamkit.ledger.state_name(task.status.state)


# B1: the yes is inside the signed statement ------------------------------------------

async def test_a_signed_no_closes_the_question_and_pays_nothing(clock: Clock) -> None:
    meridian = TwoParty(clock)
    graph, asked = await asked_on(meridian, "no")
    with pytest.raises(PartnerFailed):
        await graph.ainvoke(Command(resume=answered(meridian, asked, yes=False)),
                            thread("no"))
    assert await state_at_finance(meridian, str(asked["task_id"])) == "failed"
    assert meridian.finance.executor.waiting == {}  # Finance's approver: never asked
    assert meridian.finance.paid == []


async def test_a_signed_yes_beside_a_no_is_not_a_yes(clock: Clock) -> None:
    """The screen says no and the credential says yes: unclear, so it is refused."""
    meridian = TwoParty(clock)
    graph, asked = await asked_on(meridian, "mixed")
    answer = {**answered(meridian, asked, yes=True), "approved": False}
    try:
        await graph.ainvoke(Command(resume=answer), thread("mixed"))
    except PartnerFailed:
        pass
    assert meridian.finance.executor.waiting == {}
    assert meridian.finance.paid == []


def test_the_decision_is_under_the_signature(clock: Clock) -> None:
    """A signed no with its decision rewritten, or left out, no longer verifies."""
    meridian = TwoParty(clock)
    asked = {"task_id": "t", "claim_id": "CLM-1001", "amount": 3_000.0, "asked": "q"}
    signed = decode_approval(answered(meridian, asked, yes=False)["approval"])
    assert signed is not None and signed.decision == "no"

    def why(approval: Any) -> str:
        return refuse_approval({"approval": encode_approval(approval)},
                               {ISSUER: MERIDIAN.keys[ISSUER]}, signed.role, "t",
                               "CLM-1001", 3_000.0, "q")

    assert KEYS[ISSUER].public_key() == MERIDIAN.keys[ISSUER]
    assert "said no" in why(signed)
    assert "signature" in why(replace(signed, decision="yes"))
