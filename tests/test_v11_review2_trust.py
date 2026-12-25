"""v1.1 after the second review: what one bad answer may stop. A suspended skill gets no
new work and no fresh authority, and still settles and undoes what it did. A shop's note
that is too long stops its own claim, and no other."""

from collections.abc import Iterator
from typing import Any

import pytest
from langgraph.types import Command

import seamkit.ledger
from meridian.assembled import unusual_repair
from meridian.drill import T0
from meridian.federated import EXPECTED, SEAMS, A2APartners
from meridian.inprocess import ClaimState
from meridian.saga import reopen
from meridian.risk_server import (
    BASIS_DEGRADED,
    BASIS_FULL,
    RISK_TERMS_2027_02,
    RiskPartner,
)
from meridian.samples import clean_claim
from northgate.server import NorthgatePartner
from seamkit.contract import load_expectations, seam_spec
from seamkit.drill import Clock
from seamkit.errors import CardUntrusted, MalformedAnswer, SeamError
from tests.test_ch12_retries import PAY, Meridian
from tests.test_ch13_compensation import BOOKING, Saga
from tests.v11_review import FA_12
from tests.wire import Federation, thread

pytestmark = pytest.mark.anyio

SMALL: Any = {**clean_claim(), "amount": 2_000.0}  # Finance pays it without asking


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> Iterator[Clock]:
    """One clock for every owner: Meridian's issuer, the partners, and the ledger."""
    shared = Clock(T0)
    monkeypatch.setattr(seamkit.ledger, "CLOCK", shared)
    yield shared


async def test_one_shops_long_note_does_not_stop_every_other_claim(clock: Clock) -> None:
    """A shop writes 601 characters where Claims takes 600. That claim needs a person.
    Every other claim's estimate is as good as it was."""
    partners = A2APartners(northgate=NorthgatePartner(
        now=clock, notes={"CLM-1001": "The bumper is scratched. " * 25}))
    fed = Federation(partners)
    graph = await fed.graph()
    for value, tid in ((clean_claim(), "long"), (None, "long"), (clean_claim(), "new")):
        with pytest.raises(MalformedAnswer, match="over its 600"):  # each run says why
            await graph.ainvoke(value, thread(tid))
        values = (await graph.aget_state(thread(tid))).values
        assert "repair_estimate" not in values and "decision" not in values
    other: ClaimState = {**clean_claim(), "claim_id": "CLM-1002"}
    out = await graph.ainvoke(other, thread("other"))
    assert out["decision"] == "paid"


async def test_a_lost_payment_is_recorded_once_the_skill_is_trusted_again(
        clock: Clock) -> None:
    """The seam of C and D: paid, the answer lost, and the skill suspended by another
    claim's answer. The claim may wait, and may not end wrong."""
    meridian = Meridian(clock)
    graph = await meridian.graph()
    meridian.pay.drops, meridian.pay.down_after_drop = 1, True
    with pytest.raises(SeamError):
        await graph.ainvoke(SMALL, thread("lost"))
    meridian.pay.down = False
    record = meridian.connections[PAY].record("pay_claim")
    record.malformed.add("another")
    for _ in range(2):
        with pytest.raises(CardUntrusted):
            await graph.ainvoke(None, thread("lost"))
    assert "decision" not in (await graph.aget_state(thread("lost"))).values
    record.malformed.clear()
    clock.advance(3 * 24 * 3600)  # and Finance's key window has run out meanwhile
    out = await graph.ainvoke(None, thread("lost"))
    assert out["decision"] == "paid" and len(meridian.finance.paid) == 1


async def test_a_suspended_forward_skill_does_not_stop_its_undo(clock: Clock) -> None:
    saga = Saga(clock)
    graph = await saga.graph()
    await saga.paid(graph, "one")
    saga.nodes[PAY].partner.record("pay_claim").malformed.add("another")
    saga.nodes[BOOKING].partner.record("book_repair").malformed.add("another")
    out = await reopen(graph, thread("one"), prior_claims=3)
    assert (out["undone"][PAY], out["undone"][BOOKING]) == ("compensated",) * 2


async def test_a_suspended_skill_is_given_no_fresh_authority(clock: Clock) -> None:
    """Finance waits on a fresh chain to use its approver's yes. pay_claim is suspended
    meanwhile. The gate renews before the node asks the trust policy: Finance pays on
    authority a suspended skill was handed, and the claim does not record it."""
    meridian = Meridian(clock)
    graph = await meridian.graph()
    await meridian.approve_at_claims(graph, "r")
    [task_id] = meridian.payment_tasks()
    clock.advance(20 * 60)  # her chain has run out
    assert await meridian.finance.approve(task_id, FA_12) != "ok"
    with pytest.raises(SeamError):  # recorded: Finance needs a chain
        meridian.connections[PAY].record("pay_claim").malformed.add("another")
        await graph.ainvoke(None, thread("r"))
    assert meridian.finance.paid == []


@pytest.mark.parametrize("file", ["", ".costed", ".evidenced"])
@pytest.mark.parametrize(("lost", "basis", "decision"), [
    (True, BASIS_DEGRADED, "refer"), (False, BASIS_FULL, "paid")])
async def test_no_graph_pays_a_claim_screened_without_its_history(
        clock: Clock, file: str, lost: bool, basis: str,
        decision: str) -> None:
    """Risk 2027.02 says so in `basis`. Every file Claims has for the seam reads it, so
    the claim is referred whichever graph it is in."""
    risk = RiskPartner(release="2027.02", terms=RISK_TERMS_2027_02, now=clock,
                       assistant=unusual_repair)
    fed = Federation(A2APartners(risk=risk), seams={
        **SEAMS, "fraud_screening": seam_spec(load_expectations(
            EXPECTED / f"fraud_screening{file}.toml"))})
    graph = await fed.graph()
    tool = await risk.history_tool()

    async def down(*args: Any, **kwargs: Any) -> Any:
        raise SeamError("estimate_history", "down")

    if lost:
        object.__setattr__(tool, "coroutine", down)
    out = await graph.ainvoke({**clean_claim(), "amount": 11_000.0}, thread("bare"))
    assert "police report" in out["__interrupt__"][0].value["why"]
    out = await graph.ainvoke(Command(resume={"police_report": "PR-2041"}),
                              thread("bare"))
    assert (out["screening_basis"], out["decision"]) == (basis, decision)


async def test_a_basis_the_terms_state_and_the_answer_lacks_is_malformed(
        clock: Clock, monkeypatch: pytest.MonkeyPatch) -> None:
    """Read where the terms state it: a release that promises nothing owes nothing, and
    one that promises it may not leave it out."""
    without = Federation(A2APartners(risk=RiskPartner(now=clock)))
    out = await (await without.graph()).ainvoke(SMALL, thread("old"))
    assert out["decision"] == "paid" and "screening_basis" not in out
    risk = RiskPartner(release="2027.02", terms=RISK_TERMS_2027_02, now=clock)
    monkeypatch.setattr(risk.executor, "to_artifact",
                        lambda out: {"fraud_score": out["fraud_score"]})
    fed = Federation(A2APartners(risk=risk))
    with pytest.raises(MalformedAnswer, match=r"lacks \['basis'\]"):
        await (await fed.graph()).ainvoke(SMALL, thread("new"))
