"""v1.1, the assembled run: a claim screened without its history is referred, never
cleared (C7, Chapter 14's rule), and the gateway looks at what was built and at what a
waiver says (C8, the closer)."""

from collections.abc import Iterator
from dataclasses import replace
from datetime import date
from typing import Any

import pytest
from a2a.client.errors import A2AClientTimeoutError

from meridian.assembled import AUGUST, Assembled, assemble, august
from meridian.inprocess import ClaimState
from meridian.risk_server import BASIS_DEGRADED, BASIS_FULL
from meridian.samples import clean_claim
from seamkit.drill import Clock
from seamkit.gateway import UnguardedSeam, Waiver
from seamkit.remote import RemoteAgentNode

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
def clock() -> Iterator[Clock]:
    with august(Clock(AUGUST)) as shared:
        yield shared


# C7: a screening without the history may refer a claim, never clear it ----------------

UNUSUAL: ClaimState = {**clean_claim(), "amount": 11_000.0}  # one signal: it scores 54


def cut_risk_off(a: Assembled, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only Risk's line to Northgate is down; Claims still reaches everybody."""
    def down(*args: Any, **kwargs: Any) -> Any:
        raise A2AClientTimeoutError("timed out")

    monkeypatch.setattr(a.risk.connections["estimate_history"].client, "send_message",
                        down)


async def test_a_claim_screened_without_its_history_goes_to_a_person(
        clock: Clock, monkeypatch: pytest.MonkeyPatch) -> None:
    a = await assemble(clock)
    cut_risk_off(a, monkeypatch)
    [out] = (await a.run([UNUSUAL])).values()
    assert (out["fraud_score"], out["screening_basis"]) == (54, BASIS_DEGRADED)
    assert out["decision"] == "refer"
    assert a.finance_partner.executor.received == []  # nobody was asked to pay
    assert "repair_estimate" not in out["ledger"]  # nor to estimate


async def test_the_same_claim_with_its_history_is_paid(clock: Clock) -> None:
    [out] = (await (await assemble(clock)).run([UNUSUAL])).values()
    assert (out["screening_basis"], out["decision"]) == (BASIS_FULL, "paid")


# C8: the check reads what was built, and what a waiver says ---------------------------

def test_a_waiver_names_a_reason_a_person_and_a_date() -> None:
    good = Waiver("no price per payment", "manager:mgr-204", date(2028, 8, 1))
    today = date(2027, 8, 2)
    assert good.fails(today) == ""
    assert replace(good, reason=" ").fails(today) == "its waiver gives no reason"
    assert replace(good, accepted_by="").fails(today) == "its waiver names nobody"
    assert replace(good, until=None).fails(today) == "its waiver has no end date"
    assert good.fails(date(2028, 8, 1)) == "its waiver ran out on 2028-08-01"


async def test_empty_waivers_let_no_seam_start(clock: Clock) -> None:
    a = await assemble(clock)
    config = a.claims.config
    bare = {c: Waiver() for c in config.requires}
    a.claims.config = replace(config, seams={
        name: replace(sc, waivers=bare) for name, sc in config.seams.items()})
    with pytest.raises(UnguardedSeam, match=r"payments would start without budget "
                                            r"\(its waiver gives no reason\), evidence"):
        a.claims.check()


async def test_a_waiver_that_ran_out_stops_the_next_start(clock: Clock) -> None:
    a = await assemble(clock)
    a.claims.check()
    clock.advance(366 * 24 * 3600)
    with pytest.raises(UnguardedSeam, match="ran out on 2028-08-01"):
        a.claims.check()


def test_a_waiver_written_as_a_bare_reason_is_refused_with_its_line() -> None:
    assert Waiver.read("no price").fails(date(2027, 8, 2)) == "its waiver names nobody"


@pytest.mark.parametrize(("control", "part"), [
    ("breaker", "breaker"), ("receipts", "receipts"), ("budget", "costs")])
async def test_a_control_taken_off_a_built_node_stops_the_start(
        clock: Clock, control: str, part: str) -> None:
    a = await assemble(clock)
    setattr(a.claims.built["repair_estimate"], part, None)
    with pytest.raises(UnguardedSeam, match=f"repair_estimate would start without "
                                            f"{control}$"):
        a.claims.check()
    cells = " ".join(a.claims.inventory("claims_intake").entries[1].answers.values())
    assert f"{control}: " not in cells  # and the inventory stops saying it's on


async def test_a_node_without_its_gate_filter_or_chain_stops_the_start(
        clock: Clock) -> None:
    a = await assemble(clock)
    held = a.claims.built["payments"]
    a.claims.built["payments"] = RemoteAgentNode(
        replace(held.seam, rules=None), held.partner, breaker=held.breaker,
        receipts=held.receipts)
    a.claims.clients["payments"].auth = None  # type: ignore[assignment]
    with pytest.raises(UnguardedSeam) as refused:
        a.claims.check()
    assert refused.value.missing == ("chain", "revocation", "ingress")


async def test_a_seam_nobody_built_does_not_start(clock: Clock) -> None:
    a = await assemble(clock)
    del a.claims.built["payments"]
    with pytest.raises(UnguardedSeam, match="payments would start without"):
        a.claims.check()


async def test_risks_tool_is_looked_at_too(clock: Clock) -> None:
    a = await assemble(clock)
    a.risk.check()
    a.risk.built["estimate_history"].breaker = None
    with pytest.raises(UnguardedSeam, match="estimate_history would start without "
                                            "breaker"):
        a.risk.check()
