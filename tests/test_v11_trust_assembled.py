"""v1.1, the assembled run: a claim screened without its history is referred, never
cleared (C7, Chapter 14's rule), and the gateway looks at what was built and at what a
waiver says (C8, the closer)."""

from collections.abc import Iterator
from typing import Any

import pytest
from a2a.client.errors import A2AClientTimeoutError

from meridian.assembled import AUGUST, Assembled, assemble, august
from meridian.inprocess import ClaimState
from meridian.risk_server import BASIS_DEGRADED, BASIS_FULL
from meridian.samples import clean_claim
from seamkit.drill import Clock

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
