"""v1.1, a partner that starts answering differently stays under the limit until a person
accepts the change, however many ordinary claims pass (C6, Chapter 15)."""

from typing import cast

import pytest

from meridian.agents import PART_PRICES
from meridian.canaries import canary_suites
from meridian.drill import T0
from meridian.incident import swap_model
from meridian.inprocess import ClaimState, Node
from meridian.samples import clean_claim
from seamkit.canary import CanarySuite
from seamkit.errors import CardUntrusted
from seamkit.reconcile import Finding
from tests.test_ch15_versions import HOUR, Watched, tier

pytestmark = pytest.mark.anyio

SEAM, SKILL = "repair_estimate", "estimate_repair"


async def changed() -> tuple[Watched, CanarySuite]:
    """Northgate's model was swapped, the round found it, and nobody has accepted it."""
    fed, findings = Watched(), list[Finding]()
    estimate = (await fed.suites(findings))[SEAM]
    swap_model(fed.partners.northgate)
    assert (await estimate.go(T0)).kind == "drift"
    return fed, estimate


def big() -> ClaimState:
    """An estimate over Claims' limit of 5,000 for an unproven skill."""
    return {**clean_claim(), "job": "big", "amount": 9_000.0,
            "damaged_parts": ["bumper", "door"] * 3}


async def test_a_change_nobody_accepted_never_becomes_proven() -> None:
    fed, _ = await changed()
    for n in range(25):  # more than the twenty clean answers that prove a skill
        assert (await fed.run(clean_claim(), f"real-{n}"))["decision"] == "paid"
    assert tier(fed, SEAM, SKILL) == "unproven"
    with pytest.raises(CardUntrusted, match="over the 5,000 an unproven"):
        await fed.run(big(), "big")


async def test_once_a_person_accepts_it_twenty_clean_answers_prove_it() -> None:
    fed, estimate = await changed()
    for n in range(20):  # these came before anybody accepted, so they don't count
        await fed.run(clean_claim(), f"before-{n}")
    estimate.accept("lead:tl-031", T0 + HOUR)
    assert tier(fed, SEAM, SKILL) == "unproven"
    for n in range(20):
        await fed.run(clean_claim(), f"after-{n}")
    assert tier(fed, SEAM, SKILL) == "proven"
    assert (await fed.run(big(), "big"))["decision"] == "paid"


async def test_a_round_back_in_band_does_not_accept_it() -> None:
    fed, estimate = await changed()
    swap_model(fed.partners.northgate, PART_PRICES)  # the old model again, for now
    assert (await estimate.go(T0 + 6 * HOUR)).kind == "in band"
    for n in range(20):
        await fed.run(clean_claim(), f"real-{n}")
    assert tier(fed, SEAM, SKILL) == "unproven"


async def test_a_second_suite_on_the_seam_does_not_accept_it() -> None:
    fed, estimate = await changed()
    canary_suites({SEAM: cast(Node, estimate.node)})
    assert fed.connections[SEAM].unaccepted(SKILL)
