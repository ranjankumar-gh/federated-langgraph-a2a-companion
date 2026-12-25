"""v1.1, what leaves through a seam: a field nobody tagged stays (C1, Chapter 8)."""

from collections.abc import Mapping
from typing import Any, cast

import pytest

from meridian.data_classes import MERIDIAN_POLICY
from meridian.federated import A2APartners
from meridian.incident import INCIDENT_NOTE
from meridian.inprocess import ClaimState, Node
from meridian.samples import clean_claim
from northgate.server import NorthgatePartner
from seamkit.errors import UntrustedEgress
from seamkit.ingress import Provenance, derive, egress
from tests.wire import Federation, thread

pytestmark = pytest.mark.anyio


def noted() -> A2APartners:
    return A2APartners(northgate=NorthgatePartner(notes={"CLM-1001": INCIDENT_NOTE}))


# C1: no tag means "don't send" ---------------------------------------------------------

def forgets_its_tag(state: ClaimState) -> ClaimState:
    """A review step that writes the memo from the shop's note, and records nothing."""
    return {"payment_memo": state["estimate_notes"], "completed": ["review_estimate"]}


def tags_only_the_memo(state: ClaimState) -> ClaimState:
    """It drafts from the note without a tag, then derives the memo from the draft."""
    # `policy` may cross to Finance, so only the missing tag can stop the memo
    return {"policy": {"terms": state["estimate_notes"]},
            "payment_memo": state["estimate_notes"], "completed": ["review_estimate"],
            "provenance": {"payment_memo": derive(state["provenance"], "policy")}}


@pytest.mark.parametrize("review", [forgets_its_tag, tags_only_the_memo])
async def test_a_memo_with_a_forgotten_tag_never_reaches_finance(review: Node) -> None:
    partners = noted()
    graph = await Federation(partners).graph(review=review)
    with pytest.raises(UntrustedEgress, match="payment_memo"):
        await graph.ainvoke(clean_claim(), thread("untagged"))
    assert partners.finance.executor.received == []  # the payment included


def test_a_result_derived_from_an_untagged_input_is_text() -> None:
    assert derive({}, "draft")["kind"] == "text"
    assert derive({}, "draft", closed=True)["kind"] == "value"  # a schema stands between


def test_a_closed_result_of_an_untagged_input_does_not_leave() -> None:
    # The schema closes the words. Which data they were made from, nobody recorded.
    tags: Mapping[str, Provenance] = {"payment_memo": derive({}, "draft", closed=True)}
    with pytest.raises(UntrustedEgress, match="derived from draft, which has no tag"):
        egress({"payment_memo": "ok"}, tags, "Finance", MERIDIAN_POLICY, "payments")


async def test_a_claims_own_fields_are_tagged_when_it_arrives() -> None:
    out = await (await Federation().graph()).ainvoke(clean_claim(), thread("own"))
    assert out["decision"] == "paid"  # an honest claim still crosses every seam
    own = cast(dict[str, Any], out["provenance"])["amount"]
    assert (own["seam"], own["kind"], own["derived_from"]) == ("", "value", [])
