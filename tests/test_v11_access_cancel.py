"""A4 (Chapters 7 and 13): the root minted for a cancel orders, reads and renews
nothing, also in the minute before the partners' lists catch up."""

from typing import Any

import httpx
import pytest

from meridian.drill import MINUTE, T0, DrillFederation, adjusters_run
from meridian.federated import GRANTS
from meridian.identity import ADJUSTER, KEYS, MeridianIssuer, revocation_sources
from meridian.samples import suspect_claim
from northgate.server import NorthgatePartner
from seamkit.delegation import HEADER, Chain, DelegationAuth, decode, mint
from seamkit.drill import Clock
from seamkit.errors import DelegationRefused, DelegationRevoked
from tests.v11_access import claims_chain, data, message, refusal, result, rpc

pytestmark = pytest.mark.anyio

AT = T0 + 3 * MINUTE
FRAME = data(claim_id="CLM-1002", damaged_parts=["frame"])
DOOR = data(claim_id="CLM-1002", damaged_parts=["door"])


def for_a_cancel(issuer: MeridianIssuer, seam: str = "repair_estimate") -> Chain:
    """Claims' chain under a cancel root, minted as its own client mints it."""
    auth = DelegationAuth("claims", KEYS["claims"], "northgate", GRANTS[seam],
                          lambda: issuer.cancel_root(ADJUSTER), NorthgatePartner().card,
                          lambda card: True)
    request = httpx.Request("POST", "http://n.test/", json={"method": "CancelTask"})
    return decode(next(auth.auth_flow(request)).headers[HEADER])


async def paused(clock: Clock) -> tuple[MeridianIssuer, NorthgatePartner, str]:
    """Her frame waits at Northgate, whose copy of the list is still fresh when she is
    suspended: for up to a minute it doesn't know."""
    issuer = MeridianIssuer(now=clock)
    northgate = NorthgatePartner(release="v7.4", now=clock,
                                 revocations=revocation_sources(issuer))
    task = result(await rpc(northgate.app, "claims", claims_chain(issuer=issuer),
                            "SendMessage", message("estimate_repair", FRAME)))["task"]
    issuer.revoke(ADJUSTER, clock())
    return issuer, northgate, str(task["id"])


async def test_a_cancel_root_mints_no_order_and_no_booking() -> None:
    issuer = MeridianIssuer(now=Clock(AT))
    claims_chain(issuer=issuer)
    issuer.revoke(ADJUSTER, AT)
    dead = issuer.cancel_root(ADJUSTER)
    for grant in GRANTS.values():
        with pytest.raises(DelegationRefused, match="widens the skills"):
            mint(dead, KEYS["claims"], "claims", "northgate", grant,
                 frozenset({"CLM-1002"}))


async def test_a_chain_for_a_cancel_does_nothing_else_before_the_lists_catch_up(
        ) -> None:
    clock = Clock(AT)
    issuer, northgate, task = await paused(clock)
    dead, before = for_a_cancel(issuer), len(northgate.executor.received)

    async def call(method: str, params: dict[str, Any]) -> str:
        return refusal(await rpc(northgate.app, "claims", dead, method, params))

    for skill in ("estimate_repair", "book_repair", "CancelTask"):
        assert "for a cancel" in await call("SendMessage", message(skill, DOOR))
    assert "for a cancel" in await call("SendMessage", message(
        "estimate_repair", FRAME, taskId=task))
    for method, params in (("GetTask", {"id": task}), ("ListTasks", {}),
                           ("SubscribeToTask", {"id": task}),
                           ("ListTaskPushNotificationConfigs", {"taskId": task})):
        assert "for a cancel" in await call(method, params), method
    assert len(northgate.executor.received) == before
    ended = await rpc(northgate.app, "claims", dead, "CancelTask", {"id": task})
    assert result(ended)["status"]["state"] == "TASK_STATE_CANCELED"


async def test_a_chain_for_a_cancel_cancels_after_the_lists_catch_up_too() -> None:
    clock = Clock(AT)
    issuer, northgate, task = await paused(clock)
    clock.advance(61)
    dead = for_a_cancel(issuer)
    assert "revoked" in refusal(await rpc(northgate.app, "claims", dead, "GetTask",
                                          {"id": task}))
    ended = await rpc(northgate.app, "claims", dead, "CancelTask", {"id": task})
    assert result(ended)["status"]["state"] == "TASK_STATE_CANCELED"


async def test_a_chain_for_a_cancel_cancels_only_her_tasks() -> None:
    clock = Clock(AT)
    issuer, northgate, _ = await paused(clock)
    dead = for_a_cancel(issuer)
    for after in (0, 61):
        clock.advance(after)
        answer = await rpc(northgate.app, "claims", dead, "CancelTask", {"id": "other"})
        assert refusal(answer)


async def test_the_resume_gate_cancels_within_the_first_minute() -> None:
    fed = DrillFederation()
    estimate, _ = await fed.connect()
    await fed.run(estimate, suspect_claim(), "clm-1002")
    fed.clock.t = AT
    fed.issuer.revoke(ADJUSTER, AT)
    with pytest.raises(DelegationRevoked):
        await estimate.ainvoke(suspect_claim(), adjusters_run("clm-1002"))
    cancel = [e for e in fed.partners.northgate.guard.log if e["method"] == "CancelTask"]
    assert cancel and cancel[-1]["refused"] == ""
    assert fed.partners.northgate.executor.canceled


async def test_the_wire_form_is_one_an_older_partner_reads() -> None:
    # The purpose is in the signed skills. An older guard decodes the chain, refuses any
    # order under it, because the skill isn't granted, and still takes the cancel.
    issuer = MeridianIssuer(now=Clock(AT))
    claims_chain(issuer=issuer)
    issuer.revoke(ADJUSTER, AT)
    root, link = for_a_cancel(issuer)
    assert root.skills == link.skills == frozenset({"CancelTask"})
    assert not root.fields and link.hops == 0
