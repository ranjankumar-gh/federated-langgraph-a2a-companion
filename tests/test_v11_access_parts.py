"""A3 (Chapters 6 and 10): the guard and the work read the same bytes of a message."""

from typing import Any

import pytest

from meridian.finance_server import FinancePartner
from meridian.identity import MANAGER_SESSION, MeridianIssuer
from meridian.policy_server import PolicyServer
from northgate.server import NorthgatePartner
from seamkit.approval import encode_approval
from seamkit.ledger import question_digest
from tests.v11_access import (
    claims_chain,
    data,
    message,
    refusal,
    result,
    rpc,
    text,
)

pytestmark = pytest.mark.anyio

PHOTO = "https://example.test/clm-1002.jpg"


async def frame_estimate(northgate: NorthgatePartner) -> dict[str, Any]:
    """CLM-1002's frame, sent by Claims: Northgate asks for a photo and waits."""
    task: dict[str, Any] = result(await rpc(
        northgate.app, "claims", claims_chain(), "SendMessage",
        message("estimate_repair", data(claim_id="CLM-1002",
                                        damaged_parts=["frame"]))))["task"]
    assert task["status"]["state"] == "TASK_STATE_INPUT_REQUIRED"
    return task


async def test_a_field_never_granted_does_not_ride_behind_another_part() -> None:
    northgate = NorthgatePartner()
    task = await frame_estimate(northgate)
    ungranted = data(claim_id="CLM-1002", damaged_parts=["frame"], photo_url=PHOTO)
    for parts in ([ungranted],  # read by both: refused before this repair too
                  [text("here is the photo"), ungranted],  # the guard read the text
                  [data(claim_id="CLM-1002"), ungranted],
                  [ungranted, data(claim_id="CLM-1002")], []):
        answer = await rpc(northgate.app, "claims", claims_chain(), "SendMessage",
                           message("estimate_repair", *parts, taskId=task["id"]))
        assert answer.status_code == 403, parts
    assert northgate.executor.billed == {}  # the estimate never ran


async def test_a_follow_up_is_a_follow_up_however_its_task_is_spelled() -> None:
    # The SDK reads protobuf JSON, where task_id and taskId name the same field.
    northgate = NorthgatePartner()
    task = await frame_estimate(northgate)
    answer = await rpc(northgate.app, "claims", claims_chain(claim="CLM-1001"),
                       "SendMessage", message(
                           "estimate_repair", data(claim_id="CLM-1001",
                                                   damaged_parts=["door"]),
                           task_id=task["id"]))
    assert refusal(answer) == "Task not found"  # CLM-1002's, and this chain is not
    assert northgate.executor.billed == {}


async def test_claims_cannot_give_finances_own_yes_in_a_second_part() -> None:
    issuer = MeridianIssuer()
    finance = FinancePartner(release="2026.12")
    chain = claims_chain("finance", "payments", "CLM-1001", issuer)

    async def send(*parts: dict[str, Any], **ids: str) -> Any:
        return await rpc(finance.app, "claims", chain, "SendMessage",
                         message("pay_claim", *parts, **ids))

    task = result(await send(data(claim_id="CLM-1001", amount=3_000.0,
                                  repair_estimate=3_000.0)))["task"]
    asked = task["status"]["message"]["parts"][0]["data"]
    signed = issuer.approve(MANAGER_SESSION, task["id"], "CLM-1001", 3_000.0,
                            question_digest(asked))
    result(await send(data(approved=True, approval=encode_approval(signed)),
                      taskId=task["id"], contextId=task["contextId"]))
    assert list(finance.executor.waiting) == [task["id"]]  # Finance's approver is next
    answer = await send(text("approved"), data(approver="finance:fa-12"),
                        taskId=task["id"], contextId=task["contextId"])
    assert answer.status_code == 403 and "one data part" in refusal(answer)
    assert finance.paid == []


async def test_a_server_with_no_guard_in_front_refuses_a_second_part_too() -> None:
    policy = PolicyServer()
    answer = await rpc(policy.app, "claims", (), "SendMessage", message(
        "lookup_policy", data(claim_id="CLM-1001", damaged_parts=["door"]),
        data(claim_id="CLM-1002", damaged_parts=["frame"])))
    assert "one data part" in refusal(answer) and policy.executor.received == []
