"""A5 (Chapter 7): a follow-up, a read and a cancel are tied to the workload, the skill
and the claim of the order that opened the task, and so is the conversation it is in."""

from typing import Any

import pytest

from meridian.drill import MINUTE, T0, DrillFederation, adjusters_run
from meridian.finance_server import FinancePartner
from meridian.identity import MeridianIssuer
from meridian.risk_server import RiskPartner
from meridian.samples import suspect_claim
from northgate.server import NorthgatePartner
from tests.v11_access import (
    claims_chain,
    data,
    message,
    refusal,
    result,
    risk_chain,
    rpc,
)

pytestmark = pytest.mark.anyio

FRAME = data(claim_id="CLM-1002", damaged_parts=["frame"])
DOOR = data(claim_id="CLM-1002", damaged_parts=["door"])


async def test_risk_cannot_answer_the_pause_of_a_task_claims_ordered() -> None:
    fed = DrillFederation()
    estimate, _ = await fed.connect()
    await fed.run(estimate, suspect_claim(), "clm-1002")  # 10:00, for 21 minutes
    fed.clock.t = T0 + 21 * MINUTE
    fed.assessors.set()
    await fed.settle()
    northgate = fed.partners.northgate
    [task_id] = northgate.executor.pending  # auth-required: the 8,300 is kept
    entry = (await estimate.aget_state(adjusters_run("clm-1002"))).values[
        "ledger"]["repair_estimate"]
    answer = await rpc(northgate.app, "risk", risk_chain(issuer=fed.issuer),
                       "SendMessage", message("estimate_history", data(),
                                              taskId=task_id,
                                              contextId=entry["context_id"]))
    assert refusal(answer) == "Task not found"
    assert list(northgate.executor.pending) == [task_id]  # kept for who ordered it
    assert northgate.executor.billed == {}
    renewed = await rpc(northgate.app, "claims", claims_chain(issuer=fed.issuer),
                        "SendMessage", message("estimate_repair", data(),
                                               taskId=task_id,
                                               contextId=entry["context_id"]))
    assert result(renewed)["task"]["status"]["state"] == "TASK_STATE_COMPLETED"


async def test_risk_cannot_read_or_cancel_what_claims_ordered() -> None:
    northgate = NorthgatePartner()
    for part, state in ((DOOR, "TASK_STATE_COMPLETED"),
                        (FRAME, "TASK_STATE_INPUT_REQUIRED")):
        task = result(await rpc(northgate.app, "claims", claims_chain(), "SendMessage",
                                message("estimate_repair", part)))["task"]
        for method in ("GetTask", "CancelTask", "SubscribeToTask"):
            answer = await rpc(northgate.app, "risk", risk_chain(), method,
                               {"id": task["id"]})
            assert refusal(answer) == "Task not found", method
        mine = await rpc(northgate.app, "claims", claims_chain(), "GetTask",
                         {"id": task["id"]})
        assert result(mine)["status"]["state"] == state


async def test_a_chain_for_another_skill_cannot_use_the_task() -> None:
    northgate = NorthgatePartner(release="v7.4")
    task = result(await rpc(northgate.app, "claims", claims_chain(), "SendMessage",
                            message("estimate_repair", FRAME)))["task"]
    booking = claims_chain(seam="repair_booking")
    for method in ("GetTask", "CancelTask"):
        answer = await rpc(northgate.app, "claims", booking, method, {"id": task["id"]})
        assert refusal(answer) == "Task not found", method
    follow = message("book_repair", FRAME, taskId=task["id"])
    answer = await rpc(northgate.app, "claims", booking, "SendMessage", follow)
    assert refusal(answer) == "Task not found"
    assert northgate.executor.booked == {}


async def test_a_follow_up_names_no_other_claim_than_its_task() -> None:
    northgate = NorthgatePartner()
    task = result(await rpc(northgate.app, "claims", claims_chain(), "SendMessage",
                            message("estimate_repair", FRAME)))["task"]
    other = data(claim_id="CLM-1001", damaged_parts=["door"])
    answer = await rpc(northgate.app, "claims", claims_chain(), "SendMessage",
                       message("estimate_repair", other, taskId=task["id"]))
    assert answer.status_code == 403 and "CLM-1001" in refusal(answer)
    assert northgate.executor.estimates == {}


async def test_a_new_order_cannot_join_another_orders_conversation() -> None:
    # The conversation is the partner's thread: an order that joins one that is waiting
    # for an answer is taken for the answer.
    issuer, finance = MeridianIssuer(), FinancePartner(release="2026.12")

    async def pay(claim: str, amount: float, **ids: str) -> Any:
        return await rpc(
            finance.app, "claims", claims_chain("finance", "payments", claim, issuer),
            "SendMessage", message("pay_claim", data(
                claim_id=claim, amount=amount, repair_estimate=amount), **ids))

    paused = result(await pay("CLM-1001", 3_000.0))["task"]
    assert paused["status"]["state"] == "TASK_STATE_INPUT_REQUIRED"
    joined = await pay("CLM-1002", 100.0, contextId=paused["contextId"])
    assert joined.status_code == 403 and "conversation" in refusal(joined)
    assert len(finance.executor.received) == 1
    invented = await pay("CLM-1002", 100.0, contextId="a-name-finance-never-gave")
    assert invented.status_code == 403 and "conversation" in refusal(invented)
    assert finance.paid == []


async def test_a_follow_up_with_no_context_continues_its_tasks_own() -> None:
    # A2A 1.0.1, section 3.4.3: agents MUST infer the contextId from the task.
    risk = RiskPartner()
    chain = claims_chain("risk", "fraud_screening")
    claim = {k: suspect_claim()[k] for k in (
        "claim_id", "amount", "days_to_report", "prior_claims")}
    task = result(await rpc(risk.app, "claims", chain, "SendMessage",
                            message("screen_fraud", data(**claim))))["task"]
    assert task["status"]["state"] == "TASK_STATE_INPUT_REQUIRED"
    answer = await rpc(risk.app, "claims", chain, "SendMessage", message(
        "screen_fraud", data(police_report="PR-5521"), taskId=task["id"]))
    done = result(answer)["task"]
    assert done["status"]["state"] == "TASK_STATE_COMPLETED"
    assert done["contextId"] == task["contextId"]
