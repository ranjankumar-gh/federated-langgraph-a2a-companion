"""A6 (Chapters 6, 11, 12 and the closer): a task's owner includes the customer, from
the moment the task exists, for reads, cancels, follow-ups, undos and repeated keys."""

import time
from typing import Any

import pytest
from a2a.server.context import ServerCallContext
from a2a.types import ListTasksRequest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from meridian.identity import ADJUSTER
from northgate.server import TRUSTS, NorthgatePartner
from seamkit.delegation import Chain, Grant, Link, Trust, mint, sign
from tests.v11_access import (
    claims_chain,
    data,
    insurer_b_chain,
    message,
    refusal,
    result,
    rpc,
)

pytestmark = pytest.mark.anyio

FRAME = data(claim_id="CLM-1002", damaged_parts=["frame"])
DOOR = data(claim_id="CLM-1001", damaged_parts=["door"])

# A third insurer, whose service happens to be called "claims" as Meridian's is.
C_KEYS = {owner: Ed25519PrivateKey.generate() for owner in ("insurer-c-idp", "claims")}
INSURER_C = Trust("insurer-c", "insurer-c-idp",
                  {o: k.public_key() for o, k in C_KEYS.items()})


def insurer_c_chain(claim: str, *skills: str, task: str = "") -> Chain:
    fields = frozenset({"claim_id", "damaged_parts", "task"})
    tasks = frozenset({task} if task else ())
    root = sign(Link("insurer-c-idp", "claims", ADJUSTER, frozenset({claim}),
                     frozenset(skills), fields, 1, time.time() + 600),
                C_KEYS["insurer-c-idp"])
    return (root, mint((root,), C_KEYS["claims"], "claims", "northgate",
                       Grant(root.skills, fields, 0, tasks), root.claims))


def three_insurers(release: str = "v7") -> NorthgatePartner:
    northgate = NorthgatePartner(release=release)
    northgate.guard.trusts = {**TRUSTS, INSURER_C.root: INSURER_C}
    return northgate


async def ordered(northgate: NorthgatePartner, part: dict[str, Any],
                  skill: str = "estimate_repair", seam: str = "repair_estimate",
                  **ids: str) -> dict[str, Any]:
    """A task Claims opens at Northgate for the adjuster."""
    claim = str(part["data"]["claim_id"])
    task: dict[str, Any] = result(await rpc(
        northgate.app, "claims", claims_chain(seam=seam, claim=claim), "SendMessage",
        message(skill, part, **ids)))["task"]
    return task


async def test_another_insurer_with_the_same_names_cannot_touch_a_task() -> None:
    northgate = NorthgatePartner()
    task = await ordered(northgate, FRAME)
    theirs = insurer_b_chain(ADJUSTER, ["CLM-1002"])  # its issuer signs any name
    for method in ("GetTask", "CancelTask", "SubscribeToTask"):
        answer = await rpc(northgate.app, "insurer-b", theirs, method,
                           {"id": task["id"]})
        assert refusal(answer) == "Task not found", method
    answer = await rpc(northgate.app, "insurer-b", theirs, "SendMessage", message(
        "estimate_repair", FRAME, taskId=task["id"]))
    assert refusal(answer) == "Task not found"
    mine = await rpc(northgate.app, "claims", claims_chain(), "GetTask",
                     {"id": task["id"]})
    assert result(mine)["status"]["state"] == "TASK_STATE_INPUT_REQUIRED"


async def test_a_repeated_key_is_the_customers_own() -> None:
    northgate = three_insurers("v7.3")  # honours a key for an hour
    first = await ordered(northgate, DOOR, messageId="one-key")
    assert first["artifacts"]
    again = await ordered(northgate, DOOR, messageId="one-key")
    assert again["id"] == first["id"]
    theirs = await rpc(northgate.app, "claims",
                       insurer_c_chain("CLM-1001", "estimate_repair"), "SendMessage",
                       message("estimate_repair", DOOR, messageId="one-key"))
    assert result(theirs)["task"]["id"] != first["id"]
    assert "artifacts" not in result(theirs)["task"]


async def test_another_customers_service_cannot_undo_a_booking() -> None:
    northgate = three_insurers("v7.4")
    booked = await ordered(northgate, DOOR, "book_repair", "repair_booking")
    undo = data(claim_id="CLM-1001", task=booked["id"])
    answer = await rpc(northgate.app, "claims", insurer_c_chain(
        "CLM-1001", "cancel_booking", task=booked["id"]), "SendMessage",
        message("cancel_booking", undo))
    assert answer.status_code == 403 and "was not sent by" in refusal(answer)
    assert northgate.executor.booked[booked["id"]].cancelled is None


async def test_a_task_opened_on_a_stream_has_an_owner() -> None:
    northgate = NorthgatePartner()
    northgate.card.capabilities.streaming = True
    await rpc(northgate.app, "claims", claims_chain(), "SendStreamingMessage",
              message("estimate_repair", FRAME))
    listed = await northgate.handler.task_store.list(ListTasksRequest(),
                                                 ServerCallContext())
    [task] = listed.tasks
    stranger = await rpc(northgate.app, "insurer-b", insurer_b_chain(), "GetTask",
                         {"id": task.id})
    assert refusal(stranger) == "Task not found"
    mine = await rpc(northgate.app, "claims", claims_chain(), "GetTask",
                     {"id": task.id})
    assert result(mine)["id"] == task.id


async def test_a_task_whose_send_ended_in_an_error_has_an_owner() -> None:
    northgate = NorthgatePartner()
    broken = data(claim_id="CLM-1002", damaged_parts=5)  # the executor trips over it
    answer = await rpc(northgate.app, "claims", claims_chain(), "SendMessage",
                       message("estimate_repair", broken))
    assert refusal(answer)  # an error, naming no task, although one was opened
    [task] = (await northgate.handler.task_store.list(ListTasksRequest(),
                                                      ServerCallContext())).tasks
    stranger = await rpc(northgate.app, "insurer-b", insurer_b_chain(), "GetTask",
                         {"id": task.id})
    assert refusal(stranger) == "Task not found"
    mine = await rpc(northgate.app, "claims", claims_chain(), "GetTask",
                     {"id": task.id})
    assert result(mine)["id"] == task.id
