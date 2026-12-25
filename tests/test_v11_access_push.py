"""A8 (Chapter 11): only a task's own sender leaves, reads, adds or replaces an address
on it, and only an address the two companies agreed on beforehand is ever rung."""

import asyncio
import json
from typing import Any

import httpx
import pytest

from meridian.finance_server import FinancePartner
from meridian.identity import ADJUSTER
from northgate.server import NorthgatePartner
from tests.v11_access import (
    claims_chain,
    data,
    insurer_b_chain,
    message,
    refusal,
    result,
    risk_chain,
    rpc,
)

pytestmark = pytest.mark.anyio

AGREED = "http://claims.example.test/push/clm-1002/repair_estimate"
FRAME = data(claim_id="CLM-1002", damaged_parts=["frame"])


class Rung:
    """Whoever answers at whatever address the partner posts to."""

    def __init__(self) -> None:
        self.urls: list[str] = []

    def http(self) -> httpx.AsyncClient:
        def answer(request: httpx.Request) -> httpx.Response:
            self.urls.append(str(request.url))
            return httpx.Response(202)
        return httpx.AsyncClient(transport=httpx.MockTransport(answer))


def config(url: str = AGREED, **ids: str) -> dict[str, Any]:
    return {"url": url, "token": "the-callers-secret", **ids}


async def ordered(northgate: NorthgatePartner) -> str:
    """CLM-1002's frame, with Claims' address on its task."""
    sent = {**message("estimate_repair", FRAME),
            "configuration": {"taskPushNotificationConfig": config()}}
    return str(result(await rpc(northgate.app, "claims", claims_chain(), "SendMessage",
                                sent))["task"]["id"])


async def test_nobody_else_touches_the_addresses_on_a_task() -> None:
    rung = Rung()
    northgate = NorthgatePartner(push=rung.http())
    task = await ordered(northgate)
    theirs = "http://insurer-b.example.test/push"
    for workload, chain in (("insurer-b", insurer_b_chain()),
                            ("insurer-b", insurer_b_chain(ADJUSTER, ["CLM-1002"])),
                            ("risk", risk_chain())):
        for method, params in (
                ("ListTaskPushNotificationConfigs", {"taskId": task}),
                ("GetTaskPushNotificationConfig", {"taskId": task, "id": task}),
                ("CreateTaskPushNotificationConfig", config(theirs, taskId=task)),
                ("CreateTaskPushNotificationConfig",
                 config(theirs, task_id=task, id=task)),  # in the place of Claims' own
                ("DeleteTaskPushNotificationConfig", {"taskId": task, "id": task}),
                ("SendMessage", {**message("estimate_repair", FRAME, taskId=task),
                                 "configuration": {
                                     "taskPushNotificationConfig": config(theirs)}})):
            answer = await rpc(northgate.app, workload, chain, method, params)
            assert refusal(answer) == "Task not found", (workload, method)
            assert "secret" not in answer.text
    mine = result(await rpc(northgate.app, "claims", claims_chain(),
                            "ListTaskPushNotificationConfigs", {"taskId": task}))
    assert [found["url"] for found in mine["configs"]] == [AGREED]


async def test_the_tasks_own_sender_reads_adds_and_deletes_addresses() -> None:
    northgate = NorthgatePartner(push=Rung().http())
    task = await ordered(northgate)

    async def mine(method: str, params: dict[str, Any]) -> Any:
        return await rpc(northgate.app, "claims", claims_chain(), method, params)

    again = config(AGREED + "-2", taskId=task, id="second")
    assert result(await mine("CreateTaskPushNotificationConfig", again))["id"] == "second"
    named = {"taskId": task, "id": "second"}
    assert result(await mine("GetTaskPushNotificationConfig", named))["url"]
    assert not refusal(await mine("DeleteTaskPushNotificationConfig", named))
    left = result(await mine("ListTaskPushNotificationConfigs", {"taskId": task}))
    assert [found["url"] for found in left["configs"]] == [AGREED]


@pytest.mark.parametrize("url", [
    "http://10.0.0.7/push", "http://localhost/push/x", "", "claims.example.test/push/x",
    "https://claims.example.test/push/x",  # agreed for http: another address
    "http://claims.example.test:8080/push/x", "http://claims.example.test/pushed/x",
    "http://claims.example.test/admin", "http://claims.example.test/push/../admin",
    "http://claims.example.test/push/%2e%2e/admin",
    "http://claims.example.test/push/..%2fadmin", "http://claims.example.test/push/\\x",
    "http://claims.example.test@10.0.0.7/push/x",
    "http://claims.example.test.example.org/push/x"])
async def test_an_address_nobody_agreed_on_is_refused_and_never_rung(url: str) -> None:
    rung = Rung()
    northgate = NorthgatePartner(push=rung.http())
    sent = {**message("estimate_repair", FRAME),
            "configuration": {"taskPushNotificationConfig": config(url)}}
    answer = await rpc(northgate.app, "claims", claims_chain(), "SendMessage", sent)
    why = "agreed" if url else "Validation failed"  # the SDK itself refuses none
    assert why in refusal(answer) and northgate.executor.received == []
    task = await ordered(northgate)
    before = len(rung.urls)
    added = await rpc(northgate.app, "claims", claims_chain(),
                      "CreateTaskPushNotificationConfig", config(url, taskId=task))
    assert why in refusal(added)
    ended = await rpc(northgate.app, "claims", claims_chain(), "CancelTask", {"id": task})
    assert result(ended)["status"]["state"] == "TASK_STATE_CANCELED"
    for _ in range(100):  # the cancel's own push goes out beside its answer
        if len(rung.urls) > before:
            break
        await asyncio.sleep(0.01)
    assert len(rung.urls) > before and set(rung.urls) == {AGREED}


async def test_an_address_is_agreed_with_one_customer_and_not_with_all() -> None:
    northgate = NorthgatePartner(push=Rung().http())
    sent = {**message("estimate_repair", data(claim_id="B-2201",
                                              damaged_parts=["frame"])),
            "configuration": {"taskPushNotificationConfig": config()}}
    answer = await rpc(northgate.app, "insurer-b", insurer_b_chain(), "SendMessage", sent)
    assert "agreed" in refusal(answer)  # it is Meridian's address


async def test_finance_rings_only_an_agreed_address_too() -> None:
    rung = Rung()
    finance = FinancePartner(push=rung.http())
    order = data(claim_id="CLM-1001", amount=2_400.0, repair_estimate=2_400.0)
    sent = {**message("pay_claim", order), "configuration": {
        "taskPushNotificationConfig": config("http://10.0.0.7/push")}}
    chain = claims_chain("finance", "payments", "CLM-1001")
    answer = await rpc(finance.app, "claims", chain, "SendMessage", sent)
    assert "agreed" in refusal(answer) and finance.paid == [] and rung.urls == []
    assert json.loads(answer.text)["error"]["code"] == -32602
