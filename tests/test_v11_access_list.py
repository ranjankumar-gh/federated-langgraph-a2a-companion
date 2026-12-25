"""A1 (Chapter 6): the order book stays shut. ListTasks returns the caller's own tasks."""

from typing import Any

import pytest

from northgate.server import NorthgatePartner
from seamkit.delegation import Chain
from tests.v11_access import (
    claims_chain,
    data,
    insurer_b_chain,
    message,
    result,
    risk_chain,
    rpc,
)

pytestmark = pytest.mark.anyio


async def estimate(northgate: NorthgatePartner, workload: str, chain: Chain,
                   claim: str) -> str:
    task = result(await rpc(northgate.app, workload, chain, "SendMessage", message(
        "estimate_repair", data(claim_id=claim, damaged_parts=["door"]))))["task"]
    assert task["artifacts"]
    return str(task["id"])


async def listed(northgate: NorthgatePartner, workload: str, chain: Chain,
                 **params: Any) -> dict[str, Any]:
    return result(await rpc(northgate.app, workload, chain, "ListTasks", {
        "includeArtifacts": True, **params}))


async def test_each_customer_lists_its_own_tasks_and_no_others() -> None:
    northgate = NorthgatePartner()
    ours = await estimate(northgate, "claims", claims_chain(claim="CLM-1001"),
                          "CLM-1001")
    theirs = await estimate(northgate, "insurer-b", insurer_b_chain(), "B-2201")
    for workload, chain, own in (("claims", claims_chain(claim="CLM-1001"), ours),
                                 ("insurer-b", insurer_b_chain(), theirs)):
        page = await listed(northgate, workload, chain)
        assert [task["id"] for task in page["tasks"]] == [own]
        assert page["totalSize"] == 1  # not even how many others there are
        assert page["tasks"][0]["artifacts"]


async def test_another_department_is_another_caller() -> None:
    northgate = NorthgatePartner()
    await estimate(northgate, "claims", claims_chain(), "CLM-1002")
    page = await listed(northgate, "risk", risk_chain())
    assert page.get("tasks", []) == [] and page.get("totalSize", 0) == 0


async def test_a_task_the_chain_may_not_read_is_listed_without_what_it_says() -> None:
    # The same service sent both. It may know that the other task exists, because it
    # looks its lost sends up here (Chapter 12), but this chain is for one claim.
    northgate = NorthgatePartner()
    other = await estimate(northgate, "claims", claims_chain(), "CLM-1002")
    mine = await estimate(northgate, "claims", claims_chain(claim="CLM-1001"),
                          "CLM-1001")
    page = await listed(northgate, "claims", claims_chain(claim="CLM-1001"))
    tasks = {task["id"]: task for task in page["tasks"]}
    assert set(tasks) == {mine, other} and tasks[mine]["artifacts"]
    bare = tasks[other]
    # A list's answer spells empty fields out, so read them, and don't look for keys.
    assert not bare.get("artifacts") and not bare["status"].get("message")
    [first] = bare["history"]  # the key that opened it and its skill, and no more
    assert first["messageId"] and first["metadata"] == {"skill": "estimate_repair"}
    assert not first.get("parts") and "CLM-1002" not in str(bare)


async def test_the_pages_hold_only_the_callers_tasks() -> None:
    northgate = NorthgatePartner()
    chain, ours = claims_chain(claim="CLM-1001"), set()
    for _ in range(3):
        ours.add(await estimate(northgate, "claims", chain, "CLM-1001"))
        await estimate(northgate, "insurer-b", insurer_b_chain(), "B-2201")
    found, token = [], ""
    while True:
        page = await listed(northgate, "claims", chain, pageSize=2, pageToken=token)
        found += [task["id"] for task in page["tasks"]]
        if not (token := page.get("nextPageToken", "")):
            break
    assert len(found) == 3 and set(found) == ours
