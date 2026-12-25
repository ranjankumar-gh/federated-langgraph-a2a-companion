"""v1.1, "cancelled" is the partner's word: a cancel nobody confirmed leaves the task open,
a person hears about it, and the next run of the claim asks again. Every test compares
what Claims wrote down with what the partner has."""

from collections.abc import Iterator
from dataclasses import replace
from typing import Any, cast

import httpx
import pytest
from langgraph.types import Command

import seamkit.ledger
from meridian.drill import T0
from meridian.finance_server import FINANCE_URL
from meridian.saga import build_saga, reopen
from seamkit.drill import Clock
from seamkit.errors import PartnerUnavailable, TaskUnfinished
from seamkit.resume import wake
from tests.test_ch10_resume import TwoParty
from tests.test_ch12_retries import Wire, no_wait
from tests.test_ch13_compensation import BOOKING, PAY, Saga
from tests.test_v11_money_approvals import answered, asked_on
from tests.wire import thread

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> Iterator[Clock]:
    """One clock for every owner: Meridian's issuer, the partners, and the ledger."""
    shared = Clock(T0)
    monkeypatch.setattr(seamkit.ledger, "CLOCK", shared)
    yield shared


class Deaf(Wire):
    """Finance's door: `lost` cancels never arrive; `cut` closes it to everything."""

    lost = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if b'"CancelTask"' in request.content and self.lost:
            self.lost -= 1
            raise httpx.ReadTimeout("nobody answered the cancel", request=request)
        return await super().handle_async_request(request)


async def waiting_payment(clock: Clock) -> tuple[Saga, Any, Deaf, str]:
    """A repair is booked, and its payment waits on Claims' manager."""
    saga = Saga(clock)
    door = Deaf(saga.finance.app)
    http = {"payments": door.http(FINANCE_URL), "payments.undo": door.http(FINANCE_URL)}
    graph, saga.nodes, saga.undoer = await build_saga(
        saga.partners, http, saga.saver, saga.issuer, saga.records.append,
        saga.findings.append)
    for node in [*saga.nodes.values(), *saga.undoer.undo.values()]:
        node.sleep = no_wait
    record = saga.nodes["repair_estimate"].partner.record("estimate_repair")
    record.clean.update(f"earlier-{n}" for n in range(20))
    asked = await saga.booked_and_waiting(graph, "x")
    return saga, graph, door, str(asked["task_id"])


async def settled(graph: Any) -> dict[str, str]:
    undone: dict[str, str] = (await graph.aget_state(thread("x"))).values["undone"]
    return undone


async def test_a_lost_cancel_is_open_and_a_person_hears(clock: Clock) -> None:
    saga, graph, door, task_id = await waiting_payment(clock)
    door.lost = 99
    with pytest.raises(PartnerUnavailable, match="still open"):
        await reopen(graph, thread("x"), prior_claims=3)
    assert await saga.finance_state(task_id) == "input-required"
    assert (await settled(graph))[PAY] == "open"
    assert (await settled(graph))[BOOKING] == "compensated"  # the rest is undone
    [finding] = saga.findings
    assert (finding.verdict, finding.task_id) == ("open", task_id)
    door.lost = 0
    assert await wake(graph, thread("x"), set()) == "done"  # asked again, and it held
    assert (await settled(graph))[PAY] == "cancelled"
    assert await saga.finance_state(task_id) == "canceled"
    assert saga.finance.paid == [] and len(saga.findings) == 1


async def test_a_payment_made_after_a_lost_cancel_is_voided(clock: Clock) -> None:
    """The undo may be ordered from the finding's task: it was paid, so it's voided."""
    saga, graph, door, task_id = await waiting_payment(clock)
    [asked] = (await graph.aget_state(thread("x"))).interrupts
    with pytest.raises(TaskUnfinished):
        await graph.ainvoke(Command(resume=saga.approval(asked.value)), thread("x"))
    door.lost = 99
    with pytest.raises(PartnerUnavailable):
        await reopen(graph, thread("x"), prior_claims=3)
    await saga.finance.approve(task_id, "finance:fa-12")  # Finance never heard
    door.lost = 0
    assert await wake(graph, thread("x"), set()) == "done"
    assert (await settled(graph))[PAY] == "compensated"
    [paid] = saga.finance.paid
    assert paid["voided"]


async def test_a_partner_that_cannot_be_read_does_not_stop_the_other_undos(
        clock: Clock) -> None:
    saga, graph, door, task_id = await waiting_payment(clock)
    door.down = True
    with pytest.raises(PartnerUnavailable):
        await reopen(graph, thread("x"), prior_claims=3)
    assert (await settled(graph))[PAY] == "open"
    assert saga.booking().cancelled is not None
    assert [f.verdict for f in saga.findings] == ["open"]


async def test_a_lost_cancel_of_an_open_estimate_is_open_too(clock: Clock) -> None:
    saga, graph, _, _ = await waiting_payment(clock)
    plan = saga.undoer.plan.step("repair_estimate")
    entry = (await saga.ledger(graph, "x"))["repair_estimate"]
    open_entry: Any = {**entry, "state": "working"}

    class Unheard:
        partner = saga.nodes["repair_estimate"].partner

        async def cancel(self, task_id: str) -> str:
            return "ReadTimeout"

        async def read(self, task_id: str) -> Any:
            from a2a.types import Task, TaskState, TaskStatus
            return Task(id=task_id, status=TaskStatus(
                state=TaskState.TASK_STATE_WORKING))

    saga.undoer.forward = {"repair_estimate": Unheard()}  # type: ignore[dict-item]
    out = await saga.undoer.end_open("repair_estimate", plan, open_entry, {})
    assert out["undone"] == {"repair_estimate": "open"}


async def test_a_wait_that_ends_while_finance_pays_takes_the_payment(
        clock: Clock) -> None:
    """Claims gives up on the wait, and the answer to its cancel is "too late"."""
    meridian = TwoParty(clock)
    graph, asked = await asked_on(meridian, "w")
    with pytest.raises(TaskUnfinished):
        await graph.ainvoke(Command(resume=answered(meridian, asked, yes=True)),
                            thread("w"))
    clock.advance(120)
    node = cast(Any, graph.nodes["payments"].bound).afunc
    node.seam = replace(node.seam, wait_seconds=60)  # while the chain still holds
    read = node.read

    async def slow(task_id: str) -> Any:
        task = await read(task_id)
        if not meridian.finance.paid:  # Finance's approver says yes just after this read
            await meridian.finance.approve(task_id, "finance:fa-12")
        return task

    node.read = slow
    out = await graph.ainvoke(None, thread("w"))
    assert out["payment_ref"] and len(meridian.finance.paid) == 1
