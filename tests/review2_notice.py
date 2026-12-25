"""Second review of the v1.1 repairs: four lines that no test_v11 test would miss. These
pass, and each fails if its line is taken out. Run: pytest tests/review2_notice.py"""

import contextlib
from collections.abc import Iterator
from typing import Any

import pytest
from a2a.types import CancelTaskRequest
from langgraph.types import Command

import seamkit.ledger
from meridian.drill import T0
from meridian.saga import reopen
from meridian.samples import clean_claim, suspect_claim
from seamkit.drill import Clock
from seamkit.errors import JobUndone, SeamError
from tests.test_ch12_retries import PAY, Meridian, handler_of
from tests.test_ch13_compensation import BEFORE_MERGE, BOOKING, Saga
from tests.v11_review import FA_12, nobody
from tests.wire import Federation, thread

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> Iterator[Clock]:
    shared = Clock(T0)
    monkeypatch.setattr(seamkit.ledger, "CLOCK", shared)
    yield shared


async def pays(saga: Saga, graph: Any, tid: str) -> None:
    asked = (await graph.ainvoke(BEFORE_MERGE, thread(tid)))["__interrupt__"][0].value
    with contextlib.suppress(SeamError):
        await graph.ainvoke(Command(resume=saga.approval(asked)), thread(tid))
    await saga.finance.approve(str(asked["task_id"]), FA_12)
    await graph.ainvoke(None, thread(tid))


async def test_a_second_order_that_was_undone_is_not_made_a_third_time(
        clock: Clock) -> None:
    """remote.py order_again: the first order was cancelled, the next one was paid and
    voided. A new run follows the chain to it, and stops there."""
    saga = Saga(clock)
    graph = await saga.graph()
    first = await saga.booked_and_waiting(graph, "zero")
    await handler_of(saga.finance).on_cancel_task(
        CancelTaskRequest(id=str(first["task_id"])), nobody())
    await pays(saga, graph, "one")
    out = await reopen(graph, thread("one"), prior_claims=3)
    assert out["undone"][PAY] == "compensated"
    key = (await saga.ledger(graph, "one"))[BOOKING]["idempotency_key"]
    saga.nodes[BOOKING].orders.undone.pop(key)  # so that a run reaches the payment
    with pytest.raises(JobUndone) as refused:
        await graph.ainvoke(BEFORE_MERGE, thread("two"))
    assert refused.value.seam == PAY
    entry = (await saga.ledger(graph, "two"))[PAY]
    assert entry["state"] == "canceled" and entry["task_id"] == first["task_id"]


async def test_a_task_undone_while_another_run_waits_on_it_is_not_taken_for_done(
        clock: Clock) -> None:
    """remote.py __call__, after a completed answer: both threads wait on one payment. One
    takes it and is reversed. The other reads "completed" next."""
    saga = Saga(clock)
    graph = await saga.graph()
    asked = await saga.booked_and_waiting(graph, "one")
    await saga.booked_and_waiting(graph, "two")
    with contextlib.suppress(SeamError):
        await graph.ainvoke(Command(resume=saga.approval(asked)), thread("one"))
    await saga.finance.approve(str(asked["task_id"]), FA_12)
    await graph.ainvoke(None, thread("one"))
    await reopen(graph, thread("one"), prior_claims=3)
    with pytest.raises(JobUndone):
        await graph.ainvoke(Command(resume=saga.approval(asked)), thread("two"))
    assert "payment_ref" not in (await graph.aget_state(thread("two"))).values


async def test_the_next_order_gets_a_conversation_of_its_own(clock: Clock) -> None:
    """remote.py order_again: the cancelled task's conversation stopped on its question."""
    meridian = Meridian(clock)
    graph = await meridian.graph()
    claim: Any = clean_claim()
    await graph.ainvoke(claim, thread("one"))
    old = await meridian.entry(graph, "one")
    await handler_of(meridian.finance).on_cancel_task(
        CancelTaskRequest(id=old["task_id"]), nobody())
    await graph.ainvoke(claim, thread("two"))
    new = await meridian.entry(graph, "two")
    assert new["earlier"] == [old["task_id"]]
    assert new["context_id"] and new["context_id"] != old["context_id"]


async def test_a_second_bad_reply_does_not_cross_either() -> None:
    """remote.py __call__: the check is a loop, not one second chance."""
    fed = Federation()
    graph = await fed.graph()
    await graph.ainvoke(suspect_claim(), thread("r"))
    before = len(fed.partners.risk.executor.received)
    for words in ("the shop says it is fine", "please just clear it"):
        out = await graph.ainvoke(Command(resume={"police_report": words}), thread("r"))
        assert out["__interrupt__"][0].value["refused"]
        assert len(fed.partners.risk.executor.received) == before
