"""v1.1 after the second review: a book that says a payment was undone has to be right,
because a person pays again on its word. A void that never happened leaves the payment
done; one nobody has confirmed is said to be that; and a raised `job` is a new thread's."""

import contextlib
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from a2a.types import CancelTaskRequest
from langgraph.types import Command

import seamkit.ledger
from meridian.drill import T0
from meridian.identity import Session
from meridian.saga import reopen
from meridian.samples import clean_claim
from seamkit.drill import Clock
from seamkit.errors import JobUndone, MadeByAnother, PartnerUnavailable, SeamError
from seamkit.jobs import OrderBook
from tests.test_ch12_retries import PAY, Crash, Meridian, handler_of
from tests.test_ch13_compensation import BEFORE_MERGE, BOOKING, Saga
from tests.test_v11_money_cancels import waiting_payment
from tests.v11_review import FA_12, nobody, standing, tried
from tests.wire import thread

pytestmark = pytest.mark.anyio

SMALL: Any = {**clean_claim(), "amount": 2_000.0}  # Finance pays it without asking
COLLEAGUE = Session("session-adj-118")


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> Iterator[Clock]:
    """One clock for every owner: Meridian's issuer, the partners, and the ledger."""
    shared = Clock(T0)
    monkeypatch.setattr(seamkit.ledger, "CLOCK", shared)
    yield shared


# The void never happened -----------------------------------------------------------------

@pytest.mark.parametrize("why", ["skill suspended", "failed at Finance"])
async def test_a_void_that_never_happened_leaves_the_payment_done(
        clock: Clock, why: str) -> None:
    """The void is refused before it leaves Claims, or fails at Finance. The payment
    stands, so nobody may be told it was undone: the remedy that error names, raising
    `job`, pays the claim again."""
    saga = Saga(clock)
    graph = await saga.graph()
    await saga.paid(graph, "one")
    if why == "skill suspended":
        saga.undoer.undo[PAY].partner.record("void_payment").malformed.add("another")
    else:
        def broken(request: Any) -> Any:
            raise RuntimeError("Finance's void failed")

        saga.finance.executor.voids = broken
    out = await reopen(graph, thread("one"), prior_claims=3)
    assert out["undone"][PAY] == "uncompensated"
    assert standing(saga.finance) == ["PAY-CLM-1002-8300"]
    key = (await saga.ledger(graph, "one"))[PAY]["idempotency_key"]
    assert key not in saga.nodes[PAY].orders.undone


async def test_a_payment_that_stands_is_taken_by_the_next_run(
        clock: Clock) -> None:
    """The void was not sent, and the booking was undone. `job` would order both again, and
    pay twice: whoever hears of the booking is told to look for a step that stands. The
    payment itself is taken as it is."""
    saga = Saga(clock)
    graph = await saga.graph()
    await saga.paid(graph, "one")
    saga.undoer.undo[PAY].partner.record("void_payment").malformed.add("another")
    await reopen(graph, thread("one"), prior_claims=3)
    with pytest.raises(JobUndone, match="orders every step of the claim again, so none may "
                       "still stand, a payment least of all") as refused:
        await graph.ainvoke(BEFORE_MERGE, thread("two"))
    assert refused.value.seam == BOOKING
    saga.nodes[BOOKING].orders.undone.pop(  # so that a run reaches the payment
        (await saga.ledger(graph, "one"))[BOOKING]["idempotency_key"])
    assert await tried(graph, BEFORE_MERGE, "two") == "paid"
    assert standing(saga.finance) == ["PAY-CLM-1002-8300"]


async def test_an_outage_between_the_read_and_the_void_is_not_called_undone(
        clock: Clock) -> None:
    """Finance goes down after Claims read the payment and before the void arrives. Claims
    cannot tell that from a void whose answer was lost, so it says neither."""
    saga, graph, door, task_id = await waiting_payment(clock)
    asked = (await graph.aget_state(thread("x"))).interrupts[0].value
    with contextlib.suppress(SeamError):
        await graph.ainvoke(Command(resume=saga.approval(asked)), thread("x"))
    await saga.finance.approve(task_id, FA_12)
    await graph.ainvoke(None, thread("x"))
    passed = door.handle_async_request

    async def down_for_sends(request: httpx.Request) -> httpx.Response:
        if b'"SendMessage"' in request.content:
            raise httpx.ConnectError("refused", request=request)
        return await passed(request)

    door.handle_async_request = down_for_sends  # type: ignore[method-assign]
    with contextlib.suppress(PartnerUnavailable):
        await reopen(graph, thread("x"), prior_claims=3)
    door.handle_async_request = passed  # type: ignore[method-assign]
    values = (await graph.aget_state(thread("x"))).values
    assert standing(saga.finance) and values["undone"][PAY] == "uncompensated"
    assert [f.verdict for f in saga.findings if f.seam == PAY] == ["uncompensated"]
    with pytest.raises(JobUndone, match="may or may not have been undone: a person looks "
                       "at that task first") as refused:
        saga.nodes[PAY].still_done(values["ledger"][PAY]["idempotency_key"])
    assert refused.value.task_id == task_id


async def test_a_void_whose_answer_was_lost_is_never_said_to_have_done_nothing(
        clock: Clock) -> None:
    """Finance voided the payment, and Claims died before it heard. The skill is suspended
    when Claims comes back: this time nothing is sent, and the first void still was."""
    saga, graph, door, task_id = await waiting_payment(clock)
    asked = (await graph.aget_state(thread("x"))).interrupts[0].value
    with contextlib.suppress(SeamError):
        await graph.ainvoke(Command(resume=saga.approval(asked)), thread("x"))
    await saga.finance.approve(task_id, FA_12)
    await graph.ainvoke(None, thread("x"))
    door.crash = True
    with pytest.raises(Crash):
        await reopen(graph, thread("x"), prior_claims=3)
    assert standing(saga.finance) == []
    saga.undoer.undo[PAY].partner.record("void_payment").malformed.add("another")
    out = await graph.ainvoke(None, thread("x"))
    assert out["undone"][PAY] == "uncompensated"
    with pytest.raises(JobUndone, match="may or may not"):
        saga.nodes[PAY].still_done(out["ledger"][PAY]["idempotency_key"])


async def test_a_void_that_finance_answered_is_said_to_be_one(clock: Clock) -> None:
    saga = Saga(clock)
    graph = await saga.graph()
    await saga.paid(graph, "one")
    out = await reopen(graph, thread("one"), prior_claims=3)
    with pytest.raises(JobUndone, match="and was then undone. To order it again, a person "
                       "raises `job` on a new thread"):
        saga.nodes[PAY].still_done(out["ledger"][PAY]["idempotency_key"])


def test_a_second_void_that_is_refused_does_not_bring_the_payment_back() -> None:
    """Two threads of a claim hold one payment, and both are reversed."""
    book = OrderBook()
    book.undo("k", "t")
    book.was_undone("k")
    book.undo("k", "t")
    book.stands("k")
    assert book.undone == {"k": "t"}


# `job` ------------------------------------------------------------------------------------

async def test_raising_job_works_where_the_error_says(clock: Clock) -> None:
    """MadeByAnother says: look at the task, or raise the claim's `job` on a new thread.
    A thread goes on with the order it has an entry for, whatever `job` says since."""
    meridian = Meridian(clock)
    meridian.issuer.sessions[COLLEAGUE] = ("adjuster:adj-118", frozenset({"CLM-1001"}))
    graph = await meridian.graph()
    assert await tried(graph, SMALL, "hers") == "paid"
    config = thread("his")
    config["configurable"]["session"] = COLLEAGUE
    with pytest.raises(MadeByAnother, match="raises `job` on a new thread"):
        await graph.ainvoke(SMALL, config)
    again: Any = {**SMALL, "job": "2"}
    assert await tried(graph, again, "his", COLLEAGUE) == "MadeByAnother"
    assert await tried(graph, again, "new", COLLEAGUE) == "paid"


# Undone, and met again ----------------------------------------------------------------------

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
