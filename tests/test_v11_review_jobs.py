"""v1.1 after the review: what a job's key means once its task is over. Nothing came of
the task: the job is ordered again, once, under a key that follows on. It was done, and
stands: it is taken over, or refused by name if another person's. It was done and undone:
nobody takes it for done, and only a person orders it again."""

import asyncio
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from a2a.types import CancelTaskRequest

import seamkit.ledger
from meridian.drill import T0
from meridian.identity import ADJUSTER, Session
from meridian.inprocess import ClaimGraph
from meridian.saga import reopen
from meridian.samples import clean_claim
from seamkit.drill import Clock
from seamkit.errors import JobUndone, MadeByAnother, SeamError
from seamkit.jobs import OrderBook
from seamkit.revocation import ListUnavailable
from seamkit.store import FileStore
from tests.test_ch12_retries import DAY, PAY, Crash, Meridian, handler_of
from tests.test_ch13_compensation import BEFORE_MERGE, BOOKING, Saga
from tests.v11_review import nobody, state_of
from tests.wire import thread

pytestmark = pytest.mark.anyio

SMALL: Any = {**clean_claim(), "amount": 2_000.0}  # Finance pays it without asking
PAID = "PAY-CLM-1001-2000"
COLLEAGUE = Session("session-adj-118")


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> Iterator[Clock]:
    """One clock for every owner: Meridian's issuer, the partners, and the ledger."""
    shared = Clock(T0)
    monkeypatch.setattr(seamkit.ledger, "CLOCK", shared)
    yield shared


def office(clock: Clock, release: str = "2026.14") -> Meridian:
    """Meridian with a second adjuster who works the same claim."""
    meridian = Meridian(clock, release=release)
    meridian.issuer.sessions[COLLEAGUE] = ("adjuster:adj-118", frozenset({"CLM-1001"}))
    return meridian


async def run(graph: ClaimGraph, tid: str, claim: Any = SMALL,
              session: Session | None = None) -> str:
    """One run of the claim: its payment, "asking", or the error's name."""
    config = thread(tid)
    if session is not None:
        config["configurable"]["session"] = session
    try:
        out = await graph.ainvoke(claim, config)
    except SeamError as exc:
        return type(exc).__name__
    return "asking" if "__interrupt__" in out else str(out.get("payment_ref", ""))


# D5, and D2's first rule: nothing came of the task --------------------------------------

async def test_a_colleague_takes_over_from_a_revoked_adjuster(clock: Clock) -> None:
    """She is suspended while her payment waits, and it is cancelled. Her task is listed
    for him, and may not be read: that it is over is all he needs to know."""
    meridian = office(clock)
    graph = await meridian.graph()
    await meridian.approve_at_claims(graph, "hers")
    clock.advance(60)
    meridian.issuer.revoke(ADJUSTER, clock())
    clock.advance(120)
    await run(graph, "hers", None)  # Claims' gate cancels the task
    [old] = meridian.payment_tasks()
    assert await state_of(meridian.finance, old) == "canceled"
    assert await run(graph, "his", clean_claim(), COLLEAGUE) == "asking"
    entry = await meridian.entry(graph, "his")
    assert entry["earlier"] == [old] and entry["task_id"] == meridian.payment_tasks()[1]


async def cancelled(meridian: Meridian, graph: ClaimGraph, tid: str) -> str:
    """A payment that waited on Claims' manager, called off."""
    assert await run(graph, tid, clean_claim()) == "asking"
    task_id = meridian.payment_tasks()[-1]
    await handler_of(meridian.finance).on_cancel_task(
        CancelTaskRequest(id=task_id), nobody())
    return task_id


async def test_two_runs_that_find_a_cancelled_order_make_one_new_one(
        clock: Clock) -> None:
    meridian = office(clock)
    graph = await meridian.graph()
    first = await cancelled(meridian, graph, "one")
    ends = await asyncio.gather(run(graph, "two", clean_claim()),
                                run(graph, "three", clean_claim(), COLLEAGUE))
    assert "asking" in ends
    [old, new] = meridian.payment_tasks()  # one new task, whoever got it
    assert old == first and await state_of(meridian.finance, new) == "input-required"


async def test_an_order_cancelled_twice_is_made_a_third_time(clock: Clock) -> None:
    """Each new run follows the chain of orders to its end, and adds one."""
    meridian = office(clock)
    graph = await meridian.graph()
    tasks = [await cancelled(meridian, graph, tid) for tid in ("one", "two")]
    clock.advance(3 * DAY)  # Finance's promise about the keys is long over
    assert await run(graph, "three", {**clean_claim(), "amount": 2_000.0}) == PAID
    entry = await meridian.entry(graph, "three")
    assert entry["earlier"] == tasks and len(meridian.finance.paid) == 1


async def test_a_run_whose_own_order_failed_does_not_order_again(clock: Clock) -> None:
    """A thread orders once. It is the next run of the claim that may order again."""
    meridian = office(clock)
    graph = await meridian.graph()
    await cancelled(meridian, graph, "one")
    await cancelled(meridian, graph, "two")
    for _ in range(3):
        assert await run(graph, "two", None) == "PartnerFailed"
    assert len(meridian.payment_tasks()) == 2


# D5: done, under another person ---------------------------------------------------------

async def test_a_colleague_is_told_whose_payment_did_the_job(clock: Clock) -> None:
    meridian = office(clock)
    graph = await meridian.graph()
    assert await run(graph, "hers") == PAID
    config = thread("his")
    config["configurable"]["session"] = COLLEAGUE
    with pytest.raises(MadeByAnother, match="under another person") as refused:
        await graph.ainvoke(SMALL, config)
    assert refused.value.task_id == meridian.finance.paid[0]["task_id"]
    assert len(meridian.finance.paid) == 1
    assert await run(graph, "new", {**SMALL, "job": "2"}, COLLEAGUE) == PAID


async def test_a_colleague_does_not_pay_beside_an_open_order(clock: Clock) -> None:
    meridian = office(clock)
    graph = await meridian.graph()
    assert await run(graph, "hers", clean_claim()) == "asking"
    assert await run(graph, "his", clean_claim(), COLLEAGUE) == "MadeByAnother"
    assert len(meridian.payment_tasks()) == 1


async def test_the_comparison_goes_on_when_the_task_is_another_persons(
        clock: Clock) -> None:
    """His entry says "intended", and hers did the job: a person hears, in the end."""
    meridian = office(clock)
    graph = await meridian.graph()
    assert await run(graph, "hers") == PAID
    assert await run(graph, "his", SMALL, COLLEAGUE) == "MadeByAnother"
    clock.advance(700)
    config = thread("his")
    config["configurable"]["session"] = COLLEAGUE
    job = meridian.reconciler(graph, "his")
    job.threads = lambda: {"his": config}
    found = await job.run()
    assert ("unreadable", meridian.finance.paid[0]["task_id"]) in [
        (f.verdict, f.task_id) for f in found]


# D2: done, and undone -------------------------------------------------------------------

async def reversed_claim(clock: Clock) -> tuple[Saga, Any]:
    """Booked and paid, then referred by mistake: both steps are undone."""
    saga = Saga(clock)
    graph = await saga.graph()
    await saga.paid(graph, "one")
    out = await reopen(graph, thread("one"), prior_claims=3)
    assert (out["undone"][PAY], out["undone"][BOOKING]) == ("compensated",) * 2
    return saga, graph


async def test_an_undone_booking_is_not_taken_for_a_booking(clock: Clock) -> None:
    saga, graph = await reversed_claim(clock)
    for value in (BEFORE_MERGE, None):  # and asking again changes nothing
        with pytest.raises(JobUndone, match="a person raises `job`") as refused:
            await graph.ainvoke(value, thread("two"))
        assert refused.value.seam == BOOKING
    values = (await graph.aget_state(thread("two"))).values
    assert "booking_ref" not in values and "payment_ref" not in values
    assert len(saga.northgate.executor.booked) == len(saga.finance.paid) == 1


async def test_a_voided_payment_is_not_called_paid(clock: Clock) -> None:
    """The payment alone: a thread whose booking still stands reaches the payment."""
    saga, graph = await reversed_claim(clock)
    saga.nodes[BOOKING].orders.undone.pop(
        (await saga.ledger(graph, "one"))[BOOKING]["idempotency_key"])
    with pytest.raises(JobUndone) as refused:
        await graph.ainvoke(BEFORE_MERGE, thread("two"))
    [voided] = saga.finance.paid
    assert (refused.value.seam, refused.value.task_id) == (PAY, voided["task_id"])
    values = (await graph.aget_state(thread("two"))).values
    assert "payment_ref" not in values and PAY not in values["completed"]


@pytest.mark.parametrize("tid", ["two", "three"])  # the thread that was refused, or new
async def test_a_person_who_raises_job_orders_an_undone_job_again(
        clock: Clock, tid: str) -> None:
    saga, graph = await reversed_claim(clock)
    with pytest.raises(JobUndone):
        await graph.ainvoke(BEFORE_MERGE, thread("two"))
    out = await graph.ainvoke({**BEFORE_MERGE, "job": "2"}, thread(tid))
    assert out["booking_ref"] and "__interrupt__" in out  # the payment asks its manager
    booked = saga.northgate.executor.booked.values()
    assert [b.cancelled is None for b in booked] == [False, True]


async def test_a_step_the_partner_would_not_undo_is_still_done(clock: Clock) -> None:
    """The payment run has sent the money. The refusal leaves the payment standing, so
    another run takes it, and pays nothing."""
    saga = Saga(clock)
    graph = await saga.graph()
    await saga.paid(graph, "one")
    clock.advance(12 * 3600)
    assert saga.finance.payment_run()
    out = await reopen(graph, thread("one"), prior_claims=3)
    assert out["undone"][PAY] == "refused"
    key = (await saga.ledger(graph, "one"))[PAY]["idempotency_key"]
    assert key not in saga.nodes[PAY].orders.undone


async def test_a_step_whose_undo_got_no_answer_is_not_taken_for_done(
        clock: Clock) -> None:
    """Northgate cancelled the booking, and Claims never heard."""
    saga = Saga(clock)
    graph = await saga.graph()
    await saga.booked_and_waiting(graph, "one")
    saga.undo_wire.crash = True
    with pytest.raises(Crash):
        await reopen(graph, thread("one"), prior_claims=3)
    assert saga.booking().cancelled is not None
    with pytest.raises(JobUndone):
        await graph.ainvoke(BEFORE_MERGE, thread("two"))


# D7: refused at the door ----------------------------------------------------------------

@pytest.mark.parametrize("release, later", [
    ("2026.14", 60.0), ("2026.14", DAY + 60), ("2026.11", 60.0)])
async def test_an_order_refused_at_the_door_can_be_made_later(
        clock: Clock, release: str, later: float) -> None:
    """Finance's guard answers 403, because it could not pull Meridian's list. Nothing
    was done, so the order is as good as new, whatever Finance promises about keys."""
    meridian = office(clock, release)
    graph = await meridian.graph()
    [source] = meridian.finance.sources.values()
    fetch = source.fetch

    def down() -> Any:
        raise ListUnavailable("down")

    source.fetch = down
    assert await run(graph, "d") == "PartnerRejected"
    assert meridian.finance.paid == []
    source.fetch = fetch
    clock.advance(later)
    assert await run(graph, "d", None) == PAID


def test_a_refusal_does_not_forget_what_another_run_sent() -> None:
    """One run's order is refused at the door. Before it heard so, another run had sent
    the same order, and that one's answer is lost."""
    book = OrderBook()
    book.write("k")
    book.leaves("k", T0)
    book.leaves("k", T0 + 1)
    book.never_left("k")
    assert book.may_have_left("k")
    book.never_left("k")  # both were refused
    assert not book.may_have_left("k")


def test_a_refusal_does_not_forget_what_an_earlier_process_sent(
        clock: Clock, tmp_path: Path) -> None:
    store = FileStore(tmp_path / "c.db")
    OrderBook(store.rows("orders")).leaves("k", clock())
    book = OrderBook(store.rows("orders"))  # a restart
    book.leaves("k", clock() + 5)
    book.never_left("k")
    assert book.may_have_left("k") and book.first("k", clock() + 9) == clock()
    store.close()


def test_what_was_undone_outlives_a_restart(tmp_path: Path) -> None:
    for _ in range(2):
        store = FileStore(tmp_path / "c.db")
        book = OrderBook(store.rows("orders"), store.rows("undone"))
        if not book.undone:
            book.undo("key", "task")
        store.close()
    assert book.undone == {"key": "task"}
