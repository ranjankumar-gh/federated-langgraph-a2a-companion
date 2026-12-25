"""v1.1 after the second review: an error from a partner is not always "nothing was
done". A claim that is paid, or being paid, keeps its repair, and a person hears of it;
a step the partner did refuse still undoes the steps before it."""

import asyncio
import contextlib
from collections.abc import Iterator
from typing import Any

import pytest
from a2a.server.context import ServerCallContext
from langgraph.types import Command

import seamkit.ledger
from meridian.drill import T0
from meridian.identity import Session
from meridian.samples import clean_claim
from seamkit.drill import Clock
from seamkit.errors import PartnerRejected, SeamError
from seamkit.jobs import OrderBook
from tests.test_ch12_retries import PAY
from tests.test_ch13_compensation import BEFORE_MERGE, BOOKING, Saga
from tests.test_v11_money_stops import Stopped
from tests.v11_review import FA_12, standing, tried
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


def booked(saga: Saga) -> list[bool]:
    return [b.cancelled is None for b in saga.northgate.executor.booked.values()]


async def test_a_second_run_with_a_corrected_amount_leaves_the_booking(
        clock: Clock) -> None:
    """The claim is booked and paid. Somebody starts it again with a corrected amount:
    its payment key names another request. The first payment stands, so must its repair."""
    saga = Saga(clock)
    graph = await saga.graph()
    await saga.paid(graph, "one")
    ended = await tried(graph, {**BEFORE_MERGE, "amount": 9_100.0}, "two")
    assert len(standing(saga.finance)) == 1
    assert booked(saga) == [True], ended


async def test_a_restore_at_finance_does_not_cancel_a_paid_repair(clock: Clock) -> None:
    """Paid, and the task lost in a restore: the key is refused, "no longer held"."""
    saga = Saga(clock)
    graph = await saga.graph()
    last_night = saga.finance.backup()
    await saga.paid(graph, "one")
    saga.finance.restore(last_night)
    ended = await tried(graph, BEFORE_MERGE, "two")
    assert len(standing(saga.finance)) == 1
    assert booked(saga) == [True], ended


async def test_two_adjusters_at_once_do_not_cancel_a_paid_repair(clock: Clock) -> None:
    """She and a colleague start the claim at the same moment. He looks his order up
    before hers is listed, so he sends the same key, and is handed her task, which he may
    not read again. (`gather` shows it too, on some runs; here the order is fixed.)"""
    saga = Saga(clock)
    saga.issuer.sessions[COLLEAGUE] = ("adjuster:adj-118", frozenset({"CLM-1002"}))
    graph = await saga.graph()
    await saga.booked_and_waiting(graph, "hers")
    for seam in (BOOKING, PAY):
        node = saga.nodes[seam]

        async def not_listed_yet(entry: Any) -> None:
            return None

        node.lookup = not_listed_yet  # type: ignore[method-assign]
    ended = await tried(graph, BEFORE_MERGE, "his", COLLEAGUE)
    assert booked(saga) == [True], ended
    [waits] = {r["task_id"] for r in saga.finance.executor.received}
    assert await saga.finance_state(waits) == "input-required"  # hers, still open


@pytest.mark.parametrize("finance_paid", [False, True])
async def test_a_colleague_who_goes_on_with_her_thread_does_not_undo_it(
        clock: Clock, finance_paid: bool) -> None:
    """Her payment waits on a person, or Finance has just made it. A colleague opens her
    thread: he may not read her task. That is no reason to void it."""
    saga = Saga(clock)
    saga.issuer.sessions[COLLEAGUE] = ("adjuster:adj-118", frozenset({"CLM-1002"}))
    graph = await saga.graph()
    asked = await saga.booked_and_waiting(graph, "one")
    if finance_paid:
        with contextlib.suppress(SeamError):
            await graph.ainvoke(Command(resume=saga.approval(asked)), thread("one"))
        await saga.finance.approve(str(asked["task_id"]), FA_12)
    ended = await tried(graph, None, "one", COLLEAGUE)
    assert booked(saga) == [True], ended
    assert len(standing(saga.finance)) == int(finance_paid)


async def test_a_payment_whose_task_could_not_be_saved_is_not_a_refusal(
        clock: Clock) -> None:
    """Finance's store fails one write, and the payment is made all the same. "Refused"
    ends the claim and cancels its repair, though Finance has paid."""
    saga = Saga(clock)
    graph = await saga.graph()
    store = saga.finance.executor.store
    save, left = store.save, [1]

    async def flaky(task: Any, context: ServerCallContext) -> None:
        if left[0]:
            left[0] -= 1
            raise OSError("the store is locked")
        await save(task, context)

    store.save = flaky  # type: ignore[method-assign]
    ended = ""
    try:
        out = await graph.ainvoke(SMALL, thread("one"))
        ended = f"{out.get('decision')}: {out.get('aborted')}"
    except SeamError as exc:
        ended = type(exc).__name__
    await asyncio.sleep(0.05)
    assert len(saga.finance.paid) == 1
    assert [b.cancelled is None for b in saga.northgate.executor.booked.values()] == [
        True], ended


async def test_a_person_hears_of_a_claim_that_was_stopped_this_way(clock: Clock) -> None:
    """The run ends with the error. The finding names the task to look at, and the claim
    is left undecided, so the next run asks again."""
    saga = Saga(clock)
    graph = await saga.graph()
    last_night = saga.finance.backup()
    await saga.paid(graph, "one")
    saga.finance.restore(last_night)
    with pytest.raises(PartnerRejected):
        await graph.ainvoke(BEFORE_MERGE, thread("two"))
    [found] = saga.findings
    assert (found.seam, found.verdict, found.thread) == (PAY, "open", "two")
    assert found.detail.startswith("may be done, so nothing was undone: PartnerRejected")
    values = (await graph.aget_state(thread("two"))).values
    assert "decision" not in values and not values["undone"]


async def test_a_contained_seam_does_not_undo_it_either(clock: Clock) -> None:
    """Chapter 14's graph has one more wrapper around the same node."""
    fed = Stopped(clock)
    fed.issuer.sessions[COLLEAGUE] = ("adjuster:adj-118", frozenset({"CLM-1001"}))
    graph = await fed.begin()
    out = await graph.ainvoke(clean_claim(), thread("one"))
    task_id = str(out["__interrupt__"][0].value["task_id"])
    assert await tried(graph, None, "one", COLLEAGUE) == "PartnerFailed"
    assert [(f.verdict, f.task_id) for f in fed.found] == [("open", task_id)]
    assert [b.cancelled for b in fed.northgate.executor.booked.values()] == [None]


# A step that was refused ---------------------------------------------------------------

async def test_an_order_refused_at_the_door_still_undoes_the_booking(
        clock: Clock) -> None:
    """Finance's guard answers 403: no payment was opened, whoever asks."""
    saga = Saga(clock)
    graph = await saga.graph()
    saga.finance.guard.revoked = lambda chain, now: "not today"
    out = await graph.ainvoke(SMALL, thread("one"))
    assert out["decision"] == "refer"
    assert out["aborted"].startswith("payments: PartnerRejected")
    assert out["undone"][BOOKING] == "compensated" and booked(saga) == [False]
    assert saga.finance.paid == []


async def test_a_payment_that_failed_at_finance_still_undoes_the_booking(
        clock: Clock) -> None:
    """Its task says that it failed: over, with nothing done."""
    saga = Saga(clock)
    graph = await saga.graph()
    asked = await saga.booked_and_waiting(graph, "one")
    with contextlib.suppress(SeamError):
        await graph.ainvoke(Command(resume=saga.approval(asked)), thread("one"))
    await saga.finance.approve(str(asked["task_id"]), FA_12, approved=False)
    out = await graph.ainvoke(None, thread("one"))
    assert out["aborted"].startswith("payments: PartnerFailed")
    assert booked(saga) == [False] and standing(saga.finance) == []


def test_a_refusal_does_not_clear_an_order_this_book_never_wrote() -> None:
    """Claims restarts with an empty book, and its entry says "intended". An earlier
    process may have sent the order, whatever Finance's door answers now."""
    book = OrderBook()
    book.leaves("k", T0)
    book.never_left("k")
    assert book.may_have_left("k")
