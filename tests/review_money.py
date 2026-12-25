"""Independent review of the v1.1 repairs: money. A test here states what should hold,
so a test that fails is a finding and one that passes is an attack that did not work."""

import asyncio
import contextlib
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from a2a.helpers import get_data_parts, new_data_message
from a2a.server.context import ServerCallContext
from a2a.types import CancelTaskRequest, Role, SendMessageRequest, Task
from langgraph.types import Command

import seamkit.ledger
from meridian.drill import T0
from meridian.finance_server import FinancePartner
from meridian.identity import (
    ADJUSTER,
    MANAGER_SESSION,
    MeridianIssuer,
    revocation_sources,
)
from meridian.samples import clean_claim
from seamkit.approval import encode_approval
from seamkit.drill import Clock
from seamkit.errors import SeamError
from tests.test_ch12_retries import DAY, Crash, Meridian, handler_of, payment
from tests.test_ch13_compensation import Saga
from tests.wire import thread

pytestmark = pytest.mark.anyio

SMALL: Any = {**clean_claim(), "amount": 2_000.0}
PAID = "PAY-CLM-1001-2000"
FA_12 = "finance:fa-12"


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> Iterator[Clock]:
    shared = Clock(T0)
    monkeypatch.setattr(seamkit.ledger, "CLOCK", shared)
    yield shared


def nobody() -> ServerCallContext:
    return ServerCallContext()


async def pays(graph: Any, tid: str, claim: Any = SMALL, session: Any = None) -> str:
    config = thread(tid)
    if session is not None:
        config["configurable"]["session"] = session
    try:
        out = await graph.ainvoke(claim, config)
    except SeamError as exc:
        return f"{type(exc).__name__}: {exc.detail}"
    if "__interrupt__" in out:
        return "asking"
    return str(out.get("payment_ref", ""))


async def state_of(finance: FinancePartner, task_id: str) -> str:
    task = await finance.executor.store.get(task_id, nobody())
    assert task is not None
    return seamkit.ledger.state_name(task.status.state)


def order(amount: float, key: str, context_id: str = "") -> SendMessageRequest:
    message = new_data_message(
        {"claim_id": "CLM-1001", "amount": amount, "repair_estimate": amount},
        role=Role.ROLE_USER, context_id=context_id or None)
    message.message_id = key
    message.metadata.update({"skill": "pay_claim"})
    return SendMessageRequest(message=message)


class Desk:
    """Finance alone, its handler called as its guard would call it."""

    def __init__(self, clock: Clock, release: str = "2026.14", **kwargs: Any) -> None:
        self.issuer = MeridianIssuer(now=clock)
        self.finance = FinancePartner(release=release, now=clock, revocations=(
            revocation_sources(self.issuer)), **kwargs)

    async def ordered(self, amount: float, key: str, context_id: str = "") -> Task:
        back = await handler_of(self.finance).on_message_send(
            order(amount, key, context_id), nobody())
        assert isinstance(back, Task)
        return back

    async def manager_says_yes(self, task: Task) -> Task:
        [asked] = get_data_parts(task.status.message.parts)
        signed = self.issuer.approve(
            MANAGER_SESSION, task.id, asked["claim_id"], asked["amount"],
            seamkit.ledger.question_digest(asked))
        said = new_data_message({"approved": True, "approval": encode_approval(signed)},
                                role=Role.ROLE_USER, task_id=task.id,
                                context_id=task.context_id)
        said.metadata.update({"skill": "pay_claim"})
        back = await handler_of(self.finance).on_message_send(
            SendMessageRequest(message=said), nobody())
        assert isinstance(back, Task)
        return back


# Two tasks in one conversation --------------------------------------------------------

async def test_a_yes_for_one_task_does_not_pay_another_in_its_context(
        clock: Clock) -> None:
    """Finance's approver says yes to 3,000; a 9,000 order in the same conversation has
    taken over the thread by then."""
    desk = Desk(clock)
    one = await desk.ordered(3_000.0, "k1")
    await desk.manager_says_yes(one)
    two = await desk.ordered(9_000.0, "k2", one.context_id)
    await desk.manager_says_yes(two)
    with contextlib.suppress(SeamError):
        await desk.finance.approve(one.id, FA_12)  # what she was asked: 3,000
    assert [p["payment_ref"] for p in desk.finance.paid] in (
        [], ["PAY-CLM-1001-3000"]), desk.finance.paid


# The end of a wait and a cancel --------------------------------------------------------

async def test_a_kept_yes_and_a_cancel_at_once(clock: Clock) -> None:
    """The approver's yes comes on an expired chain (so it is kept), while the caller
    cancels; every write is slow. Nobody told "canceled" may find the yes still kept."""
    desk = Desk(clock)
    one = await desk.ordered(3_000.0, "k1")
    await desk.manager_says_yes(one)
    executor = desk.finance.executor
    desk.finance._holds = lambda config: "expired"  # type: ignore[method-assign]
    save = executor.store.save

    async def slow(task: Task, context: ServerCallContext) -> None:
        await asyncio.sleep(0.02)
        await save(task, context)

    for first in (0.0, 0.01, 0.03):
        executor.store.save = slow  # type: ignore[method-assign]

        async def later(first: float = first) -> Any:
            await asyncio.sleep(first)
            return await handler_of(desk.finance).on_cancel_task(
                CancelTaskRequest(id=one.id), nobody())

        said = await asyncio.gather(desk.finance.approve(one.id, FA_12), later(),
                                    return_exceptions=True)
        told = isinstance(said[1], Task) and seamkit.ledger.state_name(
            said[1].status.state)
        state = await state_of(desk.finance, one.id)
        assert not (told == "canceled" and (state != "canceled" or executor.held)), (
            said, state, executor.held)
        executor.store.save = save  # type: ignore[method-assign]
        one = await desk.ordered(3_000.0, f"k{first}")
        await desk.manager_says_yes(one)


async def test_a_message_and_the_last_yes_at_once(clock: Clock) -> None:
    """The manager's second click lands while Finance's approver says yes. Whatever the
    order, a payment that was made must end as a completed task."""
    for gap in (0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05):
        desk = Desk(clock)
        one = await desk.ordered(3_000.0, "k1")
        waiting = await desk.manager_says_yes(one)
        store = desk.finance.executor.store
        save = store.save

        async def slow(task: Task, context: ServerCallContext, save: Any = save) -> None:
            await asyncio.sleep(0.01)
            await save(task, context)

        store.save = slow  # type: ignore[method-assign]
        said = new_data_message({"approved": True}, role=Role.ROLE_USER, task_id=one.id,
                                context_id=waiting.context_id)
        said.metadata.update({"skill": "pay_claim"})

        async def click(gap: float = gap, said: Any = said, desk: Desk = desk) -> Any:
            await asyncio.sleep(gap)
            return await handler_of(desk.finance).on_message_send(
                SendMessageRequest(message=said), nobody())

        ends = await asyncio.gather(desk.finance.approve(one.id, FA_12), click(),
                                    return_exceptions=True)
        await asyncio.sleep(0.05)
        assert len(desk.finance.paid) == 1
        assert await state_of(desk.finance, one.id) == "completed", (gap, ends)


# The promise and its window -----------------------------------------------------------

async def test_a_resend_counts_the_window_from_the_first_send(clock: Clock) -> None:
    """The first send paid, and Claims died. 23 h 55 on, the run starts again while
    Finance's reads are down; it sends again and that answer is lost. Ten minutes later
    Finance's 24 hours are over."""
    meridian = Meridian(clock)
    graph = await meridian.graph()
    meridian.pay.crash = True
    with pytest.raises(Crash):
        await graph.ainvoke(SMALL, thread("w"))
    assert len(meridian.finance.paid) == 1
    clock.advance(DAY - 300)
    graph = await meridian.graph()
    passed, mode = meridian.pay.handle_async_request, ["no reads"]

    async def handle(request: httpx.Request) -> httpx.Response:
        if mode[0] == "no reads" and (b'"ListTasks"' in request.content
                                      or b'"GetTask"' in request.content):
            raise httpx.ReadTimeout("reads are down", request=request)
        response = await passed(request)
        if mode[0] == "no reads" and b'"SendMessage"' in request.content:
            raise httpx.ReadTimeout("the answer was lost", request=request)
        return response

    meridian.pay.handle_async_request = handle  # type: ignore[method-assign]
    first = [await pays(graph, "w", None)]
    mode[0] = "up"
    clock.advance(400)
    first.append(await pays(graph, "w", None))
    assert len(meridian.finance.paid) == 1, first


@pytest.mark.parametrize("release, later", [
    ("2026.14", 60.0), ("2026.14", DAY + 60), ("2026.11", 60.0)])
async def test_an_order_refused_at_the_door_can_be_made_later(
        clock: Clock, release: str, later: float) -> None:
    """Finance's guard refuses the order (403: it could not pull Meridian's revocation
    list). Nothing was done. Once the list is back, the claim must be paid."""
    meridian = Meridian(clock, release=release)
    graph = await meridian.graph()
    source = meridian.finance.sources
    [one] = source.values()
    fetch = one.fetch

    def down() -> Any:
        from seamkit.revocation import ListUnavailable
        raise ListUnavailable("down")

    one.fetch = down
    said = await pays(graph, "d")
    assert said.startswith("PartnerRejected") and meridian.finance.paid == [], said
    one.fetch = fetch
    clock.advance(later)
    said = await pays(graph, "d", None)
    assert said == PAID, said


# Ordinary work after something went wrong ----------------------------------------------

async def test_a_colleague_takes_over_from_a_revoked_adjuster(clock: Clock) -> None:
    """The adjuster is suspended while her payment waits; the task is cancelled. Her
    colleague runs the claim again."""
    meridian = Meridian(clock)
    meridian.issuer.sessions["session-b"] = (
        "adjuster:adj-118", frozenset({"CLM-1001"}))
    from meridian import identity
    colleague: Any = "session-b"
    if hasattr(identity, "Session"):
        colleague = identity.Session("session-b")
    graph = await meridian.graph()
    await meridian.approve_at_claims(graph, "hers")
    clock.advance(60)
    meridian.issuer.revoke(ADJUSTER, clock())
    clock.advance(120)
    await pays(graph, "hers", None)  # the gate cancels the task
    [old] = meridian.payment_tasks()
    assert await state_of(meridian.finance, old) == "canceled"
    said = await pays(graph, "his", clean_claim(), colleague)
    assert said == "asking", said


async def test_a_colleague_finds_a_payment_already_made(clock: Clock) -> None:
    meridian = Meridian(clock)
    from meridian import identity
    colleague: Any = "session-b"
    if hasattr(identity, "Session"):
        colleague = identity.Session("session-b")
    meridian.issuer.sessions["session-b"] = (
        "adjuster:adj-118", frozenset({"CLM-1001"}))
    graph = await meridian.graph()
    assert await pays(graph, "hers") == PAID
    said = await pays(graph, "his", SMALL, colleague)
    assert len(meridian.finance.paid) == 1
    assert said == PAID, said


async def test_a_claim_whose_payment_was_voided_is_not_called_paid(
        clock: Clock) -> None:
    """Paid, then reversed: the payment is voided and the booking cancelled. The reversal
    was a mistake, so the claim is run again."""
    saga = Saga(clock)
    graph = await saga.graph()
    await saga.paid(graph, "one")
    from meridian.saga import reopen
    out = await reopen(graph, thread("one"), prior_claims=3)
    assert out["undone"]["payments"] == "compensated"
    assert [p["voided"] for p in saga.finance.paid] == [True]
    from tests.test_ch13_compensation import BEFORE_MERGE
    out = await graph.ainvoke(BEFORE_MERGE, thread("two"))
    live = [p for p in saga.finance.paid if not p["voided"]]
    assert out.get("decision") != "paid" or live, (
        out["decision"], out["payment_ref"], saga.finance.paid)


async def test_a_claim_whose_booking_was_undone_is_booked_again(clock: Clock) -> None:
    saga = Saga(clock)
    graph = await saga.graph()
    await saga.booked_and_waiting(graph, "one")
    from meridian.saga import reopen
    await reopen(graph, thread("one"), prior_claims=3)
    assert saga.booking().cancelled is not None
    from tests.test_ch13_compensation import BEFORE_MERGE
    with contextlib.suppress(SeamError):
        await graph.ainvoke(BEFORE_MERGE, thread("two"))
    values = (await graph.aget_state(thread("two"))).values
    live = [b for b in saga.northgate.executor.booked.values() if b.cancelled is None]
    assert not values.get("booking_ref") or live, values["booking_ref"]


# Restores ------------------------------------------------------------------------------

async def test_a_restore_does_not_bring_back_a_cancelled_payment(clock: Clock) -> None:
    desk = Desk(clock)
    one = await desk.ordered(3_000.0, "k1")
    await desk.manager_says_yes(one)
    last_night = desk.finance.backup()
    back = await handler_of(desk.finance).on_cancel_task(
        CancelTaskRequest(id=one.id), nobody())
    assert back and seamkit.ledger.state_name(back.status.state) == "canceled"
    desk.finance.restore(last_night)
    with contextlib.suppress(SeamError):
        await desk.finance.approve(one.id, FA_12)
    assert desk.finance.paid == []


# Keys ----------------------------------------------------------------------------------

async def test_a_repeat_by_a_streamed_send_pays_nothing_more(clock: Clock) -> None:
    desk = Desk(clock)
    await desk.ordered(2_000.0, "k")
    with contextlib.suppress(Exception):
        async for _ in handler_of(desk.finance).on_message_send_stream(
                payment("k"), nobody()):
            pass
    assert len(desk.finance.paid) == 1


async def test_a_key_kept_for_a_task_that_was_never_opened(clock: Clock) -> None:
    """The send fails after its key is kept and before its task exists (here the store is
    briefly locked). Nothing was done, so a repeat must be able to pay."""
    desk = Desk(clock)
    store = desk.finance.executor.store
    get, left = store.get, [1]

    async def locked(task_id: str, context: ServerCallContext) -> Any:
        if left[0]:
            left[0] -= 1
            raise OSError("the store is locked")
        return await get(task_id, context)

    store.get = locked  # type: ignore[method-assign]
    with contextlib.suppress(Exception):
        await desk.ordered(2_000.0, "k")
    assert desk.finance.paid == []
    back = await desk.ordered(2_000.0, "k")
    assert seamkit.ledger.state_name(back.status.state) == "completed"


async def test_a_new_job_is_the_way_out_for_a_colleague(clock: Clock) -> None:
    """What does work after a revocation: somebody raises the claim's `job` by hand."""
    from meridian.identity import Session
    meridian = Meridian(clock)
    meridian.issuer.sessions["session-b"] = (
        "adjuster:adj-118", frozenset({"CLM-1001"}))
    graph = await meridian.graph()
    await meridian.approve_at_claims(graph, "hers")
    clock.advance(60)
    meridian.issuer.revoke(ADJUSTER, clock())
    clock.advance(120)
    await pays(graph, "hers", None)
    said = await pays(graph, "his", {**clean_claim(), "job": "2"}, Session("session-b"))
    assert said == "asking", said
