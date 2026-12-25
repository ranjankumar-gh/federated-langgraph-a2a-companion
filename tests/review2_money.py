"""Second review of the v1.1 repairs, payments. Each test states what should hold; a
failing one is a finding. Run: pytest tests/review2_money.py"""

import asyncio
import contextlib
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from a2a.server.context import ServerCallContext
from a2a.types import CancelTaskRequest
from langgraph.types import Command

import seamkit.ledger
from meridian.drill import T0
from meridian.identity import Session
from meridian.saga import reopen
from meridian.samples import clean_claim
from seamkit.drill import Clock
from seamkit.errors import PartnerUnavailable, SeamError
from tests.test_ch12_retries import PAY, Meridian, handler_of
from tests.test_ch13_compensation import BEFORE_MERGE, BOOKING, Saga
from tests.v11_review import FA_12, Desk, nobody, state_of
from tests.wire import thread

pytestmark = pytest.mark.anyio

SMALL: Any = {**clean_claim(), "amount": 2_000.0}
COLLEAGUE = Session("session-adj-118")


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> Iterator[Clock]:
    shared = Clock(T0)
    monkeypatch.setattr(seamkit.ledger, "CLOCK", shared)
    yield shared


async def tried(graph: Any, value: Any, tid: str, session: Session | None = None) -> str:
    """How one run ended: an error's name, "asking", or the claim's decision."""
    config = thread(tid)
    if session is not None:
        config["configurable"]["session"] = session
    try:
        out = await graph.ainvoke(value, config)
    except SeamError as exc:
        return type(exc).__name__
    return "asking" if "__interrupt__" in out else str(out.get("decision", ""))


def standing(finance: Any) -> list[str]:
    """Payments Finance made and nobody voided."""
    return [p["payment_ref"] for p in finance.paid if not p["voided"]]


# A compensation that did nothing -------------------------------------------------------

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


async def test_following_the_advice_of_jobundone_does_not_pay_twice(
        clock: Clock) -> None:
    """The whole way: the void is not sent, another run hears "was then undone: raise
    `job`", a person does, both approvers approve, and Finance has paid twice."""
    saga = Saga(clock)
    graph = await saga.graph()
    await saga.paid(graph, "one")
    saga.undoer.undo[PAY].partner.record("void_payment").malformed.add("another")
    await reopen(graph, thread("one"), prior_claims=3)
    said = await tried(graph, BEFORE_MERGE, "two")
    assert said == "JobUndone"
    out = await graph.ainvoke({**BEFORE_MERGE, "job": "2"}, thread("three"))
    asked = out["__interrupt__"][0].value
    with contextlib.suppress(SeamError):
        await graph.ainvoke(Command(resume=saga.approval(asked)), thread("three"))
    await saga.finance.approve(str(asked["task_id"]), FA_12)
    assert len(standing(saga.finance)) == 1


# The saga gives up on a step that was made ---------------------------------------------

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


# `job` on the thread that was refused --------------------------------------------------

async def test_raising_job_works_on_the_thread_that_was_told_to(clock: Clock) -> None:
    """MadeByAnother says: look at the task, or raise the claim's `job`."""
    meridian = Meridian(clock)
    meridian.issuer.sessions[COLLEAGUE] = ("adjuster:adj-118", frozenset({"CLM-1001"}))
    graph = await meridian.graph()
    assert await tried(graph, SMALL, "hers") == "paid"
    assert await tried(graph, SMALL, "his", COLLEAGUE) == "MadeByAnother"
    assert await tried(graph, {**SMALL, "job": "2"}, "his", COLLEAGUE) == "paid"


# A key re-run while the first attempt still works --------------------------------------

@pytest.mark.parametrize("pause", [0.0, 0.1])
@pytest.mark.parametrize("amount", [2_000.0, 3_000.0])
async def test_a_repeat_after_a_first_save_that_failed_gets_its_answer(
        clock: Clock, amount: float, pause: float) -> None:
    """Finance's store fails one write, which the run behind it does not notice. The
    repeat, at once or later, is answered with the payment, or with the question."""
    desk = Desk(clock)
    store = desk.finance.executor.store
    save, left = store.save, [1]

    async def flaky(task: Any, context: ServerCallContext) -> None:
        if left[0]:
            left[0] -= 1
            raise OSError("the store is locked")
        await save(task, context)

    store.save = flaky  # type: ignore[method-assign]
    with pytest.raises(OSError, match="locked"):
        await desk.ordered(amount, "k")
    await asyncio.sleep(pause)
    back = await desk.ordered(amount, "k")
    assert len(desk.finance.paid) == int(amount == 2_000.0)
    assert seamkit.ledger.state_name(back.status.state) == (
        "completed" if amount == 2_000.0 else "input-required")


@pytest.mark.parametrize("amount", [2_000.0, 3_000.0])
@pytest.mark.parametrize("waits", [0.005, 0.03])
async def test_a_repeat_after_a_timeout_on_a_slow_store_opens_one_task(
        clock: Clock, amount: float, waits: float) -> None:
    """The caller's connection goes away while the first save is still on its way."""
    desk = Desk(clock)
    store = desk.finance.executor.store
    save = store.save

    async def slow(task: Any, context: ServerCallContext) -> None:
        await asyncio.sleep(0.02)
        await save(task, context)

    store.save = slow  # type: ignore[method-assign]
    with contextlib.suppress(TimeoutError):
        async with asyncio.timeout(waits):
            await desk.ordered(amount, "k")
    back = await desk.ordered(amount, "k")
    await asyncio.sleep(0.2)
    [kept] = desk.finance.keys.values()
    assert back.id == kept.task
    if amount == 2_000.0:
        assert len(desk.finance.paid) == 1
        assert await state_of(desk.finance, back.id) == "completed"
        return
    now = await store.get(back.id, nobody())
    assert now is not None
    assert seamkit.ledger.state_name(now.status.state) == "input-required"
    await desk.manager_says_yes(now)
    assert await desk.finance.approve(back.id, FA_12) == "ok"
    assert len(desk.finance.paid) == 1


# Locks ---------------------------------------------------------------------------------

async def test_a_mix_of_orders_answers_and_cancels_never_hangs(clock: Clock) -> None:
    """Eight orders in one conversation, with cancels and yeses, on a slow store: no
    deadlock, and no payment without its own two approvals."""
    desk = Desk(clock)
    context = (await desk.ordered(2_000.0, "k0")).context_id
    store = desk.finance.executor.store
    save, get = store.save, store.get

    async def slow_save(task: Any, ctx: ServerCallContext) -> None:
        await asyncio.sleep(0.003)
        await save(task, ctx)

    async def slow_get(task_id: str, ctx: ServerCallContext) -> Any:
        await asyncio.sleep(0.002)
        return await get(task_id, ctx)

    store.save, store.get = slow_save, slow_get  # type: ignore[method-assign,assignment]
    approved: set[str] = set()
    cancelled: set[str] = set()

    async def one(n: int) -> None:
        with contextlib.suppress(Exception):
            task = await desk.ordered(3_000.0 + n, f"k{n}", context)
            await desk.manager_says_yes(task)
            if n % 3 == 0:
                if await desk.cancel(task) == "canceled":
                    cancelled.add(task.id)
            approved.add(task.id)
            await asyncio.gather(
                desk.finance.approve(task.id, FA_12), desk.cancel(task),
                return_exceptions=True)

    async with asyncio.timeout(20):
        await asyncio.gather(*(one(n) for n in range(1, 9)))
    for payment in desk.finance.paid[1:]:
        assert payment["task_id"] in approved - cancelled
        assert await state_of(desk.finance, payment["task_id"]) == "completed"
    tasks = [p["task_id"] for p in desk.finance.paid]
    assert len(tasks) == len(set(tasks))


# Chains of cancelled orders ------------------------------------------------------------

async def test_two_runs_behind_a_chain_of_cancelled_orders_add_one(clock: Clock) -> None:
    meridian = Meridian(clock)
    graph = await meridian.graph()
    for n in range(3):
        assert await tried(graph, clean_claim(), f"old-{n}") == "asking"
        await handler_of(meridian.finance).on_cancel_task(
            CancelTaskRequest(id=meridian.payment_tasks()[-1]), nobody())
    before = len(meridian.payment_tasks())
    await asyncio.gather(*(tried(graph, clean_claim(), f"new-{n}") for n in range(3)))
    assert len(meridian.payment_tasks()) == before + 1


# Meridian's outage in the middle of a compensation --------------------------------------

async def test_an_outage_between_the_read_and_the_void_can_still_be_undone(
        clock: Clock) -> None:
    """Finance goes down after Claims read the payment and before the void arrives. When
    Finance is back, the next run of the claim voids it, or a person hears it stands."""
    from tests.test_v11_money_cancels import waiting_payment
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
    key = values["ledger"][PAY]["idempotency_key"]
    told = values["undone"][PAY]
    stands = standing(saga.finance)
    assert stands and told == "uncompensated"
    assert [f.verdict for f in saga.findings if f.seam == PAY] == ["uncompensated"]
    assert key not in saga.nodes[PAY].orders.undone  # nothing says that it was undone

