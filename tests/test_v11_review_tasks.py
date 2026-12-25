"""v1.1 after the review: one question, one answer, one end. An answer is used for the
task it was given on, a second order does not take over a conversation that waits, and a
task that has ended stays as it ended, whatever is sent on it and whenever. Every test
counts the payments Finance made."""

import asyncio
import contextlib
import time
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from a2a.server.context import ServerCallContext
from a2a.types import CancelTaskRequest, Task, TaskState

import seamkit.ledger
from seamkit.drill import Clock
from seamkit.errors import QuestionClosed, SeamError
from seamkit.ledger import state_name
from seamkit.server import a2a_app
from tests.test_v11_access_result import Screening
from tests.v11_access import data, message, refusal, result
from tests.v11_review import FA_12, Desk, Wired, nobody, state_of

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> Iterator[Clock]:
    """One clock for every owner: Meridian's issuer, Finance, and the ledger."""
    shared = Clock(time.time())
    monkeypatch.setattr(seamkit.ledger, "CLOCK", shared)
    yield shared


def paid(at: Desk | Wired) -> list[str]:
    return [p["payment_ref"] for p in at.finance.paid]


def slow_store(at: Desk | Screening, seconds: float = 0.01) -> None:
    """The partner's task store takes its time over every write, as one on a disk does."""
    store = (at.finance if isinstance(at, Desk) else at.risk).executor.store
    save = store.save

    async def slow(task: Task, context: ServerCallContext) -> None:
        await asyncio.sleep(seconds)
        await save(task, context)

    store.save = slow  # type: ignore[method-assign]


# D1: an answer belongs to one task ------------------------------------------------------

async def test_a_second_order_does_not_take_over_a_waiting_conversation(
        clock: Clock) -> None:
    """Guard included: 3,000 waits on Finance's approver, and 9,000 joins its
    conversation. The 9,000 is refused, and her yes pays the 3,000 she was asked about."""
    wired = Wired(clock)
    one = await wired.order(3_000.0)
    await wired.yes(one)
    two = await wired.order(9_000.0, contextId=one["contextId"])
    assert two["status"]["state"] == "TASK_STATE_REJECTED"
    assert "waits on another task" in str(two["status"]["message"])
    assert await wired.finance.approve(one["id"], FA_12) == "ok"
    assert paid(wired) == ["PAY-CLM-1001-3000"]
    assert await wired.read(one) == "TASK_STATE_COMPLETED"


@pytest.mark.parametrize("ends", ["canceled", "completed"])
async def test_a_conversation_is_free_again_once_its_task_has_ended(
        clock: Clock, ends: str) -> None:
    desk = Desk(clock)
    one = await desk.ordered(3_000.0, "k1")
    if ends == "canceled":
        assert await desk.cancel(one) == "canceled"
    else:
        await desk.manager_says_yes(one)
        await desk.finance.approve(one.id, FA_12)
    before = len(desk.finance.paid)
    two = await desk.ordered(2_000.0, "k2", one.context_id)
    assert two.status.state == TaskState.TASK_STATE_COMPLETED
    assert len(desk.finance.paid) == before + 1


async def test_a_yes_is_not_used_on_a_thread_that_went_on_to_another_task(
        clock: Clock) -> None:
    """A state file from before this repair can hold a thread that was taken over."""
    desk = Desk(clock)
    one = await desk.ordered(3_000.0, "k1")
    await desk.manager_says_yes(one)
    waiting = desk.finance.executor.waiting[one.id]
    await desk.finance.graph.ainvoke(
        desk.finance._received({"claim_id": "CLM-1001", "amount": 9_000.0}),
        {**waiting.config, "metadata": {"a2a_task": "another"}})
    with pytest.raises(SeamError, match="went on to another task"):
        await desk.finance.approve(one.id, FA_12)
    assert paid(desk) == []
    assert await state_of(desk.finance, one.id) == "failed"  # and the caller hears


async def test_two_orders_at_once_in_one_conversation_pay_only_what_was_approved(
        clock: Clock) -> None:
    """The second is on the thread before the store has the first: one of them loses it,
    and says so."""
    desk = Desk(clock)
    context = (await desk.ordered(2_000.0, "k0")).context_id
    slow_store(desk)
    one, two = await asyncio.gather(desk.ordered(3_000.0, "k1", context),
                                    desk.ordered(9_000.0, "k2", context))
    asking = [t for t in (one, two)
              if t.status.state == TaskState.TASK_STATE_INPUT_REQUIRED]
    for task in asking:
        await desk.manager_says_yes(task)
    for task in asking:
        with contextlib.suppress(SeamError):
            await desk.finance.approve(task.id, FA_12)
    [_, payment] = desk.finance.paid
    approved = {one.id: "PAY-CLM-1001-3000", two.id: "PAY-CLM-1001-9000"}
    assert payment["payment_ref"] == approved[payment["task_id"]]


# D3: a yes and a cancel, whatever the yes comes to --------------------------------------

async def test_a_yes_kept_across_a_cancel_pays_nothing(clock: Clock) -> None:
    """Her chain has expired, so the approver's yes is kept for a fresh one. Finance's
    store takes 50 ms to answer the inbox's read, and the cancel comes in between."""
    wired = Wired(clock)
    one = await wired.order(3_000.0)
    await wired.yes(one)
    clock.advance(20 * 60)
    fresh = wired.fresh()
    executor = wired.finance.executor
    get, reads = executor.store.get, [0]

    async def slow(task_id: str, context: ServerCallContext) -> Any:
        got = await get(task_id, context)
        reads[0] += 1
        if reads[0] == 1:
            await asyncio.sleep(0.05)
        return got

    executor.store.get = slow  # type: ignore[method-assign]

    async def cancel() -> httpx.Response:
        await asyncio.sleep(0.01)
        return await wired.call("CancelTask", {"id": one["id"]}, fresh)

    _, got = await asyncio.gather(wired.finance.approve(one["id"], FA_12), cancel(),
                                  return_exceptions=True)
    assert isinstance(got, httpx.Response)
    assert got.json()["result"]["status"]["state"] == "TASK_STATE_CANCELED"
    assert await state_of(wired.finance, one["id"]) == "canceled"
    await wired.call("SendMessage", message("pay_claim", data(), taskId=one["id"]), fresh)
    assert paid(wired) == [] and executor.held == {}


@pytest.mark.parametrize("why", ["expired", "revoked"])
@pytest.mark.parametrize("first", [0.0, 0.01, 0.03])
async def test_a_yes_that_cannot_be_used_and_a_cancel_at_once(
        clock: Clock, why: str, first: float) -> None:
    desk = Desk(clock)
    one = await desk.ordered(3_000.0, "k1")
    await desk.manager_says_yes(one)
    desk.finance._holds = lambda config: why  # type: ignore[method-assign]
    slow_store(desk, 0.02)

    async def later() -> str:
        await asyncio.sleep(first)
        return await desk.cancel(one)

    said = await asyncio.gather(desk.finance.approve(one.id, FA_12), later(),
                                return_exceptions=True)
    assert await state_of(desk.finance, one.id) == "canceled", said
    assert desk.finance.executor.held == {} and paid(desk) == []


# D4: a task that has ended stays as it ended --------------------------------------------

@pytest.mark.parametrize("ends", ["COMPLETED", "FAILED", "CANCELED"])
async def test_an_ended_task_stays_as_it_ended_whatever_is_sent_on_it(
        clock: Clock, ends: str) -> None:
    """No race: the answer came through the inbox, so the SDK's handler never heard that
    the task had ended, and takes one more message on it."""
    wired = Wired(clock)
    one = await wired.order(3_000.0)
    await wired.yes(one)
    if ends == "CANCELED":
        wired.finance.ship("2026.14")  # a new handler: it only writes the state
        await wired.call("CancelTask", {"id": one["id"]})
    else:
        await wired.finance.approve(one["id"], FA_12, approved=ends == "COMPLETED")
    assert await wired.read(one) == f"TASK_STATE_{ends}"
    got = await wired.call("SendMessage", message("pay_claim", data(), taskId=one["id"]))
    assert refusal(got)  # the caller is told, not left with an answer to nothing
    assert await wired.read(one) == f"TASK_STATE_{ends}"
    assert len(wired.finance.paid) == (1 if ends == "COMPLETED" else 0)


async def test_a_cancel_by_an_older_handler_is_not_undone_by_a_message(
        clock: Clock) -> None:
    """Finance deploys while a task waits: the old release's handler still has the task
    open, and the cancel goes to the new one."""
    desk = Desk(clock)
    one = await desk.ordered(3_000.0, "k1")
    old = desk.handler
    desk.finance.ship("2026.15")
    assert await desk.cancel(one) == "canceled"
    desk.finance.guard.app.state.handler = old  # type: ignore[attr-defined]
    with pytest.raises(QuestionClosed, match="has ended"):
        await desk.says(one, {"approved": True})
    assert await state_of(desk.finance, one.id) == "canceled"


@pytest.mark.parametrize("gap", [0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05])
async def test_a_message_and_the_last_yes_at_once(clock: Clock, gap: float) -> None:
    """The manager's second click lands while Finance's approver says yes. Whichever is
    first, a payment that was made ends as a completed task."""
    desk = Desk(clock)
    one = await desk.ordered(3_000.0, "k1")
    await desk.manager_says_yes(one)
    slow_store(desk)

    async def click() -> None:
        await asyncio.sleep(gap)
        with contextlib.suppress(QuestionClosed):
            await desk.says(one, {"approved": True})

    await asyncio.gather(desk.finance.approve(one.id, FA_12), click())
    await asyncio.sleep(0.05)
    assert paid(desk) == ["PAY-CLM-1001-3000"]
    assert await state_of(desk.finance, one.id) == "completed"


async def test_a_message_does_not_change_whom_a_task_waits_on(clock: Clock) -> None:
    """Nothing is written for it, and the caller gets the task as it stands."""
    desk = Desk(clock)
    one = await desk.ordered(3_000.0, "k1")
    await desk.manager_says_yes(one)
    before = await desk.finance.executor.store.get(one.id, nobody())
    back = await desk.says(one, {"approved": True})
    assert before is not None and back.status == before.status
    assert "finance/payments_approver" in str(back.status.message)
    assert await desk.finance.approve(one.id, FA_12) == "ok"


# D14: at a partner with no payments log, whose store is slow -----------------------------

async def test_a_cancel_after_the_result_left_the_graph_is_refused() -> None:
    """The screening is done, and the store has not heard so yet. The caller of the
    cancel is told that it came too late, and the result stands."""
    at = Screening()
    await at.start()
    slow_store(at, 0.05)
    at.found.set()
    for _ in range(400):
        if at.risk.executor.done(at.task):
            break
        await asyncio.sleep(0.001)
    assert await at.risk.executor._closed(at.task) is False  # the store is behind
    late = await at.call("CancelTask", {"id": at.task})
    assert "cannot be canceled" in refusal(late)
    assert (await at.stored("TASK_STATE_COMPLETED")).artifacts


async def test_a_renewal_behind_a_cancel_neither_delivers_nor_runs_again() -> None:
    """The result waits for a fresh chain. The cancel goes to another of Risk's handlers,
    and the renewal to the one that still has the task open."""
    at = Screening()
    await at.start()
    at.clock.advance(16 * 60)
    at.found.set()
    context = (await at.stored("TASK_STATE_AUTH_REQUIRED")).context_id
    executor = at.risk.executor
    other = a2a_app(at.risk.card, executor).state.handler
    slow_store(at, 0.02)
    ended = asyncio.create_task(other.on_cancel_task(
        CancelTaskRequest(id=at.task), nobody()))
    await asyncio.sleep(0.005)
    assert at.task in executor.undelivered  # the cancel is at work, and not done
    renewed = await at.call("SendMessage", message(
        "screen_fraud", data(), taskId=at.task, contextId=context), at.fresh())
    assert "has ended" in refusal(renewed)
    assert state_name((await ended).status.state) == "canceled"
    task = await at.stored("TASK_STATE_CANCELED")
    assert not task.artifacts and at.runs() == 1
