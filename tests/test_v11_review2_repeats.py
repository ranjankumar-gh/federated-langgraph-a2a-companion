"""v1.1 after the second review: a key sent again while Finance's store is slow or fails,
and many orders at once. One key, one payment, and the caller gets its answer."""

import asyncio
import contextlib
from collections.abc import Iterator
from typing import Any

import pytest
from a2a.helpers import get_data_parts
from a2a.server.context import ServerCallContext
from a2a.types import CancelTaskRequest

import seamkit.ledger
from meridian.drill import T0
from meridian.samples import clean_claim
from seamkit.drill import Clock
from tests.test_ch12_retries import Meridian, handler_of
from tests.v11_review import FA_12, Desk, nobody, state_of, tried

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> Iterator[Clock]:
    """One clock for every owner: Meridian's issuer, the partners, and the ledger."""
    shared = Clock(T0)
    monkeypatch.setattr(seamkit.ledger, "CLOCK", shared)
    yield shared


def fails_once(store: Any) -> None:
    """Finance's store fails its next write."""
    save, left = store.save, [1]

    async def flaky(task: Any, context: ServerCallContext) -> None:
        if left[0]:
            left[0] -= 1
            raise OSError("the store is locked")
        await save(task, context)

    store.save = flaky


@pytest.mark.parametrize("pause", [0.0, 0.1])
@pytest.mark.parametrize("amount", [2_000.0, 3_000.0])
async def test_a_repeat_after_a_first_save_that_failed_gets_its_answer(
        clock: Clock, amount: float, pause: float) -> None:
    """Finance's store fails one write, which the run behind it does not notice. The
    repeat, at once or later, is answered with the payment, or with the question."""
    desk = Desk(clock)
    fails_once(desk.finance.executor.store)
    with pytest.raises(OSError, match="locked"):
        await desk.ordered(amount, "k")
    await asyncio.sleep(pause)
    back = await desk.ordered(amount, "k")
    assert len(desk.finance.paid) == int(amount == 2_000.0)
    assert seamkit.ledger.state_name(back.status.state) == (
        "completed" if amount == 2_000.0 else "input-required")


async def test_repeats_at_once_get_one_answer_that_can_be_read(clock: Clock) -> None:
    """The answer is made again from the payments log once, and kept: a read finds it,
    and the payment it names can be voided."""
    desk = Desk(clock)
    fails_once(desk.finance.executor.store)
    with pytest.raises(OSError, match="locked"):
        await desk.ordered(2_000.0, "k")
    three = await asyncio.gather(*(desk.ordered(2_000.0, "k") for _ in range(3)))
    [paid] = desk.finance.paid
    assert {(t.id, t.context_id) for t in three} == {(paid["task_id"],
                                                      three[0].context_id)}
    for task in three:
        [artifact] = task.artifacts
        assert get_data_parts(artifact.parts) == [{"payment_ref": paid["payment_ref"]}]
        assert [m.message_id for m in task.history] == ["k"]  # how a lost send is found
    assert await state_of(desk.finance, paid["task_id"]) == "completed"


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
