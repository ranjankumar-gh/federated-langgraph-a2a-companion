"""v1.1, one payment for one job: the entry is saved before the send, the key names the
job, an error does not forget it, and an entry that may have been sent is asked about
first. Every test counts the payments Finance made. They are of 2,000, which Finance pays
without asking anybody."""

import asyncio
import copy
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from a2a.server.context import ServerCallContext
from a2a.types import CancelTaskRequest, Task
from a2a.utils.errors import TaskNotCancelableError
from langgraph.checkpoint.memory import InMemorySaver

import seamkit.ledger
from meridian.drill import T0
from meridian.finance_server import FinancePartner
from meridian.inprocess import ClaimGraph
from meridian.samples import clean_claim
from seamkit.drill import Clock
from seamkit.errors import SeamError
from seamkit.resume import wake
from tests.test_ch12_retries import (
    DAY,
    PAY,
    Crash,
    Meridian,
    Named,
    handler_of,
    payment,
)
from tests.wire import thread

pytestmark = pytest.mark.anyio

SMALL: Any = {**clean_claim(), "amount": 2_000.0}
PAID = "PAY-CLM-1001-2000"


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> Iterator[Clock]:
    """One clock for every owner: Meridian's issuer, the partners, and the ledger."""
    shared = Clock(T0)
    monkeypatch.setattr(seamkit.ledger, "CLOCK", shared)
    yield shared


class SlowSaver(InMemorySaver):
    """A store that takes its time over every write, as one on a disk does."""

    async def aput(self, *args: Any, **kwargs: Any) -> Any:
        await asyncio.sleep(0.05)
        return await super().aput(*args, **kwargs)

    async def aput_writes(self, *args: Any, **kwargs: Any) -> None:
        await asyncio.sleep(0.05)
        await super().aput_writes(*args, **kwargs)

    def on_disk(self) -> InMemorySaver:
        """What a new process finds: the writes that had finished by now, no others."""
        found = InMemorySaver()
        found.storage, found.writes, found.blobs = copy.deepcopy(
            (self.storage, self.writes, self.blobs))
        return found


async def killed_after_the_send(meridian: Meridian, graph: ClaimGraph,
                                tid: str) -> InMemorySaver:
    """Claims loses power once Finance has the payment; what its store held then."""
    assert isinstance(meridian.saver, SlowSaver)
    saver, passed = meridian.saver, meridian.pay.handle_async_request
    held: list[InMemorySaver] = []

    async def dies(request: httpx.Request) -> httpx.Response:
        response = await passed(request)
        if b'"SendMessage"' in request.content and not held:
            held.append(saver.on_disk())
            raise Crash("power cut")
        return response

    meridian.pay.handle_async_request = dies  # type: ignore[method-assign]
    with pytest.raises(Crash):
        await graph.ainvoke(SMALL, thread(tid))
    meridian.pay.handle_async_request = passed  # type: ignore[method-assign]
    return held[0]


# B6: saved comes before sent ----------------------------------------------------------

async def test_the_entry_is_in_the_store_before_the_payment_leaves(
        clock: Clock) -> None:
    meridian = Meridian(clock, saver=SlowSaver())
    graph = await meridian.graph()
    meridian.saver = await killed_after_the_send(meridian, graph, "cut")
    graph = await meridian.graph()  # a new process, on what the store had
    entry = await meridian.entry(graph, "cut")
    assert (entry["state"], entry["task_id"]) == ("intended", "")
    assert entry["idempotency_key"] == meridian.finance.executor.received[0]["message_id"]
    out = await graph.ainvoke(None, thread("cut"))
    assert out["payment_ref"] == PAID and len(meridian.finance.paid) == 1


# B5: the key names the job, and an error does not forget it --------------------------

async def pays(graph: ClaimGraph, tid: str, claim: Any = SMALL) -> str:
    """One run of the claim: the payment it ended with, or the error's name."""
    try:
        out = await graph.ainvoke(claim, thread(tid))
    except SeamError as exc:
        return type(exc).__name__
    return str(out.get("payment_ref", ""))


@pytest.mark.parametrize("release", ["2026.11", "2026.14"])
@pytest.mark.parametrize("threads", [("one", "one"), ("one", "two")])
async def test_two_runs_of_one_claim_at_the_same_moment_pay_once(
        clock: Clock, release: str, threads: tuple[str, str]) -> None:
    """On 2026.11 Finance honours no key, so Claims' own book has to stop the second."""
    meridian = Meridian(clock, release=release)
    graph = await meridian.graph()
    ends = await asyncio.gather(*(pays(graph, tid) for tid in threads))
    assert len(meridian.finance.paid) == 1
    assert PAID in ends and set(ends) <= {PAID, "PartnerUnavailable", "TaskUnfinished"}
    assert [await pays(graph, tid, None) for tid in threads] == [PAID, PAID]
    assert len(meridian.finance.paid) == 1  # and the loser took the same payment


@pytest.mark.parametrize("release", ["2026.11", "2026.14"])
@pytest.mark.parametrize("later", [0.0, 3_600.0, 3 * DAY])
async def test_a_second_thread_takes_the_payment_the_first_made(
        clock: Clock, release: str, later: float) -> None:
    meridian = Meridian(clock, release=release)
    graph = await meridian.graph()
    assert await pays(graph, "first") == PAID
    clock.advance(later)  # three days: long past Finance's own memory of the key
    assert await pays(graph, "second") == PAID
    first, second = [await meridian.entry(graph, t) for t in ("first", "second")]
    assert first["task_id"] == second["task_id"]
    assert len(meridian.finance.paid) == 1


async def test_runs_on_one_thread_take_turns(clock: Clock) -> None:
    """The second waits for the first and finds its answer, instead of racing it."""
    meridian = Meridian(clock, release="2026.11", saver=SlowSaver())
    graph = await meridian.graph()
    assert await asyncio.gather(*(pays(graph, "one") for _ in range(3))) == [PAID] * 3
    assert len(meridian.finance.paid) == 1 and len(meridian.payment_tasks()) == 1


async def test_a_person_who_wants_a_second_payment_makes_a_new_job(
        clock: Clock) -> None:
    meridian = Meridian(clock)
    graph = await meridian.graph()
    assert await pays(graph, "job1") == PAID
    assert await pays(graph, "job2", {**SMALL, "job": "2"}) == PAID
    assert len({p["task_id"] for p in meridian.finance.paid}) == 2


async def test_a_changed_amount_on_a_paid_job_is_refused(clock: Clock) -> None:
    meridian = Meridian(clock)
    graph = await meridian.graph()
    assert await pays(graph, "old") == PAID
    assert await pays(graph, "new", {**SMALL, "amount": 1_800.0}) == "PartnerRejected"
    clock.advance(2 * DAY)  # looked up now, and still not taken for this one's payment
    assert await pays(graph, "newer", {**SMALL, "amount": 1_700.0}) == "PartnerRejected"
    assert len(meridian.finance.paid) == 1


async def test_a_run_from_before_the_intent_gets_the_same_payment(
        clock: Clock) -> None:
    """An old checkpoint has no entry; the job's key brings the first payment back."""
    meridian = Meridian(clock)
    graph = await meridian.graph()
    await pays(graph, "past")
    before = [s async for s in graph.aget_state_history(thread("past"))
              if PAY not in s.values.get("ledger", {}) and s.next == (PAY,)][0]
    out = await graph.ainvoke(None, {"configurable": {
        **thread("past")["configurable"], **before.config["configurable"]}})
    assert out["payment_ref"] == PAID and len(meridian.finance.paid) == 1


def fails_after_paying(meridian: Meridian, times: int) -> None:
    """Finance's log fails just after the payment left, `times` times."""
    executor, left = meridian.finance.executor, [times]
    made = executor.to_artifact

    def artifact(out: dict[str, Any]) -> dict[str, Any]:
        answer = made(out)
        if left[0]:
            left[0] -= 1
            raise RuntimeError("log disk full, after the payment")
        return answer

    executor.to_artifact = artifact


@pytest.mark.parametrize("release", ["2026.11", "2026.14"])
async def test_an_error_after_the_payment_is_not_a_payment_that_failed(
        clock: Clock, release: str) -> None:
    meridian = Meridian(clock, release=release)
    graph = await meridian.graph()
    fails_after_paying(meridian, 99)
    ends = [await pays(graph, "err", SMALL if n == 0 else None) for n in range(3)]
    assert len(meridian.finance.paid) == 1
    assert ends == [PAID] * 3  # the task says what happened: it was paid
    [task_id] = meridian.payment_tasks()
    handler = meridian.finance.guard.app.state.handler  # type: ignore[attr-defined]
    with pytest.raises(TaskNotCancelableError):
        await handler.on_cancel_task(CancelTaskRequest(id=task_id), ServerCallContext())


async def test_an_error_after_the_second_yes_is_not_a_payment_that_failed(
        clock: Clock) -> None:
    """The same from Finance's own inbox: 3,000, approved by both."""
    meridian = Meridian(clock)
    graph = await meridian.graph()
    await meridian.approve_at_claims(graph, "inbox")
    fails_after_paying(meridian, 99)
    [task_id] = meridian.payment_tasks()
    await meridian.finance.approve(task_id, "finance:fa-12")
    assert await wake(graph, thread("inbox"), set()) == "done"
    assert len(meridian.finance.paid) == 1


async def test_finance_keeps_the_key_whatever_the_first_send_came_to(
        clock: Clock) -> None:
    """An error before the payment: the repeat gets the failed task, and no new one."""
    finance = FinancePartner(release="2026.14", now=clock)
    handler, claims = handler_of(finance), ServerCallContext(user=Named("claims"))

    class Breaks:
        def __getattr__(self, name: str) -> Any:
            return getattr(finance.graph, name)

        async def ainvoke(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("no memory")

    finance.executor.graph = Breaks()  # type: ignore[assignment]
    with pytest.raises(RuntimeError):
        await handler.on_message_send(payment("k"), claims)
    finance.executor.graph = finance.graph
    repeat = await handler.on_message_send(payment("k"), claims)
    assert isinstance(repeat, Task)
    assert seamkit.ledger.state_name(repeat.status.state) == "failed"
    assert finance.paid == [] and len(finance.executor.received) == 1


@pytest.mark.parametrize("lost", [False, True])
async def test_a_restore_from_backup_does_not_forget_a_payments_key(
        clock: Clock, lost: bool) -> None:
    meridian = Meridian(clock)
    last_night = meridian.finance.backup()
    graph = await meridian.graph()
    if lost:  # the answer never came: the entry is unknown, and would be sent again
        meridian.pay.drops, meridian.pay.down_after_drop = 1, True
    await pays(graph, "one")
    meridian.pay.down = False
    meridian.finance.restore(last_night)  # the task and the key index go back
    ends = await pays(graph, "one" if lost else "two", None if lost else SMALL)
    assert ends == "PartnerRejected"  # Finance knows the key, and has lost its task
    assert len(meridian.finance.paid) == 1


# B7: an entry that may have been sent is asked about first ----------------------------

@pytest.mark.parametrize("release", ["2026.11", "2026.14"])
@pytest.mark.parametrize("later", [0.0, 3_600.0, DAY + 60.0])
async def test_a_crash_after_the_send_never_pays_twice(
        clock: Clock, release: str, later: float) -> None:
    meridian = Meridian(clock, release=release)
    graph = await meridian.graph()
    meridian.pay.crash = True
    with pytest.raises(Crash):
        await graph.ainvoke(SMALL, thread("c"))
    clock.advance(later)
    graph = await meridian.graph()  # a new process: only the checkpoint is left
    assert await pays(graph, "c", None) == PAID
    assert len(meridian.payment_tasks()) == len(meridian.finance.paid) == 1


@pytest.mark.parametrize("release, later, ends", [
    ("2026.14", 3_600.0, PAID),  # inside Finance's 24 hours: sent under the same key
    ("2026.14", DAY + 60.0, "PartnerUnavailable"),  # the promise ran out: a person
    ("2026.11", 0.0, "PartnerUnavailable")])  # there never was one: a person
async def test_an_entry_that_never_arrived_is_sent_only_inside_the_promise(
        clock: Clock, release: str, later: float, ends: str) -> None:
    meridian = Meridian(clock, release=release)
    graph = await meridian.graph()
    passed = meridian.pay.handle_async_request

    async def dies(request: httpx.Request) -> httpx.Response:
        if b'"SendMessage"' in request.content:
            raise Crash("before the request left")
        return await passed(request)

    meridian.pay.handle_async_request = dies  # type: ignore[method-assign]
    with pytest.raises(Crash):
        await graph.ainvoke(SMALL, thread("n"))
    meridian.pay.handle_async_request = passed  # type: ignore[method-assign]
    clock.advance(later)
    graph = await meridian.graph()
    assert await pays(graph, "n", None) == ends
    assert len(meridian.finance.paid) == (1 if ends == PAID else 0)


async def test_the_comparison_rings_a_run_that_does_not_pay_again(
        clock: Clock) -> None:
    meridian = Meridian(clock, release="2026.11")
    graph = await meridian.graph()
    meridian.pay.crash = True
    with pytest.raises(Crash):
        await graph.ainvoke(SMALL, thread("r"))
    clock.advance(700)
    graph = await meridian.graph()
    job = meridian.reconciler(graph, "r")
    assert [f.verdict for f in await job.run()] == ["found"]
    assert await job.queue.drain() == {"r": "done"}
    assert len(meridian.finance.paid) == 1


@pytest.mark.parametrize("wait, payments", [("30", 1), ("700", 1), ("90000", 1)])
async def test_the_clock_is_read_again_after_a_long_wait(
        clock: Clock, wait: str, payments: int) -> None:
    """Finance says "busy, come back in 25 hours", after it had taken the payment."""
    meridian = Meridian(clock)
    graph = await meridian.graph()
    passed, busy = meridian.pay.handle_async_request, [2]

    async def handle(request: httpx.Request) -> httpx.Response:
        response = await passed(request)
        if b'"SendMessage"' in request.content and busy[0]:
            busy[0] -= 1
            return httpx.Response(503, headers={"retry-after": wait}, request=request)
        return response

    async def waits(seconds: float) -> None:
        clock.advance(seconds)

    meridian.pay.handle_async_request = handle  # type: ignore[method-assign]
    for node in meridian.nodes.values():
        node.sleep = waits
    await pays(graph, "w")
    assert await pays(graph, "w", None) == PAID  # looked up, once the time had gone
    assert len(meridian.finance.paid) == payments
