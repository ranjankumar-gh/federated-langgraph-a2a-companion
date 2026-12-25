"""v1.1, a stop and a release: before anything is ordered again Claims looks at what became
of the first order, a stop outlives the process, and a milder one never replaces it."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from langgraph.types import Command

import seamkit.ledger
from meridian.containment import build_contained
from meridian.drill import T0
from meridian.finance_server import FINANCE_URL
from meridian.samples import clean_claim
from seamkit.drill import Clock
from seamkit.errors import BreakerOpen, TaskUnfinished
from seamkit.push import WakeQueue
from seamkit.stop import Stop
from seamkit.store import FileStore
from tests.test_ch14_containment import Contained
from tests.test_v11_money_cancels import Deaf
from tests.wire import thread

pytestmark = pytest.mark.anyio

SMALL: Any = {**clean_claim(), "amount": 2_000.0}
PAY = "payments"


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> Iterator[Clock]:
    """One clock for every owner: Meridian's issuer, the partners, and the ledger."""
    shared = Clock(T0)
    monkeypatch.setattr(seamkit.ledger, "CLOCK", shared)
    yield shared


class Stopped(Contained):
    """Chapter 14's federation, with a door to Finance that can lose a cancel."""

    async def begin(self, store: FileStore | None = None) -> Any:
        self.door = Deaf(self.finance.app)
        self.found: list[Any] = []
        graph, self.nodes, self.undoer, self.room = await build_contained(
            self.partners, {**self.http(), PAY: self.door.http(FINANCE_URL)},
            None if store else self.saver, self.issuer, self.records.append,
            self.found.append, store=store)
        self.proven()
        return graph

    async def waits_on_finance(self, graph: Any) -> tuple[WakeQueue, str]:
        """3,000 approved at Claims; Finance's own approver is next."""
        queue = WakeQueue(graph, thread)
        out = await queue.run(clean_claim(), thread("s"))
        asked = out["__interrupt__"][0].value
        with pytest.raises(TaskUnfinished):
            await queue.run(Command(resume=self.approval(asked)), thread("s"))
        return queue, str(asked["task_id"])


def stop_finance(clock: Clock, unwind: bool = False) -> Stop:
    return Stop("Finance", "maintenance", "claims/on-call", clock(), unwind)


async def test_a_payment_made_under_a_stop_is_not_ordered_again(clock: Clock) -> None:
    """The cancel is lost, Finance's approver says yes, and then the stop is released."""
    fed = Stopped(clock)
    graph = await fed.begin()
    queue, task_id = await fed.waits_on_finance(graph)
    fed.door.lost = 99
    await fed.room.stops.stop(stop_finance(clock), queue, ["s"])
    await queue.drain()
    assert [(f.verdict, f.task_id) for f in fed.found] == [("open", task_id)]
    await fed.finance.approve(task_id, "finance:fa-12")
    fed.door.lost = 0
    fed.room.stops.release("Finance", clock())
    queue.ring("s")
    assert await queue.drain() == {"s": "done"}
    values = (await graph.aget_state(thread("s"))).values
    assert values["payment_ref"] == "PAY-CLM-1001-3000"
    assert len(fed.finance.paid) == 1
    assert len({r["task_id"] for r in fed.finance.executor.received}) == 1


async def test_a_task_the_stop_could_not_end_goes_on_after_the_release(
        clock: Clock) -> None:
    fed = Stopped(clock)
    graph = await fed.begin()
    queue, task_id = await fed.waits_on_finance(graph)
    fed.door.lost = 99
    await fed.room.stops.stop(stop_finance(clock), queue, ["s"])
    await queue.drain()
    fed.room.stops.release("Finance", clock())
    queue.ring("s")
    assert await queue.drain() == {"s": "TaskUnfinished"}  # still Finance's approver's
    await fed.finance.approve(task_id, "finance:fa-12")
    queue.ring("s")
    assert await queue.drain() == {"s": "done"}
    assert len(fed.finance.paid) == 1


async def test_a_cancelled_payment_is_ordered_again_once_after_the_release(
        clock: Clock) -> None:
    """Finance confirmed the cancel, so the job is not done: a new task, asked afresh."""
    fed = Stopped(clock)
    graph = await fed.begin()
    queue, old = await fed.waits_on_finance(graph)
    await fed.room.stops.stop(stop_finance(clock), queue, ["s"])
    await queue.drain()
    assert fed.found == []
    fed.room.stops.release("Finance", clock())
    queue.ring("s")
    assert await queue.drain() == {"s": "asking"}
    entry = await queue.entry("s", PAY)
    assert entry is not None and entry["earlier"] == [old] and entry["task_id"] != old
    received = {r["task_id"]: r["context_id"] for r in fed.finance.executor.received}
    assert len(set(received.values())) == 2  # not into the cancelled task's context
    assert fed.finance.paid == []


async def test_a_stop_outlives_the_process(clock: Clock, tmp_path: Path) -> None:
    fed = Stopped(clock)
    store = FileStore(tmp_path / "claims.db")
    graph = await fed.begin(store)
    queue = WakeQueue(graph, thread)
    await fed.room.stops.stop(stop_finance(clock), queue, [])
    with pytest.raises(BreakerOpen):
        await queue.run(SMALL, thread("s"))
    store.close()  # Claims restarts
    store = FileStore(tmp_path / "claims.db")
    graph = await fed.begin(store)
    assert set(fed.room.held) == {"s"}  # and still knows who is waiting
    queue = WakeQueue(graph, thread)
    with pytest.raises(BreakerOpen, match="stopped"):
        await queue.run(None, thread("s"))
    assert fed.finance.paid == []
    fed.room.stops.release("Finance", clock())
    store.close()
    graph = await fed.begin(FileStore(tmp_path / "claims.db"))  # so does a release
    out = await graph.ainvoke(None, thread("s"))  # an order known never to have left
    assert out["payment_ref"] and len(fed.finance.paid) == 1


async def test_a_milder_stop_does_not_replace_a_stricter_one(clock: Clock) -> None:
    fed = Stopped(clock)
    graph = await fed.begin()
    queue = WakeQueue(graph, thread)
    await fed.room.stops.stop(stop_finance(clock, unwind=True), queue, [])
    await fed.room.stops.stop(stop_finance(clock), queue, [])
    assert fed.room.stops.unwinding("Finance") is not None
    fed.room.stops.release("Finance", clock())
    assert fed.room.stops.unwinding("Finance") is None


