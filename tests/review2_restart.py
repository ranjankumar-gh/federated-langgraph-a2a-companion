"""Second review of the v1.1 repairs: crashes, restarts and stops combined, and ordinary
work after them. Each test states what should hold; a failing one is a finding.
Run: pytest tests/review2_restart.py"""

import asyncio
import contextlib
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, cast

import pytest
from a2a.server.context import ServerCallContext
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

import seamkit.ledger
from meridian.assembled import AUGUST, assemble, august, thread as assembled_thread
from meridian.containment import build_contained
from meridian.drill import T0
from meridian.finance_server import FINANCE_URL
from meridian.inprocess import Node, build_graph
from meridian.federated import with_review
from meridian.review import keyword_reader, reviewer
from meridian.samples import clean_claim
from seamkit.drill import Clock
from seamkit.errors import SeamError
from seamkit.push import WakeQueue
from seamkit.store import FileStore
from tests.test_ch12_retries import DAY, PAY, Crash
from tests.test_ch13_compensation import Saga
from tests.test_v11_money_cancels import Deaf
from tests.test_v11_money_stops import Stopped, stop_finance
from tests.v11_review import FA_12
from tests.wire import thread

pytestmark = pytest.mark.anyio

SMALL: Any = {**clean_claim(), "amount": 2_000.0}


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> Iterator[Clock]:
    shared = Clock(T0)
    monkeypatch.setattr(seamkit.ledger, "CLOCK", shared)
    yield shared


class Restarting(Stopped):
    """Chapter 14's federation with Claims' state in a file, and a door to void_payment
    behind which Claims can die."""

    def at(self, path: Path) -> "Restarting":
        self.path, self.held_file = path, cast(FileStore | None, None)
        self.undo_door_wire = Deaf(self.finance.app)
        return self

    async def start(self) -> tuple[Any, WakeQueue]:
        if self.held_file:
            self.held_file.close()
        self.held_file = FileStore(self.path)
        self.door, self.found = Deaf(self.finance.app), []
        graph, self.nodes, self.undoer, self.room = await build_contained(
            self.partners, {**self.http(), PAY: self.door.http(FINANCE_URL),
                            "payments.undo": self.undo_door_wire.http(FINANCE_URL)},
            None, self.issuer, self.records.append, self.found.append,
            store=self.held_file)
        self.proven()
        return graph, WakeQueue(graph, thread)

    def standing(self) -> int:
        return sum(1 for p in self.finance.paid if not p["voided"])


async def test_claims_dies_in_the_middle_of_a_compensation(
        clock: Clock, tmp_path: Path) -> None:
    """Paid; a stop that unwinds; Claims dies with the void at Finance. After the restart
    the claim says what happened, no run takes the payment for done, and `job` works."""
    fed = Restarting(clock).at(tmp_path / "c.db")
    graph, queue = await fed.start()
    paid_first: Any = {**SMALL, "amount": 3_000.0}
    out = await queue.run(paid_first, thread("s"))
    asked = out["__interrupt__"][0].value
    with contextlib.suppress(SeamError):
        await queue.run(Command(resume=fed.approval(asked)), thread("s"))
    await fed.finance.approve(str(asked["task_id"]), FA_12)
    fed.door.down = True  # Claims has not read the answer when the stop comes
    await fed.room.stops.stop(stop_finance(clock, unwind=True), queue, ["s"])
    fed.door.down = False
    fed.undo_door_wire.crash = True
    with contextlib.suppress(Crash):
        for _ in range(4):
            queue.ring("s")
            await queue.drain()
    graph, queue = await fed.start()
    for _ in range(4):
        queue.ring("s")
        await queue.drain()
    values = (await graph.aget_state(thread("s"))).values
    assert values["decision"] == "refer", values
    assert fed.standing() == 0 and len(fed.finance.paid) == 1
    assert values["undone"][PAY] in ("compensated", "residue")
    fed.room.stops.release("Finance", clock())
    graph, queue = await fed.start()  # and the release is kept too
    with pytest.raises(SeamError):
        await queue.run(paid_first, thread("t"))
    assert len(fed.finance.paid) == 1
    out = await queue.run({**SMALL, "job": "2"}, thread("u"))
    assert out["payment_ref"] and fed.standing() == 1


@pytest.mark.parametrize("dies_at", ["cancel", "after"])
async def test_stop_restart_release_restart_orders_once(
        clock: Clock, tmp_path: Path, dies_at: str) -> None:
    fed = Restarting(clock).at(tmp_path / "c.db")
    graph, queue = await fed.start()
    out = await queue.run(clean_claim(), thread("s"))
    asked = out["__interrupt__"][0].value
    with contextlib.suppress(SeamError):
        await queue.run(Command(resume=fed.approval(asked)), thread("s"))
    fed.door.lost = 1 if dies_at == "cancel" else 0
    await fed.room.stops.stop(stop_finance(clock), queue, ["s"])
    await queue.drain()
    graph, queue = await fed.start()
    queue.ring("s")
    await queue.drain()
    fed.room.stops.release("Finance", clock())
    graph, queue = await fed.start()
    ends = []
    for _ in range(3):
        queue.ring("s")
        ends.append((await queue.drain())["s"])
    waiting = [t for t in {r["task_id"] for r in fed.finance.executor.received}
               if seamkit.ledger.state_name((await _task(fed, t)).status.state)
               == "input-required"]
    assert ends[-1] == "asking" and len(waiting) == 1, ends
    state = await graph.aget_state(thread("s"))
    with contextlib.suppress(SeamError):
        await queue.run(Command(resume=fed.approval(state.interrupts[0].value)),
                        thread("s"))
    await fed.finance.approve(waiting[0], FA_12)
    queue.ring("s")
    await queue.drain()
    assert len(fed.finance.paid) == 1


async def _task(fed: Restarting, task_id: str) -> Any:
    return await fed.finance.executor.store.get(task_id, ServerCallContext())


# Paid, and the partner's own machinery failed after it -----------------------------------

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


# The gateway's book ----------------------------------------------------------------------

async def test_a_gateway_that_restarts_does_not_pay_the_claim_again() -> None:
    """The gateway builds each node with a book of its own, in memory, and has no place to
    name a file. Two days later its process starts again, and the claim is run again."""
    with august(Clock(AUGUST)) as clock:
        a = await assemble(clock)

        def started() -> Any:
            nodes = {seam: a.claims.outbound(seam) for seam in a.claims.config.seams}
            return build_graph(with_review(cast(Mapping[str, Node], nodes),
                                           reviewer(keyword_reader)), InMemorySaver())

        assert (await started().ainvoke(SMALL, assembled_thread("one")))["payment_ref"]
        clock.advance(2 * DAY)
        with contextlib.suppress(SeamError):
            await started().ainvoke(SMALL, assembled_thread("two"))
        assert len(a.finance_partner.paid) == 1
