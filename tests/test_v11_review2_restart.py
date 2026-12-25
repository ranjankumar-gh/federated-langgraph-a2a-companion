"""v1.1 after the second review: crashes, restarts and stops combined, and what each owner
still knows after one. Whoever builds Claims, its book of orders can be kept in a file."""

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
from meridian.federated import with_review
from meridian.finance_server import FINANCE_URL
from meridian.identity import (
    ADJUSTER_SESSION,
    ISSUER,
    MeridianIssuer,
    root_of,
    root_row,
)
from meridian.inprocess import Node, build_graph
from meridian.review import keyword_reader, reviewer
from meridian.saga import build_saga, reopen
from meridian.samples import clean_claim
from seamkit.delegation import chain_id
from seamkit.drill import Clock
from seamkit.errors import JobUndone, SeamError
from seamkit.jobs import OrderBook
from seamkit.push import WakeQueue
from seamkit.revocation import RevocationList, sign_list
from seamkit.store import FileStore
from tests.test_ch12_retries import DAY, PAY, Crash
from tests.test_ch13_compensation import BEFORE_MERGE, Saga
from tests.test_v11_money_cancels import Deaf
from tests.test_v11_money_stops import Stopped, stop_finance
from tests.v11_review import FA_12, standing
from tests.wire import thread

pytestmark = pytest.mark.anyio

SMALL: Any = {**clean_claim(), "amount": 2_000.0}  # Finance pays it without asking


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> Iterator[Clock]:
    """One clock for every owner: Meridian's issuer, the partners, and the ledger."""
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


# Where a book is kept ----------------------------------------------------------------------

@pytest.mark.parametrize("dies", [False, True])  # the graph is built again, or Claims dies
async def test_a_claims_built_by_the_gateway_pays_once(tmp_path: Path,
                                                       dies: bool) -> None:
    """Two days later the claim is run again. The gateway's nodes share its book, and the
    owner keeps that in a file."""
    with august(Clock(AUGUST)) as clock:
        a = await assemble(clock)
        store = FileStore(tmp_path / "claims.db")

        def started() -> Any:
            nodes = {seam: a.claims.outbound(seam) for seam in a.claims.config.seams}
            assert all(n.orders is a.claims.runtime.orders for n in nodes.values())
            return build_graph(with_review(cast(Mapping[str, Node], nodes),
                                           reviewer(keyword_reader)), InMemorySaver())

        a.claims.runtime.orders = OrderBook.kept(store.rows)
        assert (await started().ainvoke(SMALL, assembled_thread("one")))["payment_ref"]
        clock.advance(2 * DAY)
        if dies:
            store.close()
            store = FileStore(tmp_path / "claims.db")
            a.claims.runtime.orders = OrderBook.kept(store.rows)
        with contextlib.suppress(SeamError):
            await started().ainvoke(SMALL, assembled_thread("two"))
        assert len(a.finance_partner.paid) == 1
        store.close()


async def test_a_saga_keeps_its_book_across_a_restart(clock: Clock,
                                                      tmp_path: Path) -> None:
    """A payment that stands is taken over; one that was undone is refused by name."""
    saga, store = Saga(clock), FileStore(tmp_path / "claims.db")

    async def started() -> Any:
        graph, saga.nodes, saga.undoer = await build_saga(
            saga.partners, None, saga.saver, saga.issuer,
            orders=OrderBook.kept(store.rows))
        record = saga.nodes["repair_estimate"].partner.record("estimate_repair")
        record.clean.update(f"earlier-{n}" for n in range(20))
        return graph

    await saga.paid(await started(), "one")
    clock.advance(2 * DAY)  # Finance's promise about the key is over
    store.close()
    store = FileStore(tmp_path / "claims.db")
    graph = await started()
    assert (await graph.ainvoke(BEFORE_MERGE, thread("two")))["payment_ref"]
    assert len(saga.finance.paid) == 1
    store.close()


# What a restart may not forget -------------------------------------------------------------

async def test_an_undone_payment_is_still_undone_after_a_restart(
        clock: Clock, tmp_path: Path) -> None:
    fed = Restarting(clock).at(tmp_path / "c.db")
    graph, queue = await fed.start()
    assert (await queue.run(SMALL, thread("one")))["payment_ref"]
    out = await reopen(graph, thread("one"), prior_claims=3, days_to_report=45,
                       amount=14_500.0)  # the facts were wrong: it scores 82
    assert out["undone"][PAY] == "compensated" and standing(fed.finance) == []
    key = out["ledger"][PAY]["idempotency_key"]
    graph, queue = await fed.start()
    with pytest.raises(JobUndone, match="was then undone"):
        fed.nodes[PAY].still_done(key)
    with pytest.raises(JobUndone):
        await queue.run(SMALL, thread("two"))
    assert len(fed.finance.paid) == 1


def test_one_chain_on_the_list_is_dead_after_a_restart_too(clock: Clock,
                                                           tmp_path: Path) -> None:
    """A list can name a single chain. The file keeps a root without its signature, so
    the chain is looked up by the id it was recorded under, not by one made anew."""
    issuer, store = MeridianIssuer(now=clock), FileStore(tmp_path / "c.db")
    with issuer.recording(store.rows("issued", root_of, root_row)):
        old = chain_id(issuer.exchange(ADJUSTER_SESSION))
    store.close()
    store = FileStore(tmp_path / "c.db")
    again = MeridianIssuer(now=clock)
    with again.recording(store.rows("issued", root_of, root_row)):
        assert again.revoked_id(old) == ""
        again._list = sign_list(RevocationList(
            ISSUER, 9, clock(), clock() + 60, {}, frozenset({old})), again.key)
        assert again.revoked_id(old) == "chain revoked (list 9)"
    store.close()
