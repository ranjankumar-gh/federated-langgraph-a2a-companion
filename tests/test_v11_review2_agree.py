"""v1.1: whatever goes wrong around a payment, the payment and its repair agree. Both
stand, or neither does, and Finance never pays twice."""

import asyncio
import contextlib
from collections.abc import Iterator
from typing import Any

import pytest
from langgraph.types import Command

import seamkit.ledger
from meridian.drill import T0
from meridian.finance_server import FINANCE_URL
from meridian.identity import ADJUSTER
from meridian.saga import SagaGraph, build_saga
from meridian.samples import clean_claim
from northgate.server import NORTHGATE_URL
from seamkit.drill import Clock
from seamkit.errors import SeamError
from tests.test_ch12_retries import PAY, Crash, Wire, no_wait
from tests.test_ch13_compensation import HOUR, UNDO_BOOKING, Saga
from tests.v11_review import FA_12, standing, tried
from tests.wire import thread

pytestmark = pytest.mark.anyio

SMALL: Any = {**clean_claim(), "amount": 2_000.0}  # Finance pays it without asking


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> Iterator[Clock]:
    """One clock for every owner: Meridian's issuer, the partners, and the ledger."""
    shared = Clock(T0)
    monkeypatch.setattr(seamkit.ledger, "CLOCK", shared)
    yield shared


async def claims(saga: Saga, finance: Wire) -> SagaGraph:
    """Claims, started new on the saga's checkpoints, with Finance behind `finance`."""
    graph, saga.nodes, saga.undoer = await build_saga(
        saga.partners, {UNDO_BOOKING: saga.undo_wire.http(NORTHGATE_URL),
                        PAY: finance.http(FINANCE_URL)},
        saga.saver, saga.issuer, saga.records.append, saga.findings.append)
    for node in [*saga.nodes.values(), *saga.undoer.undo.values()]:
        node.sleep = no_wait
    record = saga.nodes["repair_estimate"].partner.record("estimate_repair")
    record.clean.update(f"earlier-{n}" for n in range(20))
    return graph


async def ends_paid_and_booked(saga: Saga, graph: SagaGraph) -> None:
    """Three more runs of the claim change nothing."""
    ended = [await tried(graph, None, "one") for _ in range(3)]
    assert len(saga.finance.paid) == len(standing(saga.finance)) == 1, ended
    assert saga.booking().cancelled is None, ended


@pytest.mark.parametrize("how", ["lost answer", "crash", "crash and restart"])
@pytest.mark.parametrize("revoked", [False, True])
async def test_a_payment_claims_never_heard_of_keeps_its_repair(
        clock: Clock, how: str, revoked: bool) -> None:
    saga = Saga(clock)
    wire = Wire(saga.finance.app)
    graph = await claims(saga, wire)
    if how == "lost answer":
        wire.drops, wire.down_after_drop = 1, True
    else:
        wire.crash = True
    with contextlib.suppress(Crash):
        await tried(graph, SMALL, "one")
    await asyncio.sleep(0.05)
    wire.down = False
    if how == "crash and restart":
        graph = await claims(saga, wire)
    if revoked:
        saga.issuer.revoke(ADJUSTER, clock())
        clock.advance(61)
    await ends_paid_and_booked(saga, graph)


@pytest.mark.parametrize("why", ["revoked", "expired"])
@pytest.mark.parametrize("unreachable", [False, True])
async def test_a_payment_made_just_before_claims_gives_up_keeps_its_repair(
        clock: Clock, why: str, unreachable: bool) -> None:
    saga = Saga(clock)
    wire = Wire(saga.finance.app)
    graph = await claims(saga, wire)
    asked = await saga.booked_and_waiting(graph, "one")
    with contextlib.suppress(SeamError):  # Finance's own approver is next
        await graph.ainvoke(Command(resume=saga.approval(asked)), thread("one"))
    await saga.finance.approve(str(asked["task_id"]), FA_12)
    if why == "revoked":
        saga.issuer.revoke(ADJUSTER, clock())
        clock.advance(61)
    else:
        clock.advance(30 * 24 * HOUR)  # far past the time Claims waits
    if unreachable:
        wire.down = True
        await tried(graph, None, "one")
        wire.down = False
    await ends_paid_and_booked(saga, graph)
