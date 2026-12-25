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
from langgraph.checkpoint.memory import InMemorySaver

import seamkit.ledger
from meridian.drill import T0
from meridian.inprocess import ClaimGraph
from meridian.samples import clean_claim
from seamkit.drill import Clock
from tests.test_ch12_retries import PAY, Crash, Meridian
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
