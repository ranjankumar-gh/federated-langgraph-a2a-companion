"""v1.1 after the review: how a graph is run and what its saver writes. A session given as
plain text starts no run, a stream nobody reads to its end holds its thread for a stated
time and no longer, and a file's checkpoints are the ones LangGraph would have kept."""

import asyncio
import operator
import random
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Any, TypedDict

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

import seamkit.ledger
import seamkit.runs
from meridian.drill import T0
from meridian.identity import ADJUSTER_SESSION
from meridian.samples import clean_claim
from seamkit.drill import Clock
from seamkit.errors import DelegationRefused, ThreadBusy
from seamkit.push import WakeQueue
from seamkit.runs import saved_first
from seamkit.store import FileSaver, FileStore
from tests.test_ch12_retries import Meridian
from tests.v11_review import texts_of
from tests.wire import thread

pytestmark = pytest.mark.anyio

SMALL: Any = {**clean_claim(), "amount": 2_000.0}  # Finance pays it without asking
PAID = "PAY-CLM-1001-2000"
TOKEN = str(ADJUSTER_SESSION)


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> Iterator[Clock]:
    """One clock for every owner: Meridian's issuer, the partners, and the ledger."""
    shared = Clock(T0)
    monkeypatch.setattr(seamkit.ledger, "CLOCK", shared)
    yield shared


class Little(TypedDict, total=False):
    log: Annotated[list[str], operator.add]
    raw: bytes
    pair: tuple[int, int]
    nested: dict[str, Any]


def little_graph(saver: Any) -> Any:
    """A question beside a plain step, then a last one that can fail, over the kinds of
    value that JSON has no form for."""

    def ask(state: Little) -> Any:
        said = interrupt({"q": len(state.get("log", []))})
        return {"log": [f"ask:{said}"], "raw": b"\x00\xff"}

    def side(state: Little) -> Any:
        return {"log": ["side"], "nested": {"$bytes": "AAAA", "t": (1, 2)}}

    def last(state: Little) -> Any:
        if "boom" in str(state["log"]):
            raise ValueError("boom")
        return {"log": ["last"], "pair": (1, 2)}

    graph = StateGraph(Little)
    for name, node in (("ask", ask), ("side", side), ("last", last)):
        graph.add_node(name, node)
    graph.add_edge(START, "ask")
    graph.add_edge(START, "side")
    graph.add_edge(["ask", "side"], "last")
    graph.add_edge("last", END)
    return graph.compile(checkpointer=saver)


# D12: a plain session starts nothing ----------------------------------------------------

@pytest.mark.parametrize("how", ["ainvoke", "invoke", "astream", "aupdate_state",
                                 "update_state", "with_config"])
async def test_a_plain_text_session_leaves_no_checkpoint(how: str) -> None:
    """LangGraph writes the first checkpoint before the first node, session and all."""
    saver = InMemorySaver()
    graph = saved_first(little_graph(saver))
    plain: Any = {"configurable": {"thread_id": "p", "session": TOKEN}}
    said: Any = {"log": ["in"]}
    with pytest.raises(DelegationRefused, match="plain text"):
        if how == "with_config":
            await graph.with_config(plain).ainvoke(said, {})
        elif how == "astream":
            async for _ in graph.astream(said, plain):
                pass
        elif how.startswith("a"):
            args = (said, plain) if how == "ainvoke" else (plain, said)
            await getattr(graph, how)(*args)
        else:
            args = (said, plain) if how == "invoke" else (plain, said)
            getattr(graph, how)(*args)
    assert not saver.storage and not saver.writes and not saver.blobs


async def test_claims_own_graph_refuses_one_before_it_saves(clock: Clock) -> None:
    meridian = Meridian(clock)
    graph = await meridian.graph()
    plain: Any = {"configurable": {"thread_id": "p", "session": TOKEN}}
    with pytest.raises(DelegationRefused, match="plain text"):
        await graph.ainvoke(SMALL, plain)
    assert not meridian.saver.storage
    assert (await graph.ainvoke(SMALL, thread("p")))["payment_ref"] == PAID


# D13: a stream read halfway -------------------------------------------------------------

async def test_a_stream_read_halfway_holds_its_thread_for_a_stated_time(
        clock: Clock, monkeypatch: pytest.MonkeyPatch) -> None:
    """A page streams a run and still holds the stream when a push arrives. The push's run
    does not overlap it, and does not wait for ever; closed, the thread is free."""
    monkeypatch.setattr(seamkit.runs, "TURN_WAIT", 0.05)
    meridian = Meridian(clock)
    graph = await meridian.graph()
    second: Any = {**SMALL, "job": "2"}
    stream: Any = graph.astream(SMALL, thread("s"))
    await anext(stream)
    before = await graph.aget_state(thread("s"))
    async with asyncio.timeout(3):
        with pytest.raises(ThreadBusy, match="left unread"):
            await graph.ainvoke(None, thread("s"))
        other = await graph.ainvoke(second, thread("another"))
    assert other["payment_ref"] == PAID  # another thread waits for nobody
    assert (await graph.aget_state(thread("s"))).config == before.config
    await stream.aclose()
    assert (await graph.ainvoke(None, thread("s")))["payment_ref"] == PAID


async def test_a_wake_that_found_the_thread_busy_says_so(
        clock: Clock, monkeypatch: pytest.MonkeyPatch) -> None:
    """The queue goes on to its other threads. The backstop sweep looks at this one."""
    monkeypatch.setattr(seamkit.runs, "TURN_WAIT", 0.05)
    graph = await Meridian(clock).graph()
    queue = WakeQueue(graph, thread)
    await graph.ainvoke(SMALL, thread("done"))
    stream: Any = graph.astream(SMALL, thread("s"))
    await anext(stream)
    queue.ring("s")
    queue.ring("done")
    assert await queue.drain() == {"s": "ThreadBusy", "done": "done"}
    assert queue.running == set()
    await stream.aclose()


async def test_a_run_that_was_given_up_leaves_the_turn_as_it_was(clock: Clock) -> None:
    """The caller of the waiting run goes away. The first run ends, and a third starts."""
    graph = await Meridian(clock).graph()
    stream: Any = graph.astream(SMALL, thread("s"))
    await anext(stream)
    waits = asyncio.create_task(graph.ainvoke(None, thread("s")))
    await asyncio.sleep(0.01)
    waits.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waits
    async for _ in stream:
        pass
    async with asyncio.timeout(3):
        assert (await graph.ainvoke(None, thread("s")))["payment_ref"] == PAID


# The saver on a file, beside LangGraph's own --------------------------------------------

def test_a_file_saver_leaves_a_plain_session_out(tmp_path: Path) -> None:
    """For a graph that nothing else guards. With `unsaved` empty the same search finds
    the token, so it does look where LangGraph puts it."""
    for name, unsaved in (("kept", ()), ("left", ("session",))):
        store = FileStore(tmp_path / f"{name}.db")
        graph = little_graph(FileSaver(store, unsaved=unsaved))
        said: Any
        for said in ({"log": ["in"]}, Command(resume="x")):
            graph.invoke(said, {"configurable": {"thread_id": "a", "session": TOKEN}})
        store.close()
    held = {name: [text for _, text in texts_of(tmp_path / f"{name}.db") if TOKEN in text]
            for name in ("kept", "left")}
    assert held["kept"] and not held["left"]


def without_ids(value: Any) -> str:
    """A value without the ids LangGraph draws at random."""
    return re.sub(r"id='[0-9a-f]+'", "id", str(value))


async def everything(saver: Any) -> list[Any]:
    """Every checkpoint of both threads, with its values and its pending writes."""
    return [(tid, c.checkpoint["channel_values"], c.metadata.get("step"),
             sorted((w[1], without_ids(w[2])) for w in c.pending_writes or []))
            for tid in ("a", "b")
            async for c in saver.alist({"configurable": {"thread_id": tid}})]


async def one_step(saver: Any, step: str, tid: str) -> str:
    """One thing done to a thread, and what came back: an error's name if it failed."""
    graph, config = little_graph(saver), {"configurable": {"thread_id": tid}}
    try:
        if step == "run":
            return without_ids(await graph.ainvoke({"log": ["in"]}, config))
        if step in ("resume", "boom"):
            return without_ids(await graph.ainvoke(Command(resume=step), config))
        if step == "fork":
            past = [s async for s in graph.aget_state_history(config)]
            return without_ids(await graph.ainvoke(None, past[len(past) // 2].config)
                               ) if past else ""
        if step == "edit":
            await graph.aupdate_state(config, {"log": ["edit"]}, as_node="side")
        else:
            await saver.adelete_thread(tid)
    except Exception as exc:  # the same error from both is the same behaviour
        return type(exc).__name__
    return ""


@pytest.mark.parametrize("seed", range(6))
async def test_a_file_saver_behaves_as_langgraphs_own(seed: int, tmp_path: Path) -> None:
    """Runs, resumes, forks, edits and deletes in a random order, and the file is closed
    and read again after each."""
    rng = random.Random(seed)
    steps = [(rng.choice(["run", "resume", "fork", "edit", "delete", "boom"]),
              rng.choice(["a", "b"])) for _ in range(14)]
    memory = InMemorySaver()
    in_memory = [await one_step(memory, *step) for step in steps]
    in_file = []
    for step in steps:
        store = FileStore(tmp_path / "s.db")
        in_file.append(await one_step(FileSaver(store), *step))
        store.close()
    assert in_file == in_memory, steps
    store = FileStore(tmp_path / "s.db")
    assert await everything(FileSaver(store)) == await everything(memory), steps
    store.close()
