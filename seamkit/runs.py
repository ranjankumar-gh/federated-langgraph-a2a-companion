"""How a caller's graph is run, so that what it says about a send outlives a crash.

A step that sends writes its intent in one superstep and sends in the next. LangGraph's
default, `durability="async"`, starts the next superstep while the last one's checkpoint
is still being written, so a crash just after a send can leave a store that has never
heard of it. `saved_first` makes "sync" the graph's own default: no superstep starts
before the one before it is saved. The setting is on the graph, so no call site can
forget it.

Two runs on one thread would each read the same checkpoint and each act on it, so they
take turns: the second starts from what the first one saved. That holds in one process,
which is all a file (seamkit.store) lets in. Two threads of one claim do not wait for
each other; the key of the job and the order book (seamkit.jobs) are what stops them.
"""

import asyncio
import weakref

from collections.abc import AsyncIterator, Iterator
from typing import Any

from langgraph.graph.state import CompiledStateGraph


# (checkpointer, thread) -> its runs' turn. Copies of a graph share it, as they share
# the checkpointer; an entry lasts only as long as a run holds or waits for it.
_turns: weakref.WeakValueDictionary[tuple[int, str], asyncio.Lock] = (
    weakref.WeakValueDictionary())


def _turn(graph: Any, config: Any) -> asyncio.Lock:
    thread = str(((config or {}).get("configurable") or {}).get("thread_id", ""))
    if not thread:
        return asyncio.Lock()  # no thread, nothing shared
    return _turns.setdefault((id(graph.checkpointer), thread), asyncio.Lock())


class SavedFirst(CompiledStateGraph[Any, Any, Any, Any]):
    """A compiled graph whose every step is saved before the next one starts."""

    def stream(self, *args: Any, **kwargs: Any) -> Iterator[Any]:
        return super().stream(*args, **self._saved(kwargs))

    async def astream(self, input: Any, config: Any = None,
                      **kwargs: Any) -> AsyncIterator[Any]:
        async with _turn(self, config):
            async for chunk in super().astream(input, config, **self._saved(kwargs)):
                yield chunk

    @staticmethod
    def _saved(kwargs: dict[str, Any]) -> dict[str, Any]:
        """The caller's own durability if it named one, "sync" if it did not."""
        return kwargs if kwargs.get("durability") else {**kwargs, "durability": "sync"}


def saved_first(graph: CompiledStateGraph[Any, Any, Any, Any]) -> SavedFirst:
    """The same graph, over the same checkpointer, saving each step before the next, one run at a time."""
    kept = {k: v for k, v in graph.__dict__.items() if k != "__orig_class__"}
    return SavedFirst(**kept)  # as Pregel.copy() builds its own copies


__all__ = ["SavedFirst", "saved_first"]
