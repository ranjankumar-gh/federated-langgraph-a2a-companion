"""An owner's state in one file, for the records that have to outlive its process.

The in-memory stores are right for a test and wrong for a server: a partner that forgets
its keys at a restart pays a repeat again, and a caller that forgets what it has ordered
orders it twice. `FileStore` keeps every such record in one SQLite file, one table of
rows in named spaces, and each write is on the disk before the call that made it
returns. Three things are served from it:

- `rows` gives a dict that writes itself through: keys, stops, payments, orders;
- `FileTaskStore` is the SDK's in-memory task store, written through (`EndedStays` is
  the same without a file);
- `FileSaver` is LangGraph's in-memory checkpointer, written through.

A file belongs to one process. A second one that opens it is refused at once: two
processes that each trust their own copy of a key index would each honour a key once.
"""

import base64
import json
import sqlite3
import threading
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from pathlib import Path
from typing import Any, TypeVar, cast

from a2a.server.context import ServerCallContext
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import Task
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import ChannelVersions, Checkpoint, CheckpointMetadata
from langgraph.checkpoint.memory import InMemorySaver

from seamkit.ledger import TERMINAL, state_name

K = TypeVar("K")
V = TypeVar("V")


def _plain(value: Any) -> Any:
    """bytes, which JSON has no form for."""
    if isinstance(value, bytes):
        return {"$bytes": base64.b64encode(value).decode()}
    raise TypeError(f"{type(value).__name__} cannot be kept in a store")


def _back(value: Any) -> Any:
    """What `dump` wrote. JSON has no tuples, so every list comes back as one."""
    if isinstance(value, list):
        return tuple(_back(v) for v in value)
    if isinstance(value, dict):
        if set(value) == {"$bytes"}:
            return base64.b64decode(value["$bytes"])
        return {k: _back(v) for k, v in value.items()}
    return value


def dump(value: Any) -> str:
    return json.dumps(value, default=_plain, separators=(",", ":"))


class FileStore:
    """One owner's file. `write` is a transaction: all of it is on the disk, or none."""

    def __init__(self, path: Path) -> None:
        self.path, self.lock = path, threading.Lock()
        self.db = sqlite3.connect(path, isolation_level=None, check_same_thread=False,
                                  timeout=0.0)
        try:
            self.db.execute("PRAGMA locking_mode=EXCLUSIVE")
            self.db.execute("PRAGMA synchronous=FULL")
            self.db.execute("BEGIN EXCLUSIVE")  # refused if another process has it
            self.db.execute("CREATE TABLE IF NOT EXISTS kept (space TEXT, key TEXT, "
                            "value TEXT NOT NULL, PRIMARY KEY (space, key))")
            self.db.execute("COMMIT")
        except sqlite3.Error:
            self.db.close()
            raise

    def read(self, space: str) -> dict[str, str]:
        with self.lock:
            return dict(self.db.execute(
                "SELECT key, value FROM kept WHERE space = ? ORDER BY rowid", (space,)))

    def write(self, space: str, changed: Mapping[str, str | None],
              clear: bool = False) -> None:
        """Keep each value under its key; None deletes. `clear` empties it first."""
        with self.lock:
            self.db.execute("BEGIN")
            try:
                if clear:
                    self.db.execute("DELETE FROM kept WHERE space = ?", (space,))
                for key, value in changed.items():
                    if value is None:
                        self.db.execute("DELETE FROM kept WHERE space = ? AND key = ?",
                                        (space, key))
                    else:
                        self.db.execute(
                            "INSERT INTO kept VALUES (?, ?, ?) ON CONFLICT (space, key) "
                            "DO UPDATE SET value = excluded.value", (space, key, value))
                self.db.execute("COMMIT")
            except BaseException:
                self.db.execute("ROLLBACK")
                raise

    def rows(self, space: str, load: Callable[[Any], Any] = lambda v: v,
             plain: Callable[[Any], Any] = lambda v: v) -> dict[Any, Any]:
        """A dict over one space. `plain` and `load` turn a value into JSON and back."""
        return Rows(self, space, load, plain)

    def close(self) -> None:
        self.db.close()


class Rows(dict[K, V]):
    """A dict whose every change is in the file before the call returns.

    A value changed in place is not noticed: put it back under its key.
    """

    def __init__(self, store: FileStore, space: str, load: Callable[[Any], V],
                 plain: Callable[[V], Any]) -> None:
        super().__init__({_back(json.loads(k)): load(_back(json.loads(v)))
                          for k, v in store.read(space).items()})
        self.store, self.space, self.plain = store, space, plain

    def _keep(self, changed: Mapping[K, V], clear: bool = False) -> None:
        self.store.write(self.space, {dump(k): dump(self.plain(v))
                                      for k, v in changed.items()}, clear)

    def __setitem__(self, key: K, value: V) -> None:
        self._keep({key: value})  # the file first: what is not saved did not happen
        super().__setitem__(key, value)

    def __delitem__(self, key: K) -> None:
        if key not in self:
            raise KeyError(key)
        self.store.write(self.space, {dump(key): None})
        super().__delitem__(key)

    def pop(self, key: K, *default: Any) -> Any:
        if key not in self:
            return super().pop(key, *default)
        value = self[key]
        del self[key]
        return value

    def popitem(self) -> tuple[K, V]:
        key = next(reversed(self))
        return key, self.pop(key)

    def setdefault(self, key: K, default: Any = None) -> V:
        if key not in self:
            self[key] = default
        return self[key]

    def update(self, *args: Any, **kwargs: Any) -> None:
        changed: dict[K, V] = dict(*args, **kwargs)
        self._keep(changed)
        super().update(changed)

    def __ior__(self, other: Any) -> "Rows[K, V]":  # type: ignore[override, misc]
        self.update(other)
        return self

    def clear(self) -> None:
        self._keep({}, clear=True)
        super().clear()


class EndedStays(InMemoryTaskStore):
    """The SDK's in-memory task store, with one rule: a task that has ended stays so.

    The SDK (1.2.2) keeps its own copy of a task while a message on it is answered, and
    writes that copy back. If the task ended meanwhile, from the partner's own inbox, a
    completed payment would read "working" again, or "failed".

    `ended` says how each task ended. A partner that restores its tasks from a backup
    leaves this log alone, as it does its payments.
    """

    def __init__(self, ended: MutableMapping[str, str] | None = None) -> None:
        super().__init__()
        self.ended: MutableMapping[str, str] = {} if ended is None else ended

    def owners(self) -> dict[str, dict[str, Task]]:
        """owner -> its tasks, as the SDK holds them."""
        return self._impl.tasks

    def keep(self, owner: str, task_id: str) -> None:
        """Write one task as it stands now. There is no file here to write it to."""

    async def save(self, task: Task, context: ServerCallContext) -> None:
        held = await self.get(task.id, context)
        if held is None or state_name(held.status.state) not in TERMINAL:
            await super().save(task, context)
            self.log(task)

    def log(self, task: Task) -> None:
        if (state := state_name(task.status.state)) in TERMINAL:
            self.ended[task.id] = state


class FileTaskStore(EndedStays):
    """The task store, every saved task in the file under its owner's name."""

    def __init__(self, store: FileStore, space: str = "tasks",
                 ended: MutableMapping[str, str] | None = None) -> None:
        super().__init__(ended)
        self.file, self.space = store, space
        for key, value in store.read(space).items():
            owner, task_id = json.loads(key)
            task = Task.FromString(_back(json.loads(value)))
            self.owners().setdefault(owner, {})[task_id] = task
            if task_id not in self.ended:  # it ended just before the process did
                self.log(task)

    def keep(self, owner: str, task_id: str) -> None:
        """Write one task as it stands now; one that is gone is deleted."""
        task = self.owners().get(owner, {}).get(task_id)
        self.file.write(self.space, {
            dump([owner, task_id]): dump(task.SerializeToString()) if task else None})

    async def save(self, task: Task, context: ServerCallContext) -> None:
        await super().save(task, context)
        self.keep(self._impl.owner_resolver(context), task.id)

    async def delete(self, task_id: str, context: ServerCallContext) -> None:
        await super().delete(task_id, context)
        self.keep(self._impl.owner_resolver(context), task_id)

    def rewrite(self) -> None:
        """Write everything again, after the tasks were replaced (a restore)."""
        self.file.write(self.space, {
            dump([owner, task_id]): dump(task.SerializeToString())
            for owner, tasks in self.owners().items()
            for task_id, task in tasks.items()}, clear=True)


class FileSaver(InMemorySaver):
    """LangGraph's in-memory checkpointer, each checkpoint and write in the file.

    LangGraph copies a run's plain config values into the checkpoint's metadata. The
    ones named in `unsaved` are left out: a session is a credential, and a file is no
    place for one.
    """

    def __init__(self, store: FileStore, space: str = "checkpoints",
                 unsaved: tuple[str, ...] = ("session",)) -> None:
        super().__init__()
        self.file, self.space, self.unsaved = store, space, unsaved
        for key, value in store.read(space).items():
            kind, *where = _back(json.loads(key))
            kept = _back(json.loads(value))
            if kind == "checkpoint":
                self.storage[where[0]][where[1]][where[2]] = kept
            elif kind == "blob":
                self.blobs[(where[0], where[1], where[2], where[3])] = kept
            else:
                self.writes[(where[0], where[1], where[2])][(where[3], where[4])] = kept

    def put(self, config: RunnableConfig, checkpoint: Checkpoint,
            metadata: CheckpointMetadata, new_versions: ChannelVersions) -> RunnableConfig:
        config = {**config, "configurable": {
            k: v for k, v in config["configurable"].items() if k not in self.unsaved}}
        metadata = cast(CheckpointMetadata, {
            k: v for k, v in metadata.items() if k not in self.unsaved})
        saved = super().put(config, checkpoint, metadata, new_versions)
        thread, ns = (saved["configurable"][k] for k in ("thread_id", "checkpoint_ns"))
        self.file.write(self.space, {
            dump(["checkpoint", thread, ns, checkpoint["id"]]):
                dump(self.storage[thread][ns][checkpoint["id"]]),
            **{dump(["blob", thread, ns, k, v]): dump(self.blobs[(thread, ns, k, v)])
               for k, v in new_versions.items()}})
        return saved

    def put_writes(self, config: RunnableConfig, writes: Sequence[tuple[str, Any]],
                   task_id: str, task_path: str = "") -> None:
        super().put_writes(config, writes, task_id, task_path)
        where = config["configurable"]
        outer = (where["thread_id"], where.get("checkpoint_ns", ""),
                 where["checkpoint_id"])
        self.file.write(self.space, {
            dump(["write", *outer, *inner]): dump(kept)
            for inner, kept in self.writes[outer].items() if inner[0] == task_id})

    def delete_thread(self, thread_id: str) -> None:
        super().delete_thread(thread_id)
        self.rewrite()

    def rewrite(self) -> None:
        """Write everything again, after the state was replaced (a restore)."""
        kept: dict[str, str | None] = {}
        for thread, spaces in self.storage.items():
            for ns, checkpoints in spaces.items():
                for cid, one in checkpoints.items():
                    kept[dump(["checkpoint", thread, ns, cid])] = dump(one)
        for blob, value in self.blobs.items():
            kept[dump(["blob", *blob])] = dump(value)
        for outer, writes in self.writes.items():
            for inner, write in writes.items():
                kept[dump(["write", *outer, *inner])] = dump(write)
        self.file.write(self.space, kept, clear=True)


__all__ = ["EndedStays", "FileSaver", "FileStore", "FileTaskStore", "Rows"]
