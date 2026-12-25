"""One name for one job, and the caller's own book of what it has ordered.

A key only stops a second payment if the second run sends the same one. A random key
names the attempt, so two runs of one claim send two keys, and get two payments. The key
here is made from the job: whose claim, which order of that work (`job` in the claim's
state, "1" until a person decides on another), and which skill. Every run of the claim
makes the same key, on whatever thread, and so does a run that starts from an old
checkpoint or found nothing saved.

The partner keeps a key only as long as its terms say. So the caller keeps its own book:
each key of a job that commits something at the partner, with the time it was first about
to leave. The key goes into the book before the request goes out. An order that is in the
book already may have been made, whoever finds it: it is asked about, never simply sent.
"""

import uuid
from collections.abc import Callable, Mapping, MutableMapping
from dataclasses import dataclass, field
from typing import Any

from seamkit.retry import onward_key


def job_key(state: Mapping[str, Any], seam: str, skill: str, within: str = "") -> str:
    """The key for one job of the claim in `state`; random if the state names no claim.

    `within` narrows the job to one thread: a job that changes nothing at the partner,
    such as a screening, is made again for each thread of a claim that asks for it.
    """
    claim = state.get("claim_id")
    if not claim:
        return uuid.uuid4().hex
    return onward_key("\n".join([str(claim), str(state.get("job", "1")), within]),
                      f"{seam}/{skill}")


NOT_YET = 0.0


@dataclass
class OrderBook:
    """What this caller has ordered, by key, and when each was first about to leave."""

    # key -> when it was first about to leave; NOT_YET if only its intent was written.
    # A key that is not here at all is another book's, and may have left.
    orders: MutableMapping[str, float] = field(default_factory=dict)
    # key -> the task that did the job, from when its compensation is about to be sent
    undone: MutableMapping[str, str] = field(default_factory=dict)
    # The keys in `undone` whose compensation the partner has answered: it is undone. For
    # any other, a person has to look at the task
    confirmed: MutableMapping[str, bool] = field(default_factory=dict)
    # key -> its sends that nobody refused, if this process made the first of them
    out: dict[str, int] = field(default_factory=dict)

    @classmethod
    def kept(cls, rows: Callable[[str], MutableMapping[Any, Any]]) -> "OrderBook":
        """The book in a file: `rows` is a FileStore's."""
        return cls(rows("orders"), rows("undone"), rows("confirmed"))

    def write(self, key: str) -> None:
        self.orders.setdefault(key, NOT_YET)

    def leaves(self, key: str, now: float) -> None:
        """The request is about to go out: from here on it may have arrived."""
        if not self.has_left(key):
            if key in self.orders:  # else another book's: it may have left before
                self.out[key] = 0
            self.orders[key] = now
        if key in self.out:
            self.out[key] += 1

    def never_left(self, key: str) -> None:
        """One send of this key was refused before anything was done with it. The key is
        free again only if every send of it was: another run may have sent it too, and
        an earlier process may have."""
        if key in self.out:
            self.out[key] -= 1
            if not self.out[key]:
                self.orders[key] = NOT_YET
                del self.out[key]

    def has_left(self, key: str) -> bool:
        """A send of this key is on record here."""
        return self.orders.get(key, NOT_YET) != NOT_YET

    def may_have_left(self, key: str) -> bool:
        return self.orders.get(key) != NOT_YET

    def undo(self, key: str, task_id: str) -> None:
        """A compensation of this job is about to go out: from now on it may be undone."""
        self.undone[key] = task_id

    def was_undone(self, key: str) -> None:
        """The partner says that the compensation did its work."""
        self.confirmed[key] = True

    def stands(self, key: str) -> None:
        """Nothing undid it: the compensation never left, or came to nothing at the
        partner. The job is still done, unless another run's compensation undid it."""
        if key not in self.confirmed:
            self.undone.pop(key, None)

    def first(self, key: str, otherwise: float) -> float:
        """When the first send can have left: the earliest anybody here knows of."""
        return min(self.orders[key], otherwise) if self.has_left(key) else otherwise


__all__ = ["OrderBook", "job_key"]
