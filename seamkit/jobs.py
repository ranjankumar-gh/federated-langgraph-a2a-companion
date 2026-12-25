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
from collections.abc import Mapping, MutableMapping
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


@dataclass
class OrderBook:
    """What this caller has ordered, by key, and when each was first about to leave."""

    orders: MutableMapping[str, float] = field(default_factory=dict)
    # Keys this process wrote an intent for and has not sent yet. A restart forgets
    # them, which errs the right way: the entry it finds is then asked about first.
    fresh: set[str] = field(default_factory=set)

    def write(self, key: str) -> None:
        self.fresh.add(key)

    def leaves(self, key: str, now: float) -> None:
        """The request is about to go out: from here on it may have arrived."""
        self.fresh.discard(key)
        self.orders.setdefault(key, now)

    def never_left(self, key: str) -> None:
        """The first send of this key was refused before anything was done with it."""
        self.orders.pop(key, None)
        self.fresh.add(key)

    def may_have_left(self, key: str) -> bool:
        return key in self.orders or key not in self.fresh

    def first(self, key: str, otherwise: float) -> float:
        """When the first send can have left: the earliest anybody here knows of."""
        return min(self.orders.get(key, otherwise), otherwise)


__all__ = ["OrderBook", "job_key"]
