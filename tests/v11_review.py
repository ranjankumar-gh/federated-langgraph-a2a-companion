"""Plumbing for the tests that came out of the review of the v1.1 repairs: Finance alone,
called as its guard would call it (`Desk`) or through its guard, by a client written by
hand (`Wired`), what is really in a state file (`rows_of`, `texts_of`), and how a run
and its payment ended (`tried`, `standing`)."""

import base64
import binascii
import json
import sqlite3
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import httpx
from a2a.helpers import get_data_parts, new_data_message
from a2a.server.context import ServerCallContext
from a2a.types import CancelTaskRequest, Role, SendMessageRequest, Task

from meridian.finance_server import FinancePartner
from meridian.identity import (
    MANAGER_SESSION,
    MeridianIssuer,
    Session,
    revocation_sources,
)
from seamkit.approval import encode_approval
from seamkit.delegation import Chain
from seamkit.drill import Clock
from seamkit.errors import SeamError
from seamkit.ledger import question_digest, state_name
from seamkit.server import KeyedHandler
from tests.test_ch12_retries import handler_of
from tests.v11_access import claims_chain, data, message, refusal, rpc
from tests.wire import thread

FA_12 = "finance:fa-12"  # one of Finance's own approvers


def nobody() -> ServerCallContext:
    return ServerCallContext()


async def state_of(finance: FinancePartner, task_id: str) -> str:
    """What Finance's own store says of a task."""
    task = await finance.executor.store.get(task_id, nobody())
    assert task is not None
    return state_name(task.status.state)


def order(amount: float, key: str, context_id: str = "") -> SendMessageRequest:
    sent = new_data_message(
        {"claim_id": "CLM-1001", "amount": amount, "repair_estimate": amount},
        role=Role.ROLE_USER, context_id=context_id or None)
    sent.message_id = key
    sent.metadata.update({"skill": "pay_claim"})
    return SendMessageRequest(message=sent)


class Desk:
    """Finance alone, its handler called as its guard would call it."""

    def __init__(self, clock: Clock, release: str = "2026.14", **kwargs: Any) -> None:
        self.issuer = MeridianIssuer(now=clock)
        self.finance = FinancePartner(release=release, now=clock, revocations=(
            revocation_sources(self.issuer)), **kwargs)

    @property
    def handler(self) -> KeyedHandler:
        return handler_of(self.finance)

    async def ordered(self, amount: float, key: str, context_id: str = "") -> Task:
        back = await self.handler.on_message_send(order(amount, key, context_id),
                                                  nobody())
        assert isinstance(back, Task)
        return back

    async def says(self, task: Task, said: dict[str, Any]) -> Any:
        sent = new_data_message(said, role=Role.ROLE_USER, task_id=task.id,
                                context_id=task.context_id)
        sent.metadata.update({"skill": "pay_claim"})
        return await self.handler.on_message_send(SendMessageRequest(message=sent),
                                                  nobody())

    async def manager_says_yes(self, task: Task) -> None:
        [asked] = get_data_parts(task.status.message.parts)
        signed = self.issuer.approve(MANAGER_SESSION, task.id, asked["claim_id"],
                                     asked["amount"], question_digest(asked))
        await self.says(task, {"approved": True, "approval": encode_approval(signed)})

    async def cancel(self, task: Task) -> str:
        """What the caller of a cancel is told: the state its task ended in."""
        back = await self.handler.on_cancel_task(CancelTaskRequest(id=task.id), nobody())
        assert back is not None
        return state_name(back.status.state)


class Wired:
    """Finance behind its guard, called by a client written by hand, with a chain of
    Claims' for the adjuster and CLM-1001."""

    def __init__(self, clock: Clock, **kwargs: Any) -> None:
        self.issuer = MeridianIssuer(now=clock)
        self.finance = FinancePartner(release="2026.14", now=clock, **kwargs,
                                      revocations=revocation_sources(self.issuer))
        self.chain = self.fresh()

    def fresh(self) -> Chain:
        return claims_chain("finance", "payments", "CLM-1001", self.issuer)

    async def call(self, method: str, params: Mapping[str, Any],
                   chain: Chain | None = None) -> httpx.Response:
        return await rpc(self.finance.app, "claims", chain or self.chain, method, params)

    async def order(self, amount: float, **ids: str) -> dict[str, Any]:
        got = await self.call("SendMessage", message("pay_claim", data(
            claim_id="CLM-1001", amount=amount, repair_estimate=amount), **ids))
        assert not refusal(got), refusal(got)
        task: dict[str, Any] = got.json()["result"]["task"]
        return task

    async def yes(self, task: dict[str, Any]) -> None:
        """Claims' manager approves what the task asks."""
        asked = task["status"]["message"]["parts"][0]["data"]
        asked = {k: float(v) if isinstance(v, int) else v for k, v in asked.items()}
        signed = self.issuer.approve(MANAGER_SESSION, task["id"], "CLM-1001",
                                     asked["amount"], question_digest(asked))
        got = await self.call("SendMessage", message("pay_claim", data(
            approved=True, approval=encode_approval(signed)), taskId=task["id"]))
        assert not refusal(got), refusal(got)

    async def read(self, task: dict[str, Any]) -> str:
        got = await self.call("GetTask", {"id": task["id"]})
        state: str = got.json()["result"]["status"]["state"]
        return state


# What is in a file ----------------------------------------------------------------------

def rows_of(path: Path) -> list[tuple[str, str, str]]:
    """Every (space, key, value) of a state file that no process has open."""
    db = sqlite3.connect(path)
    try:
        return list(db.execute("SELECT space, key, value FROM kept"))
    finally:
        db.close()


def texts_of(path: Path) -> Iterator[tuple[str, str]]:
    """(space, text) for everything in the file, base64 decoded: a checkpoint and a task
    are bytes, so a search of the file as it lies would find nothing in them."""
    for space, key, value in rows_of(path):
        for text in (key, value):
            yield space, text
            for piece in _strings(json.loads(text)):
                yield space, piece
                try:
                    yield space, base64.b64decode(piece, validate=True).decode("latin-1")
                except (binascii.Error, ValueError):
                    pass


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for one in value:
            yield from _strings(one)
    elif isinstance(value, dict):
        for name, one in value.items():
            yield name
            yield from _strings(one)


# How runs and payments ended ------------------------------------------------------------

async def tried(graph: Any, value: Any, tid: str, session: Session | None = None) -> str:
    """How one run ended: an error's name, "asking", or the claim's decision."""
    config = thread(tid)
    if session is not None:
        config["configurable"]["session"] = session
    try:
        out = await graph.ainvoke(value, config)
    except SeamError as exc:
        return type(exc).__name__
    return "asking" if "__interrupt__" in out else str(out.get("decision", ""))


def standing(finance: Any) -> list[str]:
    """Payments Finance made and nobody voided."""
    return [p["payment_ref"] for p in finance.paid if not p["voided"]]
