"""Independent review of the v1.1 repairs: money. A test here states what should hold,
so a test that fails is a finding and one that passes is an attack that did not work."""

import asyncio
import contextlib
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from a2a.helpers import get_data_parts, new_data_message
from a2a.server.context import ServerCallContext
from a2a.types import CancelTaskRequest, Role, SendMessageRequest, Task
from langgraph.types import Command

import seamkit.ledger
from meridian.drill import T0
from meridian.finance_server import FinancePartner
from meridian.identity import (
    ADJUSTER,
    MANAGER_SESSION,
    MeridianIssuer,
    revocation_sources,
)
from meridian.samples import clean_claim
from seamkit.approval import encode_approval
from seamkit.drill import Clock
from seamkit.errors import SeamError
from tests.test_ch12_retries import DAY, Crash, Meridian, handler_of, payment
from tests.test_ch13_compensation import Saga
from tests.wire import thread

pytestmark = pytest.mark.anyio

SMALL: Any = {**clean_claim(), "amount": 2_000.0}
PAID = "PAY-CLM-1001-2000"
FA_12 = "finance:fa-12"


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> Iterator[Clock]:
    shared = Clock(T0)
    monkeypatch.setattr(seamkit.ledger, "CLOCK", shared)
    yield shared


def nobody() -> ServerCallContext:
    return ServerCallContext()


async def pays(graph: Any, tid: str, claim: Any = SMALL, session: Any = None) -> str:
    config = thread(tid)
    if session is not None:
        config["configurable"]["session"] = session
    try:
        out = await graph.ainvoke(claim, config)
    except SeamError as exc:
        return f"{type(exc).__name__}: {exc.detail}"
    if "__interrupt__" in out:
        return "asking"
    return str(out.get("payment_ref", ""))


async def state_of(finance: FinancePartner, task_id: str) -> str:
    task = await finance.executor.store.get(task_id, nobody())
    assert task is not None
    return seamkit.ledger.state_name(task.status.state)


def order(amount: float, key: str, context_id: str = "") -> SendMessageRequest:
    message = new_data_message(
        {"claim_id": "CLM-1001", "amount": amount, "repair_estimate": amount},
        role=Role.ROLE_USER, context_id=context_id or None)
    message.message_id = key
    message.metadata.update({"skill": "pay_claim"})
    return SendMessageRequest(message=message)


class Desk:
    """Finance alone, its handler called as its guard would call it."""

    def __init__(self, clock: Clock, release: str = "2026.14", **kwargs: Any) -> None:
        self.issuer = MeridianIssuer(now=clock)
        self.finance = FinancePartner(release=release, now=clock, revocations=(
            revocation_sources(self.issuer)), **kwargs)

    async def ordered(self, amount: float, key: str, context_id: str = "") -> Task:
        back = await handler_of(self.finance).on_message_send(
            order(amount, key, context_id), nobody())
        assert isinstance(back, Task)
        return back

    async def manager_says_yes(self, task: Task) -> Task:
        [asked] = get_data_parts(task.status.message.parts)
        signed = self.issuer.approve(
            MANAGER_SESSION, task.id, asked["claim_id"], asked["amount"],
            seamkit.ledger.question_digest(asked))
        said = new_data_message({"approved": True, "approval": encode_approval(signed)},
                                role=Role.ROLE_USER, task_id=task.id,
                                context_id=task.context_id)
        said.metadata.update({"skill": "pay_claim"})
        back = await handler_of(self.finance).on_message_send(
            SendMessageRequest(message=said), nobody())
        assert isinstance(back, Task)
        return back


# Two tasks in one conversation --------------------------------------------------------

# The end of a wait and a cancel --------------------------------------------------------

# The promise and its window -----------------------------------------------------------

# Ordinary work after something went wrong ----------------------------------------------

# Restores ------------------------------------------------------------------------------

async def test_a_restore_does_not_bring_back_a_cancelled_payment(clock: Clock) -> None:
    desk = Desk(clock)
    one = await desk.ordered(3_000.0, "k1")
    await desk.manager_says_yes(one)
    last_night = desk.finance.backup()
    back = await handler_of(desk.finance).on_cancel_task(
        CancelTaskRequest(id=one.id), nobody())
    assert back and seamkit.ledger.state_name(back.status.state) == "canceled"
    desk.finance.restore(last_night)
    with contextlib.suppress(SeamError):
        await desk.finance.approve(one.id, FA_12)
    assert desk.finance.paid == []


# Keys ----------------------------------------------------------------------------------
