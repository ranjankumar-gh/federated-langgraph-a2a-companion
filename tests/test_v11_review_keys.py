"""v1.1 after the review: a key promises one task, and a task that ended stays ended,
whatever fails between the two, and whatever a backup brings back."""

import asyncio
import contextlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from a2a.helpers import get_data_parts
from a2a.server.context import ServerCallContext
from a2a.types import Task
from a2a.utils.errors import InvalidParamsError

import seamkit.ledger
from meridian.drill import T0
from meridian.finance_server import ApprovalRefused, FinancePartner
from meridian.samples import clean_claim
from northgate.server import NorthgatePartner
from seamkit.drill import Clock
from seamkit.errors import SeamError
from seamkit.ledger import state_name
from seamkit.store import FileStore
from tests.test_ch12_retries import DAY, Crash, Meridian, payment
from tests.test_v11_money_restart import Deployed
from tests.v11_access import claims_chain, data, message, refusal, rpc
from tests.v11_review import FA_12, Desk, Wired, nobody, state_of
from tests.wire import thread

pytestmark = pytest.mark.anyio

SMALL: Any = {**clean_claim(), "amount": 2_000.0}  # Finance pays it without asking
PAID = "PAY-CLM-1001-2000"


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> Iterator[Clock]:
    """One clock for every owner: Meridian's issuer, the partners, and the ledger."""
    shared = Clock(T0)
    monkeypatch.setattr(seamkit.ledger, "CLOCK", shared)
    yield shared


def rings_nobody() -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200)))


# D6: a key kept for a task that never began ---------------------------------------------

def locked_once(desk: Desk) -> None:
    """The task store fails the first call, which is before the task is opened."""
    store = desk.finance.executor.store
    get, left = store.get, [1]

    async def locked(task_id: str, context: ServerCallContext) -> Any:
        if left[0]:
            left[0] -= 1
            raise OSError("the store is locked")
        return await get(task_id, context)

    store.get = locked  # type: ignore[method-assign]


async def test_a_key_whose_task_never_began_can_be_sent_again(clock: Clock) -> None:
    desk = Desk(clock)
    locked_once(desk)
    with pytest.raises(OSError, match="locked"):
        await desk.ordered(2_000.0, "k")
    [kept] = desk.finance.keys.values()
    assert desk.finance.paid == []
    back = await desk.ordered(2_000.0, "k")
    assert state_name(back.status.state) == "completed" and back.id == kept.task
    assert [p["task_id"] for p in desk.finance.paid] == [kept.task]
    assert list(desk.finance.keys.values()) == [kept]  # the window runs on from then


async def test_two_repeats_of_such_a_key_at_once_open_one_task(clock: Clock) -> None:
    desk = Desk(clock)
    locked_once(desk)
    with pytest.raises(OSError, match="locked"):
        await desk.ordered(2_000.0, "k")
    three = await asyncio.gather(*(desk.ordered(2_000.0, "k") for _ in range(3)))
    assert len({task.id for task in three}) == len(desk.finance.paid) == 1


async def test_a_key_whose_task_was_paid_and_lost_is_still_refused(clock: Clock) -> None:
    """The payments log is what tells the two apart."""
    desk = Desk(clock)
    last_night = desk.finance.backup()
    await desk.ordered(2_000.0, "k")
    desk.finance.restore(last_night)
    with pytest.raises(InvalidParamsError, match="no longer held"):
        await desk.ordered(2_000.0, "k")
    assert len(desk.finance.paid) == 1


async def test_a_push_address_refused_once_does_not_spend_the_key(clock: Clock) -> None:
    """The client fixes the address, and repeats its order under the same key."""
    wired = Wired(clock, push=rings_nobody())
    order = message("pay_claim", data(claim_id="CLM-1001", amount=2_000.0,
                                      repair_estimate=2_000.0), messageId="k")
    wrong = {**order, "configuration": {"taskPushNotificationConfig": {
        "url": "http://claims.example.test:8080/push"}}}
    assert refusal(await wired.call("SendMessage", wrong))
    assert wired.finance.paid == []
    got = await wired.call("SendMessage", order)
    assert not refusal(got) and len(wired.finance.paid) == 1, refusal(got)


async def test_nor_at_northgate_whose_executor_is_not_a_graph(clock: Clock) -> None:
    northgate = NorthgatePartner(release="v7.3", now=clock, push=rings_nobody())
    order = message("estimate_repair", data(claim_id="CLM-1002",
                                            damaged_parts=["bumper"]), messageId="k")
    wrong = {**order, "configuration": {"taskPushNotificationConfig": {
        "url": "http://claims.example.test:8080/push"}}}
    chain = claims_chain()
    assert refusal(await rpc(northgate.app, "claims", chain, "SendMessage", wrong))
    for _ in range(2):
        got = await rpc(northgate.app, "claims", chain, "SendMessage", order)
        assert not refusal(got), refusal(got)
    assert len(northgate.executor.received) == 1


async def test_a_power_cut_between_the_key_and_the_task(clock: Clock,
                                                        tmp_path: Path) -> None:
    """Finance dies after it wrote the key and before it wrote the task."""
    fed = Deployed(clock, tmp_path)
    graph = await fed.start_claims()
    file, store = fed.stores["finance"], fed.finance.executor.store

    async def dies(*_: Any) -> None:
        file.close()
        raise RuntimeError("power cut")

    store.save = dies  # type: ignore[method-assign,assignment]
    with pytest.raises(SeamError):
        await graph.ainvoke(SMALL, thread("t"))
    fed.start_finance()
    assert len(fed.finance.keys) == 1 and fed.finance.paid == []
    out = await graph.ainvoke(None, thread("t"))
    assert out["payment_ref"] == PAID and len(fed.finance.paid) == 1


# D9: a backup from before a task ended --------------------------------------------------

@pytest.mark.parametrize("restarts", [False, True])
async def test_a_restore_does_not_bring_back_a_cancelled_payment(
        clock: Clock, tmp_path: Path, restarts: bool) -> None:
    """Finance's approver was being asked when the backup was made. The caller cancelled
    after it."""
    file = tmp_path / "f.db"
    desk = Desk(clock, store=FileStore(file) if restarts else None)
    task = await desk.ordered(3_000.0, "k")
    await desk.manager_says_yes(task)
    last_night = desk.finance.backup()
    assert await desk.cancel(task) == "canceled"
    if restarts:
        assert desk.finance.store
        desk.finance.store.close()
        desk = Desk(clock, store=FileStore(file))
    desk.finance.restore(last_night)
    assert await state_of(desk.finance, task.id) == "canceled"
    with pytest.raises(ApprovalRefused, match="no question is open"):
        await desk.finance.approve(task.id, FA_12)
    again = await desk.ordered(3_000.0, "k")  # its key still names it
    assert (again.id, desk.finance.paid) == (task.id, [])


async def test_a_restore_does_not_reopen_the_key_of_a_cancelled_payment(
        clock: Clock) -> None:
    """Made and cancelled since the backup: the task is lost, and the key stays spent."""
    desk = Desk(clock)
    last_night = desk.finance.backup()
    await desk.cancel(await desk.ordered(3_000.0, "k"))
    desk.finance.restore(last_night)
    with pytest.raises(InvalidParamsError, match="no longer held"):
        await desk.ordered(3_000.0, "k")


async def test_a_payment_made_since_the_backup_reads_paid_after_it(clock: Clock) -> None:
    desk = Desk(clock)
    task = await desk.ordered(3_000.0, "k")
    await desk.manager_says_yes(task)
    last_night = desk.finance.backup()
    await desk.finance.approve(task.id, FA_12)
    desk.finance.restore(last_night)
    back = await desk.ordered(3_000.0, "k")
    assert state_name(back.status.state) == "completed" and back.id == task.id
    [said] = get_data_parts(back.artifacts[0].parts)
    assert said == {"payment_ref": "PAY-CLM-1001-3000"} and len(desk.finance.paid) == 1


async def test_a_task_still_open_at_the_restore_goes_on(clock: Clock) -> None:
    desk = Desk(clock)
    task = await desk.ordered(3_000.0, "k")
    await desk.manager_says_yes(task)
    desk.finance.restore(desk.finance.backup())
    assert await desk.finance.approve(task.id, FA_12) == "ok"
    assert len(desk.finance.paid) == 1


# The promise and its window -------------------------------------------------------------

async def test_a_resend_counts_the_window_from_the_first_send(clock: Clock) -> None:
    """The first send paid, and Claims died. 23 h 55 on, it sends again while Finance's
    reads are down, and that answer is lost. Then Finance's 24 hours run out."""
    meridian = Meridian(clock)
    graph = await meridian.graph()
    meridian.pay.crash = True
    with pytest.raises(Crash):
        await graph.ainvoke(SMALL, thread("w"))
    clock.advance(DAY - 300)
    graph = await meridian.graph()
    passed, reads_down = meridian.pay.handle_async_request, [True]

    async def handle(request: httpx.Request) -> httpx.Response:
        sends = b'"SendMessage"' in request.content
        if reads_down[0] and not sends:
            raise httpx.ReadTimeout("reads are down", request=request)
        response = await passed(request)
        if reads_down[0]:
            raise httpx.ReadTimeout("the answer was lost", request=request)
        return response

    meridian.pay.handle_async_request = handle  # type: ignore[method-assign]
    with contextlib.suppress(SeamError):
        await graph.ainvoke(None, thread("w"))
    reads_down[0] = False
    clock.advance(400)
    with contextlib.suppress(SeamError):
        await graph.ainvoke(None, thread("w"))
    assert len(meridian.finance.paid) == 1


async def test_a_repeat_by_a_streamed_send_pays_nothing_more(clock: Clock) -> None:
    desk = Desk(clock)
    await desk.ordered(2_000.0, "k")
    with contextlib.suppress(Exception):
        async for _ in desk.handler.on_message_send_stream(payment("k"), nobody()):
            pass
    assert len(desk.finance.paid) == 1


@pytest.mark.parametrize("ids", [
    {"messageId": ""}, {"messageId": "\ud800"}, {"messageId": "k" * 100_000},
    {"messageId": "\u0000"}, {"contextId": "\u0000"}, {"taskId": " "},
    {"taskId": "\u0000"}])
async def test_unusual_ids_pay_once_at_most(clock: Clock, tmp_path: Path,
                                            ids: dict[str, str]) -> None:
    """Whatever Finance makes of one, its file says the same after a restart."""
    wired = Wired(clock, store=FileStore(tmp_path / "f.db"))
    for _ in range(2):
        with contextlib.suppress(Exception):
            await wired.call("SendMessage", message("pay_claim", data(
                claim_id="CLM-1001", amount=2_000.0, repair_estimate=2_000.0), **ids))
    assert len(wired.finance.paid) <= 1 and wired.finance.store
    wired.finance.store.close()
    again = FinancePartner(release="2026.14", now=clock,
                           store=FileStore(tmp_path / "f.db"))
    assert len(again.paid) == len(wired.finance.paid)
