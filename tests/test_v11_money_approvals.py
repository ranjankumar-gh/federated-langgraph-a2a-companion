"""v1.1, the approval repairs: a signed no is a no, Finance checks its own people, a
refused answer leaves the question open, a called-off payment cannot be approved, and a
suspended manager's yes no longer counts. Every test counts the payments Finance made."""

import asyncio
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import pytest
from a2a.helpers import get_data_parts, new_data_message
from a2a.server.context import ServerCallContext
from a2a.types import CancelTaskRequest, Role, SendMessageRequest, Task
from langgraph.types import Command

import seamkit.ledger
from meridian.drill import T0
from meridian.finance_server import ApprovalRefused
from meridian.identity import (
    ISSUER,
    KEYS,
    LEAD_SESSION,
    MANAGER,
    MANAGER_SESSION,
    MERIDIAN,
    ROLES,
)
from meridian.inprocess import ClaimGraph
from meridian.samples import clean_claim
from seamkit.approval import decode_approval, encode_approval, refuse_approval
from seamkit.drill import Clock
from seamkit.errors import PartnerFailed, TaskUnfinished, WaitExpired
from seamkit.resume import wake
from seamkit.server import KeyedHandler
from tests.test_ch10_resume import DAY, TwoParty, asked_of, context
from tests.wire import thread

pytestmark = pytest.mark.anyio

FA_12 = "finance:fa-12"


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> Iterator[Clock]:
    """One clock for every owner: Meridian's issuer, Finance, and Claims' ledger."""
    shared = Clock(T0)
    monkeypatch.setattr(seamkit.ledger, "CLOCK", shared)
    yield shared


async def asked_on(meridian: TwoParty, tid: str) -> tuple[ClaimGraph, dict[str, Any]]:
    """The claim runs up to Finance's question for Claims' manager."""
    graph = await meridian.graph()
    return graph, asked_of(await graph.ainvoke(clean_claim(), thread(tid)))


def answered(meridian: TwoParty, asked: dict[str, Any], *, yes: bool,
             session: str = MANAGER_SESSION) -> dict[str, Any]:
    """What the approver's screen sends: her decision, signed by Meridian's issuer."""
    signed = meridian.issuer.approve(session, str(asked["task_id"]),
                                     str(asked["claim_id"]), float(asked["amount"]),
                                     str(asked["asked"]), approved=yes)
    return {"approved": yes, "approval": encode_approval(signed)}


async def state_at_finance(meridian: TwoParty, task_id: str) -> str:
    task = await meridian.finance.executor.store.get(task_id, context())
    assert task is not None
    return seamkit.ledger.state_name(task.status.state)


# B1: the yes is inside the signed statement ------------------------------------------

async def test_a_signed_no_closes_the_question_and_pays_nothing(clock: Clock) -> None:
    meridian = TwoParty(clock)
    graph, asked = await asked_on(meridian, "no")
    with pytest.raises(PartnerFailed):
        await graph.ainvoke(Command(resume=answered(meridian, asked, yes=False)),
                            thread("no"))
    assert await state_at_finance(meridian, str(asked["task_id"])) == "failed"
    assert meridian.finance.executor.waiting == {}  # Finance's approver: never asked
    assert meridian.finance.paid == []


async def test_a_signed_yes_beside_a_no_is_not_a_yes(clock: Clock) -> None:
    """The screen says no and the credential says yes: unclear, so it is refused."""
    meridian = TwoParty(clock)
    graph, asked = await asked_on(meridian, "mixed")
    answer = {**answered(meridian, asked, yes=True), "approved": False}
    try:
        await graph.ainvoke(Command(resume=answer), thread("mixed"))
    except PartnerFailed:
        pass
    assert meridian.finance.executor.waiting == {}
    assert meridian.finance.paid == []


def test_the_decision_is_under_the_signature(clock: Clock) -> None:
    """A signed no with its decision rewritten, or left out, no longer verifies."""
    meridian = TwoParty(clock)
    asked = {"task_id": "t", "claim_id": "CLM-1001", "amount": 3_000.0, "asked": "q"}
    signed = decode_approval(answered(meridian, asked, yes=False)["approval"])
    assert signed is not None and signed.decision == "no"

    def why(approval: Any) -> str:
        return refuse_approval({"approval": encode_approval(approval)},
                               {ISSUER: MERIDIAN.keys[ISSUER]}, signed.role, "t",
                               "CLM-1001", 3_000.0, "q")

    assert KEYS[ISSUER].public_key() == MERIDIAN.keys[ISSUER]
    assert "said no" in why(signed)
    assert "signature" in why(replace(signed, decision="yes"))


# B2: Finance checks its own people, and a refused answer leaves the question open -----

async def at_finance(meridian: TwoParty, tid: str) -> tuple[ClaimGraph, str]:
    """Claims' manager has said yes; Finance's own approver is next."""
    graph, asked = await asked_on(meridian, tid)
    with pytest.raises(TaskUnfinished):
        await graph.ainvoke(Command(resume=answered(meridian, asked, yes=True)),
                            thread(tid))
    return graph, str(asked["task_id"])


@pytest.mark.parametrize("who", ["anybody at all", "", "lead:tl-031", MANAGER,
                                 "MGR-204 at Finance", "Finance:FA-12"])
async def test_only_a_named_finance_approver_answers_at_finance(
        clock: Clock, who: str) -> None:
    meridian = TwoParty(clock)
    _, task_id = await at_finance(meridian, "names")
    with pytest.raises(ApprovalRefused):
        await meridian.finance.approve(task_id, who)
    assert meridian.finance.paid == []
    assert await state_at_finance(meridian, task_id) == "working"  # still asked
    await meridian.finance.approve(task_id, FA_12)  # the right person answers it
    assert [p["approvers"] for p in meridian.finance.paid] == [[MANAGER, FA_12]]


async def test_one_person_on_both_lists_is_still_one_person(clock: Clock) -> None:
    meridian = TwoParty(clock)
    meridian.finance.approvers[MANAGER] = "finance/payments_approver"
    _, task_id = await at_finance(meridian, "both")
    with pytest.raises(ApprovalRefused, match="already approved"):
        await meridian.finance.approve(task_id, MANAGER)
    assert meridian.finance.paid == []


async def test_finances_approver_can_say_no(clock: Clock) -> None:
    meridian = TwoParty(clock)
    graph, task_id = await at_finance(meridian, "finno")
    await meridian.finance.approve(task_id, FA_12, approved=False)
    assert await state_at_finance(meridian, task_id) == "failed"
    with pytest.raises(ApprovalRefused):  # the question is closed
        await meridian.finance.approve(task_id, "finance:fa-31")
    assert await wake(graph, thread("finno"), set()) == PartnerFailed.__name__
    assert meridian.finance.paid == []


async def test_a_refused_answer_leaves_the_question_for_the_right_person(
        clock: Clock) -> None:
    meridian = TwoParty(clock)
    graph, asked = await asked_on(meridian, "again")
    for n, wrong in enumerate(({"approved": True},  # nobody's name on it
                               answered(meridian, asked, yes=True,
                                        session=LEAD_SESSION)), start=1):
        out = await graph.ainvoke(Command(resume=wrong), thread("again"))
        asked = asked_of(out)  # asked again, with the reason beside the question
        assert asked["to"] == "claims/claims_manager" and asked["again"] == n
        assert asked["refused"]
    assert meridian.finance.paid == []
    with pytest.raises(TaskUnfinished):
        await graph.ainvoke(Command(resume=answered(meridian, asked, yes=True)),
                            thread("again"))
    await meridian.finance.approve(str(asked["task_id"]), FA_12)
    assert await wake(graph, thread("again"), set()) == "done"
    assert [p["approvers"] for p in meridian.finance.paid] == [[MANAGER, FA_12]]


async def test_the_managers_yes_twice_at_once_is_one_answer(clock: Clock) -> None:
    """The second yes lands on Finance's own question: it answers nothing there."""
    meridian = TwoParty(clock)
    graph, asked = await asked_on(meridian, "twice")
    yes: Command[Any] = Command(resume=answered(meridian, asked, yes=True))
    await asyncio.gather(graph.ainvoke(yes, thread("twice")),
                         graph.ainvoke(yes, thread("twice")), return_exceptions=True)
    task_id = str(asked["task_id"])
    assert await state_at_finance(meridian, task_id) == "working"
    await meridian.finance.approve(task_id, FA_12)
    assert await wake(graph, thread("twice"), set()) == "done"
    assert [p["approvers"] for p in meridian.finance.paid] == [[MANAGER, FA_12]]


async def test_no_message_answers_finances_own_question(clock: Clock) -> None:
    """The guard is bypassed here on purpose: the executor itself takes no answer to a
    question for Finance's people from a message, whoever sends it."""
    meridian = TwoParty(clock)
    _, task_id = await at_finance(meridian, "outside")
    task = await meridian.finance.executor.store.get(task_id, context())
    assert task is not None
    said = new_data_message({"approver": FA_12}, role=Role.ROLE_USER, task_id=task_id,
                            context_id=task.context_id)
    said.metadata.update({"skill": "pay_claim"})
    back = await handler_of(meridian).on_message_send(
        SendMessageRequest(message=said), context())
    assert isinstance(back, Task)
    assert seamkit.ledger.state_name(back.status.state) == "working"
    assert meridian.finance.paid == []
    await meridian.finance.approve(task_id, "finance:fa-31")
    assert [p["approvers"] for p in meridian.finance.paid] == [
        [MANAGER, "finance:fa-31"]]


# B3: calling a payment off closes its question ----------------------------------------

def handler_of(meridian: TwoParty) -> KeyedHandler:
    """Finance's request handler behind its guard, whose own checks are not at issue."""
    handler: KeyedHandler = (
        meridian.finance.guard.app.state.handler)  # type: ignore[attr-defined]
    return handler


async def call_off(meridian: TwoParty, task_id: str) -> str:
    back = await handler_of(meridian).on_cancel_task(CancelTaskRequest(id=task_id),
                                                     context())
    assert back is not None
    return seamkit.ledger.state_name(back.status.state)


@pytest.mark.parametrize("shipped", ["", "2026.12.1"])
async def test_a_yes_after_the_cancel_pays_nothing(clock: Clock, shipped: str) -> None:
    """A new release's handler never opened the task, so the SDK cancels it in the store
    and the executor hears nothing: the question has to close there too."""
    meridian = TwoParty(clock)
    graph, task_id = await at_finance(meridian, "off")
    if shipped:
        meridian.finance.ship(shipped)
    assert await call_off(meridian, task_id) == "canceled"
    with pytest.raises(ApprovalRefused):
        await meridian.finance.approve(task_id, FA_12)
    assert await state_at_finance(meridian, task_id) == "canceled"
    assert meridian.finance.paid == []
    assert await wake(graph, thread("off"), set()) == PartnerFailed.__name__


async def test_a_yes_after_claims_stopped_waiting_pays_nothing(clock: Clock) -> None:
    meridian = TwoParty(clock)
    graph, task_id = await at_finance(meridian, "late")
    clock.advance(4 * DAY)  # past Claims' 72 hours
    assert await wake(graph, thread("late"), set()) == WaitExpired.__name__
    with pytest.raises(ApprovalRefused):
        await meridian.finance.approve(task_id, FA_12)
    assert await wake(graph, thread("late"), set()) == PartnerFailed.__name__
    assert await state_at_finance(meridian, task_id) == "canceled"
    assert meridian.finance.paid == []


async def test_a_held_yes_dies_with_its_task(clock: Clock) -> None:
    """The yes came on an expired chain and was kept; the cancel throws it away."""
    meridian = TwoParty(clock)
    graph, task_id = await at_finance(meridian, "held")
    clock.advance(2 * DAY)
    assert await meridian.finance.approve(task_id, FA_12) == "expired"
    await call_off(meridian, task_id)
    assert meridian.finance.executor.held == {}
    await wake(graph, thread("held"), set())
    assert meridian.finance.paid == []


@pytest.mark.parametrize("first", ["yes", "cancel"])
async def test_a_yes_and_a_cancel_at_once_agree_on_what_happened(
        clock: Clock, first: str) -> None:
    """Every write to Finance's store is slow: whoever wins, the state tells the truth."""
    meridian = TwoParty(clock)
    _, task_id = await at_finance(meridian, "race")
    store = meridian.finance.executor.store
    save = store.save

    async def slow(task: Task, context: ServerCallContext) -> None:
        await asyncio.sleep(0.02)
        await save(task, context)

    store.save = slow  # type: ignore[method-assign]
    both = [meridian.finance.approve(task_id, FA_12), call_off(meridian, task_id)]
    said = await asyncio.gather(*(both if first == "yes" else both[::-1]),
                                return_exceptions=True)
    state, paid = await state_at_finance(meridian, task_id), len(meridian.finance.paid)
    assert (state, paid) in {("completed", 1), ("canceled", 0)}
    assert ("canceled" in said) == (paid == 0)  # nobody was told of a cancel that failed


async def test_a_new_order_in_the_same_context_is_not_an_answer(clock: Clock) -> None:
    """Finance was paused on the old task's question; the new task gets its own."""
    meridian = TwoParty(clock)
    _, asked = await asked_on(meridian, "anew")
    old = await meridian.finance.executor.store.get(str(asked["task_id"]), context())
    assert old is not None
    await call_off(meridian, old.id)
    order = new_data_message({"claim_id": "CLM-1001", "amount": 3_000.0,
                              "repair_estimate": 3_000.0}, role=Role.ROLE_USER,
                             context_id=old.context_id)
    order.metadata.update({"skill": "pay_claim"})
    back = await handler_of(meridian).on_message_send(
        SendMessageRequest(message=order), context())
    assert isinstance(back, Task) and back.id != old.id
    assert seamkit.ledger.state_name(back.status.state) == "input-required"
    [question] = get_data_parts(back.status.message.parts)
    assert "refused" not in question  # asked for the first time, not asked again
    assert meridian.finance.paid == []


# B4: a manager who is suspended has not approved --------------------------------------

@pytest.fixture
def next_manager(monkeypatch: pytest.MonkeyPatch) -> tuple[str, str]:
    """Whoever takes over from the manager: her session, and her name."""
    monkeypatch.setitem(ROLES, "manager:mgr-205", "claims/claims_manager")
    return "session-mgr-205", "manager:mgr-205"


@pytest.mark.parametrize("wait", [6.0, 120.0])  # the list is pulled anew after 5 s
async def test_a_yes_from_a_manager_suspended_before_it_is_used(
        clock: Clock, wait: float) -> None:
    meridian = TwoParty(clock)
    graph, asked = await asked_on(meridian, "gone")
    answer = answered(meridian, asked, yes=True)  # signed on Monday
    meridian.issuer.revoke(MANAGER, clock())  # suspended on Tuesday
    clock.advance(wait)
    out = await graph.ainvoke(Command(resume=answer), thread("gone"))
    assert MANAGER in asked_of(out)["refused"]
    assert meridian.finance.executor.waiting == {} and meridian.finance.paid == []


async def test_a_manager_suspended_while_finance_waits_is_asked_for_again(
        clock: Clock, next_manager: tuple[str, str]) -> None:
    meridian = TwoParty(clock)
    session, name = next_manager
    meridian.issuer.sessions[session] = (name, frozenset())
    graph, task_id = await at_finance(meridian, "mid")
    clock.advance(60)
    meridian.issuer.revoke(MANAGER, clock())
    clock.advance(120)
    with pytest.raises(ApprovalRefused, match=MANAGER):
        await meridian.finance.approve(task_id, FA_12)
    assert meridian.finance.paid == []
    assert await wake(graph, thread("mid"), set()) == "asking"
    head = await graph.aget_state(thread("mid"))
    again = head.interrupts[0].value  # the question is back with Claims' managers
    with pytest.raises(TaskUnfinished):
        await graph.ainvoke(Command(resume=answered(meridian, again, yes=True,
                                                    session=session)), thread("mid"))
    assert meridian.finance.paid == []  # and Finance's own approver is asked again too
    await meridian.finance.approve(task_id, FA_12)
    assert [p["approvers"] for p in meridian.finance.paid] == [[name, FA_12]]


async def test_an_approval_that_cannot_be_checked_is_not_used(clock: Clock) -> None:
    """No list, a stale one, or no date on the approval: unclear, so refused."""
    meridian = TwoParty(clock)
    finance = meridian.finance
    signed = meridian.issuer.approve(MANAGER_SESSION, "t", "CLM-1001", 3_000.0, "q")
    assert signed.at == clock()
    assert finance.withdrawn(signed) == ""
    assert "no date" in finance.withdrawn(replace(signed, at=0.0))
    meridian.issuer.serving = False
    clock.advance(DAY)
    assert "stale" in finance.withdrawn(signed)
    finance.sources = {}
    assert "no revocation list" in finance.withdrawn(signed)
