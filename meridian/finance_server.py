"""Finance's payments over A2A: a one-node LangGraph graph behind GraphExecutor.

Finance publishes its seam terms on its card (Chapter 4). Since Chapter 8, release
2026.11's terms accept an optional remittance memo, which Finance prints on the payment.
Claims cannot see who or what reads it next at Finance.

Release 2026.12 (Chapter 10) adds two-party approval: a payment over 2,500 needs one
approver at Claims and one at Finance, two different people. The graph asks each with
`ask`, which names who must answer; the executor keeps Finance's own question inside,
and Finance's inbox answers it. `addressed=False` deploys 2026.12 as it first shipped,
with two bare interrupt() calls behind Chapter 3's executor: the opening incident.

Each owner vouches for its own person. Meridian's signature names the approver at Claims;
Finance looks its own approver up in its own list (`FINANCE_APPROVERS`). An answer that
proves nothing is refused, and the question stays open for the right person. A no is an
answer: it closes the question, and nothing is paid. An approval is dated, and Finance
looks at Meridian's list again when it uses one: a manager suspended while Finance's own
approver was being asked no longer speaks for Claims, so whoever took over is asked.

Release 2026.14 (Chapter 12) states a key window on pay_claim: for 24 hours, a send that
repeats a key gets the task the first send opened. The key index is kept across releases
with the task store, and a restore from backup takes both back; the `paid` log, which
stands for money that left Finance's bank, never goes back.

Release 2026.15 (Chapter 13) declares `void_payment` as the compensating skill of
pay_claim. A completed payment waits for Finance's payment run, which sends only
payments that have waited out the 12-hour void window; until the run sends it,
void_payment voids it. After that the money has left, and the answer is a refusal: what
remains is a recovery from the payee, which is for people. `void_payment` has no graph
behind it, so the executor answers it directly.
"""

import copy
import logging
import time
import uuid
from collections.abc import Callable, Collection, Mapping
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, TypedDict, cast

import httpx

from a2a.server.context import ServerCallContext
from a2a.helpers import new_data_part, new_task_from_user_message
from a2a.server.agent_execution import RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import (
    AgentCard,
    Artifact,
    Message,
    Role,
    Task,
    TaskState,
    TaskStatus,
)
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from starlette.types import ASGIApp

from meridian.agents import pay
from meridian.identity import (
    ISSUER,
    KEYS,
    MERIDIAN,
    MERIDIAN_TRUSTS,
    ROOT_LIFETIME,
    revocation_sources,
)
from seamkit.approval import SAID_NO, Approval, decode_approval, refuse_approval
from seamkit.cards import card_digest
from seamkit.contract import Field, SeamTerms, SkillTerms, publish
from seamkit.delegation import Guard, Verified, chain_id, data_of
from seamkit.errors import DelegationRefused, QuestionClosed, SeamError
from seamkit.ledger import TERMINAL, question_digest, state_name
from seamkit.revocation import RevocationSource, checker, still_holds
from seamkit.store import EndedStays, FileSaver, FileStore, FileTaskStore
from seamkit.server import (
    Countersigner,
    GraphExecutor,
    Kept,
    Keys,
    Waiting,
    a2a_app,
    agent_card,
    ask,
    push_sender,
    skill_of,
)

logger = logging.getLogger("meridian.finance")

FINANCE_URL = "http://finance.meridian.test/"

FINANCE_TERMS = SeamTerms(
    "2026.10", date(2026, 10, 1),
    {"pay_claim": SkillTerms(
        inputs=(Field("claim_id", "string"), Field("amount", "number"),
                Field("repair_estimate", "number", unit="claim currency")),
        outputs=(Field("payment_ref", "string"),), p95_seconds=3.0)},
    auth=("mtls", "delegation"), skew_seconds=30,
    accepts=frozenset({"claim", "estimate"}))
# Chapter 8: one optional input, the memo Finance prints on the remittance.
FINANCE_TERMS_2026_11 = replace(
    FINANCE_TERMS, revision="2026.11", effective=date(2026, 10, 19),
    skills={"pay_claim": replace(FINANCE_TERMS.skills["pay_claim"], inputs=(
        *FINANCE_TERMS.skills["pay_claim"].inputs,
        Field("payment_memo", "string", required=False)))})
# Chapter 10: two-party approval over 2,500. A task may wait 48 hours on Finance's
# approver; after that Finance reassigns it to an alternate approver.
FINANCE_TERMS_2026_12 = replace(
    FINANCE_TERMS_2026_11, revision="2026.12", effective=date(2026, 12, 7),
    skills={"pay_claim": replace(FINANCE_TERMS_2026_11.skills["pay_claim"],
                                 asks=("approval",), wait_seconds=48 * 3600)})
# Two later releases, shipped while a task waits: the first changes nothing about
# pay_claim; the second shortens the wait horizon, a change to the skill's terms.
FINANCE_TERMS_2026_12_1 = replace(FINANCE_TERMS_2026_12, revision="2026.12.1")
FINANCE_TERMS_2026_13 = replace(
    FINANCE_TERMS_2026_12, revision="2026.13", effective=date(2026, 12, 14),
    skills={"pay_claim": replace(FINANCE_TERMS_2026_12.skills["pay_claim"],
                                 wait_seconds=24 * 3600)})
# Chapter 12: a repeat of a key inside 24 hours gets the task the first send opened.
FINANCE_TERMS_2026_14 = replace(
    FINANCE_TERMS_2026_13, revision="2026.14", effective=date(2027, 1, 11),
    skills={"pay_claim": replace(FINANCE_TERMS_2026_13.skills["pay_claim"],
                                 key_seconds=24 * 3600)})
# Chapter 13: a payment can be voided until the payment run sends it, 12 hours on.
VOID_PAYMENT = SkillTerms(
    inputs=(Field("claim_id", "string"), Field("task", "string")),
    outputs=(Field("outcome", "string"), Field("owed", "number", unit="claim currency"),
             Field("residue", "string")),
    p95_seconds=2.0, key_seconds=24 * 3600)
FINANCE_TERMS_2026_15 = replace(
    FINANCE_TERMS_2026_14, revision="2026.15", effective=date(2027, 2, 1),
    skills={"pay_claim": replace(FINANCE_TERMS_2026_14.skills["pay_claim"],
                                 compensated_by="void_payment",
                                 compensate_seconds=12 * 3600),
            "void_payment": VOID_PAYMENT})
TERMS = {"2026.10": FINANCE_TERMS, "2026.11": FINANCE_TERMS_2026_11,
         "2026.12": FINANCE_TERMS_2026_12, "2026.12.1": FINANCE_TERMS_2026_12_1,
         "2026.13": FINANCE_TERMS_2026_13, "2026.14": FINANCE_TERMS_2026_14,
         "2026.15": FINANCE_TERMS_2026_15}
TWO_PARTY = frozenset({"2026.12", "2026.12.1", "2026.13", "2026.14", "2026.15"})
TWO_PARTY_OVER = 2_500.0

# Where Finance may ring about a payment (v1.1): Claims' receiver, and nowhere else.
PUSH_ADDRESSES = {"meridian": ("http://claims.example.test/push",)}

# Who may answer at Finance, by the name Finance's own directory gives them.
FINANCE_APPROVERS: Mapping[str, str] = {
    "finance:fa-12": "finance/payments_approver",
    "finance:fa-31": "finance/alternate_approver"}


@dataclass(frozen=True)
class Backup:
    tasks: dict[str, Any]
    keys: dict[Any, Any]
    checkpoints: Any
    waiting: dict[str, Waiting]


class ApprovalRefused(SeamError):
    """An answer to Finance's approval question is not an approval Finance can use: it
    does not verify, it came from the wrong person, or it was a no."""


class PaymentState(TypedDict, total=False):
    claim: dict[str, Any]
    payment_ref: str
    approvers: list[str]  # Chapter 10: who approved, as each owner's identity says
    task_id: str  # Chapter 13: the task that made the payment, which a void names
    approval: str  # the Claims approval as it arrived: checked again when it is used
    refused: str  # why the last answer was refused; "" once one was accepted
    again: int  # how often a question on this task was asked again


def make_payment(state: PaymentState, config: RunnableConfig) -> PaymentState:
    return {"payment_ref": pay(state["claim"]),
            "task_id": str(config["configurable"].get("task_id", ""))}


class PaymentsExecutor(GraphExecutor):
    """pay_claim runs the payment graph; void_payment, a plain skill, is answered here
    with no graph behind it."""

    def __init__(self, *args: Any,
                 voids: Callable[[Mapping[str, Any]], dict[str, Any] | str],
                 made: Callable[[str], dict[str, Any] | None],
                 called_off: Callable[[str], bool],
                 lost: Callable[[str], bool],
                 **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.voids = voids
        self.made = made  # task -> the answer its payment gives, or None: none was made
        self.called_off = called_off  # and nothing may be paid on it any more
        self.lost = lost  # it was saved as ended once: a restore took it, not a failed save

    async def execute(self, context: RequestContext, queue: EventQueue) -> None:
        message = context.message
        if not (message and skill_of(message) == "void_payment"):
            await super().execute(context, queue)
            return
        assert context.task_id and context.context_id
        await queue.enqueue_event(new_task_from_user_message(message))
        updater = TaskUpdater(queue, context.task_id, context.context_id)
        answer = self.voids(data_of(message))
        if isinstance(answer, str):  # refused: the reason is the answer
            await updater.reject(updater.new_agent_message(
                [new_data_part({"why": answer})]))
            return
        await updater.add_artifact([new_data_part(answer)], name="void_payment")
        await updater.complete()

    async def _settle(self, updater: TaskUpdater, out: dict[str, Any] | SeamError,
                      config: RunnableConfig) -> None:
        """An error after the payment left does not make it a payment that failed: the
        task says what the payments log says."""
        try:
            await super()._settle(updater, out, config)
        except Exception:
            answer = self.made(updater.task_id)
            if answer is None:  # nothing left the bank: the error is the outcome
                raise
            logger.exception("task %s failed after its payment", updater.task_id)
            await updater.add_artifact([new_data_part(answer)], name=self.name)
            await updater.complete()

    async def rebuilt(self, task_id: str, message: Message,
                      call: ServerCallContext) -> Task | None:
        """A payment left and its task could not be saved: the payments log answers."""
        async with self.turn(task_id):
            if task := await self.store.get(task_id, call):  # another repeat was first
                return task
            answer = self.made(task_id)
            if answer is None or self.lost(task_id):
                return None
            asked = Message()
            asked.CopyFrom(message)
            asked.task_id = task_id
            asked.context_id = asked.context_id or str(uuid.uuid4())
            task = new_task_from_user_message(asked)
            task.artifacts.append(Artifact(artifact_id=str(uuid.uuid4()), name=self.name,
                                           parts=[new_data_part(answer)]))
            task.status.state = TaskState.TASK_STATE_COMPLETED
            await self.store.save(task, call)
            return task

    def done(self, task_id: str) -> bool:
        return (super().done(task_id) or self.made(task_id) is not None
                or self.called_off(task_id))


def finance_card(release: str) -> AgentCard:
    """Finance's card for one release, as Finance's pipeline builds and publishes it."""
    skills = {"pay_claim": "Pay a claim against its estimate"}
    if "void_payment" in TERMS[release].skills:  # Chapter 13
        skills["void_payment"] = "Void a payment before the payment run sends it"
    return agent_card("Finance payments", FINANCE_URL, release, skills,
                      extensions=[publish(TERMS[release])], push=True)


# Finance's pipeline publishes each release's card digest with the release.
PUBLISHED_DIGESTS = frozenset(card_digest(finance_card(r)) for r in TERMS)


def _waiting_row(waiting: Waiting) -> dict[str, Any]:
    """A waiting task without its chain: a chain is a credential, and this is a file."""
    config = {k: v for k, v in waiting.config["configurable"].items()
              if k != "delegation"}
    return {**asdict(replace(waiting, config={})), "config": {
        "configurable": {**config, "chain_lost": True},
        "metadata": waiting.config.get("metadata", {})}}


@dataclass
class FinancePartner:
    release: str = "2026.11"
    checkpointer: InMemorySaver = field(default_factory=InMemorySaver)
    # Chapter 7: Meridian's revocation list, checked by the guard on every call.
    revocations: Mapping[str, RevocationSource] | None = None
    now: Callable[[], float] = time.time
    # Chapter 10: False deploys 2026.12 as it first shipped, with bare interrupts
    addressed: bool = True
    # Chapter 11: the client the push sender posts with; None rings nobody
    push: httpx.AsyncClient | None = None
    # Chapter 17: Finance signs its half of every seam receipt, a CI rule inside Meridian
    countersigns: bool = False
    # Who Finance says may approve a payment, and in which role
    approvers: dict[str, str] = field(default_factory=lambda: dict(FINANCE_APPROVERS))
    # The file Finance keeps its state in. None keeps it in memory, which is for tests:
    # a Finance that forgets its keys at a restart pays a repeat again
    store: FileStore | None = None

    def __post_init__(self) -> None:
        if self.store:
            self.checkpointer = FileSaver(self.store)
        sources = (revocation_sources() if self.revocations is None
                   else self.revocations)
        self.sources = sources
        self.countersigner = Countersigner(KEYS["finance"], "finance", self.now) if (
            self.countersigns) else None  # one across releases, like the task store
        graph = StateGraph(PaymentState)
        graph.add_node("make_payment", make_payment)
        if self.release in TWO_PARTY:  # Chapter 10: two approvals before the payment
            graph.add_node("claims_approval", self._claims_approval)
            graph.add_node("finance_approval", self._finance_approval)
            graph.add_edge(START, "claims_approval")
            graph.add_conditional_edges(  # refused: the same question, still open
                "claims_approval", lambda s: "again" if s.get("refused") else "next",
                {"again": "claims_approval", "next": "finance_approval"})
            graph.add_conditional_edges(
                "finance_approval", self._after_finance,
                ["claims_approval", "finance_approval", "make_payment"])
        else:
            graph.add_edge(START, "make_payment")
        graph.add_edge("make_payment", END)
        self.graph = graph.compile(checkpointer=self.checkpointer)
        self.memos: dict[str, str] = {}  # claim -> the memo printed on its payment
        self.payments = self._rows("payments")  # number -> payment
        self.paid = list(self.payments.values())  # each one, with who approved it
        ended = self._rows("ended")  # task -> how it ended, whatever a backup says
        self.tasks = (FileTaskStore(self.store, ended=ended) if self.store
                      else EndedStays(ended))
        self.executor = PaymentsExecutor(
            self.graph, "payments",
            to_input=self._received,
            to_artifact=self._paid,
            store=self.tasks,
            own="finance" if self.addressed else "", now=self.now, voids=self._void,
            made=self._made, called_off=self._called_off,
            lost=self.tasks.ended.__contains__)
        # One push config store across releases, like the task store; the inbox rings
        # through the same sender, because a write from outside a request pushes nothing
        self.pushing = push_sender(self.push, PUSH_ADDRESSES) if self.push else None
        self.executor.push = self.pushing[1] if self.pushing else None
        # The guard's task bindings outlive any one release's app.
        self.bound: dict[str, tuple[str, str]] = self._rows("bound")
        self.holders: dict[str, str] = self._rows("holders")
        self.orders: dict[str, str] = self._rows("orders")
        self.contexts: dict[str, tuple[str, str, str]] = self._rows("contexts")
        # Chapter 12: the key index, kept like the task store
        self.keys: Keys = self._rows("keys", lambda v: Kept(**v), asdict)
        if self.store:
            self.executor.waiting = self._rows(
                "waiting", lambda v: Waiting(**v), _waiting_row)
            self.executor.held = self._rows("held")
            self._after_restart()
        self.ship(self.release)

    def _rows(self, space: str, load: Callable[[Any], Any] = lambda v: v,
              plain: Callable[[Any], Any] = lambda v: v) -> dict[Any, Any]:
        return self.store.rows(space, load, plain) if self.store else {}

    def _after_restart(self) -> None:
        """Settle the tasks a run was working on when the process ended.

        No run is left to finish them. The payments log says which were paid; the rest
        paid nothing, and say so. A task that waits on a person or on its caller is
        left as it is, because its question and its checkpoint were both kept.
        """
        for owner, held in self.tasks.owners().items():
            for task_id, task in held.items():
                state = state_name(task.status.state)
                made = self._made(task_id)
                if state in TERMINAL or not made and (
                        task_id in self.executor.waiting
                        or state in ("input-required", "auth-required")):
                    continue
                self._end(owner, task, "failed", {
                    "error": "Interrupted",
                    "detail": "Finance restarted before the payment"})

    def _end(self, owner: str, task: Task, state: str, said: dict[str, Any]) -> None:
        """Write a task's ending outside any run: paid if the log says so, or `state`."""
        if made := self._made(task.id):
            task.artifacts.append(Artifact(artifact_id=str(uuid.uuid4()),
                                           name="payments", parts=[new_data_part(made)]))
            status = TaskStatus(state=TaskState.TASK_STATE_COMPLETED)
        else:
            status = TaskStatus(
                state=f"TASK_STATE_{state.upper()}", message=Message(
                    message_id=str(uuid.uuid4()), role=Role.ROLE_AGENT, task_id=task.id,
                    context_id=task.context_id, parts=[new_data_part(said)]))
        status.timestamp.FromDatetime(datetime.fromtimestamp(self.now(), UTC))
        task.status.CopyFrom(status)
        self.tasks.keep(owner, task.id)
        self.tasks.log(task)
        self.executor.close(task.id)

    def ship(self, release: str) -> None:
        """Deploy a release's card. Open tasks keep running on the same graph and store,
        and the guard keeps the tasks it has bound to a person and a claim."""
        self.release, self.card = release, finance_card(release)
        inner = a2a_app(self.card, self.executor, store=self.executor.store,
                        push=self.pushing, keys=self.keys, now=self.now,
                        countersign=self.countersigner)
        self.guard = Guard(inner, "finance", MERIDIAN_TRUSTS, now=self.now,
                           revoked=checker(self.sources), tasks=self.bound,
                           holders=self.holders, orders=self.orders,
                           contexts=self.contexts)
        self.app: ASGIApp = self.guard

    def backup(self) -> "Backup":
        """Last night's backup: the task store, the key index, and the graph's state."""
        saver = self.checkpointer
        return Backup(copy.deepcopy(self._held_tasks()), dict(self.keys),
                      copy.deepcopy((saver.storage, saver.writes, saver.blobs)),
                      dict(self.executor.waiting))

    def restore(self, backup: "Backup") -> None:
        """Restore from backup. The records go back; payments already made do not, nor
        does a task that has ended since: it reads as it ended. A key spent since on a
        payment, or on a task called off, stays spent: a repeat is refused, because its
        task is lost."""
        spent = {index: kept for index, kept in self.keys.items()
                 if self._made(kept.task) or self._called_off(kept.task)}
        held = self._held_tasks()
        held.clear()
        held.update(copy.deepcopy(backup.tasks))
        self.keys.clear()
        self.keys.update({**backup.keys, **spent})
        saver = self.checkpointer
        stores: tuple[dict[Any, Any], ...] = (saver.storage, saver.writes, saver.blobs)
        for live, kept in zip(stores, copy.deepcopy(backup.checkpoints), strict=True):
            live.clear()
            live.update(kept)
        self.executor.waiting.clear()
        self.executor.waiting.update(backup.waiting)
        for kept_in_file in (saver, self.executor.store):
            if isinstance(kept_in_file, FileSaver | FileTaskStore):
                kept_in_file.rewrite()
        for owner, tasks in self.tasks.owners().items():
            for task_id, task in tasks.items():
                ended = self.tasks.ended.get(task_id)
                if ended and state_name(task.status.state) not in TERMINAL:
                    self._end(owner, task, ended, {
                        "why": f"{ended} after the backup Finance was restored from"})

    def _held_tasks(self) -> dict[str, Any]:
        """The in-memory store's own dict: what a database restore would put back."""
        store = cast(InMemoryTaskStore, self.executor.store)
        tasks = cast(dict[str, Any], store._impl.tasks)  # the SDK keeps no handle
        return tasks

    def _called_off(self, task_id: str) -> bool:
        return self.tasks.ended.get(task_id) == "canceled"

    def _made(self, task_id: str) -> dict[str, Any] | None:
        """What the payments log says one task paid: the bank's word, not the task's."""
        return next(({"payment_ref": p["payment_ref"]} for p in self.paid
                     if p["task_id"] == task_id), None)

    def _paid(self, out: dict[str, Any]) -> dict[str, Any]:
        if made := self._made(out.get("task_id", "")):  # one task pays once
            return made
        self.paid.append({"claim_id": out["claim"]["claim_id"],
                          "payment_ref": out["payment_ref"],
                          "approvers": out.get("approvers", []),
                          # Chapter 13: which task paid it, when, and where it is now
                          "task_id": out.get("task_id", ""), "at": self.now(),
                          "sent": False, "voided": False})
        self._write(self.paid[-1])
        return {"payment_ref": out["payment_ref"]}

    def _void(self, request: Mapping[str, Any]) -> dict[str, Any] | str:
        """void_payment: honoured until the payment run sends the payment."""
        if "void_payment" not in TERMS[self.release].skills:
            return f"void_payment is not offered on {self.release}"
        payment = next((p for p in self.paid if p["task_id"] == request["task"]
                        and p["claim_id"] == request["claim_id"]), None)
        if payment is None:
            return f"no payment was made by task {request['task']}"
        if payment["sent"]:  # the money has left: a recovery is for people
            return f"{payment['payment_ref']} left in the payment run"
        payment["voided"] = True
        self._write(payment)
        return {"outcome": "voided", "owed": 0.0, "residue": ""}

    def payment_run(self) -> list[str]:
        """Finance's payment run: every payment past its void window leaves the bank."""
        held = TERMS[self.release].skills["pay_claim"].compensate_seconds or 0
        due = [p for p in self.paid if not (p["sent"] or p["voided"])
               and self.now() - p["at"] >= held]
        for payment in due:
            payment["sent"] = True
            self._write(payment)
        return [p["payment_ref"] for p in due]

    def _write(self, payment: dict[str, Any]) -> None:
        """The payments log's own copy, in the file if there is one."""
        at = next(n for n, p in enumerate(self.paid) if p is payment)
        self.payments[at] = payment

    def _question(self, state: PaymentState, stage: str) -> dict[str, Any]:
        claim = state["claim"]
        question = {"needs": "approval", "stage": stage,
                    "claim_id": claim["claim_id"], "amount": claim["amount"]}
        if refused := state.get("refused"):  # a new question: it says why it is asked
            # a float: that is how a number comes back off the wire, into the digest
            question |= {"refused": refused, "again": float(state.get("again", 0))}
        return question

    def _refuse(self, state: PaymentState, why: str, task: str) -> PaymentState:
        """A no ends the task; any other refused answer leaves the question open."""
        if why == SAID_NO:
            raise ApprovalRefused("payments", why, task)
        return {"refused": why, "again": state.get("again", 0) + 1}

    def _claims_approval(self, state: PaymentState,
                         config: RunnableConfig) -> PaymentState:
        if state["claim"]["amount"] <= TWO_PARTY_OVER:
            return {}
        question = self._question(state, "first approver")
        if not self.addressed:  # as first shipped: whoever resumes it, approves
            interrupt(question)
            return {"approvers": ["claims (unverified)"]}
        answer = ask(question, "claims", "claims_manager")
        task = str(config["configurable"]["task_id"])
        why = refuse_approval(answer, {ISSUER: MERIDIAN.keys[ISSUER]},
                              "claims/claims_manager", task, question["claim_id"],
                              question["amount"], question_digest(
                                  {**question, "to": "claims/claims_manager"}))
        if why:  # the answer's body never says who answered; the signature does
            return self._refuse(state, why, task)
        carried = str(cast(dict[str, Any], answer)["approval"])
        approval = decode_approval(carried)
        assert approval is not None  # refuse_approval decoded it already
        if why := self.withdrawn(approval):
            return self._refuse(state, why, task)
        return {"approvers": [approval.approver], "approval": carried, "refused": ""}

    def withdrawn(self, approval: Approval) -> str:
        """May this person still say it? Why not, by the issuer's list now, or ""."""
        source = self.sources.get(approval.issuer)
        if source is None:
            return f"no revocation list from {approval.issuer} to check it against"
        if not approval.at:
            return "the approval has no date"
        source.ring(self.now())  # money rests on it: a fresh list, not the minute's copy
        try:
            cut = source.current(self.now()).subjects.get(approval.approver)
        except DelegationRefused as exc:
            return exc.detail
        # The list cuts by the expiry of a root, so the date is put in the same terms
        if cut is not None and approval.at + ROOT_LIFETIME <= cut:
            return f"{approval.approver} may no longer approve"
        return ""

    @staticmethod
    def _after_finance(state: PaymentState) -> str:
        """Pay, ask again here, or ask Claims again: its approval no longer stands."""
        if not state.get("refused"):
            return "make_payment"
        return "finance_approval" if state["approvers"] else "claims_approval"

    def _finance_approval(self, state: PaymentState,
                          config: RunnableConfig) -> PaymentState:
        if state["claim"]["amount"] <= TWO_PARTY_OVER:
            return {}
        question = self._question(state, "second approver")
        if not self.addressed:
            interrupt(question)
            return {"approvers": [*state.get("approvers", []), "finance (unverified)"]}
        answer = ask(question, "finance", "payments_approver")
        approver, approvers = str(answer.get("approver", "")), state["approvers"]
        if why := self._not_ours(approver, approvers):
            return self._refuse(state, why, "")
        if answer.get("approved") is not True:
            return self._refuse(state, SAID_NO, str(config["configurable"]["task_id"]))
        first = decode_approval(state.get("approval", ""))
        if why := self.withdrawn(first) if first else "no Claims approval is on record":
            return {**self._refuse(state, why, ""), "approvers": []}
        return {"approvers": [*approvers, approver], "refused": ""}

    def _not_ours(self, approver: str, approvers: Collection[str]) -> str:
        """Why this is nobody Finance lets give the second approval, or ""."""
        if not approver or approver not in self.approvers:
            return f"{approver or 'nobody'} is not an approver Finance names"
        if approver in approvers:  # two-party means two people
            return f"{approver} has already approved"
        return ""

    async def approve(self, task_id: str, approver: str, approved: bool = True) -> str:
        """Finance's own inbox: one of Finance's approvers answers. Never over A2A.

        A name Finance does not know is refused here, and the question stays open.
        """
        waiting = self.executor.waiting.get(task_id)
        if waiting is None:
            raise ApprovalRefused("payments", "no question is open here", task_id)
        state = (await self.graph.aget_state(waiting.config)).values
        if why := self._not_ours(approver, state.get("approvers", [])):
            raise ApprovalRefused("payments", why, task_id)
        try:
            said = await self.executor.answer(
                task_id, {"approver": approver, "approved": approved},
                holds=self._holds)
        except QuestionClosed as exc:  # called off, or answered, while this one came
            raise ApprovalRefused("payments", exc.detail, task_id) from exc
        state = (await self.graph.aget_state(waiting.config)).values
        if said == "ok" and (why := state.get("refused", "")):  # asked again: not used
            raise ApprovalRefused("payments", why, task_id)
        return said

    def _holds(self, config: RunnableConfig) -> str:
        """The commit act point: does the chain the task last held still hold?"""
        if config["configurable"].get("chain_lost"):  # no file holds a chain
            return "lost in a restart"
        chain = config["configurable"].get("delegation")
        if not chain:
            return "ok"
        verified = Verified(chain, chain_id(chain), chain[-1].subject, "meridian")
        return still_holds(verified, self.sources, self.now())

    def _received(self, claim: dict[str, Any]) -> PaymentState:
        if "payment_memo" in claim:
            self.memos[str(claim["claim_id"])] = str(claim["payment_memo"])
        # A new order in a context starts clean: no approval of an earlier one is left
        return {"claim": claim, "approvers": [], "approval": "", "refused": "",
                "again": 0}


def finance_app(data: Path, release: str = "2026.15",
                push: httpx.AsyncClient | None = None) -> ASGIApp:
    """The deployable shape: one Finance process, with its state in the file `data`."""
    return FinancePartner(release=release, push=push, store=FileStore(data)).app
