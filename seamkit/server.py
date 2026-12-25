"""The server side of a seam: a compiled LangGraph graph behind an A2A executor.

The executor is where the mapping runs in the other direction. The incoming contextId
becomes the partner's own thread_id, a data part becomes graph input (or a resume value
when the thread is paused), interrupt() becomes input-required, and the final state
becomes one artifact. The caller never sees the partner's checkpoint.

Since Chapter 10 a question can name who must answer it (`ask`). The executor keeps a
question addressed to its own people inside: the task stays working, with a status
message naming who it waits on and since when, and the partner's own inbox answers it
later, from outside any request (`answer`). Only a question for the caller crosses, and
no message answers a question that did not. A task that ends takes its question with it:
the end of a run and a cancel take turns on the task (`turn`), and each looks at the
stored task first, so a payment called off is never made and one made is never called off.

A partner that verifies delegation chains puts a Guard (seamkit.delegation) in front of
this app. The guard leaves the verified chain in the request's auth, and the executor
hands it to the partner's own run as config, never as state: a chain is a credential,
and a checkpoint is no place for one.

Since Chapter 12 the request handler honours a send's key for every skill whose terms on
the card state a key window (`KeyedHandler`): a repeat of a key inside the window gets
the task the first send opened, and nothing runs again. The SDK's own handler does
nothing with a message id but pass it on.
"""

import asyncio
import hashlib
import json
import time
import uuid
import weakref

from collections.abc import AsyncGenerator, Callable, Mapping, MutableMapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any, cast
from urllib.parse import unquote, urlsplit

import httpx
from a2a.server.context import ServerCallContext

from a2a.helpers import get_data_parts, new_data_part, new_task_from_user_message
from a2a.server.agent_execution import (
    AgentExecutor,
    RequestContext,
    SimpleRequestContextBuilder,
)
from a2a.server.events import Event, EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import (
    BasePushNotificationSender,
    InMemoryPushNotificationConfigStore,
    InMemoryTaskStore,
    PushNotificationSender,
    TaskManager,
    TaskStore,
    TaskUpdater,
)
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentExtension,
    AgentInterface,
    AgentSkill,
    CancelTaskRequest,
    GetTaskRequest,
    ListTasksRequest,
    ListTasksResponse,
    Message,
    SendMessageRequest,
    Task,
    TaskArtifactUpdateEvent,
    TaskPushNotificationConfig,
    TaskStatus,
    TaskStatusUpdateEvent,
)
from a2a.utils.errors import InvalidParamsError, TaskNotCancelableError
from a2a.utils.task import apply_history_length
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from jwt.algorithms import OKPAlgorithm
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, interrupt
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import BaseRoute, Route

from seamkit.contract import terms_of
from seamkit.costs import Meter, ceiling_of
from seamkit.delegation import Verified, data_of
from seamkit.errors import QuestionClosed, SeamError
from seamkit.ledger import TERMINAL, state_name
from seamkit.receipt import NONCE, RECEIPT_URI, ReceiptHalf, answered, digest
from seamkit.store import EndedStays
from seamkit.tracing import served

AnyGraph = CompiledStateGraph[Any, Any, Any, Any]


def verified_of(call: ServerCallContext) -> Verified | None:
    auth = call.state.get("auth")
    return auth if isinstance(auth, Verified) else None


def delegation_config(call: ServerCallContext) -> dict[str, Any]:
    """The run's authority: the chain the guard verified, for the partner's calls."""
    verified = verified_of(call)
    return {"delegation": verified.chain} if verified else {}


def agent_card(name: str, url: str, release: str, skills: Mapping[str, str],
               extensions: Sequence[AgentExtension] = (),
               push: bool = False,
               protocols: Sequence[str] = ("1.0",)) -> AgentCard:
    """A minimal card: one JSON-RPC interface, no streaming, one entry per skill.

    `extensions` carries what the protocol has no field for, such as seam terms.
    `push` says the partner can send push notifications (Chapter 11).
    `protocols` lists one interface per protocol version, as a partner in the middle
    of a migration serves both (Chapter 15).
    """
    return AgentCard(
        name=name,
        description=f"{name} (Meridian claims federation)",
        version=release,
        supported_interfaces=[AgentInterface(
            protocol_binding="JSONRPC", protocol_version=version, url=url)
            for version in protocols],
        capabilities=AgentCapabilities(streaming=False, push_notifications=push,
                                       extensions=list(extensions)),
        default_input_modes=["application/json"],
        default_output_modes=["application/json"],
        skills=[AgentSkill(id=sid, name=sid, description=text, tags=["meridian"])
                for sid, text in skills.items()],
    )


def under(url: str, agreed: str) -> bool:
    """Whether `url` is the agreed address or a path below it, and nothing cleverer: the
    same scheme, host and port, and no path that could climb back out of it."""
    try:
        asked, base = urlsplit(url), urlsplit(agreed)
    except ValueError:
        return False
    path = unquote(asked.path)
    root = base.path.rstrip("/")
    return ((asked.scheme, asked.netloc) == (base.scheme, base.netloc)
            and (asked.path == root or asked.path.startswith(root + "/"))
            and "\\" not in path and not {".", ".."} & set(path.split("/")))


class AgreedAddresses(InMemoryPushNotificationConfigStore):
    """A push config store that takes only addresses agreed with the task's customer.

    A partner that posts to any address it is handed can be sent anywhere, its own
    network included. So the addresses are settled beforehand, like the issuer it pins.
    The check sits in the store because every way to leave an address ends here.
    """

    def __init__(self, agreed: Mapping[str, Sequence[str]]) -> None:
        super().__init__()
        self.agreed = agreed

    async def set_info(self, task_id: str,
                       notification_config: TaskPushNotificationConfig,
                       context: ServerCallContext) -> TaskPushNotificationConfig:
        verified = verified_of(context)
        tenant = verified.tenant if verified else ""
        url = notification_config.url
        if not any(under(url, agreed) for agreed in self.agreed.get(tenant, ())):
            raise InvalidParamsError(message="the push address is not one agreed with "
                                             f"{tenant or 'an unknown caller'}")
        return await super().set_info(task_id, notification_config, context)

    async def rings(self, url: str) -> bool:
        """The same question when it is rung: an agreement may have ended meanwhile."""
        return any(under(url, a) for held in self.agreed.values() for a in held)


def push_sender(http: httpx.AsyncClient, agreed: Mapping[str, Sequence[str]] | None,
                ) -> tuple[InMemoryPushNotificationConfigStore, PushNotificationSender]:
    """The SDK's push config store and sender: one POST per event, no retry.

    `agreed` names, per customer, the addresses that may be rung (v1.1). None takes any
    address, and is for a stub alone, which has no customers to tell apart.
    """
    if agreed is None:
        configs = InMemoryPushNotificationConfigStore()
        return configs, BasePushNotificationSender(http, configs)
    kept = AgreedAddresses(agreed)
    return kept, BasePushNotificationSender(http, kept, push_url_validator=kept.rings)


@dataclass
class Kept:
    """A key the partner has seen: what was asked, when, and the task it opens."""

    digest: str  # the request's skill and data, hashed: a repeat must match it
    at: float
    task: str  # chosen before the work starts, so no error can lose it


Keys = MutableMapping[tuple[str, str], Kept]


def skill_of(message: Message) -> str:
    return str(message.metadata["skill"]) if "skill" in message.metadata else ""


def request_digest(message: Message) -> str:
    """What a repeat must ask for again: the skill and the data, never the ids."""
    asked = {"skill": skill_of(message), "data": get_data_parts(message.parts)}
    raw = json.dumps(asked, sort_keys=True, separators=(",", ":"), default=str)
    return "sha256:" + hashlib.sha256(raw.encode()).hexdigest()


def caller_of(call: ServerCallContext) -> str:
    """Who sent the call: the customer and workload that hold the verified chain, else
    the user. A key is its customer's own: two companies may each have a "claims"."""
    verified = verified_of(call)
    return verified.holder if verified else call.user.user_name


def bare(task: Task) -> Task:
    """A task without anything it says: that it is there, its state, and the key and
    skill of the message that opened it, which is how a lost send is looked up."""
    said = Task(id=task.id, context_id=task.context_id,
                status=TaskStatus(state=task.status.state))
    if task.status.HasField("timestamp"):
        said.status.timestamp.CopyFrom(task.status.timestamp)
    if task.history:
        first = task.history[0]
        opened = said.history.add(message_id=first.message_id, role=first.role)
        if "skill" in first.metadata:
            opened.metadata["skill"] = first.metadata["skill"]
    return said


class OwnedFromTheStart(SimpleRequestContextBuilder):
    """Tells the guard in front which task a send opened, before the executor runs.

    A send with a key opens its task under the id the handler has already kept for it.
    """

    async def build(self, context: ServerCallContext,
                    params: SendMessageRequest | None = None,
                    task_id: str | None = None, context_id: str | None = None,
                    task: Task | None = None) -> RequestContext:
        if task_id and not context_id and self._task_store:
            # A2A 1.0.1, 3.4.3: a follow-up may leave its context out, and it is the
            # task's own. The SDK (1.2.2) would make up a new one.
            opened = task or await self._task_store.get(task_id, context)
            context_id = opened.context_id if opened else None
        task_id = task_id or context.state.pop("opens", None)
        made = await super().build(context, params, task_id, context_id, task)
        verified = verified_of(context)
        if verified and verified.opens and made.task_id and made.context_id:
            verified.opens(made.task_id, made.context_id)
        return made


def key_windows(card: AgentCard) -> dict[str, int]:
    """skill -> the seconds its terms in force promise to honour a key."""
    revisions = terms_of(card)
    held = revisions[0].skills if revisions else {}
    return {sid: s.key_seconds for sid, s in held.items() if s.key_seconds is not None}


@dataclass(frozen=True)
class Arrived:
    """What a caller's message carried on one task, as the partner received it."""

    skill: str
    nonce: str
    sent: str  # digest of the data under the nonce
    fields: tuple[str, ...]


@dataclass
class Countersigner:
    """The partner's half of a seam receipt, cut as an answer leaves (Chapter 17).

    It hashes what arrived before the executor sees it, and what goes back as it
    leaves, under the nonce the caller sent, and signs both with the key behind the
    partner's card. Each task keeps what last arrived on it, so a read 21 minutes
    later is countersigned against the request it answers.
    """

    key: Ed25519PrivateKey
    kid: str
    now: Callable[[], float] = time.time
    arrived: dict[str, Arrived] = field(default_factory=dict)

    @staticmethod
    def received(message: Message) -> Arrived | None:
        """What arrived, hashed under the caller's nonce; None if it sent none."""
        nonce = str(message.metadata[NONCE]) if NONCE in message.metadata else ""
        if not nonce:  # a caller that asks for no receipt gets none
            return None
        data = data_of(message)
        return Arrived(skill_of(message), nonce, digest(data, nonce),
                       tuple(sorted(data)))

    def stamp(self, task: Task) -> Task:
        """The task as it leaves, with the partner's signed half in its metadata."""
        came = self.arrived.get(task.id)
        if came is None:
            return task
        at = datetime.fromtimestamp(self.now(), UTC).isoformat(timespec="seconds")
        half = ReceiptHalf(came.skill, task.id, task.context_id,
                           state_name(task.status.state), came.sent,
                           digest(answered(task), came.nonce), came.fields, self.kid,
                           at)
        out = Task()
        out.CopyFrom(task)  # the stored task is never changed by a receipt
        signed = asdict(half.signed(self.key))
        out.metadata.update({RECEIPT_URI: {**signed, "fields": list(came.fields)}})
        return out

    def forget(self) -> None:
        self.arrived.clear()


LET_GO = 30.0  # seconds a repeat waits for the first send's run: ours, not a measurement


class KeyedHandler(DefaultRequestHandler):
    """The partner's half of a key: a repeat inside the window gets the first task.

    The task's id is chosen, and kept under the key, before any work starts. Whatever
    the first send comes to, an error included, the key goes on naming that task, and a
    repeat gets it as it stands.

    Since Chapter 17 it also runs the partner's half of the trace and the receipt:
    every send starts a span of the partner's own, linked to the caller's context,
    and every task it returns, on a send or a read, carries the partner's
    countersignature when the partner countersigns.
    """

    countersigner: Countersigner | None = None
    meter: Meter | None = None  # Chapter 18: the partner's signed usage reports

    def __init__(self, *args: Any, windows: Mapping[str, int], keys: Keys,
                 now: Callable[[], float], **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.windows, self.keys, self.now = windows, keys, now
        # First sends still being answered here: a repeat waits for one to finish
        self.opening: dict[tuple[str, str], asyncio.Event] = {}

    async def on_message_send(self, params: SendMessageRequest,
                              context: ServerCallContext) -> Message | Task:
        message = params.message
        data_of(message)  # one data part, or refused before anything reads it (v1.1)
        signer = self.countersigner
        arrived = signer.received(message) if signer else None  # before the executor
        if (ceiling := ceiling_of(message)) is not None:  # Chapter 18: for the run
            context.state["ceiling"] = ceiling
        with served(skill_of(message), message.metadata):
            result = await self._keyed(params, context)
        if not isinstance(result, Task):
            return result
        if self.meter is not None:  # the report first: the half signs no metadata
            self.meter.received(result.id, message)
            result = self.meter.stamp(result)
        if signer is None:
            return result
        if arrived is not None:
            signer.arrived[result.id] = arrived
        return signer.stamp(result)

    async def on_message_send_stream(  # the card turns streaming off; one part, if on
            self, params: SendMessageRequest,
            context: ServerCallContext) -> AsyncGenerator[Event, None]:
        data_of(params.message)
        async for event in super().on_message_send_stream(params, context):
            yield event

    async def on_get_task(self, params: GetTaskRequest,
                          context: ServerCallContext) -> Task | None:
        task: Task | None = await super().on_get_task(params, context)
        if task is not None and self.meter is not None:
            task = self.meter.stamp(task)
        if task is None or self.countersigner is None:
            return task
        return self.countersigner.stamp(task)

    async def on_list_tasks(self, params: ListTasksRequest,
                            context: ServerCallContext) -> ListTasksResponse:
        """Behind a guard, only what the caller's chain sees (v1.1): the SDK pages and
        trims a store that holds nothing else, so no count or cursor says more."""
        verified = verified_of(context)
        if verified is None:  # no guard in front: nobody to tell the tasks apart by
            return cast(ListTasksResponse, await super().on_list_tasks(params, context))
        if verified.sees is None:
            raise InvalidParamsError(message="no guard says which tasks are the caller's")
        own, token = InMemoryTaskStore(), ""
        while True:
            page = await self.task_store.list(
                ListTasksRequest(page_size=100, page_token=token), context)
            for task in page.tasks:
                if seen := verified.sees(task.id):
                    await own.save(task if seen == "all" else bare(task), context)
            if not (token := page.next_page_token):
                break
        lister = DefaultRequestHandler(agent_executor=self.agent_executor, task_store=own,
                                       agent_card=self._agent_card)
        return cast(ListTasksResponse, await lister.on_list_tasks(params, context))

    async def on_cancel_task(self, params: CancelTaskRequest,
                             context: ServerCallContext) -> Task | None:
        """Cancel, and close the question the task was waiting on.

        The SDK tells the executor only about a task this handler has open. After a
        release or a restart it writes the state and nobody hears, so the question is
        closed here, whichever way the SDK took.
        """
        executor = self.agent_executor
        if not isinstance(executor, GraphExecutor):
            task: Task | None = await super().on_cancel_task(params, context)
            return task
        async with executor.turn(params.id):
            if (executor.done(params.id)
                    and await self.task_store.get(params.id, context)):
                raise TaskNotCancelableError  # its work is done; the state will say so
            task = await super().on_cancel_task(params, context)
            executor.close(params.id)
            return task

    async def _keyed(self, params: SendMessageRequest,
                     context: ServerCallContext) -> Message | Task:
        message = params.message
        window = self.windows.get(skill_of(message))
        if message.task_id or window is None:  # a follow-up, or no key promised
            return await self._send(params, context)
        index = (caller_of(context), message.message_id)  # scoped to who sent it
        asked, kept = request_digest(message), self.keys.get(index)
        if kept and self.now() - kept.at < window:  # a repeat inside the window
            if kept.digest != asked:  # the same key for another request
                raise InvalidParamsError(message="key reused for a different request")
            while True:
                while index in self.opening:  # an earlier send is still being answered
                    await self.opening[index].wait()
                await asyncio.sleep(0)  # the SDK forgets a send that failed one turn late
                task = await self.task_store.get(kept.task, context)
                if isinstance(task, Task):
                    return apply_history_length(task, params.configuration)
                if not self._begun(kept.task) and not await self._let_go(kept.task):
                    continue  # its first save failed, and its run went on
                if index not in self.opening:  # no other repeat got here first
                    break
            if self._begun(kept.task):
                executor = self.agent_executor
                if isinstance(executor, GraphExecutor) and (
                        made := await executor.rebuilt(kept.task, message, context)):
                    return apply_history_length(made, params.configuration)
                raise InvalidParamsError(message="key names a task no longer held")
        else:
            kept = Kept(asked, self.now(), str(uuid.uuid4()))
        # A key whose task was never begun is sent as if for the first time, under the
        # same id and in the same window
        context.state["opens"] = kept.task
        self.keys[index] = kept  # kept before any work
        self.opening[index] = asyncio.Event()
        try:
            return await self._send(params, context)
        except BaseException:
            if "opens" in context.state:  # refused before a task was opened
                del self.keys[index]
            raise  # after that the key still names the task, whatever became of it
        finally:
            self.opening.pop(index).set()

    async def _let_go(self, task_id: str) -> bool:
        """Has the SDK let the task go? If not, wait until it has, and say no: what was
        read before the wait is old. A caller is not kept waiting for ever."""
        if await self._active_task_registry.get(task_id) is None:
            return True
        for _ in range(int(LET_GO / 0.01)):
            await asyncio.sleep(0.01)
            if await self._active_task_registry.get(task_id) is None:
                return False
        raise InvalidParamsError(message="key names a task still being worked on")

    def _begun(self, task_id: str) -> bool:
        """Did any work come of this task? The executor's own log says, whatever the
        task store has lost; with no such log, it may have."""
        done = getattr(self.agent_executor, "done", None)
        return done is None or bool(done(task_id))

    async def _send(self, params: SendMessageRequest,
                    context: ServerCallContext) -> Message | Task:
        result: Message | Task = await super().on_message_send(params, context)
        return result


def a2a_app(card: AgentCard, executor: AgentExecutor,
            extra: Sequence[BaseRoute] = (),
            store: TaskStore | None = None,
            push: tuple[InMemoryPushNotificationConfigStore,
                        PushNotificationSender] | None = None,
            keys: Keys | None = None,
            now: Callable[[], float] = time.time,
            countersign: Countersigner | None = None,
            meter: Meter | None = None) -> Starlette:
    """A Starlette app serving the card and the JSON-RPC endpoint at the card's URL.

    `extra` adds routes beside them, such as the key set a card's signature names.
    `store` is the task store, when the partner also writes tasks outside a request.
    `push` is the push config store and sender (Chapter 11); without it a push config
    on a send is ignored, and nobody is ever rung.
    `keys` is the key index (Chapter 12), kept across releases like the task store.
    Its windows come from the card's own terms, so what the partner promises and what
    its handler does cannot disagree.
    `countersign` is the partner's half of every seam receipt (Chapter 17), signed with
    the key behind its card; None returns no half, and the caller's receipts are its own.
    `meter` signs a usage report into every task it returns (Chapter 18), and the
    ceiling a caller's message carries reaches the run's config as `ceiling`.
    """
    configs, sender = push or (None, None)
    if store is None:  # the one the executor writes to, or two would disagree
        store = executor.store if isinstance(executor, GraphExecutor) else EndedStays()
    handler = KeyedHandler(
        agent_executor=executor, task_store=store,
        agent_card=card, push_config_store=configs, push_sender=sender,
        request_context_builder=OwnedFromTheStart(task_store=store),
        windows=key_windows(card), keys={} if keys is None else keys, now=now)
    handler.countersigner = countersign
    handler.meter = meter
    routes = [*create_agent_card_routes(card), *extra,
              *create_jsonrpc_routes(handler, "/")]
    app = Starlette(routes=routes)
    app.state.handler = handler  # what a test reaches the key index through
    return app


def key_set_route(path: str, keys: Mapping[str, Ed25519PublicKey]) -> Route:
    """A JWK Set at `path`: the keys a partner says its card signatures use.

    Serving it is harmless. Trusting a key because a card's header points here is not:
    whoever serves the card can serve this too.
    """
    body = {"keys": [{**OKPAlgorithm.to_jwk(key, as_dict=True), "kid": kid,
                      "alg": "EdDSA", "use": "sig"} for kid, key in keys.items()]}

    async def key_set(request: Request) -> JSONResponse:
        return JSONResponse(body)

    return Route(path, key_set, methods=["GET"])


def ask(question: Mapping[str, Any], owner: str, role: str) -> Any:
    """interrupt(), with the one thing the protocol never says: who must answer."""
    return interrupt({**question, "to": f"{owner}/{role}"})


@dataclass(frozen=True)
class Waiting:
    """A task kept working on the partner's own people: what to resume it with."""

    context_id: str
    config: RunnableConfig  # the run's config, with the chain the task last held
    to: str
    since: str


class StoreWriter(EventQueue):
    """A queue with no request behind it: each event goes straight to the task store.

    The SDK's way to run an executor's updates outside the framework is a subclass.
    The SDK pushes from a request's event consumer, so a write from here pushes
    nothing unless `push` is given (Chapter 11).
    """

    def __init__(self, store: TaskStore, task_id: str, context_id: str,
                 push: PushNotificationSender | None = None) -> None:
        self.manager = TaskManager(store, ServerCallContext(), task_id, context_id,
                                   None)
        self.task_id, self.push = task_id, push

    async def enqueue_event(self, event: Event) -> None:
        await self.manager.process(event)
        if self.push and isinstance(event, (Task, TaskStatusUpdateEvent,
                                            TaskArtifactUpdateEvent)):
            await self.push.send_notification(self.task_id, event)


class GraphExecutor(AgentExecutor):
    """Serves one compiled graph over A2A. The graph keeps its own checkpointer.

    `own` is the partner's owner name: a question addressed to "own/..." never
    crosses (Chapter 10). Empty keeps Chapter 3's mapping, where every interrupt does.
    `holds` is the commit act point (Chapter 7): asked before a result leaves whether
    the chain it was made under still holds. None asks nothing.
    """

    def __init__(self, graph: AnyGraph, name: str,
                 to_input: Callable[[dict[str, Any]], Any],
                 to_artifact: Callable[[dict[str, Any]], dict[str, Any]],
                 configure: Callable[[ServerCallContext], dict[str, Any]] = (
                     delegation_config),
                 own: str = "", store: TaskStore | None = None,
                 now: Callable[[], float] | None = None,
                 holds: Callable[[RunnableConfig], str] | None = None) -> None:
        self.graph, self.name = graph, name
        self.to_input, self.to_artifact = to_input, to_artifact
        self.configure = configure
        self.own, self.store = own, store or EndedStays()
        self.now = now
        self.push: PushNotificationSender | None = None  # rings from the inbox too
        self.waiting: dict[str, Waiting] = {}  # task -> a question for our own people
        self.held: dict[str, Any] = {}  # task -> an answer waiting on a fresh chain
        self.holds = holds
        # task -> a result waiting on a fresh chain too
        self.undelivered: dict[str, dict[str, Any]] = {}
        # Tasks whose work is done, before the store says so; and one lock per task
        self.ended: set[str] = set()
        self.turns: weakref.WeakValueDictionary[str, asyncio.Lock] = (
            weakref.WeakValueDictionary())
        # The partner's own log of what it was asked: one entry per execution.
        self.received: list[dict[str, Any]] = []
        # Task ids whose execution has ended, finished or paused for an answer.
        self.finished: list[str] = []

    async def execute(self, context: RequestContext, queue: EventQueue) -> None:
        try:
            await self._execute(context, queue)
        finally:  # finished, failed, or paused for an answer
            self.finished.append(context.task_id or "")

    async def _execute(self, context: RequestContext, queue: EventQueue) -> None:
        assert context.message and context.task_id and context.context_id
        opens = context.current_task is None
        if opens:
            await queue.enqueue_event(new_task_from_user_message(context.message))
        updater = TaskUpdater(queue, context.task_id, context.context_id)
        async with self.turn(f"thread {context.context_id}"):  # one run at a time on it
            async with self.turn(context.task_id):
                if await self._closed(context.task_id):  # whatever it says, it is over
                    raise QuestionClosed(self.name, "the task has ended", context.task_id)
                ready = await self._take(context, updater, opens)
            if ready is not None:
                await self._run(updater, *ready)

    async def _take(self, context: RequestContext, updater: TaskUpdater,
                    opens: bool) -> tuple[Any, RunnableConfig] | None:
        """What a message sets going on its task: the graph's input; None for nothing."""
        assert context.message and context.task_id and context.context_id
        # The caller's contextId is our thread_id. We minted it; the caller records it.
        call = context.call_context
        # Chapter 12: the key the caller sent, from which every onward key is derived
        config: RunnableConfig = {"configurable": {"thread_id": context.context_id,
                                                   "task_id": context.task_id,
                                                   "inbound_key":
                                                       context.message.message_id,
                                                   **self.configure(call)},
                                  # every checkpoint says whose question it stopped on
                                  "metadata": {"a2a_task": context.task_id}}
        if "ceiling" in call.state:  # Chapter 18: the most the caller will pay
            config["configurable"]["ceiling"] = call.state["ceiling"]
        data = data_of(context.message)
        head = await self.graph.aget_state(config)
        asker = self._asker(head, context.task_id)
        if opens and head.interrupts and asker != context.task_id and (
                await self._open(asker, call)):  # the thread is that task's until it ends
            await updater.reject(updater.new_agent_message([new_data_part(
                {"why": "its conversation waits on another task"})]))
            return None
        # A new task answers nothing, whatever the context was paused on before it
        paused = () if opens else head.interrupts
        renewed = context.task_id in self.held
        if paused and asker != context.task_id:
            await updater.failed(updater.new_agent_message([new_data_part(
                {"error": QuestionClosed.__name__,
                 "detail": "its context went on to another task"})]))
            return None
        if paused and not renewed and self._ours(paused[0].value):
            return None  # no message answers our own people: the task stays as it reads
        if renewed:  # a renewal: resume with the held answer
            data = self.held.pop(context.task_id)
        await updater.start_work()
        run = Command(resume=data) if paused else self.to_input(data)
        headers = call.state.get("headers", {})
        verified = verified_of(call)
        self.received.append({"context_id": context.context_id, "data": data,
                              "task_id": context.task_id, "resumed": bool(paused),
                              "message_id": context.message.message_id,
                              "credential": headers.get("authorization", ""),
                              "chain": verified.chain_id if verified else "",
                              "subject": verified.subject if verified else ""})
        if context.task_id in self.undelivered:  # a finished run's renewal: no re-run
            await self._deliver(updater, self.undelivered.pop(context.task_id), config)
            return None
        return run, config

    async def _run(self, updater: TaskUpdater, run: Any,
                   config: RunnableConfig) -> None:
        try:
            out = await self.graph.ainvoke(run, config)
        except SeamError as exc:  # our own partner failed us: say so, typed
            out = exc
        async with self.turn(updater.task_id):
            if await self._closed(updater.task_id):  # called off while the run went on
                raise QuestionClosed(self.name, "the task has ended", updater.task_id)
            await self._settle(updater, out, config)

    async def _settle(self, updater: TaskUpdater, out: dict[str, Any] | SeamError,
                      config: RunnableConfig) -> None:
        """What the run came to, written on its task while no cancel can come between."""
        if isinstance(out, SeamError):
            await updater.failed(updater.new_agent_message(
                [new_data_part({"error": type(out).__name__, "detail": str(out)})]))
            return
        if out.get("__interrupt__"):
            question = out["__interrupt__"][0].value
            to = str(question.get("to", "")) if isinstance(question, dict) else ""
            if self.own and to.startswith(f"{self.own}/"):  # ours: it never crosses
                since = self._stamp()
                self.waiting[updater.task_id] = Waiting(
                    updater.context_id, config, to, since)
                await updater.start_work(updater.new_agent_message(
                    [new_data_part({"waiting_on": to, "since": since})]))
                return
            await updater.requires_input(updater.new_agent_message(  # the caller's
                [new_data_part(question)]))
            return
        await self._deliver(updater, out, config)

    async def _deliver(self, updater: TaskUpdater, out: dict[str, Any],
                       config: RunnableConfig) -> None:
        """The run is over and its result is about to leave: the commit act point."""
        why = self.holds(config) if self.holds else "ok"
        if why == "revoked":  # final: the result stays here, and nothing renews it
            await updater.cancel(updater.new_agent_message(
                [new_data_part({"why": "delegation revoked"})]))
            return
        if why != "ok":  # run out, or a list too old to check: kept for a fresh chain
            self.undelivered[updater.task_id] = out
            await updater.requires_auth(updater.new_agent_message(
                [new_data_part({"needs": "delegation", "why": f"chain {why}"})]))
            return
        artifact = self.to_artifact(out)  # the work leaves the graph here
        self.ended.add(updater.task_id)
        await updater.add_artifact([new_data_part(artifact)], name=self.name)
        await updater.complete()

    def turn(self, task_id: str) -> asyncio.Lock:
        """One at a time on a task: a message, an answer, the end of its run, a cancel.

        A run takes its thread's turn too, and always that one first."""
        return self.turns.setdefault(task_id, asyncio.Lock())

    def done(self, task_id: str) -> bool:
        """Is the task's work done, so that nothing is left to cancel?"""
        return task_id in self.ended

    async def rebuilt(self, task_id: str, message: Message,
                      call: ServerCallContext) -> Task | None:
        """The answer of a task whose work is done and that was never saved, for a
        partner whose own log can say what it was. None: it is lost, and refused."""
        return None

    def close(self, task_id: str) -> None:
        """The task has ended: nobody is asked any more, and a kept answer is dropped."""
        self.waiting.pop(task_id, None)
        self.held.pop(task_id, None)
        self.undelivered.pop(task_id, None)

    async def _closed(self, task_id: str) -> bool:
        task = await self.store.get(task_id, ServerCallContext())
        return task is not None and state_name(task.status.state) in TERMINAL

    async def _open(self, task_id: str, call: ServerCallContext) -> bool:
        task = await self.store.get(task_id, call)
        return task is not None and state_name(task.status.state) not in TERMINAL

    def _ours(self, question: Any) -> bool:
        """Is this question addressed to one of the partner's own people?"""
        to = str(question.get("to", "")) if isinstance(question, dict) else ""
        return bool(self.own) and to.startswith(f"{self.own}/")

    @staticmethod
    def _asker(head: Any, task_id: str) -> str:
        """Whose question the thread is paused on; `task_id` if an old one doesn't say."""
        return str((head.metadata or {}).get("a2a_task", task_id))

    def _stamp(self) -> str:
        at = self.now() if self.now else datetime.now(UTC).timestamp()
        return datetime.fromtimestamp(at, UTC).isoformat(timespec="seconds")

    async def answer(self, task_id: str, answer: Any,
                     holds: Callable[[RunnableConfig], str] | None = None) -> str:
        """One of our own people answered, in our own inbox: no request carries it.

        `holds` is the commit act point: does the chain the task last held still hold?
        If not, the answer is kept and the task asks the caller for a fresh chain.
        """
        waiting = self.waiting.get(task_id)
        if waiting is None:
            raise QuestionClosed(self.name, "no question is open on this task", task_id)
        updater = TaskUpdater(StoreWriter(self.store, task_id, waiting.context_id,
                                          self.push), task_id, waiting.context_id)
        async with self.turn(f"thread {waiting.context_id}"):
            async with self.turn(task_id):  # the yes, or a cancel: one of them is first
                if still := self.waiting.get(task_id) is waiting:
                    self.close(task_id)
                if not still or await self._closed(task_id):
                    raise QuestionClosed(self.name, "no question is open on this task",
                                         task_id)
                why = await self._use(updater, answer, waiting.config, holds)
            if why == "ok":
                await self._run(updater, Command(resume=answer), waiting.config)
        return why

    async def _use(self, updater: TaskUpdater, answer: Any, config: RunnableConfig,
                   holds: Callable[[RunnableConfig], str] | None) -> str:
        """May the answer be used now? "ok", or why not, which the task then says."""
        head = await self.graph.aget_state(config)
        if self._asker(head, updater.task_id) != updater.task_id:
            why = "its context went on to another task"  # a yes, but to another question
            await updater.failed(updater.new_agent_message(
                [new_data_part({"error": QuestionClosed.__name__, "detail": why})]))
            raise QuestionClosed(self.name, why, updater.task_id)
        why = holds(config) if holds else "ok"
        if why == "revoked":  # final: Chapter 7's rule at the commit act point
            await updater.cancel(updater.new_agent_message(
                [new_data_part({"why": "delegation revoked"})]))
        elif why != "ok":  # expired: renewable by the same person
            self.held[updater.task_id] = answer
            await updater.requires_auth(updater.new_agent_message(
                [new_data_part({"needs": "delegation", "why": f"chain {why}"})]))
        return why

    async def cancel(self, context: RequestContext, queue: EventQueue) -> None:
        assert context.task_id and context.context_id
        self.close(context.task_id)
        await TaskUpdater(queue, context.task_id, context.context_id).cancel()
