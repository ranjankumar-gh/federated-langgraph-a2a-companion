"""Independent review of the v1.1 repairs: access, credentials, and where the two groups
meet. A test here states what should hold, so a test that fails is a finding and one
that passes is an attack that did not work."""

import asyncio
import base64
import contextlib
import json
import random
import re
import sqlite3
import time
from collections.abc import Iterator, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest
from a2a.server.context import ServerCallContext
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

import seamkit.ledger
from meridian.claims_server import claims_app
from meridian.federated import GRANTS, A2APartners
from meridian.finance_server import FINANCE_URL, FinancePartner, finance_app
from meridian.identity import (
    ADJUSTER,
    ADJUSTER_SESSION,
    CLAIMS_ISSUER,
    KEYS,
    MANAGER_SESSION,
    SESSIONS,
    MeridianIssuer,
    revocation_sources,
)
from meridian.samples import clean_claim
from northgate.server import NorthgatePartner
from seamkit.approval import encode_approval
from seamkit.delegation import Chain, Grant, chain_id, decode, encode, mint
from seamkit.drill import Clock
from seamkit.errors import DelegationRefused, SeamError
from seamkit.revocation import RevocationFile, revoked
from seamkit.store import FileSaver, FileStore
from tests.test_ch12_retries import Meridian
from tests.test_v11_money_restart import Deployed
from tests.v11_access import claims_chain, data, insurer_b_chain, message, refusal, rpc
from tests.wire import thread

pytestmark = pytest.mark.anyio

SMALL: Any = {**clean_claim(), "amount": 2_000.0}
FA_12 = "finance:fa-12"


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> Iterator[Clock]:
    shared = Clock(time.time())
    monkeypatch.setattr(seamkit.ledger, "CLOCK", shared)
    yield shared


class Wired:
    """Finance behind its guard, called by a hand-written client with Claims' chain."""

    def __init__(self, clock: Clock, **kwargs: Any) -> None:
        self.issuer = MeridianIssuer(now=clock)
        self.finance = FinancePartner(release="2026.14", now=clock, **kwargs,
                                      revocations=revocation_sources(self.issuer))
        self.chain = claims_chain("finance", "payments", "CLM-1001", self.issuer)

    async def call(self, method: str, params: Mapping[str, Any],
                   chain: Chain | None = None) -> httpx.Response:
        return await rpc(self.finance.app, "claims", chain or self.chain, method, params)

    async def order(self, amount: float, **ids: str) -> dict[str, Any]:
        got = await self.call("SendMessage", message("pay_claim", data(
            claim_id="CLM-1001", amount=amount, repair_estimate=amount), **ids))
        assert not refusal(got), refusal(got)
        task: dict[str, Any] = got.json()["result"]["task"]
        return task

    async def yes(self, task: dict[str, Any]) -> dict[str, Any]:
        asked = task["status"]["message"]["parts"][0]["data"]
        asked = {k: float(v) if isinstance(v, int) else v for k, v in asked.items()}
        signed = self.issuer.approve(MANAGER_SESSION, task["id"], "CLM-1001",
                                     asked["amount"],
                                     seamkit.ledger.question_digest(asked))
        got = await self.call("SendMessage", message("pay_claim", data(
            approved=True, approval=encode_approval(signed)), taskId=task["id"]))
        assert not refusal(got), refusal(got)
        said: dict[str, Any] = got.json()["result"]["task"]
        return said


# The merge: conversations and held questions --------------------------------------------

async def test_the_guard_lets_a_second_order_take_over_a_waiting_conversation(
        clock: Clock) -> None:
    """The whole way, guard included: 3,000 waits on Finance's approver, 9,000 joins its
    conversation, and her yes to 3,000 pays 9,000."""
    wired = Wired(clock)
    one = await wired.order(3_000.0)
    await wired.yes(one)
    two = await wired.order(9_000.0, contextId=one["contextId"])
    await wired.yes(two)
    with contextlib.suppress(SeamError):
        await wired.finance.approve(one["id"], FA_12)
    assert [p["payment_ref"] for p in wired.finance.paid] in ([], ["PAY-CLM-1001-3000"])


async def test_a_paid_task_stays_completed_whatever_is_sent_on_it(clock: Clock) -> None:
    """No race here: the approver's yes came through the inbox, so the SDK's handler never
    heard that the task had ended, and takes one more message on it."""
    wired = Wired(clock)
    one = await wired.order(3_000.0)
    await wired.yes(one)
    await wired.finance.approve(one["id"], FA_12)
    await wired.call("SendMessage", message("pay_claim", data(), taskId=one["id"]))
    got = (await wired.call("GetTask", {"id": one["id"]})).json()["result"]
    assert len(wired.finance.paid) == 1
    assert got["status"]["state"] == "TASK_STATE_COMPLETED", got["status"]


async def test_a_refused_task_stays_failed_whatever_is_sent_on_it(clock: Clock) -> None:
    wired = Wired(clock)
    one = await wired.order(3_000.0)
    await wired.yes(one)
    await wired.finance.approve(one["id"], FA_12, approved=False)
    await wired.call("SendMessage", message("pay_claim", data(), taskId=one["id"]))
    got = (await wired.call("GetTask", {"id": one["id"]})).json()["result"]
    assert got["status"]["state"] == "TASK_STATE_FAILED", got["status"]


async def test_a_yes_kept_across_a_cancel_pays_nothing(clock: Clock) -> None:
    """Finance's store takes 50 ms to answer the inbox's read, and the cancel arrives in
    between. The caller hears "canceled"; a renewal must not find the yes."""
    wired = Wired(clock)
    one = await wired.order(3_000.0)
    await wired.yes(one)
    clock.advance(20 * 60)  # her chain has expired, so the approver's yes is kept
    fresh = claims_chain("finance", "payments", "CLM-1001", wired.issuer)
    executor = wired.finance.executor
    get, reads = executor.store.get, [0]

    async def slow(task_id: str, context: ServerCallContext) -> Any:
        got = await get(task_id, context)
        reads[0] += 1
        if reads[0] == 1:
            await asyncio.sleep(0.05)
        return got

    executor.store.get = slow  # type: ignore[method-assign]

    async def cancel() -> httpx.Response:
        await asyncio.sleep(0.01)
        return await wired.call("CancelTask", {"id": one["id"]}, fresh)

    said, got = await asyncio.gather(wired.finance.approve(one["id"], FA_12), cancel(),
                                     return_exceptions=True)
    assert isinstance(got, httpx.Response)
    told = got.json()["result"]["status"]["state"]
    await wired.call("SendMessage", message("pay_claim", data(), taskId=one["id"]), fresh)
    assert not (told == "TASK_STATE_CANCELED" and wired.finance.paid), said


async def test_a_push_address_refused_once_does_not_spend_the_key(clock: Clock) -> None:
    """The order names an address Finance does not ring, and is refused. The client fixes
    its setting and repeats the order under its key: nothing was done, so it is paid."""
    wired = Wired(clock, push=httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(200))))
    order = message("pay_claim", data(claim_id="CLM-1001", amount=2_000.0,
                                      repair_estimate=2_000.0), messageId="k")
    wrong = {**order, "configuration": {"taskPushNotificationConfig": {
        "url": "http://claims.example.test:8080/push"}}}
    assert refusal(await wired.call("SendMessage", wrong))
    assert wired.finance.paid == []
    got = await wired.call("SendMessage", order)
    assert not refusal(got) and len(wired.finance.paid) == 1, refusal(got)


async def test_a_power_cut_between_the_key_and_the_task(clock: Clock,
                                                        tmp_path: Path) -> None:
    """Finance dies after it wrote the key and before it wrote the task. Nothing was
    paid, so the resend after the restart must be."""
    fed = Deployed(clock, tmp_path)
    graph = await fed.start_claims()
    store = fed.finance.executor.store

    async def dies(*_: Any) -> None:
        fed.stores["finance"].close()
        raise RuntimeError("power cut")

    store.save = dies  # type: ignore[method-assign,assignment]
    said = []
    for claim in (SMALL, None, None):
        try:
            out = await graph.ainvoke(claim, thread("t"))
            said.append(out["payment_ref"])
        except SeamError as exc:
            said.append(f"{type(exc).__name__}: {exc.detail}")
        if claim:
            fed.start_finance()
    assert len(fed.finance.paid) == 1, said


# Authority --------------------------------------------------------------------------------

async def test_a_root_for_a_cancel_reads_nothing_even_narrowed(clock: Clock) -> None:
    """Claims mints its link under a cancel's root with no skill at all, and names the
    task. The guard asks whether the last link says "cancel", and it does not."""
    issuer = MeridianIssuer(now=clock)
    finance = FinancePartner(release="2026.14", now=clock,
                             revocations=revocation_sources(issuer))
    chain = claims_chain("finance", "payments", "CLM-1001", issuer)
    got = await rpc(finance.app, "claims", chain, "SendMessage", message(
        "pay_claim", data(claim_id="CLM-1001", amount=2_000.0, repair_estimate=2_000.0)))
    task_id = got.json()["result"]["task"]["id"]
    clock.advance(1)
    issuer.revoke(ADJUSTER, clock())  # Finance's copy of the list is a second old
    root = issuer.cancel_root(ADJUSTER)
    link = mint(root, KEYS["claims"], "claims", "finance", Grant(
        frozenset(), frozenset(), 0, frozenset({task_id})), frozenset({"CLM-1001"}))
    read = await rpc(finance.app, "claims", (*root, link), "GetTask", {"id": task_id})
    assert refusal(read), read.json()["result"]["status"]


@pytest.mark.parametrize("spelling", ["taskId", "task_id"])
async def test_another_insurer_reaches_nothing_of_a_task(clock: Clock, spelling: str,
                                                         ) -> None:
    """Every method, both spellings, at the one partner with two customers."""
    northgate = NorthgatePartner(now=clock, push=httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(200))))
    issuer = MeridianIssuer(now=clock)
    ours = claims_chain(issuer=issuer)
    got = await rpc(northgate.app, "claims", ours, "SendMessage", message(
        "estimate_repair", data(claim_id="CLM-1002", damaged_parts=["bumper"])))
    task = got.json()["result"]["task"]
    before = (await rpc(northgate.app, "claims", ours, "GetTask",
                        {"id": task["id"]})).json()["result"]
    for theirs in (insurer_b_chain(), insurer_b_chain(claims=("CLM-1002",)),
                   insurer_b_chain(subject=ADJUSTER, claims=("CLM-1002",))):
        config = {spelling: task["id"], "id": "x",
                  "url": "http://claims.example.test/push/t/s"}
        calls: list[tuple[str, dict[str, Any]]] = [
            ("GetTask", {"id": task["id"]}), ("CancelTask", {"id": task["id"]}),
            ("SubscribeToTask", {"id": task["id"]}),
            ("CreateTaskPushNotificationConfig", config),
            ("GetTaskPushNotificationConfig", {spelling: task["id"], "id": "x"}),
            ("ListTaskPushNotificationConfigs", {spelling: task["id"]}),
            ("DeleteTaskPushNotificationConfig", {spelling: task["id"], "id": "x"}),
            ("SendMessage", message("estimate_repair", data(claim_id="CLM-1002"),
                                    **{spelling: task["id"]})),
            ("SendStreamingMessage", message("estimate_repair", data(),
                                             **{spelling: task["id"]})),
            ("SendMessage", message("estimate_repair", data(
                claim_id="CLM-1002", damaged_parts=["door"]), **{
                    spelling.replace("task", "context"): task["contextId"]})),
            ("tasks/get", {"id": task["id"]}), ("message/send", message(
                "estimate_repair", data(), **{spelling: task["id"]}))]
        for method, params in calls:
            back = await rpc(northgate.app, "insurer-b", theirs, method, params)
            assert refusal(back), (method, params, back.text)
            assert "bumper" not in back.text
        for params in ({}, {"pageSize": 1}, {"page_size": 100, "includeArtifacts": True},
                       {spelling.replace("task", "context"): task["contextId"]}):
            back = await rpc(northgate.app, "insurer-b", theirs, "ListTasks", params)
            assert task["id"] not in back.text, back.text
    after = (await rpc(northgate.app, "claims", ours, "GetTask",
                       {"id": task["id"]})).json()["result"]
    assert after["status"]["state"] == before["status"]["state"]


@pytest.mark.parametrize("ids", [
    {"messageId": ""}, {"messageId": "\ud800"}, {"messageId": "k" * 100_000},
    {"messageId": "\u0000"}, {"contextId": "\u0000"}, {"taskId": " "},
    {"taskId": "\u0000"}])
async def test_unusual_ids_open_and_read_nothing_twice(
        clock: Clock, ids: dict[str, str], tmp_path: Path) -> None:
    wired = Wired(clock, store=FileStore(tmp_path / "f.db"))
    for _ in range(2):
        with contextlib.suppress(Exception):
            await wired.call("SendMessage", message("pay_claim", data(
                claim_id="CLM-1001", amount=2_000.0, repair_estimate=2_000.0), **ids))
    assert len(wired.finance.paid) <= 1
    assert wired.finance.store
    wired.finance.store.close()
    again = FinancePartner(release="2026.14", now=clock,
                           store=FileStore(tmp_path / "f.db"))
    assert len(again.paid) == len(wired.finance.paid)


# The deployed Claims, and its issuer ---------------------------------------------------

def spaces(path: Path) -> list[tuple[str, str, str]]:
    db = sqlite3.connect(path)
    try:
        return list(db.execute("SELECT space, key, value FROM kept"))
    finally:
        db.close()


async def test_the_deployed_claims_keeps_no_signed_link_in_its_file(
        tmp_path: Path) -> None:
    """A root link is what a chain is made from. The file should name it, not hold it."""
    partners = A2APartners()
    apps = {**partners.apps(), "payments": (FINANCE_URL, finance_app(tmp_path / "f.db"))}
    app = claims_app(apps, tmp_path / "c.db")
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://claims") as http:
            await http.post("/", headers={
                "authorization": f"Bearer {ADJUSTER_SESSION}", "A2A-Version": "1.0"},
                json={"jsonrpc": "2.0", "id": 1, "method": "SendMessage", "params": {
                    "message": {"messageId": "m", "role": "ROLE_USER",
                                "parts": [{"data": SMALL}]}}})
    found = []
    for space, _, value in spaces(tmp_path / "c.db"):
        with contextlib.suppress(DelegationRefused, TypeError, AttributeError):
            found += [link for link in decode(json.loads(value)) if link.sig]
        assert str(ADJUSTER_SESSION) not in value, space
    root = found[0] if found else None
    if root:  # and it is good for a payment, to whoever also holds Claims' key
        link = mint((root,), KEYS["claims"], "claims", "finance", GRANTS["payments"],
                    frozenset({"CLM-1001"}))
        got = await rpc(FinancePartner(release="2026.14").app, "claims", (root, link),
                        "SendMessage", message("pay_claim", data(
                            claim_id="CLM-1001", amount=1.0, repair_estimate=1.0)))
        assert refusal(got), "the root in the file pays"
    assert not found


@pytest.mark.parametrize("kept", [False, True])
async def test_the_deployed_claims_hears_of_a_revocation(
        clock: Clock, tmp_path: Path, kept: bool) -> None:
    """claims_app gives Claims a copy of the issuer. The security desk suspends the
    adjuster at the issuer itself, and the copy must know."""
    issuer = MeridianIssuer(now=clock, kept=RevocationFile.create(tmp_path / "r.json")
                            if kept else None)
    issuer.publish(clock())
    held = FileStore(tmp_path / "c.db")  # the lines of claims_app's lifespan
    copy = replace(issuer, _roots={}, _undo={}, issued=held.rows(
        "issued", lambda v: decode(v)[0], lambda link: encode((link,))))
    old = copy.exchange(ADJUSTER_SESSION)
    clock.advance(60)
    issuer.revoke(ADJUSTER, clock())
    clock.advance(60)
    problems = []
    if not copy.revoked_id(chain_id(old)):
        problems.append("the gate still thinks her old chain is alive")
    with contextlib.suppress(DelegationRefused):
        fresh = copy.exchange(ADJUSTER_SESSION)
        dead = revoked(fresh, issuer.served_list())
        problems.append("the copy gives her a new root, which the list "
                        + ("kills" if dead else "does not kill"))
    assert not problems


async def test_no_chain_in_finances_file(clock: Clock, tmp_path: Path) -> None:
    fed = Deployed(clock, tmp_path)
    await fed.start_claims()
    await fed.approved_at_claims("q")
    signatures = [link.sig for link in fed.issuer.issued.values()]
    assert signatures
    for store in fed.stores.values():
        store.close()
    for name in ("finance.db", "claims.db"):
        for space, key, value in spaces(tmp_path / name):
            texts = [key, value]
            for piece in value.split('"'):
                with contextlib.suppress(ValueError):
                    texts.append(base64.b64decode(piece).decode("latin-1"))
            for text in texts:
                assert str(ADJUSTER_SESSION) not in text, (name, space)
                assert not [s for s in signatures if s in text], (name, space)


async def test_a_plain_text_session_leaves_no_trace_in_a_checkpoint(
        clock: Clock) -> None:
    """The run is refused, but only once a node asks for a chain. By then?"""
    meridian = Meridian(clock)
    graph = await meridian.graph()
    with pytest.raises(SeamError):
        await graph.ainvoke(SMALL, {"configurable": {
            "thread_id": "p", "session": str(ADJUSTER_SESSION)}})
    kept = [c.metadata async for c in meridian.saver.alist(
        {"configurable": {"thread_id": "p"}})]
    assert kept and not [m for m in kept if str(ADJUSTER_SESSION) in str(m)], kept[0]


# FileSaver beside LangGraph's own ------------------------------------------------------

def little_graph(saver: Any) -> Any:
    import operator
    from typing import Annotated, TypedDict

    class S(TypedDict, total=False):
        log: Annotated[list[str], operator.add]
        raw: bytes
        pair: tuple[int, int]
        nested: dict[str, Any]

    def ask(state: S) -> Any:
        said = interrupt({"q": len(state.get("log", []))})
        return {"log": [f"ask:{said}"], "raw": b"\x00\xff"}

    def side(state: S) -> Any:
        return {"log": ["side"], "nested": {"$bytes": "AAAA", "t": (1, 2)}}

    def last(state: S) -> Any:
        if "boom" in str(state["log"]):
            raise ValueError("boom")
        return {"log": ["last"], "pair": (1, 2)}

    graph = StateGraph(S)
    graph.add_node("ask", ask)
    graph.add_node("side", side)
    graph.add_node("last", last)
    graph.add_edge(START, "ask")
    graph.add_edge(START, "side")
    graph.add_edge(["ask", "side"], "last")
    graph.add_edge("last", END)
    return graph.compile(checkpointer=saver)


async def seen(saver: Any, tids: list[str]) -> list[Any]:
    out = []
    for tid in tids:
        async for c in saver.alist({"configurable": {"thread_id": tid}}):
            out.append((tid, c.checkpoint["channel_values"], c.metadata.get("step"),
                        sorted((w[1], plainly(w[2])) for w in c.pending_writes or [])))
    return out


def plainly(value: Any) -> str:
    """A value without the ids LangGraph draws at random."""
    return re.sub(r"id='[0-9a-f]+'", "id", str(value))


@pytest.mark.parametrize("seed", range(6))
async def test_the_file_saver_behaves_as_langgraphs_own(seed: int,
                                                        tmp_path: Path) -> None:
    """Random runs, resumes, forks, edits and deletes, with a restart after each."""
    rng = random.Random(seed)
    steps = [(rng.choice(["run", "resume", "fork", "edit", "delete", "boom"]),
              rng.choice(["a", "b"])) for _ in range(14)]
    ends = []
    for kind in ("memory", "file"):
        path = tmp_path / "s.db"
        store = FileStore(path) if kind == "file" else None
        saver: Any = FileSaver(store) if store else InMemorySaver()
        said: list[Any] = []
        for step, tid in steps:
            graph = little_graph(saver)
            config: Any = {"configurable": {"thread_id": tid}}
            try:
                if step == "run":
                    said.append(str(await graph.ainvoke({"log": ["in"]}, config)
                                    ).split("id=")[0])
                elif step in ("resume", "boom"):
                    said.append(str(await graph.ainvoke(Command(resume=step), config)
                                    ).split("id=")[0])
                elif step == "fork":
                    past = [s async for s in graph.aget_state_history(config)]
                    if past:
                        at = past[len(past) // 2].config
                        said.append(str(await graph.ainvoke(None, at)).split("id=")[0])
                elif step == "edit":
                    await graph.aupdate_state(config, {"log": ["edit"]}, as_node="side")
                else:
                    await saver.adelete_thread(tid)
            except Exception as exc:  # the same error from both is the same behaviour
                said.append(type(exc).__name__)
            if store:
                store.close()
                store = FileStore(path)
                saver = FileSaver(store)
        ends.append((said, await seen(saver, ["a", "b"])))
        if store:
            store.close()
    assert ends[0] == ends[1], steps


# The deployed shape, end to end ---------------------------------------------------------

async def test_a_revocation_ends_a_deployed_claims_open_payment(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The same through claims_app itself: she is suspended while Finance waits for
    Claims' manager. Claims' gate should end the task, with a state file or without."""
    monkeypatch.setattr(seamkit.ledger, "CLOCK", time.time)
    ends = []
    for data_file in (None, tmp_path / "c.db"):
        for name, value in (("sessions", dict(SESSIONS)), ("revoked", {}),
                            ("_roots", {}), ("issued", {}), ("_list", None)):
            monkeypatch.setattr(CLAIMS_ISSUER, name, value)
        CLAIMS_ISSUER.served_list()
        finance = FinancePartner(release="2026.14")
        app = claims_app(A2APartners(finance=finance).apps(), data_file)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                         base_url="http://claims") as http:
                async def say(said: dict[str, Any], http: Any = http,
                              **ids: str) -> Any:
                    got = await http.post("/", headers={
                        "authorization": f"Bearer {ADJUSTER_SESSION}",
                        "A2A-Version": "1.0"}, json={
                        "jsonrpc": "2.0", "id": 1, "method": "SendMessage", "params": {
                            "message": {"messageId": uuid4().hex, "role": "ROLE_USER",
                                        "parts": [{"data": said}], **ids}}})
                    return got.json()

                task = (await say(dict(clean_claim())))["result"]["task"]
                assert task["status"]["state"] == "TASK_STATE_INPUT_REQUIRED"
                await asyncio.sleep(0.05)
                CLAIMS_ISSUER.revoke(ADJUSTER, time.time())
                for source in finance.sources.values():
                    source.pulled_at = float("-inf")  # the minute until the next pull
                await say({"approved": True}, taskId=task["id"])
        [theirs] = [t for held in finance._held_tasks().values() for t in held.values()]
        ends.append(seamkit.ledger.state_name(theirs.status.state))
    assert ends == ["canceled", "canceled"], ends


async def test_a_reader_that_stops_halfway_does_not_block_the_thread(
        clock: Clock) -> None:
    """A page that streams a run and is still holding the stream when a push arrives."""
    meridian = Meridian(clock)
    graph = await meridian.graph()
    stream: Any = graph.astream(SMALL, thread("s"))
    await anext(stream)
    try:
        async with asyncio.timeout(3):
            await graph.ainvoke(None, thread("s"))
    finally:
        await stream.aclose()


async def test_looking_for_a_session_in_the_raw_file_finds_one_that_is_there(
        clock: Clock, tmp_path: Path) -> None:
    """test_a_file_serves_one_process_and_holds_no_session searches the file's bytes.
    Here the token is put there on purpose, in a checkpoint's metadata."""
    store = FileStore(tmp_path / "s.db")
    graph = little_graph(FileSaver(store, unsaved=()))
    await graph.ainvoke({"log": ["in"]}, {"configurable": {
        "thread_id": "a", "session": str(ADJUSTER_SESSION)}})
    store.close()
    raw = (tmp_path / "s.db").read_bytes()
    decoded = [base64.b64decode(piece) for _, _, v in spaces(tmp_path / "s.db")
               for piece in v.split('"') if len(piece) % 4 == 0 and len(piece) > 40]
    assert any(str(ADJUSTER_SESSION).encode() in d for d in decoded)  # it is there
    assert str(ADJUSTER_SESSION).encode() in raw


async def test_the_file_saver_leaves_a_plain_session_out(tmp_path: Path) -> None:
    store = FileStore(tmp_path / "s.db")
    graph = little_graph(FileSaver(store))
    said: Any
    for said in ({"log": ["in"]}, Command(resume="x")):
        await graph.ainvoke(said, {"configurable": {
            "thread_id": "a", "session": str(ADJUSTER_SESSION)}})
    store.close()
    for _, key, value in spaces(tmp_path / "s.db"):
        assert str(ADJUSTER_SESSION) not in key + value
        for piece in value.split('"'):
            with contextlib.suppress(ValueError):
                assert str(ADJUSTER_SESSION).encode() not in base64.b64decode(piece)
