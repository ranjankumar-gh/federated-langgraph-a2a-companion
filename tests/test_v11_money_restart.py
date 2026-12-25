"""v1.1, a restart forgets nothing about money: each side's keys, tasks, orders, questions
and payments are in its own file, and a process that starts again reads them. Every test
counts the payments Finance made, as Finance's own file has them."""

import contextlib
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from a2a.server.context import ServerCallContext
from a2a.types import Task
from langgraph.types import Command

import seamkit.ledger
from meridian.claims_server import claims_app
from meridian.drill import T0
from meridian.federated import A2APartners, build_a2a_graph, connect_partners
from meridian.finance_server import FINANCE_URL, FinancePartner, finance_app
from meridian.identity import MANAGER, MANAGER_SESSION, MeridianIssuer, revocation_sources
from meridian.inprocess import ClaimGraph
from meridian.risk_server import RiskPartner
from meridian.samples import clean_claim
from northgate.server import NorthgatePartner
from seamkit.approval import encode_approval
from seamkit.drill import Clock
from seamkit.errors import PartnerUnavailable, SeamError, TaskUnfinished
from seamkit.jobs import OrderBook
from seamkit.ledger import LedgerEntry
from seamkit.resume import wake
from seamkit.store import FileSaver, FileStore, FileTaskStore
from tests.test_ch12_retries import PAY, Crash, Named, Wire, handler_of, payment
from tests.v11_review import texts_of
from tests.wire import thread

pytestmark = pytest.mark.anyio

DAY = 24 * 3600.0
SMALL: Any = {**clean_claim(), "amount": 2_000.0}
PAID = "PAY-CLM-1001-2000"


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> Iterator[Clock]:
    """One clock for every owner: Meridian's issuer, the partners, and the ledger."""
    shared = Clock(T0)
    monkeypatch.setattr(seamkit.ledger, "CLOCK", shared)
    yield shared


class Deployed:
    """Claims and Finance as two processes, each with nothing but its file."""

    def __init__(self, clock: Clock, at: Path, release: str = "2026.14") -> None:
        self.clock, self.at, self.release = clock, at, release
        self.issuer = MeridianIssuer(now=clock)
        lists = revocation_sources(self.issuer)
        self.others = {"northgate": NorthgatePartner(revocations=lists, now=clock),
                       "risk": RiskPartner(revocations=lists, now=clock)}
        self.stores: dict[str, FileStore] = {}
        self.pay = Wire(lambda *_: None)  # type: ignore[arg-type]
        self.start_finance()

    def opened(self, owner: str) -> FileStore:
        """The process dies, with whatever it had not written, and a new one starts."""
        if owner in self.stores:
            self.stores[owner].close()
        self.stores[owner] = FileStore(self.at / f"{owner}.db")
        return self.stores[owner]

    def start_finance(self) -> None:
        self.finance = FinancePartner(
            release=self.release, now=self.clock, store=self.opened("finance"),
            revocations=revocation_sources(self.issuer))
        self.pay.inner = Wire(self.finance.app).inner

    async def start_claims(self) -> ClaimGraph:
        store = self.opened("claims")
        apps = A2APartners(finance=self.finance, **self.others).apps()  # type: ignore[arg-type]
        connections = await connect_partners(
            apps, {PAY: self.pay.http(FINANCE_URL)}, issuer=self.issuer)
        self.graph = build_a2a_graph(connections, FileSaver(store), issuer=self.issuer,
                                     orders=OrderBook(store.rows("orders")))
        return self.graph

    async def entry(self, tid: str) -> LedgerEntry:
        entry: LedgerEntry = (await self.graph.aget_state(thread(tid))
                              ).values["ledger"][PAY]
        return entry

    async def approved_at_claims(self, tid: str) -> str:
        """Claims' manager says yes, and Finance's approver is next. The task's id."""
        out = await self.graph.ainvoke(clean_claim(), thread(tid))
        asked = out["__interrupt__"][0].value
        signed = self.issuer.approve(MANAGER_SESSION, str(asked["task_id"]),
                                     str(asked["claim_id"]), float(asked["amount"]),
                                     str(asked["asked"]))
        with pytest.raises(TaskUnfinished):
            await self.graph.ainvoke(Command(resume={
                "approved": True, "approval": encode_approval(signed)}), thread(tid))
        return str(asked["task_id"])


async def test_finances_keys_outlive_a_restart(clock: Clock, tmp_path: Path) -> None:
    """The repeat of a key gets its task from a Finance that has just started."""
    here = FinancePartner(release="2026.14", now=clock,
                          store=FileStore(tmp_path / "f.db"))
    claims = ServerCallContext(user=Named("claims"))
    first = await handler_of(here).on_message_send(payment("k"), claims)
    assert here.store is not None and isinstance(first, Task)
    here.store.close()
    again = FinancePartner(release="2026.14", now=clock,
                           store=FileStore(tmp_path / "f.db"))
    repeat = await handler_of(again).on_message_send(
        payment("k"), ServerCallContext(user=Named("claims")))
    assert isinstance(repeat, Task) and repeat.id == first.id
    assert again.executor.received == [] and len(again.paid) == 1


@pytest.mark.parametrize("release", ["2026.11", "2026.14"])
@pytest.mark.parametrize("dies", ["claims", "finance", "both"])
@pytest.mark.parametrize("later", [0.0, 3_600.0, 3 * DAY])
async def test_a_restart_between_the_send_and_the_answer_pays_once(
        clock: Clock, tmp_path: Path, release: str, dies: str, later: float) -> None:
    fed = Deployed(clock, tmp_path, release)
    graph = await fed.start_claims()
    if dies == "finance":
        fed.pay.drops, fed.pay.down_after_drop = 1, True  # its answer goes with it
        with pytest.raises(PartnerUnavailable):
            await graph.ainvoke(SMALL, thread("t"))
        fed.pay.down = False
    else:
        fed.pay.crash = True
        with pytest.raises(Crash):
            await graph.ainvoke(SMALL, thread("t"))
    if dies != "claims":
        fed.start_finance()
    clock.advance(later)
    if dies != "finance":
        graph = await fed.start_claims()
    out = await graph.ainvoke(None, thread("t"))
    assert out["payment_ref"] == PAID
    assert len(fed.finance.paid) == 1


async def test_a_second_thread_after_a_restart_of_both_gets_the_first_payment(
        clock: Clock, tmp_path: Path) -> None:
    fed = Deployed(clock, tmp_path, "2026.11")  # which honours no key at all
    await (await fed.start_claims()).ainvoke(SMALL, thread("one"))
    fed.start_finance()
    out = await (await fed.start_claims()).ainvoke(SMALL, thread("two"))
    assert out["payment_ref"] == PAID and len(fed.finance.paid) == 1


async def test_a_finance_that_died_after_paying_says_that_it_paid(
        clock: Clock, tmp_path: Path) -> None:
    """The money left, and the process ended before the task could say so."""
    fed = Deployed(clock, tmp_path)
    graph = await fed.start_claims()

    def dies(out: dict[str, Any]) -> dict[str, Any]:
        fed.finance._paid(out)
        fed.stores["finance"].close()  # nothing is written after this
        raise RuntimeError("power cut")

    fed.finance.executor.to_artifact = dies
    with pytest.raises(SeamError):  # whatever a dying server manages to say
        await graph.ainvoke(SMALL, thread("p"))
    fed.start_finance()
    out = await graph.ainvoke(None, thread("p"))
    assert out["payment_ref"] == PAID and len(fed.finance.paid) == 1


async def test_a_finance_that_died_before_paying_says_that_it_did_not(
        clock: Clock, tmp_path: Path) -> None:
    fed = Deployed(clock, tmp_path)

    def dies(out: dict[str, Any]) -> dict[str, Any]:
        fed.stores["finance"].close()
        raise RuntimeError("power cut")

    fed.finance.executor.to_artifact = dies
    claims = ServerCallContext(user=Named("claims"))
    with contextlib.suppress(Exception):  # what a dying server says does not matter
        await handler_of(fed.finance).on_message_send(payment("k"), claims)
    fed.start_finance()
    assert isinstance(fed.finance.executor.store, FileTaskStore)
    [task] = fed.finance.executor.store.owners()["claims"].values()
    assert seamkit.ledger.state_name(task.status.state) == "failed"
    assert fed.finance.paid == []


async def test_finances_question_and_the_first_yes_outlive_a_restart_of_both(
        clock: Clock, tmp_path: Path) -> None:
    """Finance's file holds no chain, so its approver's yes waits for a fresh one."""
    fed = Deployed(clock, tmp_path)
    await fed.start_claims()
    task_id = await fed.approved_at_claims("q")
    fed.start_finance()
    graph = await fed.start_claims()
    assert await fed.finance.approve(task_id, "finance:fa-12") != "ok"
    assert fed.finance.paid == []  # held: nobody's authority is on record any more
    fed.start_finance()  # and the held yes outlives another
    graph = await fed.start_claims()
    for _ in range(3):
        if (outcome := await wake(graph, thread("q"), set())) == "done":
            break
    assert outcome == "done"
    [paid] = fed.finance.paid
    assert list(paid["approvers"]) == [MANAGER, "finance:fa-12"]


async def test_a_withdrawn_payment_stays_withdrawn_after_a_restart(
        clock: Clock, tmp_path: Path) -> None:
    fed = Deployed(clock, tmp_path, "2026.15")
    graph = await fed.start_claims()
    await graph.ainvoke(SMALL, thread("v"))
    [paid] = fed.finance.paid
    assert not isinstance(fed.finance._void(
        {"task": paid["task_id"], "claim_id": "CLM-1001"}), str)
    fed.start_finance()
    clock.advance(13 * 3600)
    assert [p["voided"] for p in fed.finance.paid] == [True]
    assert fed.finance.payment_run() == []


async def test_a_file_serves_one_process_and_holds_no_session(
        clock: Clock, tmp_path: Path) -> None:
    fed = Deployed(clock, tmp_path)
    await (await fed.start_claims()).ainvoke(SMALL, thread("s"))
    with pytest.raises(sqlite3.OperationalError):  # a second one would pay again
        FileStore(tmp_path / "claims.db")
    for store in fed.stores.values():
        store.close()
    session = str(thread("s")["configurable"]["session"])
    for name in ("claims.db", "finance.db"):
        texts = [text for _, text in texts_of(tmp_path / name)]
        assert any("CLM-1001" in text for text in texts)  # decoded: a checkpoint is bytes
        assert not [text for text in texts if session in text]


async def test_the_servers_as_deployed_keep_their_state_in_a_file(
        tmp_path: Path) -> None:
    partners = A2APartners()
    apps = {**partners.apps(), PAY: (FINANCE_URL, finance_app(tmp_path / "f.db"))}
    for _ in range(2):  # a start, a stop, and a start on the same file
        app = claims_app(apps, tmp_path / "c.db")
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                         base_url="http://claims") as http:
                got = await http.post("/", headers={
                    "authorization": f"Bearer {thread('x')['configurable']['session']}",
                    "A2A-Version": "1.0"}, json={
                    "jsonrpc": "2.0", "id": 1, "method": "SendMessage", "params": {
                        "message": {"messageId": "m", "role": "ROLE_USER",
                                    "parts": [{"data": SMALL}]}}})
        assert PAID in got.text
    db = sqlite3.connect(tmp_path / "f.db", timeout=0)
    with pytest.raises(sqlite3.OperationalError):
        db.execute("SELECT * FROM kept").fetchall()  # Finance has it open
    db.close()
    db = sqlite3.connect(tmp_path / "c.db")
    spaces = {s for (s,) in db.execute("SELECT DISTINCT space FROM kept")}
    db.close()
    assert spaces == {"checkpoints", "issued", "orders", "tasks"}
