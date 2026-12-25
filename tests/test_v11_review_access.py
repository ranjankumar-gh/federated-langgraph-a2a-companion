"""v1.1 after the review: who may still act, and what is written down about them. A
suspension reaches the deployed Claims, a chain for a cancel is one whoever narrows it,
and no file and no checkpoint holds a session or a signed link."""

import asyncio
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest
from starlette.applications import Starlette

import seamkit.ledger
from meridian.claims_server import claims_app
from meridian.federated import A2APartners
from meridian.finance_server import FinancePartner
from meridian.identity import (
    ADJUSTER,
    ADJUSTER_SESSION,
    KEYS,
    MeridianIssuer,
    revocation_sources,
    root_of,
    root_row,
)
from meridian.risk_server import RiskPartner
from meridian.samples import clean_claim
from northgate.server import NorthgatePartner
from seamkit.delegation import Grant, chain_id, mint
from seamkit.drill import Clock
from seamkit.ledger import state_name
from seamkit.revocation import RevocationFile
from seamkit.store import FileStore
from tests.test_v11_money_restart import Deployed
from tests.v11_access import claims_chain, data, insurer_b_chain, message, refusal, rpc
from tests.v11_review import FA_12, Wired, rows_of, texts_of

pytestmark = pytest.mark.anyio

SMALL: Any = {**clean_claim(), "amount": 2_000.0}  # Finance pays it without asking


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> Iterator[Clock]:
    """One clock for every owner, started at the machine's own: a chain made by a helper
    that knows no clock is good too."""
    shared = Clock(time.time())
    monkeypatch.setattr(seamkit.ledger, "CLOCK", shared)
    yield shared


# D8: the deployed Claims has the one issuer ---------------------------------------------

class Office:
    """Claims as it is deployed, called by the adjuster's portal, and its partners."""

    def __init__(self, clock: Clock, issuer: MeridianIssuer, file: Path | None) -> None:
        self.issuer, self.file = issuer, file

        def lists() -> dict[str, Any]:
            return revocation_sources(issuer)

        self.finance = FinancePartner(release="2026.14", now=clock, revocations=lists())
        self.partners = A2APartners(
            risk=RiskPartner(revocations=lists(), now=clock), finance=self.finance,
            northgate=NorthgatePartner(revocations=lists(), now=clock))

    def app(self) -> Starlette:
        return claims_app(self.partners.apps(), self.file, self.issuer)

    async def says(self, app: Starlette, said: dict[str, Any], **ids: str) -> Any:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://claims") as http:
            got = await http.post("/", headers={
                "authorization": f"Bearer {ADJUSTER_SESSION}", "A2A-Version": "1.0"},
                json={"jsonrpc": "2.0", "id": 1, "method": "SendMessage", "params": {
                    "message": {"messageId": uuid4().hex, "role": "ROLE_USER",
                                "parts": [{"data": said}], **ids}}})
        return got.json()["result"]["task"]


@pytest.mark.parametrize("in_a_file, restarts", [
    (False, False), (True, False), (True, True)])
async def test_a_suspension_ends_a_deployed_claims_open_payment(
        clock: Clock, tmp_path: Path, in_a_file: bool, restarts: bool) -> None:
    """She is suspended while Finance waits for Claims' manager: Claims' own gate ends
    the task, before and after a restart of Claims."""
    issuer = MeridianIssuer(now=clock)
    office = Office(clock, issuer, tmp_path / "c.db" if in_a_file else None)
    app = office.app()
    async with app.router.lifespan_context(app):
        task = await office.says(app, dict(clean_claim()))
        assert task["status"]["state"] == "TASK_STATE_INPUT_REQUIRED"
        await asyncio.sleep(0.05)  # Finance's own writer is done with the question
        if not restarts:
            clock.advance(61)  # Finance pulls a new list
            issuer.revoke(ADJUSTER, clock())
            await office.says(app, {"approved": True}, taskId=task["id"])
    if restarts:
        issuer.issued, issuer._roots = {}, {}  # what the process knew
        clock.advance(61)
        issuer.revoke(ADJUSTER, clock())
        app = office.app()
        async with app.router.lifespan_context(app):
            await office.says(app, {"approved": True}, taskId=task["id"])
    [held] = office.finance.tasks.owners().values()
    assert [state_name(t.status.state) for t in held.values()] == ["canceled"]


@pytest.mark.parametrize("kept", [False, True])
async def test_a_file_of_roots_makes_no_second_issuer(clock: Clock, tmp_path: Path,
                                                      kept: bool) -> None:
    """With her sessions in a file or not: who is suspended is refused at once, and her
    old root is dead, in this process and in the next one."""
    file = RevocationFile.create(tmp_path / "r.json") if kept else None
    issuer = MeridianIssuer(now=clock, kept=file)
    store = FileStore(tmp_path / "c.db")
    with issuer.recording(store.rows("issued", root_of, root_row)):
        old = chain_id(issuer.exchange(ADJUSTER_SESSION))
        assert issuer.revoked_id(old) == ""
        clock.advance(60)
        issuer.revoke(ADJUSTER, clock())
        assert "revoked" in issuer.revoked_id(old)
        assert ADJUSTER_SESSION not in issuer.sessions
    store.close()
    assert "revoked" in issuer.revoked_id(old)  # it goes on without its file
    if kept:
        store = FileStore(tmp_path / "c.db")
        again = MeridianIssuer(now=clock, kept=file)
        with again.recording(store.rows("issued", root_of, root_row)):
            assert again.subject_of(old) == ADJUSTER
            assert "revoked" in again.revoked_id(old)
            assert again.cancel_root(ADJUSTER)[0].claims == issuer.issued[old].claims
        store.close()


# D10, and D14: what a file says ---------------------------------------------------------

async def test_the_deployed_claims_keeps_no_signed_link_in_its_file(
        clock: Clock, tmp_path: Path) -> None:
    """The file names a root, its person and its claims. The link itself would pay, for
    whoever also holds Claims' key."""
    issuer = MeridianIssuer(now=clock)
    office = Office(clock, issuer, tmp_path / "c.db")
    app = office.app()
    async with app.router.lifespan_context(app):
        await office.says(app, SMALL)
        signatures = [link.sig for link in issuer.issued.values()]
    assert len(office.finance.paid) == 1 and signatures and all(signatures)
    assert {space for space, _, _ in rows_of(tmp_path / "c.db")} >= {"issued", "orders"}
    for space, text in texts_of(tmp_path / "c.db"):
        assert str(ADJUSTER_SESSION) not in text, space
        assert not [sig for sig in signatures if sig in text], space


async def test_no_chain_and_no_session_in_finances_file(clock: Clock,
                                                        tmp_path: Path) -> None:
    """A payment waits on Finance's approver, so its row in the file is there to read."""
    fed = Deployed(clock, tmp_path)
    await fed.start_claims()
    await fed.approved_at_claims("q")
    assert fed.finance.executor.waiting
    [link] = [w.config["configurable"]["delegation"][-1]
              for w in fed.finance.executor.waiting.values()]
    signatures = [link.sig, *(root.sig for root in fed.issuer.issued.values())]
    for store in fed.stores.values():
        store.close()
    assert "waiting" in {space for space, _, _ in rows_of(tmp_path / "finance.db")}
    for name in ("finance.db", "claims.db"):
        for space, text in texts_of(tmp_path / name):
            assert str(ADJUSTER_SESSION) not in text, (name, space)
            assert not [sig for sig in signatures if sig in text], (name, space)


# D11, and one task seen by another customer ---------------------------------------------

async def test_a_root_for_a_cancel_reads_nothing_even_narrowed(clock: Clock) -> None:
    """Claims mints its link under a cancel's root with no skill at all, so the last link
    says nothing about a cancel. The root still does."""
    issuer = MeridianIssuer(now=clock)
    finance = FinancePartner(release="2026.14", now=clock,
                             revocations=revocation_sources(issuer))
    got = await rpc(finance.app, "claims", claims_chain(
        "finance", "payments", "CLM-1001", issuer), "SendMessage", message(
        "pay_claim", data(claim_id="CLM-1001", amount=3_000.0, repair_estimate=3_000.0)))
    task_id = got.json()["result"]["task"]["id"]
    clock.advance(1)
    issuer.revoke(ADJUSTER, clock())  # Finance's copy of the list is a second old
    root = issuer.cancel_root(ADJUSTER)
    chain = (*root, mint(root, KEYS["claims"], "claims", "finance", Grant(
        frozenset(), frozenset(), 0, frozenset({task_id})), frozenset({"CLM-1001"})))
    for method in ("GetTask", "SubscribeToTask"):
        assert "for a cancel alone" in refusal(
            await rpc(finance.app, "claims", chain, method, {"id": task_id}))
    listed = await rpc(finance.app, "claims", chain, "ListTasks", {})
    assert refusal(listed) and task_id not in listed.text
    done = await rpc(finance.app, "claims", chain, "CancelTask", {"id": task_id})
    assert done.json()["result"]["status"]["state"] == "TASK_STATE_CANCELED"


@pytest.mark.parametrize("spelling", ["taskId", "task_id"])
async def test_another_insurer_reaches_nothing_of_a_task(clock: Clock,
                                                         spelling: str) -> None:
    """Every method, in both spellings, at the one partner with two customers."""
    northgate = NorthgatePartner(now=clock, push=httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(200))))
    ours = claims_chain(issuer=MeridianIssuer(now=clock))
    got = await rpc(northgate.app, "claims", ours, "SendMessage", message(
        "estimate_repair", data(claim_id="CLM-1002", damaged_parts=["bumper"])))
    task = got.json()["result"]["task"]
    on_it = {spelling: task["id"]}
    in_it = {spelling.replace("task", "context"): task["contextId"]}
    config = {**on_it, "id": "x"}
    calls: list[tuple[str, dict[str, Any]]] = [
        ("GetTask", {"id": task["id"]}), ("CancelTask", {"id": task["id"]}),
        ("SubscribeToTask", {"id": task["id"]}), ("tasks/get", {"id": task["id"]}),
        ("CreateTaskPushNotificationConfig",
         {**config, "url": "http://claims.example.test/push/t/s"}),
        ("GetTaskPushNotificationConfig", config),
        ("ListTaskPushNotificationConfigs", on_it),
        ("DeleteTaskPushNotificationConfig", config),
        ("SendMessage", message("estimate_repair", data(claim_id="CLM-1002"), **on_it)),
        ("SendStreamingMessage", message("estimate_repair", data(), **on_it)),
        ("message/send", message("estimate_repair", data(), **on_it)),
        ("SendMessage", message("estimate_repair", data(
            claim_id="CLM-1002", damaged_parts=["door"]), **in_it))]
    lists: list[dict[str, Any]] = [
        {}, {"pageSize": 1}, {"page_size": 100, "includeArtifacts": True}, in_it]
    for theirs in (insurer_b_chain(), insurer_b_chain(claims=("CLM-1002",)),
                   insurer_b_chain(subject=ADJUSTER, claims=("CLM-1002",))):
        for method, params in calls:
            back = await rpc(northgate.app, "insurer-b", theirs, method, params)
            assert refusal(back) and "bumper" not in back.text, (method, back.text)
        for params in lists:
            back = await rpc(northgate.app, "insurer-b", theirs, "ListTasks", params)
            assert task["id"] not in back.text, back.text
    after = await rpc(northgate.app, "claims", ours, "GetTask", {"id": task["id"]})
    assert after.json()["result"]["status"]["state"] == task["status"]["state"]


# D14: what outlives a restart, and an agreement that ends -------------------------------

async def test_a_conversation_keeps_its_owner_across_a_restart(clock: Clock,
                                                               tmp_path: Path) -> None:
    """Finance's file says whose it is: its own sender goes on in it, for its own claim,
    and an order for another claim does not join it."""
    wired = Wired(clock, store=FileStore(tmp_path / "f.db"))
    first = await wired.order(2_000.0)
    assert wired.finance.store
    wired.finance.store.close()
    wired.finance = FinancePartner(
        release="2026.14", now=clock, store=FileStore(tmp_path / "f.db"),
        revocations=revocation_sources(wired.issuer))
    joins = {"contextId": first["contextId"]}
    other = await wired.call("SendMessage", message("pay_claim", data(
        claim_id="CLM-1002", amount=100.0, repair_estimate=100.0), **joins),
        claims_chain("finance", "payments", "CLM-1002", wired.issuer))
    assert other.status_code == 403 and "conversation" in refusal(other)
    second = await wired.order(1_000.0, **joins)
    assert second["contextId"] == first["contextId"] and len(wired.finance.paid) == 2


async def test_an_address_is_not_rung_once_its_agreement_has_ended(clock: Clock) -> None:
    """It was agreed when the caller left it. The next push looks again."""
    rung: list[str] = []

    def answers(request: httpx.Request) -> httpx.Response:
        rung.append(str(request.url))
        return httpx.Response(202)

    wired = Wired(clock, push=httpx.AsyncClient(transport=httpx.MockTransport(answers)))
    order = message("pay_claim", data(claim_id="CLM-1001", amount=3_000.0,
                                      repair_estimate=3_000.0))
    got = await wired.call("SendMessage", {**order, "configuration": {
        "taskPushNotificationConfig": {"url": "http://claims.example.test/push/t/s"}}})
    task = got.json()["result"]["task"]
    await wired.yes(task)
    await asyncio.sleep(0.05)
    before = len(rung)
    assert before and wired.finance.pushing
    wired.finance.pushing[0].agreed = {}  # type: ignore[attr-defined]
    assert await wired.finance.approve(task["id"], FA_12) == "ok"
    await asyncio.sleep(0.05)
    assert len(wired.finance.paid) == 1 and len(rung) == before
