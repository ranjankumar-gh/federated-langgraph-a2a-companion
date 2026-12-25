"""v1.1 after the review: random histories of one claim's payment. Answers are lost,
either side dies and starts again from its file, time passes, two threads run the claim,
one is replayed, and the task is cancelled. The claim is paid once at most, never on a
task that Finance called off, and in the end somebody can always have it paid."""

import contextlib
import random
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from a2a.types import CancelTaskRequest
from a2a.utils.errors import TaskNotCancelableError
from langgraph.types import Command

import seamkit.ledger
from meridian.drill import T0
from meridian.identity import MANAGER_SESSION
from meridian.samples import clean_claim
from seamkit.approval import encode_approval
from seamkit.drill import Clock
from seamkit.errors import SeamError
from seamkit.ledger import state_name
from tests.test_ch12_retries import Crash, handler_of
from tests.test_v11_money_restart import Deployed
from tests.v11_review import FA_12, nobody
from tests.wire import thread

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> Iterator[Clock]:
    """One clock for every owner: Meridian's issuer, the partners, and the ledger."""
    shared = Clock(T0)
    monkeypatch.setattr(seamkit.ledger, "CLOCK", shared)
    yield shared


class History:
    """One claim, and everything that happens to it, drawn from one seed."""

    def __init__(self, clock: Clock, at: Path, seed: int) -> None:
        self.rng, self.clock = random.Random(seed), clock
        self.fed = Deployed(clock, at, self.rng.choice(["2026.14", "2026.14", "2026.15"]))
        self.claim: Any = {**clean_claim(), "amount": self.rng.choice([2_000.0, 3_000.0])}
        self.log: list[str] = [f"seed {seed}"]
        self.called_off: set[str] = set()
        self.calm = True  # nothing is lost and nobody dies
        self.inner = self.fed.pay.handle_async_request
        self.fed.pay.handle_async_request = self.rough  # type: ignore[method-assign]

    async def rough(self, request: httpx.Request) -> httpx.Response:
        fate = "" if self.calm else self.rng.choice(
            ["", "", "", "lost", "never", "crash", "early"])
        if fate == "never":
            raise httpx.ConnectError("refused", request=request)
        if fate == "early":
            raise Crash("before the request left")
        answer = await self.inner(request)
        if fate == "lost":
            raise httpx.ReadTimeout("lost", request=request)
        if fate == "crash":
            raise Crash("after the request arrived")
        return answer

    async def restart_claims(self) -> None:
        calm, self.calm = self.calm, True
        self.graph = await self.fed.start_claims()
        self.calm = calm

    async def runs(self, value: Any, config: Any) -> str:
        """How one run of the claim ends: "paid", "asking", or an error's name."""
        said = "crash"
        try:
            out = await self.graph.ainvoke(value, config)
            said = "asking" if "__interrupt__" in out else str(out.get("decision"))
        except SeamError as exc:
            said = f"{type(exc).__name__}: {exc.detail}"
        except Crash:
            await self.restart_claims()
        self.log.append(f"{config['configurable']['thread_id']}: {said}")
        return said

    async def goes_on(self, tid: str) -> str:
        """Whatever the thread needs next, as its people would do it."""
        head = await self.graph.aget_state(thread(tid))
        value: Any = None if head.values else self.claim
        if head.interrupts:
            asked = head.interrupts[0].value
            signed = self.fed.issuer.approve(
                MANAGER_SESSION, str(asked["task_id"]), str(asked["claim_id"]),
                float(asked["amount"]), str(asked["asked"]))
            value = Command(resume={"approved": True,
                                    "approval": encode_approval(signed)})
        return await self.runs(value, thread(tid))

    async def finance_approves(self) -> None:
        for task_id in list(self.fed.finance.executor.waiting):
            with contextlib.suppress(SeamError):
                self.log.append(await self.fed.finance.approve(task_id, FA_12))

    async def cancels(self) -> None:
        for held in self.fed.finance.tasks.owners().values():
            for task_id in list(held):
                with contextlib.suppress(TaskNotCancelableError):
                    back = await handler_of(self.fed.finance).on_cancel_task(
                        CancelTaskRequest(id=task_id), nobody())
                    if back and state_name(back.status.state) == "canceled":
                        self.called_off.add(task_id)
                        self.log.append("canceled")

    async def replays(self) -> None:
        past = [s async for s in self.graph.aget_state_history(thread("a"))]
        if past:
            at = self.rng.choice(past).config["configurable"]
            await self.runs(None, {"configurable": {**thread("a")["configurable"], **at}})

    async def step(self) -> None:
        do = self.rng.choice(["a", "a", "a", "b", "yes", "yes", "finance", "claims",
                              "wait", "replay", "cancel"])
        self.log.append(do)
        if do in ("a", "b"):
            await self.goes_on(do)
        elif do == "yes":
            await self.finance_approves()
        elif do == "finance":
            self.fed.start_finance()
        elif do == "claims":
            await self.restart_claims()
        elif do == "wait":
            self.clock.advance(self.rng.choice([5, 60, 1_200, 7_200]))
        elif do == "replay":
            await self.replays()
        elif self.rng.random() < 0.3:
            await self.cancels()

    def check(self) -> None:
        paid = self.fed.finance.paid
        assert len(paid) <= 1, self.log
        assert not self.called_off & {p["task_id"] for p in paid}, self.log

    async def settles(self) -> str:
        """Things calm down. Thread "a" is carried on, and if its order was called off, a
        new run of the claim orders again."""
        self.calm, said, tid = True, "", "a"
        for n in range(16):
            said = await self.goes_on(tid)
            await self.finance_approves()
            self.check()
            if said == "paid":
                break
            if said.startswith("PartnerFailed"):
                tid = f"new-{n}"
        return said


@pytest.mark.parametrize("seed", [5, 8, 9, 11, 16, 24, 33, 37])
async def test_a_random_history_pays_a_claim_once(clock: Clock, tmp_path: Path,
                                                  seed: int) -> None:
    history = History(clock, tmp_path, seed)
    await history.restart_claims()
    history.calm = False
    for _ in range(14):
        await history.step()
        history.check()
    assert await history.settles() == "paid", history.log
    assert len(history.fed.finance.paid) == 1
    for store in history.fed.stores.values():
        store.close()
