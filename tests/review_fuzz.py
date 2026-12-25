"""Independent review of the v1.1 repairs: random histories of one claim's payment, with
crashes, lost answers, restarts of either side from its file, long waits, two threads,
replays and cancels. A claim is paid once at most, never after Finance said "canceled",
and, when nobody cancelled and nothing was refused, it can still be paid in the end."""

import random
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from a2a.server.context import ServerCallContext
from a2a.types import CancelTaskRequest
from langgraph.types import Command

import seamkit.ledger
from meridian.drill import T0
from meridian.identity import MANAGER_SESSION
from meridian.samples import clean_claim
from seamkit.approval import encode_approval
from seamkit.drill import Clock
from seamkit.errors import SeamError
from tests.test_ch12_retries import Crash, handler_of
from tests.test_v11_money_restart import Deployed
from tests.wire import thread

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> Iterator[Clock]:
    shared = Clock(T0)
    monkeypatch.setattr(seamkit.ledger, "CLOCK", shared)
    yield shared


class History:
    def __init__(self, clock: Clock, at: Path, seed: int) -> None:
        self.rng, self.clock = random.Random(seed), clock
        self.release = self.rng.choice(["2026.14", "2026.14", "2026.15"])
        self.fed = Deployed(clock, at, self.release)
        self.amount = self.rng.choice([2_000.0, 3_000.0])
        self.log: list[str] = []
        self.canceled = False
        self.calm = False
        self.started: set[str] = set()

    async def begin(self) -> None:
        self.graph = await self.fed.start_claims()
        inner = self.fed.pay.handle_async_request

        async def rough(request: httpx.Request) -> httpx.Response:
            fate = "" if self.calm else self.rng.choice(
                ["", "", "", "lost", "never", "crash", "early"])
            if fate == "never":
                raise httpx.ConnectError("refused", request=request)
            if fate == "early":
                raise Crash("before the request left")
            answer = await inner(request)
            if fate == "lost":
                raise httpx.ReadTimeout("lost", request=request)
            if fate == "crash":
                raise Crash("after the request arrived")
            return answer

        if not hasattr(self, "rough"):
            self.rough = rough
            self.fed.pay.handle_async_request = rough  # type: ignore[method-assign]

    async def claims(self, value: Any, tid: str) -> str:
        try:
            out = await self.graph.ainvoke(value, thread(tid))
            said = "asking" if "__interrupt__" in out else str(out.get("decision"))
        except SeamError as exc:
            said = f"{type(exc).__name__}: {exc.detail}"
        except Crash:
            said = "crash"
            await self.restart_claims()
        except Exception as exc:  # anything untyped is worth a line
            said = f"untyped {exc!r}"
        self.log.append(f"{tid}: {said}")
        return said

    async def restart_claims(self) -> None:
        calm, self.calm = self.calm, True
        self.graph = await self.fed.start_claims()
        self.calm = calm
        self.log.append("claims restarted")

    async def go_on(self, tid: str) -> str:
        """Whatever the thread needs next, as its people would do it."""
        if tid not in self.started:
            self.started.add(tid)
            return await self.claims({**clean_claim(), "amount": self.amount}, tid)
        head = await self.graph.aget_state(thread(tid))
        if not head.values:
            return await self.claims({**clean_claim(), "amount": self.amount}, tid)
        if head.interrupts:
            asked = head.interrupts[0].value
            signed = self.fed.issuer.approve(
                MANAGER_SESSION, str(asked["task_id"]), str(asked["claim_id"]),
                float(asked["amount"]), str(asked["asked"]))
            return await self.claims(Command(resume={
                "approved": True, "approval": encode_approval(signed)}), tid)
        return await self.claims(None, tid)

    async def approve(self) -> None:
        for task_id in list(self.fed.finance.executor.waiting):
            try:
                said = await self.fed.finance.approve(task_id, "finance:fa-12")
            except SeamError as exc:
                said = exc.detail
            self.log.append(f"finance yes: {said}")

    async def cancel(self) -> None:
        for held in self.fed.finance._held_tasks().values():
            for task_id in list(held):
                try:
                    back = await handler_of(self.fed.finance).on_cancel_task(
                        CancelTaskRequest(id=task_id), ServerCallContext())
                    state = seamkit.ledger.state_name(back.status.state) if back else ""
                    self.canceled |= state == "canceled"
                    self.log.append(f"cancel: {state}")
                except Exception as exc:
                    self.log.append(f"cancel: {type(exc).__name__}")

    async def step(self) -> None:
        do = self.rng.choice(["a", "a", "a", "b", "yes", "yes", "finance", "claims",
                              "wait", "replay", "cancel"])
        if do in "ab":
            await self.go_on(do)
        elif do == "yes":
            await self.approve()
        elif do == "finance":
            self.fed.start_finance()
            self.log.append("finance restarted")
        elif do == "claims":
            await self.restart_claims()
        elif do == "wait":
            self.clock.advance(self.rng.choice([5, 60, 1_200, 7_200]))
        elif do == "cancel" and self.rng.random() < 0.3:
            await self.cancel()
        elif do == "replay":
            past = [s async for s in self.graph.aget_state_history(thread("a"))]
            if past:
                at = self.rng.choice(past).config["configurable"]
                try:
                    await self.graph.ainvoke(None, {"configurable": {
                        **thread("a")["configurable"], **at}})
                    self.log.append("replay ran")
                except Crash:
                    await self.restart_claims()
                except Exception as exc:
                    self.log.append(f"replay: {type(exc).__name__}")


@pytest.mark.parametrize("block", range(4))
async def test_random_histories(clock: Clock, tmp_path: Path, block: int) -> None:
    unpaid = []
    for seed in range(block * 5, block * 5 + 5):
        where = tmp_path / str(seed)
        where.mkdir()
        history = History(clock, where, seed)
        await history.begin()
        for _ in range(14):
            await history.step()
            paid = history.fed.finance.paid
            assert len(paid) <= 1, (seed, history.log)
            assert not (history.canceled and paid), (seed, history.log)
        history.calm = True
        said = ""
        for _ in range(12):
            said = await history.go_on("a")
            await history.approve()
            if said == "paid":
                break
        paid = history.fed.finance.paid
        assert len(paid) <= 1 and not (history.canceled and paid), (seed, history.log)
        if not history.canceled and (said != "paid" or not paid):
            unpaid.append((seed, history.amount, len(paid), history.log[-14:]))
        print("seed", seed, history.amount, "paid", len(paid), "canceled",
              history.canceled, "ends", said, len(history.log), "steps")
        for store in history.fed.stores.values():
            store.close()
    assert not unpaid, "\n".join(str(u) for u in unpaid)
