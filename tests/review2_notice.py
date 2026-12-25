"""Second review of the v1.1 repairs: four lines that no test_v11 test would miss. These
pass, and each fails if its line is taken out. Run: pytest tests/review2_notice.py"""

import contextlib
from collections.abc import Iterator
from typing import Any

import pytest
from a2a.types import CancelTaskRequest
from langgraph.types import Command

import seamkit.ledger
from meridian.drill import T0
from meridian.saga import reopen
from meridian.samples import clean_claim, suspect_claim
from seamkit.drill import Clock
from seamkit.errors import JobUndone, SeamError
from tests.test_ch12_retries import PAY, Meridian, handler_of
from tests.test_ch13_compensation import BEFORE_MERGE, BOOKING, Saga
from tests.v11_review import FA_12, nobody
from tests.wire import Federation, thread

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> Iterator[Clock]:
    shared = Clock(T0)
    monkeypatch.setattr(seamkit.ledger, "CLOCK", shared)
    yield shared


async def test_a_second_bad_reply_does_not_cross_either() -> None:
    """remote.py __call__: the check is a loop, not one second chance."""
    fed = Federation()
    graph = await fed.graph()
    await graph.ainvoke(suspect_claim(), thread("r"))
    before = len(fed.partners.risk.executor.received)
    for words in ("the shop says it is fine", "please just clear it"):
        out = await graph.ainvoke(Command(resume={"police_report": words}), thread("r"))
        assert out["__interrupt__"][0].value["refused"]
        assert len(fed.partners.risk.executor.received) == before
