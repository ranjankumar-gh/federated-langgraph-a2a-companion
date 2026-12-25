"""A9 (Chapters 11 and 14): junk doesn't use up a partner's turns at Claims' receiver.
The token is looked at first, and only a push that carries it is counted."""

import httpx
import pytest

from seamkit.drill import Clock
from seamkit.breaker import BreakerPolicy, SeamBreaker
from seamkit.push import TOKEN_HEADER, RateLimit, push_token, receiver
from tests.test_ch11_delivery import (
    KEY,
    MINUTE,
    RECEIVER,
    SEAM,
    Pushed,
    clock,
    forged,
    post,
)

__all__ = ["clock"]  # the fixture

pytestmark = pytest.mark.anyio

FLOOD = BreakerPolicy(late_seconds=60.0, failures=10, window_seconds=180,
                      open_seconds=600, trial="estimate_repair", max_in_flight=1_000,
                      mode="hold")


async def test_junk_does_not_keep_out_the_partners_real_push(clock: Clock) -> None:
    meridian = Pushed(clock)
    _, queue = await meridian.start()
    entry = await meridian.order("clm-1002")
    limit = RateLimit(20, MINUTE, clock)
    flood = SeamBreaker(SEAM, "Northgate", "estimate_repair", FLOOD)
    meridian.late.app = receiver(KEY, queue, limit, flood={SEAM: flood})
    real = push_token(KEY, SEAM, entry["idempotency_key"])
    for n in range(100):  # far past the limit, and far past what opens the breaker
        junk = await post(meridian, "junk", forged(entry),
                          "clm-1002" if n % 2 else f"nobody-{n}")
        assert junk.status_code == 401
    assert flood.state == "closed" and not limit.seen.get(SEAM)
    assert (await post(meridian, real, forged(entry))).status_code == 202


async def test_a_partner_that_floods_with_its_own_token_is_still_limited(
        clock: Clock) -> None:
    meridian = Pushed(clock)
    _, queue = await meridian.start()
    entry = await meridian.order("clm-1002")
    meridian.late.app = receiver(KEY, queue, RateLimit(20, MINUTE, clock))
    real = push_token(KEY, SEAM, entry["idempotency_key"])
    statuses = [(await post(meridian, real, forged(entry))).status_code
                for _ in range(25)]
    assert statuses == [202] * 20 + [429] * 5


async def test_a_token_that_is_not_text_is_junk_and_not_a_crash(clock: Clock) -> None:
    meridian = Pushed(clock)
    _, queue = await meridian.start()
    entry = await meridian.order("clm-1002")
    meridian.late.app = receiver(KEY, queue, RateLimit(20, MINUTE, clock))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=meridian.late),
                                 base_url=RECEIVER) as http:
        answer = await http.post(f"/push/clm-1002/{SEAM}", content=forged(entry),
                                 headers=[(TOKEN_HEADER.encode(), b"\xe9\xff")])
    assert answer.status_code == 401
