"""A7 (Chapter 6): every way to send gets the same check, and a method with none is
refused."""

import httpx
import pytest

from northgate.server import NorthgatePartner
from seamkit.delegation import HEADER, as_peer, encode
from tests.v11_access import claims_chain, data, message, refusal, risk_chain, rpc

pytestmark = pytest.mark.anyio


def streaming() -> NorthgatePartner:
    """Northgate with streaming turned on in its card, which is all that opens it."""
    northgate = NorthgatePartner()
    northgate.card.capabilities.streaming = True
    return northgate


async def test_a_streamed_send_is_checked_like_any_other() -> None:
    northgate = streaming()
    book = await rpc(northgate.app, "risk", risk_chain(), "SendStreamingMessage",
                     message("estimate_history", data(shop="SHOP-7")))
    assert book.status_code == 403 and "fields ['shop'] not granted" in refusal(book)
    assert northgate.executor.received == []
    mine = await rpc(northgate.app, "risk", risk_chain(), "SendStreamingMessage",
                     message("estimate_history", data(claim_id="CLM-1002")))
    assert mine.status_code == 200 and "SHOP-7" in mine.text  # what it may ask, it gets


async def test_a_streamed_send_carries_one_data_part_too() -> None:
    northgate = streaming()
    two = await rpc(northgate.app, "risk", risk_chain(), "SendStreamingMessage",
                    message("estimate_history", data(claim_id="CLM-1002"),
                            data(shop="SHOP-7")))
    assert two.status_code == 403 and northgate.executor.received == []


async def test_a_method_with_no_check_is_refused() -> None:
    northgate = NorthgatePartner()
    for method in ("GetExtendedAgentCard", "message/send", ""):
        answer = await rpc(northgate.app, "claims", claims_chain(), method, {})
        assert answer.status_code == 403 and "no check for" in refusal(answer)
    log = northgate.guard.log
    assert all("no check for" in entry["refused"] for entry in log) and len(log) == 3


@pytest.mark.parametrize("body", [b"", b"not json", b"[]", b'"text"',
                                  b'{"method": "SendMessage", "params": []}',
                                  b'{"method": "SendMessage", "params": {"message": 1}}'])
async def test_a_body_the_guard_cannot_read_is_a_typed_refusal(body: bytes) -> None:
    northgate = NorthgatePartner()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(
            app=as_peer(northgate.app, "claims")), base_url="http://n.test/") as http:
        answer = await http.post("/", content=body,
                                 headers={HEADER: encode(claims_chain())})
    assert answer.status_code == 403 and refusal(answer)
    assert northgate.guard.log[-1]["refused"]
