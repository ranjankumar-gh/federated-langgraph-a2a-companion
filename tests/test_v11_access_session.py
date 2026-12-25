"""A2 (Chapter 6): the adjuster's session reaches no checkpoint. LangGraph copies every
plain value of a run's settings into its checkpoints' metadata, and no object."""

import logging
from typing import Any

import httpx
import pytest
from langgraph.checkpoint.memory import InMemorySaver

from meridian.claims_server import CLAIMS_URL, claims_agent
from meridian.federated import A2APartners, connect_partners
from meridian.identity import ADJUSTER_SESSION, MeridianIssuer
from meridian.samples import clean_claim, suspect_claim
from seamkit.delegation import as_peer
from seamkit.errors import DelegationRefused
from tests.v11_access import data, message, result
from tests.wire import Federation, as_run, thread

pytestmark = pytest.mark.anyio

TOKEN = "session-adj-117"  # her bearer token, as the portal sends it


def everything(saver: InMemorySaver) -> str:
    """All that a saver holds: checkpoints, metadata, values and pending writes."""
    held = [*saver.list(None)]
    assert held
    return repr((held, dict(saver.storage), dict(saver.writes), dict(saver.blobs)))


async def test_no_checkpoint_of_a_claims_run_holds_her_session() -> None:
    saver = InMemorySaver()
    graph = await Federation().graph(checkpointer=saver)
    out = await graph.ainvoke(clean_claim(), thread("s1"))
    assert out["decision"] == "paid"  # so the run did have her authority
    assert TOKEN not in everything(saver)


async def test_no_checkpoint_of_the_intake_holds_the_portals_token() -> None:
    agent = claims_agent(await connect_partners(A2APartners().apps()))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(
            app=as_peer(agent.app, "adjuster-portal")), base_url=CLAIMS_URL) as http:
        answer = await http.post("/", headers={
            "Authorization": f"Bearer {TOKEN}", "A2A-Version": "1.0"}, json={
            "jsonrpc": "2.0", "id": "1", "method": "SendMessage",
            "params": message("settle_claim", data(**clean_claim()))})
    assert result(answer)["task"]["artifacts"][0]["parts"][0]["data"][
        "decision"] == "paid"
    saver = agent.executor.graph.checkpointer
    assert isinstance(saver, InMemorySaver) and TOKEN not in everything(saver)


async def test_a_run_with_a_plain_session_is_refused_and_told_why() -> None:
    fed = Federation()
    graph = await fed.graph(checkpointer=InMemorySaver())
    plain: Any = {"configurable": {"thread_id": "s2", "session": TOKEN}}
    with pytest.raises(DelegationRefused, match="plain text"):
        await graph.ainvoke(suspect_claim(), plain)
    assert all(log == [] for log in (fed.partners.risk.guard.log,
                                     fed.partners.northgate.guard.log))


def test_a_session_does_not_print_itself(caplog: pytest.LogCaptureFixture) -> None:
    config = thread("s3")
    assert TOKEN not in repr(ADJUSTER_SESSION) and TOKEN not in repr(config)
    with caplog.at_level(logging.INFO):
        logging.getLogger("a-test").info("a run started: %s", config)
    assert TOKEN not in caplog.text


def test_a_caller_with_no_token_has_no_session() -> None:
    from a2a.server.context import ServerCallContext

    from meridian.claims_server import session_of
    assert session_of(ServerCallContext()) == {}
    with as_run({"configurable": {"thread_id": "s4"}}), pytest.raises(DelegationRefused):
        MeridianIssuer().run_chain()
