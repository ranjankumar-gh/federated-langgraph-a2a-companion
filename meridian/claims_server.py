"""Claims intake exposed as an A2A agent: the mapping seen from the server side.

The same GraphExecutor that serves Risk serves the Claims graph. A caller's contextId
becomes a Claims thread_id; a Claims interrupt (Risk's police-report question, passed up
by RemoteAgentNode) becomes input-required to that caller; the decision is the artifact.

Claims is where every Meridian chain starts. Its caller, the adjuster's portal, presents
her session as a bearer token; the executor hands it to the run, and the first partner
call exchanges it at Meridian's issuer for the chain's root.

The lifespan opens the partner connections when the app starts and closes their HTTP
clients when it stops, so a cold start fetches every partner card once, not per claim.
"""

from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from a2a.server.context import ServerCallContext
from a2a.types import AgentCard
from langgraph.checkpoint.memory import InMemorySaver
from starlette.applications import Starlette
from starlette.types import ASGIApp

from meridian.federated import build_a2a_graph, connect_partners
from meridian.identity import (
    CLAIMS_ISSUER,
    MeridianIssuer,
    Session,
    root_of,
    root_row,
)
from seamkit.jobs import OrderBook
from seamkit.remote import PartnerConnection
from seamkit.server import GraphExecutor, a2a_app, agent_card
from seamkit.store import EndedStays, FileSaver, FileStore, FileTaskStore

CLAIMS_URL = "http://claims.meridian.test/"


def claim_artifact(out: dict[str, Any]) -> dict[str, Any]:
    keep = ("claim_id", "decision", "payment_ref")
    return {k: out[k] for k in keep if k in out}


@dataclass
class ClaimsAgent:
    card: AgentCard
    executor: GraphExecutor
    app: Starlette


def session_of(call: ServerCallContext) -> dict[str, Any]:
    """The adjuster's session, from the portal's bearer token, for the run's config."""
    headers: dict[str, str] = call.state.get("headers", {})
    token = headers.get("authorization", "").removeprefix("Bearer ")
    return {"session": Session(token)} if token else {}


def claims_agent(connections: Mapping[str, PartnerConnection],
                 store: FileStore | None = None,
                 issuer: MeridianIssuer = CLAIMS_ISSUER) -> ClaimsAgent:
    """`store` keeps the threads, the tasks and the orders in a file. Without one they
    are gone with the process, which is for tests."""
    graph = build_a2a_graph(connections, FileSaver(store) if store else InMemorySaver(),
                            issuer=issuer, orders=OrderBook(
                                store.rows("orders"), store.rows("undone"))
                            if store else None)
    tasks = FileTaskStore(store) if store else EndedStays()
    executor = GraphExecutor(graph, "claim_decision", to_input=dict,
                             to_artifact=claim_artifact, configure=session_of,
                             store=tasks)
    card = agent_card("Meridian claims intake", CLAIMS_URL, "2026.10",
                      {"settle_claim": "Screen, estimate, and pay or refer one claim"})
    return ClaimsAgent(card, executor, a2a_app(card, executor, store=tasks))


def claims_app(partner_apps: Mapping[str, tuple[str, ASGIApp]],
               data: Path | None = None,
               issuer: MeridianIssuer = CLAIMS_ISSUER) -> Starlette:
    """The deployable shape: partners connect in the lifespan, once per process.

    `data` is the file Claims keeps its state in. A deployment that pays money names
    one: without it a restart forgets every order that is on its way.
    """
    holder: dict[str, ClaimsAgent] = {}

    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        store = FileStore(data) if data else None
        # The roots it issued, so that an open task's chain is known after a restart
        known = (issuer.recording(store.rows("issued", root_of, root_row)) if store
                 else nullcontext())
        try:
            with known:
                connections = await connect_partners(partner_apps, issuer=issuer)
                holder["agent"] = claims_agent(connections, store, issuer)
                app.mount("/", holder["agent"].app)
                try:
                    yield
                finally:
                    for conn in connections.values():
                        await conn.client.close()
        finally:
            if store:
                store.close()

    return Starlette(lifespan=lifespan)
