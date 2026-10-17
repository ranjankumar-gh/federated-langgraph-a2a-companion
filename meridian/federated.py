"""Meridian federated over A2A: Chapter 1's graph with three RemoteAgentNodes.

build_graph and claims_intake are Chapter 1's, unchanged except for the removed
fraud_score default. Only the workers mapping differs: each worker is now a node that
sends one A2A task to a partner's server.

Every partner connection carries a DelegationAuth: each call mints a link under the
run's chain, scoped by the seam's grant, and sends the chain. The chain's root comes
from Meridian's issuer, exchanged from the adjuster's session the run carries.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import httpx
from langgraph.checkpoint.base import BaseCheckpointSaver
from starlette.types import ASGIApp

from meridian.finance_server import FINANCE_URL, FinancePartner
from meridian.identity import CLAIMS_ISSUER, KEYS, MeridianIssuer
from meridian.inprocess import ClaimGraph, build_graph
from meridian.risk_server import RISK_URL, RiskPartner
from northgate.server import NORTHGATE_URL, NorthgatePartner
from seamkit.delegation import DelegationAuth, Grant, as_peer, chain_id
from seamkit.inventory import SeamInventory
from seamkit.remote import (
    CrossingRecord,
    PartnerConnection,
    RemoteAgentNode,
    SeamSpec,
    connect,
    log_crossing,
)

SEAMS: dict[str, SeamSpec] = {
    "fraud_screening": SeamSpec(
        "fraud_screening", "Risk", "screen_fraud",
        sends=("claim_id", "amount", "days_to_report", "prior_claims"),
        receives={"fraud_score": "fraud_score"},
        asks_caller=True),  # Risk's police-report question goes to a Claims adjuster
    "repair_estimate": SeamSpec(
        "repair_estimate", "Northgate", "estimate_repair",
        sends=("claim_id", "damaged_parts"),
        receives={"estimate": "repair_estimate"}),
    "payments": SeamSpec(
        "payments", "Finance", "pay_claim",
        sends=("claim_id", "amount", "repair_estimate"),
        receives={"payment_ref": "payment_ref"}),
}

# The owner map the seam inventory reads, derived from the seams rather than retyped.
OWNERS_A2A = {"claims_intake": "Claims", **{s.name: s.owner for s in SEAMS.values()}}

# What each seam's link grants: the seam's own skill and the fields it sends, plus what
# the partner may pass on, and how many hops below it. Risk may ask Northgate for the
# estimate history of the claim it is screening, once; nobody else may delegate.
GRANTS: dict[str, Grant] = {
    "fraud_screening": Grant(
        frozenset({"screen_fraud", "estimate_history"}),
        frozenset(SEAMS["fraud_screening"].sends) | {"police_report"}, hops=1),
    "repair_estimate": Grant(frozenset({"estimate_repair"}),
                             frozenset(SEAMS["repair_estimate"].sends), hops=0),
    "payments": Grant(frozenset({"pay_claim"}),
                      frozenset(SEAMS["payments"].sends), hops=0),
}


@dataclass
class A2APartners:
    """The three partner deployments, each an ASGI app with its own state."""

    risk: RiskPartner = field(default_factory=RiskPartner)
    northgate: NorthgatePartner = field(default_factory=NorthgatePartner)
    finance: FinancePartner = field(default_factory=FinancePartner)

    def __post_init__(self) -> None:
        self.risk.peers["northgate"] = (NORTHGATE_URL, self.northgate.app)

    def apps(self) -> dict[str, tuple[str, ASGIApp]]:
        return {"fraud_screening": (RISK_URL, self.risk.app),
                "repair_estimate": (NORTHGATE_URL, self.northgate.app),
                "payments": (FINANCE_URL, self.finance.app)}


def in_process_http(url: str, app: ASGIApp, workload: str) -> httpx.AsyncClient:
    """The real SDK client over an ASGI transport: the full wire, no sockets.

    `workload` is the identity an mTLS terminator would pass the partner's server.
    """
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=as_peer(app, workload)),
                             base_url=url)


async def connect_partners(
        apps: Mapping[str, tuple[str, ASGIApp]],
        http: Mapping[str, httpx.AsyncClient] | None = None,
        issuer: MeridianIssuer = CLAIMS_ISSUER,
) -> dict[str, PartnerConnection]:
    """Fetch each partner's card, build a client, and make every call carry a chain.

    `http` overrides a transport. Claims never sends a credential of its own: each call
    mints a link for that seam under the root the issuer exchanged for this run.
    """
    out: dict[str, PartnerConnection] = {}
    for seam, (url, app) in apps.items():
        client = (http or {}).get(seam) or in_process_http(url, app, "claims")
        out[seam] = conn = await connect(url, client)
        client.auth = DelegationAuth("claims", KEYS["claims"],
                                     SEAMS[seam].owner.lower(), GRANTS[seam],
                                     issuer.run_chain, conn.card)
    return out


def with_authority(inventory: SeamInventory,
                   grants: Mapping[str, Grant] = GRANTS) -> SeamInventory:
    """Fill each seam's authority answer from its grant, never by hand."""
    for entry in inventory.entries:
        grant = grants.get(entry.callee)
        if grant is not None:
            onward = sorted(grant.skills - {SEAMS[entry.callee].skill})
            entry.answers["authority"] = (
                f"chain for {SEAMS[entry.callee].skill}"
                + (f", may pass on {', '.join(onward)}" if onward else "")
                + f"; {grant.hops} hop(s) below")
    return inventory


def run_chain_id(issuer: MeridianIssuer = CLAIMS_ISSUER) -> str:
    """What a ledger entry records as its authority: the run's chain, by id."""
    return chain_id(issuer.run_chain())


def a2a_workers(connections: Mapping[str, PartnerConnection],
                log: Callable[[CrossingRecord], None] = log_crossing,
                seams: Mapping[str, SeamSpec] = SEAMS,
                ) -> dict[str, RemoteAgentNode]:
    return {name: RemoteAgentNode(spec, connections[name], log, run_chain_id)
            for name, spec in seams.items()}


def build_a2a_graph(connections: Mapping[str, PartnerConnection],
                    checkpointer: BaseCheckpointSaver[Any] | None = None,
                    log: Callable[[CrossingRecord], None] = log_crossing,
                    seams: Mapping[str, SeamSpec] = SEAMS,
                    ) -> ClaimGraph:
    return build_graph(a2a_workers(connections, log, seams), checkpointer)


__all__ = ["GRANTS", "with_authority", "OWNERS_A2A", "SEAMS", "A2APartners",
           "CrossingRecord", "build_a2a_graph",
           "connect_partners", "in_process_http"]
