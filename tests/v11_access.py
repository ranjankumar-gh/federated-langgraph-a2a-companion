"""Plumbing for the v1.1 access tests: any chain, any message, straight at a server.

The clients in seamkit send only what their own checks allow. These helpers post a
JSON-RPC body as somebody else's client might write it, through the partner's whole
app, with the workload its certificate names.
"""

import time
from collections.abc import Mapping, Sequence
from typing import Any
from uuid import uuid4

import httpx
from starlette.types import ASGIApp

from meridian.federated import GRANTS
from meridian.identity import ADJUSTER_SESSION, KEYS, MeridianIssuer
from northgate.server import INSURER_B, INSURER_B_KEYS
from seamkit.delegation import HEADER, Chain, Grant, Link, as_peer, encode, mint, sign

__all__ = ["claims_chain", "insurer_b_chain", "message", "refusal",
           "result", "risk_chain", "rpc", "text", "data"]


def claims_chain(audience: str = "northgate", seam: str = "repair_estimate",
                 claim: str = "CLM-1002", issuer: MeridianIssuer | None = None,
                 grant: Grant | None = None) -> Chain:
    """The chain Claims sends on one seam, for the adjuster and one claim."""
    root = (issuer or MeridianIssuer()).exchange(ADJUSTER_SESSION)
    return (*root, mint(root, KEYS["claims"], "claims", audience,
                        grant or GRANTS[seam], frozenset({claim})))


def risk_chain(claim: str = "CLM-1002", issuer: MeridianIssuer | None = None) -> Chain:
    """The chain Risk sends Northgate while it screens a claim: past estimates only."""
    held = claims_chain("risk", "fraud_screening", claim, issuer)
    return (*held, mint(held, KEYS["risk"], "risk", "northgate",
                        Grant(frozenset({"estimate_history"}), frozenset({"claim_id"}),
                              0), frozenset({claim})))


def insurer_b_chain(subject: str = "adjuster:b-9", claims: Sequence[str] = ("B-2201",),
                    skills: Sequence[str] = ("estimate_repair", "estimate_history"),
                    workload: str = "insurer-b") -> Chain:
    """Another insurer's own valid chain at Northgate, for whatever it cares to name."""
    fields = frozenset({"claim_id", "damaged_parts", "photo_url"})
    root = sign(Link(INSURER_B.root, "insurer-b", subject, frozenset(claims),
                     frozenset(skills), fields, 1, time.time() + 600),
                INSURER_B_KEYS[INSURER_B.root])
    return (root, mint((root,), INSURER_B_KEYS["insurer-b"], workload, "northgate",
                       Grant(root.skills, fields, 0), root.claims))


def data(**fields: Any) -> dict[str, Any]:
    return {"data": fields}


def text(said: str) -> dict[str, Any]:
    return {"text": said}


def message(skill: str, *parts: Mapping[str, Any], **ids: str) -> dict[str, Any]:
    """`ids` are extra fields of the message, spelled as the caller spells them."""
    return {"message": {"messageId": uuid4().hex, "role": "ROLE_USER",
                        "parts": list(parts), "metadata": {"skill": skill}, **ids}}


async def rpc(app: ASGIApp, workload: str, chain: Chain, method: str,
              params: Mapping[str, Any]) -> httpx.Response:
    """One JSON-RPC call at a partner's app, by the workload its certificate names."""
    async with httpx.AsyncClient(transport=httpx.ASGITransport(
            app=as_peer(app, workload)), base_url="http://partner.test/") as http:
        return await http.post("/", json={"jsonrpc": "2.0", "id": "1", "method": method,
                                          "params": dict(params)},
                               headers={HEADER: encode(chain), "A2A-Version": "1.0"})


def refusal(response: httpx.Response) -> str:
    """Why a call was refused, whichever side of the guard refused it; "" if served."""
    return str(response.json().get("error", {}).get("message", ""))


def result(response: httpx.Response) -> dict[str, Any]:
    body: dict[str, Any] = response.json()
    assert "result" in body, body
    out: dict[str, Any] = body["result"]
    return out
