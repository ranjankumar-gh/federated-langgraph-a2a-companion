"""Meridian in one deployment: a supervisor and three workers sharing one ClaimState.

This is the hub-and-spoke shape of the LangGraph book's supervisor chapter. One owner
runs every node, so one checkpointer sees every write and one credential covers every
call.
"""

import operator
from collections.abc import Awaitable, Mapping
from typing import Annotated, Any, Protocol, TypedDict, cast

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from meridian.agents import WITHOUT_HISTORY, estimate_repair, pay, screen_fraud
from seamkit.ingress import Provenance, merge_provenance, own, sealed
from seamkit.ledger import LedgerEntry, merge_ledger
from seamkit.runs import saved_first


class ClaimState(TypedDict, total=False):
    claim_id: str
    job: str  # which order of this claim's work: a person who wants another raises it
    amount: float
    days_to_report: int
    prior_claims: int
    damaged_parts: list[str]
    policy: dict[str, Any]  # the policy record the cover check read (Chapter 2)
    covered_parts: list[str]
    fraud_score: float  # 0-100: the scale the Claims threshold was written against
    fraud_signals: list[str]
    screening_basis: str  # what Risk's screening was made from (Risk 2027.02)
    repair_estimate: float
    estimate_notes: str  # the shop's notes, through Northgate: partner text (Chapter 8)
    note_findings: dict[str, Any]  # what the quarantined reader found, closed
    payment_memo: str  # the remittance memo Finance prints on the payment
    payment_ref: str
    # The closer's hub shape: the estimate history Claims reads from Northgate
    history_shop: str
    estimate_history: list[dict[str, Any]]
    decision: str  # "paid" or "refer"
    completed: Annotated[list[str], operator.add]
    # seam -> Claims' record of the task it sent there; merged with a version check
    ledger: Annotated[dict[str, LedgerEntry], merge_ledger]
    # field -> the seam, task and release that wrote it, or what it was derived from
    provenance: Annotated[dict[str, Provenance], merge_provenance]


CLAIM_FIELDS = frozenset(ClaimState.__annotations__)
FRAUD_THRESHOLD = 70.0
# What a claim arrives with: Claims' own, and tagged so before any other step runs (v1.1)
ARRIVES = ("claim_id", "job", "amount", "days_to_report", "prior_claims",
           "damaged_parts")


class Node(Protocol):
    # A plain function in one deployment; from Chapter 3 also an awaitable remote call.
    def __call__(
        self, state: ClaimState) -> ClaimState | Awaitable[Mapping[str, Any]]: ...


ClaimGraph = CompiledStateGraph[ClaimState, None, ClaimState, ClaimState]


def claims_intake(state: ClaimState) -> ClaimState:
    if not state.get("provenance"):  # only as it arrives: a later step tags its own
        tags = {name: own() for name in ARRIVES if name in state}
    else:
        tags = state["provenance"]
    if new := sealed(state, tags):  # each tag, bound to the value it was given for
        return {**decided(state), "provenance": new}
    return decided(state)


async def tag_old_thread(graph: "CompiledStateGraph[Any, Any, Any, Any]",
                         config: RunnableConfig) -> list[str]:
    """Upgrading from code-v1.0: tag one claim in progress, and say which fields.

    v1.0 wrote no tag for what a claim arrived with, and v1.1 sends nothing untagged. A
    person runs this once for each open thread, and by that vouches that no partner's
    text was written over those fields. No graph runs it: there a missing tag is a step's
    mistake. The claim then goes on with `ainvoke(None, config)`, which asks any question
    it was waiting on again.
    """
    saved = await graph.aget_state(config)
    state = cast(ClaimState, saved.values)
    tags = state.get("provenance", {})
    old = {name: own() for name in ARRIVES if name in state and name not in tags}
    if old:
        update: ClaimState = {"provenance": sealed(state, old)}
        if "claims_intake" in saved.next:  # its own step was still to come
            update = {**decided(state), **update}
        await graph.aupdate_state(config, update, as_node="claims_intake")
    return list(old)


def decided(state: ClaimState) -> ClaimState:
    screened = "fraud_screening" in state.get("completed", [])
    # No default: after screening, a missing score raises instead of reading as 0.0.
    if screened and state["fraud_score"] > FRAUD_THRESHOLD:
        return {"decision": "refer"}
    # Chapter 14's rule, for every graph: it may refer a claim, never clear one (v1.1)
    if screened and state.get("screening_basis") == WITHOUT_HISTORY:
        return {"decision": "refer"}
    if "payment_ref" in state:
        return {"decision": "paid"}
    return {}


def build_graph(workers: Mapping[str, Node],
                checkpointer: BaseCheckpointSaver[Any] | None = None,
                intake: Node = claims_intake) -> ClaimGraph:
    def next_step(state: ClaimState) -> str:
        if "decision" in state:
            return END
        done = state.get("completed", [])
        return next((w for w in workers if w not in done), END)

    graph = StateGraph(ClaimState)
    graph.add_node("claims_intake", intake)
    for name, node in workers.items():
        graph.add_node(name, node)
        graph.add_edge(name, "claims_intake")  # every worker reports to the hub
    graph.add_edge(START, "claims_intake")
    graph.add_conditional_edges("claims_intake", next_step, [*workers, END])
    return saved_first(graph.compile(checkpointer=checkpointer or InMemorySaver()))


def fraud_screening(state: ClaimState) -> ClaimState:
    score, signals = screen_fraud(state)
    return {"fraud_score": score, "fraud_signals": signals,
            "completed": ["fraud_screening"]}


def repair_estimate(state: ClaimState) -> ClaimState:
    return {"repair_estimate": estimate_repair(state), "completed": ["repair_estimate"]}


def payments(state: ClaimState) -> ClaimState:
    return {"payment_ref": pay(state), "completed": ["payments"]}


IN_PROCESS_WORKERS: dict[str, Node] = {
    "fraud_screening": fraud_screening,
    "repair_estimate": repair_estimate,
    "payments": payments,
}


def build_inprocess_graph() -> ClaimGraph:
    return build_graph(IN_PROCESS_WORKERS)
