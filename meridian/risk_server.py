"""The Risk team's fraud screening, served over A2A.

Risk's graph is LangGraph with its own checkpointer, as in Chapter 1. Release 2026.09
asks for a police report reference on claims over 10,000 by calling interrupt(), and the
executor turns that pause into an input-required task. Release 2026.12 stops asking and
looks the reference up in the police records service instead, which is slow. The caller
never reads Risk's checkpoint; it sees a task, perhaps a question, and one artifact.
"""

import asyncio
from dataclasses import dataclass, field
from typing import Any, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from starlette.applications import Starlette

from meridian.agents import screen_fraud
from seamkit.server import GraphExecutor, a2a_app, agent_card

RISK_URL = "http://risk.meridian.test/"
POLICE_REPORT_OVER = 10_000.0
# What the police records service holds, by claim.
POLICE_RECORDS = {"CLM-1002": "PR-5521"}


class RiskScreenState(TypedDict, total=False):
    claim: dict[str, Any]
    police_report: str
    fraud_score: float
    fraud_signals: list[str]


def require_police_report(state: RiskScreenState) -> RiskScreenState:
    if float(state["claim"]["amount"]) <= POLICE_REPORT_OVER:
        return {}
    answer = interrupt({"needs": "police_report",
                        "why": "claims over 10,000 need a police report"})
    return {"police_report": str(answer["police_report"])}


def screen(state: RiskScreenState) -> RiskScreenState:
    score, signals = screen_fraud(state["claim"])
    return {"fraud_score": score, "fraud_signals": signals}


def build_risk_graph(checkpointer: InMemorySaver,
                     lookups: asyncio.Event | None = None) -> Any:
    async def look_up_police_report(state: RiskScreenState) -> RiskScreenState:
        if float(state["claim"]["amount"]) <= POLICE_REPORT_OVER:
            return {}
        assert lookups is not None
        await lookups.wait()  # the records service answers when it answers
        return {"police_report": POLICE_RECORDS.get(state["claim"]["claim_id"], "")}

    graph = StateGraph(RiskScreenState)
    first = require_police_report if lookups is None else look_up_police_report
    graph.add_node(first.__name__, first)
    graph.add_node("screen", screen)
    graph.add_edge(START, first.__name__)
    graph.add_edge(first.__name__, "screen")
    graph.add_edge("screen", END)
    return graph.compile(checkpointer=checkpointer)


@dataclass
class RiskPartner:
    """Risk's deployment: its graph, its checkpointer, its executor, its app.

    Passing `lookups` deploys the 2026.12 behaviour: no question for the caller, and a
    records lookup that finishes only when the event is set.
    """

    release: str = "2026.09"
    checkpointer: InMemorySaver = field(default_factory=InMemorySaver)
    lookups: asyncio.Event | None = None

    def __post_init__(self) -> None:
        self.graph = build_risk_graph(self.checkpointer, self.lookups)
        self.executor = GraphExecutor(
            self.graph, "fraud_screening",
            to_input=lambda claim: {"claim": claim},
            to_artifact=lambda out: {"fraud_score": out["fraud_score"]})
        self.card = agent_card("Risk fraud screening", RISK_URL, self.release,
                               {"screen_fraud": "Fraud score 0-100 for one claim"})
        self.app: Starlette = a2a_app(self.card, self.executor)

    async def finish_lookups(self) -> None:
        """Let every pending records lookup answer, and wait for Risk's tasks to end."""
        assert self.lookups is not None
        self.lookups.set()
        for _ in range(500):
            if len(self.executor.finished) == len(self.executor.received):
                return
            await asyncio.sleep(0.01)
        raise TimeoutError("Risk's tasks did not finish")
