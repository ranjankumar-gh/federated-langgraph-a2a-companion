"""Claims' resume gate: a task's authority is re-checked before the node reuses it.

Chapter 9's RemoteAgentNode reads an open task again on every later entry, and resumes
one that paused. Each of those is an act point on Claims' side. The gate runs first:
it takes the chain id recorded with the seam's task (the entry's authority), never the
chain the run holds now, and asks Meridian's issuer about it.

A revoked chain id means the task ends: the gate asks the partner to cancel it, under
a root the issuer mints already revoked, and raises DelegationRevoked, which sends the
claim to an adjuster like every SeamError. A task in auth-required is renewed with a
follow-up on the same task, under this run's chain, only if that chain acts for the
same person and covers the same claim; otherwise the gate raises PartnerNeedsAuth.

RemoteAgentNode.__call__ is unchanged: the gate is a subclass that checks, then calls it.
Since Chapter 8 the gate's parent is FilteredNode, which adds the ingress filter's
egress check before a send and the provenance tag after an answer.

Since Chapter 10 the gate reads the recorded task first and asks the cross-owner resume
state machine (seamkit.resume) for the step. A changed question is recorded and asked
again; a card whose terms for the skill changed holds the claim for an adjuster; a wait
past the seam's horizon cancels the task. Revocation and renewal stay Chapter 7's
`recheck`, unchanged.
"""

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from a2a.client import A2AClientError, ClientCallContext
from a2a.helpers import new_data_message
from a2a.types import CancelTaskRequest, Role, SendMessageConfiguration
from a2a.types import SendMessageRequest
from a2a.utils.errors import A2AError

from meridian.identity import CLAIMS_ISSUER, MeridianIssuer
from seamkit.delegation import run_values
import seamkit.ledger
from seamkit.cards import card_digest
from seamkit.errors import (
    CardUntrusted,
    ContractBreach,
    DelegationRefused,
    DelegationRevoked,
    PartnerNeedsAuth,
    SeamError,
    WaitExpired,
)
from seamkit.ledger import TERMINAL, LedgerEntry, observe, state_name
from seamkit.ingress import DETAIL_MAX_CHARS, quote
from seamkit.remote import FilteredNode, partner_said, terms_digest
from seamkit.resume import Held, resume_step

logger = logging.getLogger("meridian.resume")


@dataclass
class ResumeGate(FilteredNode):
    """An A2A call node with Claims' resume act point in front of it."""

    issuer: MeridianIssuer = field(default_factory=lambda: CLAIMS_ISSUER)

    async def __call__(self, state: Mapping[str, Any]) -> dict[str, Any]:
        name = self.seam.name
        entry = state.get("ledger", {}).get(name)
        if entry and entry["task_id"] and entry["state"] not in TERMINAL:
            if self.issuer.revoked_id(entry["authority"]):  # before anything is read
                await self.recheck(entry["task_id"], entry["authority"],
                                   entry["state"], str(state.get("claim_id", "")))
            task = await self.read(entry["task_id"])  # the task, never the belief
            step = resume_step(entry, task, self.held(entry), seamkit.ledger.CLOCK())
            if step == "reask":  # record the new question; the next entry asks it
                return {"ledger": {name: observe(entry, task, self.partner.release)}}
            if step == "hold":
                raise ContractBreach(name, "the card changed under a waiting task",
                                     task.id)
            if step == "expire" and (
                    ended := await self._withdraw(task.id)) != "completed":
                waits_on = quote(entry.get("waiting_on"), DETAIL_MAX_CHARS)
                raise WaitExpired(name, f"waited on {waits_on} past "
                                  f"{self.seam.wait_seconds:g} s"
                                  + ("" if ended in TERMINAL else
                                     "; its cancel is not confirmed"), task.id)
            if step in ("cancel", "renew"):  # Chapter 7's act point, unchanged
                await self.recheck(task.id, entry["authority"],
                                   state_name(task.status.state),
                                   str(state.get("claim_id", "")))
        return await super().__call__(state)

    def held(self, entry: LedgerEntry) -> Held:
        """What Claims holds now, for the resume state machine to compare against."""
        return Held(card_digest(self.partner.card),
                    terms_digest(self.partner, self.seam.skill),
                    self.issuer.revoked_id(entry["authority"]), self.seam.roles,
                    self.seam.asks_caller, self.seam.wait_seconds)

    async def _withdraw(self, task_id: str) -> str:
        """Cancel a task Claims stopped waiting for, under the run's own chain.

        Returns the state the partner's task has now, or "unknown". A task can finish
        while Claims gives up on it, and then there is an answer to take after all.
        """
        try:
            await self.partner.client.cancel_task(
                CancelTaskRequest(id=task_id),
                context=ClientCallContext(timeout=self.seam.timeout))
            outcome = "canceled"
        except (A2AClientError, A2AError) as exc:
            outcome = type(exc).__name__
        self.log(self._record("cancel", ())(task_id=task_id, state=outcome))
        try:
            ended = state_name((await self.read(task_id)).status.state)
        except SeamError:
            ended = "unknown"
        if ended not in TERMINAL:  # a person hears: the task may still be answered
            logger.warning("cancel of %s on %s not confirmed: %s, and it reads %s",
                           task_id, self.seam.name, outcome, ended)
        return ended

    async def recheck(self, task_id: str, chain: str, state: str, claim: str) -> None:
        """Before the node reads or resumes a task: does its authority still hold?"""
        if why := self.issuer.revoked_id(chain):  # the chain it was sent under
            await self._cancel(task_id, self.issuer.subject_of(chain))
            raise DelegationRevoked(self.seam.name, why, task_id)
        if state == "auth-required":
            held = self.issuer.run_chain()[0]  # this run's root, re-exchanged if expired
            if held.subject != self.issuer.subject_of(chain) or claim not in held.claims:
                raise PartnerNeedsAuth(self.seam.name, "a renewal needs the same "
                                       "person and the same claim", task_id)
            await self._renew(task_id)  # the partner re-checks the new chain

    async def _cancel(self, task_id: str, subject: str) -> None:
        """Ask the partner to cancel. Success is not guaranteed, so nothing waits on it."""
        context = ClientCallContext(timeout=self.seam.timeout)
        try:
            with run_values(cancel_for=subject):  # minted under a cancel root
                await self.partner.client.cancel_task(CancelTaskRequest(id=task_id),
                                                      context=context)
            outcome = "canceled"
        except (A2AClientError, A2AError, DelegationRefused) as exc:
            outcome = type(exc).__name__  # TaskNotCancelableError: already final
            logger.warning("cancel of %s on %s: %s", task_id, self.seam.name,
                           partner_said(exc))
        self.log(self._record("cancel", ())(task_id=task_id, state=outcome))

    async def _renew(self, task_id: str) -> None:
        """A follow-up on the same task, sent under the run's chain, and waited for.

        It hands the partner fresh authority, so the card trust policy is asked first, as
        before a send (v1.1). A cancel gives nothing, and asks nobody."""
        if why := self.partner.refuses(self.seam.skill):
            self.log(self._record("renew", ())(task_id=task_id, error="CardUntrusted"))
            raise CardUntrusted(self.seam.name, why, task_id)
        task = await self._get(task_id)
        message = new_data_message({}, role=Role.ROLE_USER, task_id=task_id,
                                   context_id=task.context_id)
        message.metadata.update({"skill": self.seam.skill})
        request = SendMessageRequest(message=message, configuration=(
            SendMessageConfiguration(return_immediately=False)))
        async for _ in self.partner.client.send_message(
                request, context=ClientCallContext(timeout=self.seam.timeout)):
            pass
        self.log(self._record("renew", ())(task_id=task_id))
