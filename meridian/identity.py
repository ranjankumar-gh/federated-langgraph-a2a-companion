"""Meridian's identity: signing keys per owner, and the issuer that starts every chain.

The issuer stands in for Meridian's identity provider doing an OAuth 2.0 token
exchange (RFC 8693): an adjuster's session goes in, and a root link comes out, naming
the adjuster as the subject and her open claims as the purpose. In production that is
one call to the identity provider per run; here it is a function with a cache.

Each owner signs its own links with its own key. A partner verifies them against public
keys it pinned out of band, so verifying a chain needs no call back to Meridian.

Since Chapter 13 the issuer also mints a root for Claims itself, for one claim: the
authority a compensation is sent under. It names no person, so a revoked or expired
adjuster does not take it with her, and it grants the compensating skills and nothing
else. Every link Claims mints under it names the one task it undoes.
"""

import hashlib
import time
from collections.abc import Callable, Iterator, Mapping, MutableMapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from seamkit.approval import Approval, sign_approval
from seamkit.delegation import (
    CANCEL,
    Chain,
    Grant,
    Link,
    Trust,
    chain_id,
    run_value,
    sign,
)
from seamkit.errors import DelegationRefused
from seamkit.revocation import (
    Kept,
    ListUnavailable,
    RevocationFile,
    RevocationList,
    RevocationSource,
    revoked,
    sign_list,
)

ISSUER = "meridian-idp"

# One key per signing owner. Generated per process here; in production each owner's
# key lives in that owner's own key store and only its public half is ever shared.
KEYS: dict[str, Ed25519PrivateKey] = {
    owner: Ed25519PrivateKey.generate()
    for owner in (ISSUER, "claims", "risk", "finance")}

# What a partner pins to verify Meridian's chains: the root issuer and every key.
MERIDIAN = Trust("meridian", ISSUER, {o: k.public_key() for o, k in KEYS.items()})
MERIDIAN_TRUSTS: Mapping[str, Trust] = {ISSUER: MERIDIAN}


@dataclass(frozen=True, eq=False)
class Session:
    """Whose run it is: a bearer token, in the one form a run's config may carry (v1.1).

    LangGraph copies every plain string of a run's `configurable` into the metadata of
    its checkpoints, and no object. So the token travels in one. It equals its token, to
    be looked up by, and it doesn't show it to a log that prints the config; `str` gives
    it up, for the Authorization header.
    """

    token: str = field(repr=False)

    def __str__(self) -> str:
        return self.token

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Session | str) and str(self) == str(other)

    def __hash__(self) -> int:
        return hash(self.token)


ADJUSTER_SESSION = Session("session-adj-117")
ADJUSTER = "adjuster:adj-117"

# Chapter 10: two more Claims people, who approve payments but run no claims, so their
# sessions go to the issuer alone and never into a run.
MANAGER_SESSION, MANAGER = "session-mgr-204", "manager:mgr-204"
LEAD_SESSION, LEAD = "session-lead-031", "lead:tl-031"

# Chapter 12: the reconciliation job's own session. It is nobody's, and it names no
# claim, so its chain can list a partner's tasks for Claims and read none of them.
RECONCILER_SESSION, RECONCILER = Session("session-reconcile"), "service:reconciler"

# Chapter 15: the on-call for Claims' seams, whose session the canaries run under. Her
# caseload is the reserved golden claim ids and nothing else, so a canary borrows no
# adjuster's authority and can name no customer's claim.
CANARY_SESSION, CANARY_ONCALL = Session("session-canary"), "oncall:claims-seams"
GOLDEN_CLAIMS = frozenset({"CLM-C01", "CLM-C02", "CLM-C03", "CLM-C04",
                           "CLM-C11", "CLM-C12", "CLM-C13"})

# Chapter 16: Claims' CI pipeline, whose runs send the reserved recording ids to the
# partner stub and nothing else. Its caseload is those ids, as the canary's is hers.
CI_SESSION, CI_PIPELINE = Session("session-ci"), "service:claims-ci"
RECORDED_CLAIMS = frozenset(f"CLM-R{n:02d}" for n in range(1, 10))

# Chapter 13: Claims itself, when it undoes a step it took. Not a session: the issuer
# mints this root only for a claim Claims names, and only for the compensating skills.
COMPENSATOR = "service:compensator"

# The issuer's own records: whose session it is, and which claims she is working.
SESSIONS: dict[Session | str, tuple[str, frozenset[str]]] = {
    ADJUSTER_SESSION: (ADJUSTER, frozenset({"CLM-1001", "CLM-1002"})),
    MANAGER_SESSION: (MANAGER, frozenset()),
    LEAD_SESSION: (LEAD, frozenset()),
    RECONCILER_SESSION: (RECONCILER, frozenset()),
    CANARY_SESSION: (CANARY_ONCALL, GOLDEN_CLAIMS),
    CI_SESSION: (CI_PIPELINE, RECORDED_CLAIMS)}

# Each person's role, as Meridian's directory records it: an approval states it.
ROLES: dict[str, str] = {ADJUSTER: "claims/adjuster",
                         MANAGER: "claims/claims_manager", LEAD: "claims/team_lead"}

# Everything a Claims run may ever do on an adjuster's behalf, and two hops below it.
ROOT = Grant(
    skills=frozenset({"screen_fraud", "estimate_history", "estimate_repair",
                      "book_repair", "pay_claim"}),  # Ch 13: booking, adopted
    fields=frozenset({"claim_id", "amount", "days_to_report", "prior_claims",
                      "damaged_parts", "repair_estimate", "police_report",
                      "payment_memo", "approved", "approval"}),  # Ch 10: an answer
    hops=2)

ROOT_LIFETIME = 15 * 60.0  # seconds; every link below expires no later

# Chapter 13: what a compensation root grants. The compensating skills, the two fields
# a compensation sends, and one hop: Claims' link to the partner that took the step.
UNDO = Grant(skills=frozenset({"cancel_booking", "void_payment"}),
             fields=frozenset({"claim_id", "task"}), hops=1)

# Chapter 7: Meridian's settings for its revocation list, not measurements. A partner
# that cannot pull a list for LIST_EVERY + LIST_GRACE seconds stops using it.
LIST_EVERY = 60.0  # a new list is due at least this often
LIST_GRACE = 30.0  # the skew budget the seam contracts already agree
CANCEL_LIFETIME = 60.0  # a cancel root's life, if the list does not end it sooner
REVOCATION_URL = "http://idp.meridian.test/revocations"  # where partners pull it


def _hashed(session: Session | str) -> str:
    """A session as the file keeps it: enough to refuse it, not enough to use it."""
    return hashlib.sha256(str(session).encode()).hexdigest()


@dataclass
class MeridianIssuer:
    """The token exchange at the root of every Meridian chain."""

    sessions: dict[Session | str, tuple[str, frozenset[str]]] = field(
        default_factory=lambda: dict(SESSIONS))
    key: Ed25519PrivateKey = field(default_factory=lambda: KEYS[ISSUER])
    now: Callable[[], float] = time.time
    exchanges: int = 0
    _roots: dict[Session | str, Chain] = field(default_factory=dict)
    # Chapter 7: who is revoked (person -> her roots expiring before this are dead),
    # the list that says so, and every root issued, by chain id, for the resume gate.
    revoked: dict[str, float] = field(default_factory=dict)
    serving: bool = True  # False: the list endpoint is down (the drill cuts it)
    issued: MutableMapping[str, Link] = field(default_factory=dict)
    _list: RevocationList | None = None
    _undo: dict[str, Chain] = field(default_factory=dict)  # claim -> compensation root
    # The closer: what an adjuster's root grants. The hub shape's root names one more
    # field, the estimate history Claims now reads and sends on to Risk.
    grant: Grant = ROOT
    # v1.1: where revocations outlive this process. None keeps them in memory, which
    # does only while the keys live there too, as they do here: a restart with keys that
    # are kept would sign a list with nobody on it.
    kept: RevocationFile | None = None
    _serial: int = 0  # the last list's number
    _ended: set[str] = field(default_factory=set)  # hashes of the sessions revoked

    def __post_init__(self) -> None:
        if self.kept is None:
            return
        held = self.kept.load()  # missing or damaged: this issuer does not start
        self.revoked = {**self.revoked, **held.subjects}
        self._serial, self._ended = held.serial, set(held.sessions)
        self.sessions = {token: who for token, who in self.sessions.items()
                         if _hashed(token) not in self._ended}

    def exchange(self, session: Session | str) -> Chain:
        """An adjuster's session in, a root link addressed to Claims out."""
        if session not in self.sessions:
            raise DelegationRefused("claims", "unknown or ended session")
        subject, claims = self.sessions[session]
        self.exchanges += 1
        return self._root(subject, claims, self.now() + ROOT_LIFETIME, self.grant)

    def _root(self, subject: str, claims: frozenset[str], expires: float,
              grant: Grant = ROOT) -> Chain:
        root = sign(Link(ISSUER, "claims", subject, claims, grant.skills, grant.fields,
                         grant.hops, expires), self.key)
        self.issued[chain_id((root,))] = root
        return (root,)

    @contextmanager
    def recording(self, issued: MutableMapping[str, Link]) -> Iterator[None]:
        """Keep every root issued in `issued` too, a file's rows, while this lasts. It
        is still the one issuer: a copy would not hear who is revoked (v1.1)."""
        issued.update(self.issued)
        self.issued = issued
        try:
            yield
        finally:  # the file is about to close
            self.issued = dict(issued)

    def approve(self, session: Session | str, task_id: str, claim: str, amount: float,
                asked: str, approved: bool = True) -> Approval:
        """Chapter 10: the approver's own session in, a signed approval out.

        The issuer names the person and her role from its own records; nothing she
        types reaches either field. `approved` is what she decided, and it is signed.
        """
        if session not in self.sessions:
            raise DelegationRefused("claims", "unknown or ended session")
        subject, _ = self.sessions[session]
        return sign_approval(Approval(ISSUER, subject, ROLES.get(subject, ""), task_id,
                                      claim, amount, asked,
                                      decision="yes" if approved else "no",
                                      at=self.now()), self.key)

    def revoke(self, subject: str, at: float) -> RevocationList:
        """Suspend a person: end her sessions, drop her cached roots, sign a list."""
        for session, (who, _) in list(self.sessions.items()):
            if who == subject:
                del self.sessions[session]  # no exchange will answer for her again
                self._ended.add(_hashed(session))
                self._roots.pop(session, None)  # the cache was the first zombie
        # Links carry no issue time, so the cut is in expiry terms: every root
        # issued before `at` expires before at + ROOT_LIFETIME.
        self.revoked[subject] = self._cut(subject, at + ROOT_LIFETIME)
        return self.publish(at)

    def _cut(self, subject: str, cut: float) -> float:
        """A cut only ever moves later (v1.1). An entry dated earlier than the last one
        doesn't shorten it, and one entered late covers every root made until now."""
        return max(cut, self.now() + ROOT_LIFETIME, self.revoked.get(subject, cut))

    def publish(self, now: float) -> RevocationList:
        serial = self._serial + 1
        if self.kept is not None:  # saved first: no list says what a restart forgets
            self.kept.save(Kept(serial, dict(self.revoked), frozenset(self._ended)))
        self._serial = serial
        self._list = sign_list(RevocationList(
            ISSUER, serial, now, now + LIST_EVERY, dict(self.revoked)), self.key)
        return self._list

    def served_list(self) -> RevocationList:
        """What REVOCATION_URL returns: the latest list, re-signed when one is due."""
        if not self.serving:
            raise ListUnavailable(REVOCATION_URL)
        if self._list is None or self.now() >= self._list.next_update:
            try:
                return self.publish(self.now())
            except OSError as exc:  # the file can't be written: partners go stale
                raise ListUnavailable(f"revocations not saved: {exc}") from exc
        return self._list

    def revoked_id(self, chain: str) -> str:
        """Why the chain with this id is dead, or "": Claims' check on a recorded id."""
        root = self.issued.get(chain)
        if root is None:
            return f"{chain} was not issued here"  # unknown authority is no authority
        # The issuer's own list, read in place: at home there is no copy to go stale.
        current = self._list or self.publish(self.now())
        if chain in current.chains:  # by the id asked for: a kept root has no signature
            return f"chain revoked (list {current.serial})"
        return revoked((root,), current)

    def subject_of(self, chain: str) -> str:
        root = self.issued.get(chain)
        return root.subject if root else ""

    def cancel_root(self, subject: str) -> Chain:
        """A root for a revoked person, dead on the list from the moment it is minted.

        A guard accepts it for one call only: cancelling a task already bound to her,
        from the workload that sent it. It can start, read, or renew nothing, and since
        v1.1 it says so itself: a partner whose copy of the list is a minute old doesn't
        know that she is revoked, and took it for an ordinary root.
        """
        cut = self.revoked.get(subject)
        if cut is None:
            raise DelegationRefused("claims", f"{subject} is not revoked")
        expires = min(self.now() + CANCEL_LIFETIME, cut - 1.0)  # inside the cut
        if expires <= self.now():
            raise DelegationRefused("claims", f"every chain for {subject} has expired")
        claims = frozenset().union(*(r.claims for r in self.issued.values()
                                     if r.subject == subject))
        return self._root(subject, claims, expires, CANCEL)

    def compensation_chain(self) -> Chain:
        """Chapter 13: the root a compensation of the run's claim is sent under."""
        claim = run_value("compensating")
        if not claim:
            raise DelegationRefused("claims", "this run is compensating no claim")
        root = self._undo.get(str(claim))
        if root is None or root[0].expires - 60 <= self.now():
            root = self._undo[str(claim)] = self._root(
                COMPENSATOR, frozenset({str(claim)}), self.now() + ROOT_LIFETIME, UNDO)
        return root

    def run_chain(self) -> Chain:
        """The root for the current Claims run, exchanged once per session lifetime."""
        if subject := run_value("cancel_for"):  # Chapter 7's resume gate, cancelling
            return self.cancel_root(str(subject))
        session = run_value("session")
        if not session:
            raise DelegationRefused("claims", "this run carries no adjuster session")
        if not isinstance(session, Session) and run_value("checkpoint_ns") is not None:
            raise DelegationRefused("claims", "the run carries its session as plain "
                                    "text, which LangGraph copies into every "
                                    "checkpoint: pass a Session")
        root = self._roots.get(session)
        if root is None or root[0].expires - 60 <= self.now():
            root = self._roots[session] = self.exchange(session)
        return root


# One issuer per Claims process, shared by every partner connection it opens.
CLAIMS_ISSUER = MeridianIssuer()


def root_row(root: Link) -> list[Any]:
    """What a file keeps of a root, under its chain's id: whose it was, for which claims,
    and until when. No signature: the link itself is a credential."""
    return [root.subject, sorted(root.claims), root.expires]


def root_of(row: Sequence[Any]) -> Link:
    """The root as the resume gate needs it. No partner takes it: nobody signed it."""
    subject, claims, expires = row
    return Link(ISSUER, "claims", subject, frozenset(claims), frozenset(), frozenset(),
                0, expires)


def revocation_sources(issuer: MeridianIssuer = CLAIMS_ISSUER,
                       ) -> dict[str, RevocationSource]:
    """What a partner holds to check Meridian's list: one source, the pinned key.

    The key is the issuer key the partner already pinned for Meridian's chains.
    """
    return {ISSUER: RevocationSource(ISSUER, MERIDIAN.keys[ISSUER], issuer.served_list,
                                     every=LIST_EVERY, grace=LIST_GRACE)}
