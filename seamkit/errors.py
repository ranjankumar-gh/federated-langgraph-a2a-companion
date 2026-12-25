"""Typed failures at a seam.

A partner's missing, unfinished, or refused answer raises one of these. It never
reaches the caller's state as a missing key read through a default, the habit that
Chapter 1's naive seam showed paying a suspect claim.
"""


class SeamError(Exception):
    """A seam did not produce an answer the caller may write into its state."""

    def __init__(self, seam: str, detail: str, task_id: str = "") -> None:
        super().__init__(f"{seam}: {detail}")
        self.seam = seam
        self.detail = detail
        self.task_id = task_id


class PartnerUnavailable(SeamError):
    """The partner could not be reached, or did not answer inside the seam's timeout."""


class TaskUnfinished(SeamError):
    """The partner returned a task still submitted or working: no answer yet."""


class ThreadBusy(SeamError):
    """Another run has the thread, and has had it for as long as a run waits. Nothing was
    started: the same call can be made again."""


class QuestionClosed(SeamError):
    """An answer came for a question that is no longer open: its task has ended, or the
    question was answered already. Nothing is done on such an answer."""


class PartnerNeedsInput(SeamError):
    """The partner paused for input this seam has no way to supply."""


class PartnerNeedsAuth(SeamError):
    """The partner paused for a credential; nothing in a LangGraph run answers that."""


class PartnerFailed(SeamError):
    """The partner's task ended failed, or was canceled on the partner's side."""


class PartnerRejected(SeamError):
    """The partner refused the task."""


class MadeByAnother(SeamError):
    """The job was ordered already, under another person, whose task this one may not
    read. The error names the task: a person looks at it, or raises the claim's `job`,
    on a new thread: one that has an entry for the job goes on with that one."""


class JobUndone(SeamError):
    """The job was done, and a compensation undid it, or may have: the error says which.
    It is not taken for done, and it is not ordered again by itself: a person raises the
    claim's `job` for that, on a new thread, once every step of the claim is known to be
    undone. `job` orders them all again, a payment that still stands included."""


class MalformedAnswer(SeamError):
    """The task completed, but its artifact lacks a field the seam maps into state,
    or carries one in a shape the seam's contract does not allow."""


class ContractBreach(SeamError):
    """The partner's terms in force break what this seam depends on.

    Found at connect, raised by the seam's node before anything is sent. Only the
    breached seam stops; every other seam keeps running.
    """


class CardUntrusted(SeamError):
    """The card trust policy does not let this seam use the partner's card now.

    The card is not the expected owner's, the skill is not approved on it, the skill is
    suspended under it, or an answer is over what an unproven skill may decide. Raised
    by the seam's node before anything is sent or an open task is read again, except for
    the ceiling, which is read off the answer. Only this seam stops.
    """


class StaleLedgerWrite(SeamError):
    """A ledger write was computed from an entry another writer has since replaced."""


class DelegationRefused(SeamError):
    """A delegation chain was missing, could not be minted, or failed verification.

    Raised on the caller's side when a link cannot be minted (the run has no chain, the
    partner's card fails the trust hook, or the link would be wider than its parent),
    and inside a partner's guard when an inbound chain fails a check. The guard answers
    the caller with an authorization error, which the caller sees as PartnerRejected.
    """


class DelegationRevoked(DelegationRefused):
    """The chain a task holds was revoked: the task ends, and nothing renews it.

    Raised by Claims' resume gate when the chain a task was sent under is on the
    issuer's list (after it cancels the task), by a partner's guard for any call but
    the task's own cancel, and before a link is minted under a revoked chain.
    """


class RevocationsLost(SeamError):
    """The issuer's saved revocations are missing or can't be read, so it doesn't start.

    A list signed without them would bring every revoked chain back (v1.1). `seam` is
    the file.
    """


class UntrustedEgress(SeamError):
    """A send would carry partner text, or a data class the receiving owner may not hold.

    A field a model wrote from a partner's text carries that text, and every data class
    of what the model read. Raised before anything is sent; only that seam stops.
    """


class BreakerOpen(SeamError):
    """The seam's breaker refuses a send that would open work at the partner.

    Raised by the seam's node before anything is sent and before an intent is recorded:
    the breaker is open on the partner's recent failures to answer, half-open with its
    one trial out, full to its in-flight cap, or pinned open by a partner stop. Reads,
    cancels and compensations are never refused by it. The claim takes the seam's
    degraded mode.
    """


class WaitExpired(SeamError):
    """A task waited on the partner's own people longer than this seam's wait horizon.

    Raised by Claims' resume gate after it asks the partner to cancel the task. The
    claim goes to an adjuster, like every SeamError; approvals given on the task do not
    carry over to any task that replaces it.
    """


class BehaviourDrift(SeamError):
    """The seam's canaries found the skill answering outside its accepted baseline,
    and the seam's drift action holds it.

    Raised by the seam's node before anything is sent. Only this seam stops, and only
    a person, by accepting a new baseline or releasing the hold, restarts it.
    """
