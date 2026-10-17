"""A digest of an agent card, so a record can say which card a task was sent under.

The task ledger stores it and compares digests only for equality. Pinning a partner to
a card by its digest, and deciding which cards to trust at all, is the card trust
policy's job.
"""

import hashlib

from a2a.types import AgentCard


def card_digest(card: AgentCard) -> str:
    # Deterministic serialization: the same card always gives the same bytes here.
    canonical = card.SerializeToString(deterministic=True)
    return "sha256:" + hashlib.sha256(canonical).hexdigest()
