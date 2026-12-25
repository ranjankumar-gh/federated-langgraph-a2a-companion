"""v1.1 after the second review: a gateway looks at what was built, on the way out and on
the way in, and takes nobody's word that a chain is checked."""

import pytest

from meridian.assembled import AUGUST, assemble, august
from seamkit.delegation import DelegationAuth, inbound_chain
from seamkit.drill import Clock
from seamkit.gateway import UnguardedSeam

pytestmark = pytest.mark.anyio


async def test_a_gateway_whose_onward_link_is_not_rechecked_does_not_start() -> None:
    """The client that was built mints under a chain nobody re-checked."""
    with august(Clock(AUGUST)) as clock:
        a = await assemble(clock)
        [(seam, client)] = a.risk.clients.items()
        client.auth = DelegationAuth("risk", a.risk.runtime.key, "northgate",
                                     a.risk.config.seams[seam].grant, inbound_chain,
                                     a.risk.connections[seam].card, lambda card: True)
        with pytest.raises(UnguardedSeam, match="revocation"):
            a.risk.check()


async def test_a_gateway_serves_nothing_without_a_revocation_check() -> None:
    with august(Clock(AUGUST)) as clock:
        a = await assemble(clock)
        a.finance.runtime.revoked = None
        finance = a.finance_partner
        with pytest.raises(UnguardedSeam, match="revocation"):
            a.finance.inbound(finance.card, finance.executor, store=finance.tasks)
