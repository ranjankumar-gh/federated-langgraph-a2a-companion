"""A10 (Chapter 7): a revocation outlives the issuer's process, and no later entry
shortens an earlier one."""

from pathlib import Path

import pytest

from meridian.drill import T0
from meridian.identity import (
    ADJUSTER,
    ADJUSTER_SESSION,
    ISSUER,
    MERIDIAN,
    MeridianIssuer,
    revocation_sources,
)
from northgate.server import NorthgatePartner
from seamkit.drill import Clock
from seamkit.errors import DelegationRefused, RevocationsLost
from seamkit.revocation import RevocationFile, RevocationSource
from tests.v11_access import claims_chain, data, message, refusal, rpc

pytestmark = pytest.mark.anyio

DOOR = data(claim_id="CLM-1002", damaged_parts=["door"])


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


async def test_a_revoked_chain_stays_dead_when_the_issuer_restarts(
        tmp_path: Path) -> None:
    clock, kept = Clock(T0), tmp_path / "revocations.json"
    issuer = MeridianIssuer(now=clock, kept=RevocationFile.create(kept))
    old = claims_chain(issuer=issuer)
    clock.advance(60)
    for _ in range(3):
        last = issuer.publish(clock())
    issuer.revoke(ADJUSTER, clock())

    clock.advance(60)
    again = MeridianIssuer(now=clock, kept=RevocationFile(kept))  # the process restarts
    # A partner that starts now has no older copy to compare the list's number with.
    northgate = NorthgatePartner(revocations=revocation_sources(again), now=clock)
    answer = await rpc(northgate.app, "claims", old, "SendMessage",
                       message("estimate_repair", DOOR))
    assert "revoked" in refusal(answer) and northgate.executor.received == []
    assert again.served_list().serial > last.serial + 1
    with pytest.raises(DelegationRefused):  # and her session is still ended
        again.exchange(ADJUSTER_SESSION)


async def test_a_partners_copy_is_not_newer_than_the_restarted_issuers_list(
        tmp_path: Path) -> None:
    clock, kept = Clock(T0), tmp_path / "revocations.json"
    issuer = MeridianIssuer(now=clock, kept=RevocationFile.create(kept))
    for _ in range(5):
        issuer.publish(clock())
    source = RevocationSource(ISSUER, MERIDIAN.keys[ISSUER], issuer.served_list)
    assert source.current(clock()).serial == 5
    again = MeridianIssuer(now=clock, kept=RevocationFile(kept))
    source.fetch = again.served_list
    clock.advance(120)  # past next_update and the grace: only a newer list will do
    assert source.current(clock()).serial == 6


async def test_an_earlier_date_does_not_bring_a_chain_back() -> None:
    clock = Clock(T0)
    issuer = MeridianIssuer(now=clock)
    old = claims_chain(issuer=issuer)
    clock.advance(60)
    issuer.revoke(ADJUSTER, clock())
    issuer.revoke(ADJUSTER, T0 - 600)  # entered again, from an earlier time
    northgate = NorthgatePartner(revocations=revocation_sources(issuer), now=clock)
    answer = await rpc(northgate.app, "claims", old, "SendMessage",
                       message("estimate_repair", DOOR))
    assert "revoked" in refusal(answer) and northgate.executor.received == []


async def test_a_suspension_entered_late_covers_every_root_made_since() -> None:
    clock = Clock(T0)
    issuer = MeridianIssuer(now=clock)
    clock.advance(600)
    chain = claims_chain(issuer=issuer)  # 10:10
    clock.advance(60)
    issuer.revoke(ADJUSTER, T0)  # entered at 10:11, from 10:00
    northgate = NorthgatePartner(revocations=revocation_sources(issuer), now=clock)
    answer = await rpc(northgate.app, "claims", chain, "SendMessage",
                       message("estimate_repair", DOOR))
    assert "revoked" in refusal(answer)


def test_an_issuer_with_no_readable_file_does_not_start(tmp_path: Path) -> None:
    kept = tmp_path / "revocations.json"
    with pytest.raises(RevocationsLost, match="no revocations"):
        MeridianIssuer(kept=RevocationFile(kept))  # deleted, or the wrong path
    for broken in ("", "{", "[]", '{"serial": 3}',
                   '{"serial": "3", "subjects": {}, "sessions": []}',
                   '{"serial": 3, "subjects": {"a": null}, "sessions": []}'):
        kept.write_text(broken, encoding="utf-8")
        with pytest.raises(RevocationsLost):
            MeridianIssuer(kept=RevocationFile(kept))
    with pytest.raises(RevocationsLost):  # and starting afresh never empties one
        RevocationFile.create(kept)


def test_the_file_holds_no_session(tmp_path: Path) -> None:
    kept = tmp_path / "revocations.json"
    MeridianIssuer(now=Clock(T0), kept=RevocationFile.create(kept)).revoke(ADJUSTER, T0)
    assert ADJUSTER in kept.read_text(encoding="utf-8")
    assert str(ADJUSTER_SESSION) not in kept.read_text(encoding="utf-8")
