"""Owner-overlay WireGuard peer fencing, run by the chute runner as root.

At placement the runner stamps the placement in the peer map chutes-provision reads and removes
every peer added before it; chutes-provision then refuses tokens minted before the stamp or bound
to another placement. ``stop`` clears the stamp and the peers. A redelivered deploy of the same
``config_id`` changes nothing, so a live owner tunnel survives retries.

Both operations hold the shared peer-map lock from load to save and fail closed: when a peer
cannot be listed or removed, the previous map is restored and ``RuntimeError`` raised. Removing
every peer also empties the ingress ``ssh_only_peers`` set. The map also carries the placement's
member-volume custody record.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import dataclasses
import time
from typing import AsyncIterator, Awaitable, Callable, Optional

from chutes_agent import ingress_policy
from loguru import logger
from chutes_guest_common.wg_peer_state import (
    PeerState,
    drop_peers,
    drop_volume_custody,
    parse_wg_peers,
    placement_isolated,
    stamp_isolated,
    stamp_volume_custody,
    valid_placement_binding,
)

Runner = Callable[[list], Awaitable[tuple]]
Preflight = Callable[[], None]


def _default_runner() -> Runner:
    from chutes_agent import runner as runner_mod

    return runner_mod._run


@contextlib.asynccontextmanager
async def _locked(state: PeerState) -> AsyncIterator[None]:
    """Hold the peer map's flock across ``await`` points (taken and released in worker threads)."""
    fd = await asyncio.to_thread(state.acquire)
    try:
        yield
    finally:
        await asyncio.to_thread(state.release, fd)


@dataclasses.dataclass
class RemovalOutcome:
    """The result of one pass over the peer table, including the first error text for the fence's
    exception."""

    removed: list[str] = dataclasses.field(default_factory=list)
    failed: list[str] = dataclasses.field(default_factory=list)
    listing_ok: bool = True
    ssh_only_flushed: bool = False
    first_error: str = ""

    @property
    def complete(self) -> bool:
        return self.listing_ok and not self.failed and self.ssh_only_flushed


async def _remove_peer(runner: Runner, iface: str, pubkey: str) -> tuple[bool, str]:
    try:
        rc, _out, err = await runner(["wg", "set", iface, "peer", pubkey, "remove"])
    except OSError as exc:  # the binary is missing or cannot be executed
        rc, err = 127, str(exc)
    if rc != 0:
        logger.warning(
            f"wg peer removal failed for {pubkey[:12]}… on {iface}: {err.strip()[:200]}"
        )
        return False, err.strip()[:200]
    return True, ""


async def _remove_all_locked(
    runner: Runner, iface: str, state: PeerState, current: dict
) -> RemovalOutcome:
    """Under the caller's lock: remove every peer the map knows and every kernel peer it lost.
    Never raises for a failing ``wg``; the caller judges the outcome."""
    outcome = RemovalOutcome()
    pubkeys = set(current["peers"])
    try:
        rc, out, err = await runner(["wg", "show", iface, "peers"])
    except OSError as exc:
        rc, out, err = 127, "", str(exc)
    if rc == 0:
        pubkeys.update(parse_wg_peers(out))
    else:
        outcome.listing_ok = False
        outcome.first_error = err.strip()[:200]
        logger.warning(f"wg show {iface} peers failed: {err.strip()[:200]}")
    for pubkey in sorted(pubkeys):
        ok, error = await _remove_peer(runner, iface, pubkey)
        if ok:
            outcome.removed.append(pubkey)
        else:
            outcome.failed.append(pubkey)
            outcome.first_error = outcome.first_error or error
    if outcome.listing_ok and not outcome.failed:
        # Every peer is gone: no SSH-only peer can lose its restriction by the flush.
        ok, error = await _flush_ssh_only(runner)
        outcome.ssh_only_flushed = ok
        outcome.first_error = outcome.first_error or error
    return outcome


async def _flush_ssh_only(runner: Runner) -> tuple[bool, str]:
    family, table = ingress_policy.TABLE
    try:
        rc, _out, err = await runner(
            ["nft", "flush", "set", family, table, ingress_policy.SSH_ONLY_SET]
        )
    except OSError as exc:
        rc, err = 127, str(exc)
    if rc != 0:
        logger.warning(f"flush of the SSH-only peer set failed: {err.strip()[:200]}")
        return False, err.strip()[:200]
    return True, ""


async def flush_all(
    iface: str,
    state_path: str,
    clear_placement: bool,
    runner: Optional[Runner] = None,
    *,
    expected_config_id: Optional[str] = None,
    expected_generation: Optional[int] = None,
    expected_enrollment_generation: Optional[int] = None,
    expected_binding: Optional[dict] = None,
) -> int:
    """Remove every peer from ``iface`` (map and kernel) and save an empty map; ``clear_placement``
    also clears the stamp. A stale identity raises before any change; a failed removal keeps the
    placement and raises. Returns the number of peers removed.
    """
    runner = runner or _default_runner()
    state = PeerState(state_path)
    async with _locked(state):
        current = await asyncio.to_thread(state.load)
        if clear_placement and expected_config_id is not None and current.get("placed_config_id") is None:
            # A failed deploy may already have cleared its fence; never evict a later maintenance peer.
            rc, out, _err = await runner(["wg", "show", iface, "peers"])
            if (
                current.get("interface_ready") is not True
                or current.get("placed_generation") is not None
                or current.get("placed_enrollment_generation") is not None
                or current.get("placement_binding") is not None
                or current["peers"]
                or rc != 0
                or parse_wg_peers(out)
            ):
                raise RuntimeError("scoped cleanup found unrelated or unavailable idle WireGuard state")
            return 0
        if clear_placement and current.get("placed_config_id") is not None:
            if (
                expected_config_id != current.get("placed_config_id")
                or expected_generation != current.get("placed_generation")
                or expected_enrollment_generation != current.get("placed_enrollment_generation")
                or expected_binding != current.get("placement_binding")
            ):
                raise RuntimeError("refusing WireGuard cleanup for a different placement")
        outcome = await _remove_all_locked(runner, iface, state, current)
        latest = copy.deepcopy(current)
        drop_peers(latest, outcome.removed)
        if not outcome.complete:
            # Keep the fence and the remaining peers: a failed cleanup must not leave an idle map beside
            # the previous owner's peer.
            await asyncio.to_thread(state.save, latest)
            raise RuntimeError(f"WireGuard cleanup could not prove peer absence: {outcome.first_error}")
        latest["peers"] = {}
        if clear_placement:
            latest["placed_at"] = None
            latest["placed_config_id"] = None
            latest["placed_generation"] = None
            latest["placed_enrollment_generation"] = None
            latest["placement_binding"] = None
            latest["ssh_enabled"] = False
            stamp_isolated(latest, False)
            # The volume custody record ends with its placement.
            drop_volume_custody(latest)
        await asyncio.to_thread(state.save, latest)
    logger.info(
        f"flushed {len(outcome.removed)} WireGuard peer(s) on {iface}"
        + (" and cleared the placement fence" if clear_placement else "")
    )
    return len(outcome.removed)


async def fence_placement(
    state_path: str,
    iface: str,
    config_id: str,
    runner: Optional[Runner] = None,
    now: Optional[int] = None,
    preflight: Optional[Preflight] = None,
    *,
    placement_generation: Optional[int] = None,
    enrollment_generation: Optional[int] = None,
    ssh_enabled: bool = False,
    placement_binding: Optional[dict] = None,
    isolated: bool = False,
) -> bool:
    """Stamp the placement, then remove every peer that predates it. Returns False, changing
    nothing, when the map already carries ``config_id``.

    ``isolated`` also stamps ``isolated``, so chutes-provision refuses every token route.
    ``preflight`` runs under the lock first, on every call. On failure the previous map is restored
    and ``RuntimeError`` raised.
    """
    if not isinstance(config_id, str) or not config_id:
        raise RuntimeError("placement fence requires the workload config_id")
    if type(isolated) is not bool or (isolated and ssh_enabled):
        raise RuntimeError("an isolated placement is a boolean and never has SSH")
    if placement_binding is not None and (not valid_placement_binding(placement_binding) or placement_binding["config_id"] != config_id):
        raise RuntimeError("invalid GPU owner placement binding")
    for generation in (placement_generation, enrollment_generation):
        if generation is not None and (type(generation) is not int or generation < 1):
            raise RuntimeError("placement generation must be a positive integer")
    runner = runner or _default_runner()
    state = PeerState(state_path)
    stamp = int(now if now is not None else time.time())
    async with _locked(state):
        current = await asyncio.to_thread(state.load)
        if current.get("interface_ready") is not True:
            raise RuntimeError("WireGuard endpoint is not ready for placement")
        if current.get("placed_config_id") is not None and current.get("placed_config_id") != config_id:
            raise RuntimeError("previous WireGuard placement has not completed teardown")
        if preflight is not None:
            await asyncio.to_thread(preflight)
        if (
            current.get("placed_at") is not None
            and current.get("placed_config_id") == config_id
        ):
            if (
                current.get("placed_generation") != placement_generation
                or current.get("placed_enrollment_generation") != enrollment_generation
                or current.get("ssh_enabled") != ssh_enabled
                or current.get("placement_binding") != placement_binding
                or placement_isolated(current) != isolated
            ):
                raise RuntimeError("placement replay conflicts with the retained authority")
            return False
        previous = current.get("placed_config_id")
        stamped = dict(current)
        stamped["peers"] = {}
        stamped["placed_at"] = stamp
        stamped["placed_config_id"] = config_id
        stamped["placed_generation"] = placement_generation
        stamped["placed_enrollment_generation"] = enrollment_generation
        stamped["ssh_enabled"] = ssh_enabled
        stamped["placement_binding"] = copy.deepcopy(placement_binding)
        stamp_isolated(stamped, isolated)
        # A new placement never carries an earlier one's volume custody.
        drop_volume_custody(stamped)
        await asyncio.to_thread(state.save, stamped)
        try:
            outcome = await _remove_all_locked(runner, iface, state, current)
        except BaseException:
            # Never leave the new stamp behind for a placement that did not happen.
            await asyncio.to_thread(state.save, current)
            raise
        if not outcome.complete:
            restored = copy.deepcopy(current)
            drop_peers(restored, outcome.removed)
            await asyncio.to_thread(state.save, restored)
            if not outcome.listing_ok:
                raise RuntimeError(
                    f"placement fence failed: could not list the WireGuard peers on {iface} "
                    f"({outcome.first_error}); {len(outcome.failed)} pre-placement peer(s) "
                    "may remain"
                )
            if not outcome.failed:
                raise RuntimeError(
                    "placement fence failed: could not empty the SSH-only peer set "
                    f"({outcome.first_error})"
                )
            raise RuntimeError(
                f"placement fence failed: could not remove {len(outcome.failed)} "
                f"pre-placement WireGuard peer(s) on {iface}: {outcome.first_error}"
            )
        latest = await asyncio.to_thread(state.load)
        latest["peers"] = {}
        latest["placed_at"] = stamp
        latest["placed_config_id"] = config_id
        latest["placed_generation"] = placement_generation
        latest["placed_enrollment_generation"] = enrollment_generation
        latest["ssh_enabled"] = ssh_enabled
        stamp_isolated(latest, isolated)
        drop_volume_custody(latest)
        await asyncio.to_thread(state.save, latest)
    logger.info(
        f"placement fence stamped at {stamp} for {config_id}; {len(outcome.removed)} "
        "pre-placement peer(s) removed"
        + (f" (previous placement {previous} superseded)" if previous else "")
    )
    return True


async def record_volume_custody(
    state_path: str,
    config_id: str,
    placement_generation: Optional[int],
    volume: dict,
) -> None:
    """Record the confirmed member volume's custody under the peer-map lock. Raises ``RuntimeError``
    when the map does not carry this placement or the record is malformed."""
    state = PeerState(state_path)
    async with _locked(state):
        current = await asyncio.to_thread(state.load)
        try:
            stamp_volume_custody(current, config_id, placement_generation, volume)
        except ValueError as exc:
            raise RuntimeError(f"member volume custody not recorded: {exc}") from exc
        await asyncio.to_thread(state.save, current)
    logger.info(
        f"placement {config_id}: member volume {volume['storage_uuid']} custody "
        f"{volume['custody']} recorded"
    )


async def clear_volume_custody(
    state_path: str, config_id: Optional[str] = None
) -> bool:
    """Drop the volume custody record (only ``config_id``'s when given) under the peer-map lock.
    Returns whether a record was dropped."""
    state = PeerState(state_path)
    async with _locked(state):
        current = await asyncio.to_thread(state.load)
        if not drop_volume_custody(current, config_id):
            return False
        await asyncio.to_thread(state.save, current)
    return True
