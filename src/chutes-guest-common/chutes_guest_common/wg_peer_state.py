"""Persisted, crash-safe WireGuard peer map shared by chutes-provision and chutes-agent.

The two services run with disjoint ``PYTHONPATH``s, so the shared code lives here and imports only
the standard library. The map is a small JSON document on tmpfs::

    {"version": 2, "placed_at": <int|null>, "placed_config_id": <str|null>,
     "placed_generation": <int|null>, "placed_enrollment_generation": <int|null>,
     "interface_ready": <bool>, "ssh_enabled": <bool>[, "isolated": true],
     "peers": {"<client pubkey>": {"ip": "10.66.0.2", "jti": "...", "exp": 1700000000,
                                   "added_at": 1699999000[, "overlay": "ssh"]}}}

* ``placed_*`` is the placement fence the agent stamps; ``placement_rejection`` is the one rule
  every token route applies to it. ``isolated`` (only ``true``, only beside a placement) makes
  chutes-provision refuse every token route. ``member_volume`` (only beside its placement) is the
  member volume's custody, written by the agent after the validator's confirm.
* ``load()`` raises on missing or corrupt state; only the WireGuard service's first start in a
  boot may initialize an empty map. ``save()`` replaces the file atomically and fsyncs.
* ``lock()`` takes ``fcntl.flock`` on a sidecar ``<path>.lock`` (the data file is replaced on save).
* ``allocate()`` unions the file with the live ``wg show <iface> allowed-ips`` set, so a crash
  between ``wg set`` and ``save()`` never hands one /32 to two peers. One peer per token ``jti``;
  a public key keeps the overlay kind (full or ``"ssh"``) it was added with.
"""

from __future__ import annotations

import contextlib
import fcntl
import ipaddress
import json
import os
import re
import stat
import tempfile
import time
from pathlib import Path
from typing import Iterable, Iterator, Optional
from uuid import UUID

STATE_VERSION = 2
MAX_STATE_BYTES = 1048576
DEFAULT_IDLE_AFTER_SECONDS = 600
PLACEMENT_BINDING_FIELDS = frozenset({"server_id", "config_id", "lease_id", "lease_generation",
                                     "host_boot_generation", "process_incarnation", "cert_spki_sha256"})
GPU_VM_BINDING_FIELDS = frozenset({
    "schema", "compute_type", "server_id", "vm_id", "artifact_id",
    "launch_generation", "mount_declarations_sha256", "lease_id",
    "lease_generation", "host_boot_generation", "process_incarnation",
    "cert_spki_sha256",
})


def valid_placement_binding(binding) -> bool:
    if isinstance(binding, dict) and binding.get("schema") == "chutes.vm-placement.v2":
        if set(binding) != GPU_VM_BINDING_FIELDS or binding["compute_type"] != "gpu":
            return False
        if any(type(binding[key]) is not int or binding[key] < 1 for key in (
            "launch_generation", "lease_generation", "host_boot_generation"
        )):
            return False
        try:
            if not all(isinstance(binding[key], str) and str(UUID(binding[key])) == binding[key]
                       for key in ("vm_id", "artifact_id", "lease_id", "process_incarnation")):
                return False
        except ValueError:
            return False
        return (
            isinstance(binding["server_id"], str)
            and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", binding["server_id"]) is not None
            and all(isinstance(binding[key], str) and re.fullmatch(r"[a-f0-9]{64}", binding[key]) is not None
                    for key in ("mount_declarations_sha256", "cert_spki_sha256"))
        )
    if isinstance(binding,dict) and binding.get("schema")=="chutes.vm-placement.v1":
        fields={"schema","server_id","config_id","vm_id","launch_generation","reservation_id","cert_spki_sha256"}
        return (set(binding)==fields and binding["config_id"]==binding["reservation_id"]
            and type(binding["launch_generation"]) is int and binding["launch_generation"]>0
            and all(isinstance(binding[k],str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}",binding[k]) for k in ("server_id","config_id","vm_id","reservation_id"))
            and isinstance(binding["cert_spki_sha256"],str) and re.fullmatch(r"[a-f0-9]{64}",binding["cert_spki_sha256"]) is not None)
    if not isinstance(binding, dict) or set(binding) != PLACEMENT_BINDING_FIELDS:
        return False
    for field in ("lease_generation", "host_boot_generation"):
        if type(binding[field]) is not int or binding[field] < 1:
            return False
    for field in ("server_id", "config_id", "lease_id", "process_incarnation"):
        if not isinstance(binding[field], str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", binding[field]) is None:
            return False
    return isinstance(binding["cert_spki_sha256"], str) and re.fullmatch(r"[a-f0-9]{64}", binding["cert_spki_sha256"]) is not None


# The ``overlay`` of an SSH-only peer (the token claim and the peer entry's value).
OVERLAY_SSH = "ssh"


class PeerConflict(Exception):
    """The token's ``jti`` is already bound to a different WireGuard client public key, or the
    public key is already a peer of the other overlay kind."""


class PoolExhausted(Exception):
    """No free overlay address remains after reclaiming expired idle peers."""


class PeerStateError(RuntimeError):
    """Placement authority is unavailable; callers must not interpret it as idle."""


def empty_state() -> dict:
    return {
        "version": STATE_VERSION,
        "placed_at": None,
        "placed_config_id": None,
        "placed_generation": None,
        "placed_enrollment_generation": None,
        "placement_binding": None,
        "ssh_enabled": False,
        "interface_ready": False,
        "peers": {},
    }


def placement_isolated(state: dict) -> bool:
    """Whether the stamped placement is an isolated endpoint's (no owner access at all)."""
    return state.get("isolated") is True


def stamp_isolated(state: dict, isolated: bool) -> None:
    """Set (``true``) or drop the ``isolated`` stamp in ``state`` (mutated): a map without an
    isolated placement carries no key."""
    if isolated:
        state["isolated"] = True
    else:
        state.pop("isolated", None)


# The custody a guest attests for a placement's member volume: the key service's (``chutes_vault``),
# the owner's (``owner``) or the validator's escrow (``chutes_escrow``).
MEMBER_VOLUME = "member_volume"
VOLUME_CUSTODIES = frozenset({"chutes_vault", "owner", "chutes_escrow"})
VOLUME_CUSTODY_FIELDS = (
    "storage_uuid",
    "custody",
    "initialized",
    "kid",
    "approval_sha256",
    "approval_sequence",
    "approval_key",
    "key_check",
    "initialized_this_boot",
    "key_source",
)
# The record a ``volume-custody/v1`` reader takes (``member_volume``): the first six; the status
# serves the approval key on its own (``volume-custody/v2``) and the owner key's custody facts
# (``key_check``, ``initialized_this_boot``, ``key_source``) on their own (``volume-custody/v3``).
VOLUME_CUSTODY_V1_FIELDS = VOLUME_CUSTODY_FIELDS[:6]
VOLUME_KEY_CUSTODY_FIELDS = VOLUME_CUSTODY_FIELDS[7:]
# How an owner's key reached the guest: the SSH unlock prompt or a POST to /volume-key.
VOLUME_KEY_SOURCES = frozenset({"prompt", "posted"})
_VOLUME_BINDING_FIELDS = frozenset({"config_id", "placement_generation", "volume"})
_HEX16 = re.compile(r"[0-9a-f]{16}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_APPROVAL_KEY = re.compile(r"[A-Za-z0-9_-]{43}")
_MAX_APPROVAL_SEQUENCE = 2**31 - 1


def _canonical_uuid(value: object) -> bool:
    try:
        return isinstance(value, str) and str(UUID(value)) == value
    except ValueError:
        return False


def valid_volume_custody(volume: object) -> bool:
    """``{storage_uuid, custody, initialized, kid, approval_sha256, approval_sequence,
    approval_key, key_check, initialized_this_boot, key_source}`` exactly: a canonical uuid, a
    known custody, two bools (``initialized``, ``initialized_this_boot``), for ``owner`` only the
    ``key_check`` the owner's key matched (64 hex) and its ``key_source`` (``prompt`` or
    ``posted``), both null for the other custodies, and for ``chutes_vault`` only the key service's
    ``kid`` (16 hex), the approval's ``approval_sha256`` (64 hex), its ``approval_sequence`` (a
    positive int, never a bool) and the volume's ``approval_key`` the signed release names (raw
    Ed25519, 43 characters of base64url); all four null for the other custodies."""
    if not isinstance(volume, dict) or set(volume) != set(VOLUME_CUSTODY_FIELDS):
        return False
    if (
        not _canonical_uuid(volume["storage_uuid"])
        or volume["custody"] not in VOLUME_CUSTODIES
        or type(volume["initialized"]) is not bool
        or type(volume["initialized_this_boot"]) is not bool
        or (volume["initialized"] and not volume["initialized_this_boot"])
    ):
        return False
    if volume["custody"] == "owner":
        if not (
            isinstance(volume["key_check"], str)
            and _HEX64.fullmatch(volume["key_check"]) is not None
            and volume["key_source"] in VOLUME_KEY_SOURCES
        ):
            return False
    elif volume["key_check"] is not None or volume["key_source"] is not None:
        return False
    kid, digest, sequence, approval_key = (
        volume["kid"],
        volume["approval_sha256"],
        volume["approval_sequence"],
        volume["approval_key"],
    )
    if volume["custody"] != "chutes_vault":
        return kid is None and digest is None and sequence is None and approval_key is None
    return (
        isinstance(kid, str)
        and _HEX16.fullmatch(kid) is not None
        and isinstance(digest, str)
        and _HEX64.fullmatch(digest) is not None
        and type(sequence) is int
        and 1 <= sequence <= _MAX_APPROVAL_SEQUENCE
        and isinstance(approval_key, str)
        and _APPROVAL_KEY.fullmatch(approval_key) is not None
    )


def _valid_volume_binding(document: dict) -> bool:
    binding = document[MEMBER_VOLUME]
    return (
        isinstance(binding, dict)
        and set(binding) == _VOLUME_BINDING_FIELDS
        and document.get("placed_config_id") is not None
        and binding["config_id"] == document.get("placed_config_id")
        and binding["placement_generation"] == document.get("placed_generation")
        and valid_volume_custody(binding["volume"])
    )


def placement_volume_custody(state: dict) -> Optional[dict]:
    """The custody record of the placed workload's member volume, or None (no placement, no open
    volume, or a record of another placement: never shown across placements)."""
    binding = state.get(MEMBER_VOLUME)
    if (
        not isinstance(binding, dict)
        or state.get("placed_config_id") is None
        or binding.get("config_id") != state.get("placed_config_id")
        or binding.get("placement_generation") != state.get("placed_generation")
        or not valid_volume_custody(binding.get("volume"))
    ):
        return None
    return {name: binding["volume"][name] for name in VOLUME_CUSTODY_FIELDS}


def stamp_volume_custody(
    state: dict, config_id: str, placement_generation: Optional[int], volume: dict
) -> None:
    """Record ``volume`` for the placement in ``state`` (mutated). Raises ``ValueError`` when the
    map carries another placement (or none) or the record is malformed."""
    if (
        not isinstance(config_id, str)
        or state.get("placed_config_id") != config_id
        or state.get("placed_generation") != placement_generation
    ):
        raise ValueError("the volume custody names a placement the map does not carry")
    if not valid_volume_custody(volume):
        raise ValueError("the volume custody record is malformed")
    state[MEMBER_VOLUME] = {
        "config_id": config_id,
        "placement_generation": placement_generation,
        "volume": {name: volume[name] for name in VOLUME_CUSTODY_FIELDS},
    }


def drop_volume_custody(state: dict, config_id: Optional[str] = None) -> bool:
    """Drop the custody record from ``state`` (mutated): any record, or only ``config_id``'s.
    Returns whether the map changed."""
    binding = state.get(MEMBER_VOLUME)
    if MEMBER_VOLUME not in state:
        return False
    if (
        config_id is not None
        and isinstance(binding, dict)
        and binding.get("config_id") != config_id
    ):
        return False
    del state[MEMBER_VOLUME]
    return True


def _valid_state(document: object) -> bool:
    if not isinstance(document, dict):
        return False
    if document.get("version") != STATE_VERSION:
        return False
    if not isinstance(document.get("interface_ready"), bool):
        return False
    if not isinstance(document.get("ssh_enabled"), bool):
        return False
    if "isolated" in document and (
        document["isolated"] is not True or document.get("placed_config_id") is None
    ):
        # Present only as true, and only beside a placement.
        return False
    if MEMBER_VOLUME in document and not _valid_volume_binding(document):
        # Present only beside the placement it names, with a well-formed record.
        return False
    for field in ("placed_generation", "placed_enrollment_generation"):
        value = document.get(field)
        if value is not None and (type(value) is not int or value < 1):
            return False
    placed_at = document.get("placed_at")
    if placed_at is not None and (
        isinstance(placed_at, bool) or not isinstance(placed_at, int)
    ):
        return False
    placed_config_id = document.get("placed_config_id")
    binding = document.get("placement_binding")
    if binding is not None:
        if not valid_placement_binding(binding):
            return False
        if binding.get("schema") == "chutes.vm-placement.v2":
            # Keep the peer map's existing placement key, backed by the genuine lease.
            # VM launch generation is distinct from the physical lease generation.
            if binding["lease_id"] != placed_config_id or binding["launch_generation"] != document.get("placed_generation"):
                return False
        elif binding["config_id"] != placed_config_id:
            return False
    if placed_config_id is not None:
        if not isinstance(placed_config_id, str) or not placed_config_id or len(placed_config_id) > 128:
            return False
        if placed_at is None:
            return False
    elif placed_at is not None or document.get("placed_generation") is not None or document.get("placed_enrollment_generation") is not None:
        return False
    peers = document.get("peers")
    if not isinstance(peers, dict):
        return False
    for pubkey, entry in peers.items():
        if not isinstance(pubkey, str) or not isinstance(entry, dict):
            return False
        if not isinstance(entry.get("ip"), str):
            return False
        try:
            ipaddress.ip_address(entry["ip"])
        except ValueError:
            return False
        if "overlay" in entry and entry["overlay"] != OVERLAY_SSH:
            return False
    return True


def ssh_only(entry: dict) -> bool:
    """True for an SSH-only peer's entry."""
    return entry.get("overlay") == OVERLAY_SSH


class PeerState:
    """The persisted peer map at ``path`` (file 0600, directory 0700)."""

    def __init__(self, path: str | os.PathLike[str]):
        self.path = Path(path)

    @property
    def lock_path(self) -> Path:
        return self.path.with_name(self.path.name + ".lock")

    def _ensure_dir(self) -> None:
        directory = self.path.parent
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            os.chmod(directory, 0o700)
        except OSError:  # nosec B110 - best effort on a tmpfs we do not own (tests)
            pass

    def acquire(self) -> int:
        """Take the exclusive flock (blocking) and return the descriptor that holds it.

        Callers that must keep the lock across ``await`` points (the agent's flush runs ``wg``
        through an async runner) take it in a worker thread and hand the descriptor back to
        ``release``; the lock belongs to the open file description, not to the thread.
        """
        self._ensure_dir()
        fd = os.open(
            self.lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600
        )
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
        except BaseException:
            os.close(fd)
            raise
        return fd

    @staticmethod
    def release(fd: int) -> None:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    @contextlib.contextmanager
    def lock(self) -> Iterator[None]:
        """Exclusive flock for one read-modify-write cycle (re-entrant per process is NOT provided)."""
        fd = self.acquire()
        try:
            yield
        finally:
            self.release(fd)

    def load(self) -> dict:
        """Read bounded placement authority; absent/corrupt state is never idle authority."""
        try:
            fd = os.open(self.path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
            try:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise PeerStateError("wg peer state is not a regular single-link file")
                raw = os.read(fd, MAX_STATE_BYTES + 1)
                if len(raw) > MAX_STATE_BYTES:
                    raise PeerStateError("wg peer state exceeds its size limit")
            finally:
                os.close(fd)
        except OSError as exc:
            raise PeerStateError("wg placement authority is unavailable") from exc
        try:
            document = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise PeerStateError("wg placement authority is corrupt") from exc
        # A version-1 map is read as version 2 with ``interface_ready`` false, so no token is
        # admitted until ``wg_service`` brings the interface up again.
        if isinstance(document, dict) and document.get("version") == 1:
            document = {**empty_state(), **document, "version": STATE_VERSION, "interface_ready": False}
        if not _valid_state(document):
            raise PeerStateError("wg placement authority has an unexpected shape")
        return document

    def save(self, state: dict) -> None:
        """Atomically persist state with a unique temporary inode and directory fsync."""
        if not _valid_state(state):
            raise ValueError("refusing to persist a malformed wg peer state")
        self._ensure_dir()
        payload = json.dumps(state, sort_keys=True, separators=(",", ":")) + "\n"
        if len(payload.encode("utf-8")) > MAX_STATE_BYTES:
            raise PeerStateError("wg peer state exceeds its size limit")
        fd, tmp = tempfile.mkstemp(prefix=self.path.name + ".", suffix=".tmp", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise
        os.replace(tmp, self.path)
        os.chmod(self.path, 0o600)
        directory_fd = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)

    def reset(
        self,
        *,
        placed_at: Optional[int] = None,
        placed_config_id: Optional[str] = None,
        placement_generation: Optional[int] = None,
        enrollment_generation: Optional[int] = None,
        interface_ready: bool = False,
    ) -> dict:
        state = empty_state()
        state["placed_at"] = placed_at
        state["placed_config_id"] = placed_config_id
        state["placed_generation"] = placement_generation
        state["placed_enrollment_generation"] = enrollment_generation
        state["interface_ready"] = interface_ready
        self.save(state)
        return state


def used_addresses(
    state: dict, live_allowed_ips: Iterable[str], server_ip: str
) -> set[str]:
    used = {entry["ip"] for entry in state["peers"].values()}
    used.update(str(ipaddress.ip_address(ip)) for ip in live_allowed_ips)
    used.add(str(ipaddress.ip_address(server_ip)))
    return used


def allocate(
    state: dict,
    pubkey: str,
    jti: str,
    exp: int,
    cidr: str,
    server_ip: str,
    live_allowed_ips: Iterable[str],
    now: Optional[int] = None,
    overlay: Optional[str] = None,
) -> str:
    """Bind ``pubkey`` to an overlay address in ``state`` (mutated) and return the address.

    Same pubkey, same address (a fresh token extends ``exp``, an older one never shortens it). The
    same ``jti`` on another pubkey, or a pubkey presented with another ``overlay``, raises
    ``PeerConflict``. A full pool raises ``PoolExhausted``; callers reclaim first.
    """
    if overlay not in (None, OVERLAY_SSH):
        raise ValueError(f"unknown overlay {overlay!r}")
    peers = state["peers"]
    for other_pubkey, entry in peers.items():
        if entry.get("jti") == jti and other_pubkey != pubkey:
            raise PeerConflict(
                "provisioning token already bound to a different WireGuard peer"
            )
    existing = peers.get(pubkey)
    if existing is not None:
        if existing.get("overlay") != overlay:
            raise PeerConflict(
                "WireGuard peer is already bound to a different overlay access"
            )
        if int(exp) >= int(existing.get("exp") or 0):
            existing["jti"] = jti
            existing["exp"] = int(exp)
        return existing["ip"]
    used = used_addresses(state, live_allowed_ips, server_ip)
    network = ipaddress.ip_network(cidr, strict=False)
    for host in network.hosts():
        candidate = str(host)
        if candidate not in used:
            peers[pubkey] = {
                "ip": candidate,
                "jti": jti,
                "exp": int(exp),
                "added_at": int(now if now is not None else time.time()),
            }
            if overlay is not None:
                peers[pubkey]["overlay"] = overlay
            return candidate
    raise PoolExhausted("overlay address pool exhausted")


def expired_idle_peers(
    state: dict,
    handshakes: dict[str, int],
    now: Optional[int] = None,
    idle_after: int = DEFAULT_IDLE_AFTER_SECONDS,
) -> list[str]:
    """Pubkeys whose token has expired and whose last handshake is absent or older than
    ``idle_after`` seconds. An SSH-only peer is a candidate once its ``exp`` passes, whatever its
    handshakes: it lives only while fresh tokens extend it."""
    current = int(now if now is not None else time.time())
    reclaim: list[str] = []
    for pubkey, entry in state["peers"].items():
        exp = entry.get("exp")
        if not isinstance(exp, int) or exp >= current:
            continue
        if ssh_only(entry):
            reclaim.append(pubkey)
            continue
        last = handshakes.get(pubkey, 0) or 0
        if last == 0 or current - int(last) > idle_after:
            reclaim.append(pubkey)
    return reclaim


def drop_peers(state: dict, pubkeys: Iterable[str]) -> None:
    for pubkey in list(pubkeys):
        state["peers"].pop(pubkey, None)


def token_predates_placement(
    iat: object, placed_at: object, leeway_seconds: int
) -> bool:
    """The placement fence: a token minted (``iat``) more than ``leeway_seconds`` before the current
    workload was placed belongs to the pre-placement principal (the registering miner on an idle guest)
    and is rejected. No placement stamp -> nothing to fence."""
    if placed_at is None:
        return False
    try:
        return int(iat) + int(leeway_seconds) < int(placed_at)
    except (TypeError, ValueError):
        return True


def token_config_mismatch(config_id_claim: object, placed_config_id: object) -> bool:
    """Whether the token's ``config_id`` claim disagrees with the placement: once placed, the
    claim must equal ``placed_config_id``; with nothing placed, any claim is refused (it belongs to
    an ended placement and must never reach the idle guest-login path). A non-string claim is
    refused."""
    if placed_config_id is None:
        return config_id_claim is not None
    return not isinstance(config_id_claim, str) or config_id_claim != placed_config_id


def placement_rejection(
    claims: dict, state: dict, leeway_seconds: int
) -> Optional[str]:
    """The fence as chutes-provision applies it: the reason a token is refused on this guest, or
    None. Authoritative only under the map's lock.
    """
    if state.get("interface_ready") is not True:
        return "WireGuard placement authority is not ready"
    placed_config_id = state.get("placed_config_id")
    expected_scope = "workload_owner" if placed_config_id is not None else "guest_ops"
    if claims.get("scope") != expected_scope:
        return "provisioning token does not authorize this access scope"
    binding = state.get("placement_binding")
    claimed_binding = claims.get("placement_binding")
    if (binding != claimed_binding or (binding is not None and (
        not valid_placement_binding(binding) or not valid_placement_binding(claimed_binding)
    ))):
        return "provisioning token does not match the attested placement"
    for claim, field in (("placement_generation", "placed_generation"), ("enrollment_generation", "placed_enrollment_generation")):
        expected = state.get(field)
        if expected is not None and (type(claims.get(claim)) is not int or claims[claim] != expected):
            return "provisioning token does not match the placement generation"
    if token_predates_placement(
        claims.get("iat"), state.get("placed_at"), leeway_seconds
    ):
        return "provisioning token predates workload placement"
    placed_config_id = state.get("placed_config_id")
    if token_config_mismatch(claims.get("config_id"), placed_config_id):
        if placed_config_id is None:
            return "provisioning token is bound to a workload that is not placed"
        return "provisioning token is not bound to the placed workload"
    return None


def parse_wg_allowed_ips(text: str) -> set[str]:
    """Addresses from ``wg show <iface> allowed-ips`` (``<pubkey>\\t<cidr> [<cidr> ...]`` per line)."""
    addresses: set[str] = set()
    for line in text.splitlines():
        parts = line.split()
        for cidr in parts[1:]:
            if cidr == "(none)":
                continue
            try:
                addresses.add(str(ipaddress.ip_interface(cidr).ip))
            except ValueError:
                continue
    return addresses


def parse_wg_latest_handshakes(text: str) -> dict[str, int]:
    """``wg show <iface> latest-handshakes`` -> {pubkey: unix seconds (0 = never)}."""
    result: dict[str, int] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        try:
            result[parts[0]] = int(parts[1])
        except ValueError:
            continue
    return result


def parse_wg_peers(text: str) -> list[str]:
    """``wg show <iface> peers`` -> the pubkeys, one per line."""
    return [line.strip() for line in text.splitlines() if line.strip()]
