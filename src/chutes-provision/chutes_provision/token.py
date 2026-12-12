"""Provisioning-authorization token verification.

The token is an ES256 JWT the Chutes validator signs with its launch-config key, bound to this
guest's server id and verified against the validator public key measured into the image. It
authorizes a request; confidentiality comes from the TEE and the attested channel.

A consuming verification makes a token single-use: its ``jti`` is recorded for the rest of the boot
in a root-only tmpfs registry beside the WireGuard peer map (``ConsumedJtiRegistry``). The registry
is never pruned (a stepped guest clock cannot revive a token), survives a service restart, and an
unusable registry refuses every consuming verification.
"""

import json
import os
import re
import stat
import tempfile
from contextlib import suppress
from pathlib import Path
from typing import Any, Optional

import jwt
from chutes_guest_common.wg_peer_state import OVERLAY_SSH, valid_placement_binding

# Clock-skew tolerance (seconds) for iat/exp (NTP drift between the validator and the guest).
_LEEWAY_SECONDS = 60
# The longest an SSH-only overlay token may live (``exp - iat``): the validator mints it for 15
# minutes, and the guest-side revoke rests on that bound.
OVERLAY_SSH_MAX_SECONDS = 900

# The consumed-jti registry document: {"version": 1, "jtis": {jti: exp}}.
REGISTRY_VERSION = 1
# One boot never consumes more tokens than this; a full registry refuses (a fresh guest is required).
REGISTRY_CAPACITY = 65536
_REGISTRY_MAX_BYTES = 16 * 1024 * 1024


class TokenError(Exception):
    """Raised when a provisioning token is missing, malformed, replayed, or not authorized."""


class TokenRegistryError(TokenError):
    """The boot's consumed-jti registry is unavailable (unreadable, malformed, lost) or absent.

    Raised only on a consuming verification; the service answers 503 and writes nothing.
    """


class ConsumedJtiRegistry:
    """Consumed provisioning-token jtis for the rest of the boot.

    A root-only (0600) JSON file on tmpfs beside the WireGuard peer map, read and appended by the
    provisioning service inside its peer-map critical section. The first use of a boot finds
    neither the file nor its ``<name>.initialized`` marker and creates both; a missing file while
    the marker exists is a lost registry, never a silently empty one. Entries are never pruned.
    """

    def __init__(self, path: "str | os.PathLike[str]"):
        self.path = Path(path)
        self.marker = self.path.with_name(self.path.name + ".initialized")

    def _load(self) -> dict[str, float]:
        try:
            fd = os.open(self.path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
        except FileNotFoundError:
            if os.path.lexists(self.marker):
                raise TokenRegistryError(
                    "provisioning replay registry of this boot was lost"
                ) from None
            return {}
        except OSError as exc:
            raise TokenRegistryError(
                "provisioning replay registry is unreadable"
            ) from exc
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise TokenRegistryError(
                    "provisioning replay registry is not a regular single-link file"
                )
            chunks, size = [], 0
            while True:
                chunk = os.read(fd, 1 << 20)
                if not chunk:
                    break
                size += len(chunk)
                if size > _REGISTRY_MAX_BYTES:
                    raise TokenRegistryError(
                        "provisioning replay registry exceeds its size limit"
                    )
                chunks.append(chunk)
        except OSError as exc:
            raise TokenRegistryError(
                "provisioning replay registry is unreadable"
            ) from exc
        finally:
            os.close(fd)
        try:
            document = json.loads(b"".join(chunks).decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise TokenRegistryError(
                "provisioning replay registry is malformed"
            ) from exc
        if (
            not isinstance(document, dict)
            or set(document) != {"version", "jtis"}
            or type(document["version"]) is not int
            or document["version"] != REGISTRY_VERSION
            or not isinstance(document["jtis"], dict)
        ):
            raise TokenRegistryError(
                "provisioning replay registry has an unexpected version or shape"
            )
        jtis = document["jtis"]
        for jti, exp in jtis.items():
            if (
                not isinstance(jti, str)
                or isinstance(exp, bool)
                or not isinstance(exp, (int, float))
            ):
                raise TokenRegistryError(
                    "provisioning replay registry has an unexpected entry"
                )
        return {jti: float(exp) for jti, exp in jtis.items()}

    def _save(self, jtis: dict[str, float]) -> None:
        directory = self.path.parent
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        payload = json.dumps(
            {"version": REGISTRY_VERSION, "jtis": jtis},
            sort_keys=True,
            separators=(",", ":"),
        )
        fd, tmp = tempfile.mkstemp(
            prefix=self.path.name + ".", suffix=".tmp", dir=directory
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(tmp, 0o600)
            os.replace(tmp, self.path)
        except BaseException:
            with suppress(OSError):
                os.unlink(tmp)
            raise
        directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)

    def contains(self, jti: str) -> bool:
        """True when ``jti`` was consumed on this boot (raises TokenRegistryError if unusable)."""
        return jti in self._load()

    def record(self, jti: str, exp: float) -> None:
        """Record ``jti`` as consumed for the rest of the boot (never pruned)."""
        jtis = self._load()
        if jti in jtis:
            raise TokenError(
                "token already used (single-use); request a fresh provisioning token"
            )
        if len(jtis) >= REGISTRY_CAPACITY:
            raise TokenError(
                "provisioning replay registry is full for this boot; a fresh TD is required"
            )
        jtis[jti] = float(exp)
        try:
            self._save(jtis)
            if not os.path.lexists(self.marker):
                marker_fd = os.open(
                    self.marker,
                    os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC,
                    0o600,
                )
                os.close(marker_fd)
        except OSError as exc:
            raise TokenRegistryError(
                "provisioning replay registry could not be written"
            ) from exc


def verify_provision_token(
    token: str,
    validator_pubkey_pem: str,
    server_id: str,
    consume: bool = True,
    *,
    registry: Optional[ConsumedJtiRegistry] = None,
) -> dict[str, Any]:
    """Verify a validator-signed provisioning token bound to this instance; return its claims.

    Requires an ES256 signature, issuer "chutes", unexpired ``iat``/``exp``, a ``jti``, purpose
    "provision" and this ``server_id``. With ``consume`` the ``jti`` must be unrecorded in
    ``registry`` and is then recorded (a missing registry fails closed after the other checks).
    ``/wg/peer`` passes ``consume=False``: it is idempotent per client key and follows
    ``/provision``, which consumed the token. ``overlay`` is absent or ``"ssh"`` on a
    ``workload_owner`` token naming a placed workload. Raises ``TokenError``.
    """
    if not token:
        raise TokenError("missing provisioning token")
    if len(token) > 32768:
        raise TokenError("provisioning token exceeds its size limit")
    try:
        # Advisory window: the validator's nonce, one-use and lease state is the freshness authority
        # (docs/guest-time-and-freshness.md).
        claims = jwt.decode(
            token,
            validator_pubkey_pem,
            algorithms=["ES256"],
            issuer="chutes",
            # Tolerate small validator/instance clock skew on iat/exp (NTP drift).
            leeway=_LEEWAY_SECONDS,
            options={"require": ["iat", "iss", "exp", "jti"]},
        )
    except jwt.PyJWTError as exc:
        raise TokenError(f"invalid provisioning token: {exc}") from exc

    if claims.get("purpose") != "provision":
        raise TokenError("token is not a provisioning token (purpose != 'provision')")
    token_server = claims.get("server_id")
    if not token_server or token_server != server_id:
        raise TokenError("token is not bound to this instance")
    scope = claims.get("scope")
    if scope not in ("workload_owner", "guest_ops"):
        raise TokenError("token has no recognized provisioning scope")
    if scope == "workload_owner":
        config_id = claims.get("config_id")
        if not isinstance(config_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", config_id):
            raise TokenError("workload-owner token has no valid placement identity")
    else:
        if claims.get("config_id") is not None:
            raise TokenError("guest-ops token cannot name a workload")
        if not isinstance(claims.get("ops_id"), str) or not claims["ops_id"]:
            raise TokenError("guest-ops token has no maintenance operation")
        spki = claims.get("cert_spki_sha256")
        if not isinstance(spki, str) or not re.fullmatch(r"[a-f0-9]{64}", spki):
            raise TokenError("guest-ops token has no boot-key binding")
        if type(claims.get("enrollment_generation")) is not int or claims["enrollment_generation"] < 1:
            raise TokenError("guest-ops token has no enrollment binding")
    # ``overlay`` (optional): absent is full overlay access; "ssh" is an SSH-only gateway peer,
    # minted only for the owner of a placed container job (workload_owner with a config_id).
    # Any other value, null included, is refused.
    if "overlay" in claims:
        if claims["overlay"] != OVERLAY_SSH:
            raise TokenError("token names an unknown overlay access")
        if scope != "workload_owner" or not isinstance(claims.get("config_id"), str):
            raise TokenError("an SSH-only overlay token must name a placed workload")
        iat, exp = claims.get("iat"), claims.get("exp")
        if (
            not isinstance(iat, (int, float))
            or not isinstance(exp, (int, float))
            or isinstance(iat, bool)
            or isinstance(exp, bool)
            or exp - iat > OVERLAY_SSH_MAX_SECONDS + _LEEWAY_SECONDS
        ):
            raise TokenError("an SSH-only overlay token may live at most 15 minutes")
    for name in ("placement_generation", "enrollment_generation"):
        if claims.get(name) is not None and (type(claims[name]) is not int or claims[name] < 1):
            raise TokenError("invalid provisioning generation")
    binding = claims.get("placement_binding")
    if binding is not None:
        if (scope != "workload_owner" or not valid_placement_binding(binding)
                or binding["server_id"] != server_id):
            raise TokenError("invalid attested placement binding")
        gpu_vm = binding.get("schema") == "chutes.vm-placement.v2"
        placement_id = binding["lease_id"] if gpu_vm else binding["config_id"]
        if (placement_id != claims["config_id"] or (gpu_vm and
                binding["launch_generation"] != claims.get("placement_generation"))):
            raise TokenError("invalid attested placement binding")

    jti = claims.get("jti")
    if not isinstance(jti, str) or not jti.strip():
        raise TokenError("token has no usable jti (single-use marker)")
    if len(jti) > 128:
        raise TokenError("token single-use marker is too large")
    if consume:
        if registry is None:
            raise TokenRegistryError(
                "no consumed-token registry: a single-use provisioning token cannot be consumed"
            )
        if registry.contains(jti):
            raise TokenError(
                "token already used (single-use); request a fresh provisioning token"
            )
        registry.record(jti, float(claims["exp"]))
    return claims
