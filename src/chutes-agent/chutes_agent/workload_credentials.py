"""Agent-issued, purpose-limited workload credentials.

The agent never hands its attestation-bound boot key to a chute container. For every
``deploy_chute`` it mints fresh EC P-256 leaves signed by the boot key, carrying the
``chutes.workload-delegation-claims`` document; the validator verifies them against its records. The
claims, canonical bytes, extension OID and X.509 profile match the validator's verifier and are
pinned by ``tests/fixtures/workload_delegation_v1.json``. Launch tokens are verified with
``cryptography`` alone: ES256 under the measured launch public key.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, Literal, Optional

from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

DELEGATION_CLAIMS_SCHEMA = "chutes.workload-delegation-claims"
DELEGATION_CLAIMS_VERSION = 1
DELEGATION_EXTENSION_UUID = "7f3b6a9e-1c4d-4e2f-9a8b-0d5c6e7f8a91"
DELEGATION_EXTENSION_OID = "2.25.169120463441564571805523706989275744913"
WORKLOAD_COMMON_NAME_PREFIX = "chute-"
LEAF_NOT_BEFORE_SKEW = timedelta(seconds=300)
LAUNCH_JWT_ISSUER = "chutes"
KEY_ENV_VARIABLE = "CHUTES_TEE_TLS_KEY"

_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")
_MANIFEST_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
_RFC3339_Z = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
_SERIAL_FILE = "serial"
_RECORD_SUFFIX = ".json"
_ENV_SUFFIX = ".env"
# The launch JWT's own env-file (``<config>.launch.env``; its ``.env`` suffix keeps the
# startup sweep removing a leftover one).
_LAUNCH_ENV_SUFFIX = ".launch.env"
LAUNCH_ENV_VARIABLE = "CHUTES_LAUNCH_JWT"


class CredentialIssuanceError(RuntimeError):
    """Issuance refused; the runner reports it before ``podman run`` and the deploy ack fails."""


class WorkloadDelegationClaimsV1(BaseModel):
    """Identical to the validator's model; the canonical bytes are the byte contract."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema: Literal["chutes.workload-delegation-claims"] = DELEGATION_CLAIMS_SCHEMA
    version: Literal[1] = DELEGATION_CLAIMS_VERSION
    config_id: str = Field(..., min_length=1)
    chute_id: str = Field(..., min_length=1)
    user_id: str = Field(..., min_length=1)
    job_id: Optional[str] = None
    server_id: str = Field(..., min_length=1)
    container_repository: str = Field(..., min_length=1)
    container_manifest_digest: str
    launch_token_sha256: str
    issuer_spki_sha256: str
    delegation_serial: int = Field(..., ge=1)
    lease_id: Optional[str] = None
    lease_generation: Optional[int] = Field(default=None, ge=1)
    process_incarnation: Optional[str] = None
    issued_at: str

    @field_validator("container_manifest_digest")
    @classmethod
    def _digest(cls, value: str) -> str:
        if not _MANIFEST_DIGEST.fullmatch(value):
            raise ValueError(
                "container_manifest_digest must be sha256:<64 lowercase hex>"
            )
        return value

    @field_validator("launch_token_sha256", "issuer_spki_sha256")
    @classmethod
    def _sha256(cls, value: str) -> str:
        if not _SHA256_HEX.fullmatch(value):
            raise ValueError("expected 64 lowercase hex characters")
        return value

    @field_validator("issued_at")
    @classmethod
    def _issued_at(cls, value: str) -> str:
        if not _RFC3339_Z.fullmatch(value):
            raise ValueError("issued_at must be RFC 3339 UTC with a Z suffix")
        return value

    @field_validator("job_id", "lease_id", "process_incarnation")
    @classmethod
    def _optional_non_empty(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and not value:
            raise ValueError("optional identity fields are null or non-empty")
        return value


def canonical_claims_bytes(claims: WorkloadDelegationClaimsV1) -> bytes:
    return json.dumps(
        claims.model_dump(mode="json"),
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")


def claims_sha256(claims: WorkloadDelegationClaimsV1) -> str:
    return hashlib.sha256(canonical_claims_bytes(claims)).hexdigest()


def spki_sha256(certificate: x509.Certificate) -> str:
    return hashlib.sha256(
        certificate.public_key().public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    ).hexdigest()


def workload_common_name(config_id: str) -> str:
    return f"{WORKLOAD_COMMON_NAME_PREFIX}{config_id}"


def rfc3339_utc(moment: datetime) -> str:
    return (
        moment.astimezone(timezone.utc)
        .replace(microsecond=0)
        .strftime("%Y-%m-%dT%H:%M:%SZ")
    )


def _not_valid_after(certificate: x509.Certificate) -> datetime:
    value = getattr(certificate, "not_valid_after_utc", None)
    if value is None:  # pragma: no cover - cryptography < 42
        value = certificate.not_valid_after.replace(tzinfo=timezone.utc)
    return value


# --- launch JWT (ES256, compact JWS, no JWT library) -------------------------------------------

# Every launch token is explicitly typed. The validator uses the same constants; the fixture
# ``tests/fixtures/launch_jwt_v2.json`` asserts they agree.
LAUNCH_JWT_TYP = "chutes-launch+jwt"
LAUNCH_JWT_AUD = "chutes-launch"
LAUNCH_JWT_PURPOSE = "launch"
# The managed-block claim naming the Bittensor subnet (netuid) an isolated launch is for; absent or
# null: not isolated.
ISOLATED_NETUID_CLAIM = "isolated_netuid"
# The eight signed dispatch claims inside the managed block; the
# runner requires every one of them and refuses a deploy body that differs from them.
DISPATCH_CLAIM_NAMES = (
    "validator_ss58",
    "registry",
    "registry_insecure",
    "container_repository",
    "container_manifest_digest",
    "ref_str",
    "ports",
    "job_ports",
)
# The validator's ``ref_str`` grammar, reused verbatim.
REF_STR_PATTERN = r"^[a-z][a-z0-9_]*:[a-z][a-z0-9_]*$"
MANIFEST_DIGEST_PATTERN = _MANIFEST_DIGEST


def _b64url_decode(segment: str) -> bytes:
    padding = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(segment + padding)


def verify_launch_jwt(token: str, public_key_path: str) -> dict:
    """Verify the validator's launch token (ES256, ``typ``, ``iss``, ``purpose``, ``aud``, ``exp``)
    against the measured launch public key and return its payload. Any other token signed with the
    launch key is refused; any failure is a ``CredentialIssuanceError``.
    """

    try:
        with open(public_key_path, "rb") as handle:
            public_key = serialization.load_pem_public_key(handle.read())
    except (OSError, ValueError) as exc:
        raise CredentialIssuanceError(
            f"measured launch public key is unreadable ({public_key_path}): {exc}"
        ) from exc
    if not isinstance(public_key, ec.EllipticCurvePublicKey) or not isinstance(
        public_key.curve, ec.SECP256R1
    ):
        raise CredentialIssuanceError("measured launch public key is not P-256")
    if not isinstance(token, str) or token.count(".") != 2:
        raise CredentialIssuanceError("launch token is not a compact JWS")
    header_b64, payload_b64, signature_b64 = token.split(".")
    try:
        header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        signature = _b64url_decode(signature_b64)
    except (ValueError, UnicodeDecodeError) as exc:
        raise CredentialIssuanceError("launch token is malformed") from exc
    if not isinstance(header, dict) or header.get("alg") != "ES256":
        raise CredentialIssuanceError("launch token algorithm is not ES256")
    if header.get("typ") != LAUNCH_JWT_TYP:
        raise CredentialIssuanceError(f"launch token type is not {LAUNCH_JWT_TYP}")
    if not isinstance(payload, dict):
        raise CredentialIssuanceError("launch token payload is not an object")
    if len(signature) != 64:
        raise CredentialIssuanceError(
            "launch token signature is not a raw P-256 signature"
        )
    der_signature = encode_dss_signature(
        int.from_bytes(signature[:32], "big"), int.from_bytes(signature[32:], "big")
    )
    try:
        public_key.verify(
            der_signature,
            f"{header_b64}.{payload_b64}".encode("ascii"),
            ec.ECDSA(hashes.SHA256()),
        )
    except InvalidSignature as exc:
        raise CredentialIssuanceError(
            "launch token signature is not from the measured validator"
        ) from exc
    if payload.get("iss") != LAUNCH_JWT_ISSUER:
        raise CredentialIssuanceError("launch token issuer is not chutes")
    if payload.get("purpose") != LAUNCH_JWT_PURPOSE:
        raise CredentialIssuanceError(
            f"launch token purpose is not {LAUNCH_JWT_PURPOSE}"
        )
    audience = payload.get("aud")
    if isinstance(audience, list) and len(audience) == 1:
        audience = audience[0]
    if audience != LAUNCH_JWT_AUD:
        raise CredentialIssuanceError(f"launch token audience is not {LAUNCH_JWT_AUD}")
    expires = payload.get("exp")
    if not isinstance(expires, (int, float)) or isinstance(expires, bool):
        raise CredentialIssuanceError("launch token carries no expiry")
    # Advisory window: the validator's nonce, one-use and lease state is the freshness authority
    # (docs/guest-time-and-freshness.md).
    if float(expires) <= datetime.now(timezone.utc).timestamp():
        raise CredentialIssuanceError("launch token is expired")
    return payload


# --- issuance ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class WorkloadCredential:
    cert_pem: bytes
    key_pem: bytes
    issuer_pem: bytes
    claims: WorkloadDelegationClaimsV1
    claims_sha256: str
    spki_sha256: str


def build_workload_leaf(
    *,
    issuer_certificate: x509.Certificate,
    issuer_private_key,
    leaf_public_key,
    claims: WorkloadDelegationClaimsV1,
    now: datetime,
) -> x509.Certificate:
    """The workload leaf profile (identical to the validator's reference builder)."""

    if claims.issuer_spki_sha256 != spki_sha256(issuer_certificate):
        raise CredentialIssuanceError(
            "claims name a different issuer than the attested cert"
        )
    common_name = workload_common_name(claims.config_id)
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, common_name)])
    key_usage = x509.KeyUsage(
        digital_signature=True,
        content_commitment=False,
        key_encipherment=isinstance(leaf_public_key, rsa.RSAPublicKey),
        data_encipherment=False,
        key_agreement=False,
        key_cert_sign=False,
        crl_sign=False,
        encipher_only=False,
        decipher_only=False,
    )
    builder = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer_certificate.subject)
        .public_key(leaf_public_key)
        .serial_number(claims.delegation_serial)
        .not_valid_before(now - LEAF_NOT_BEFORE_SKEW)
        .not_valid_after(_not_valid_after(issuer_certificate))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(key_usage, critical=True)
        .add_extension(
            x509.ExtendedKeyUsage(
                [ExtendedKeyUsageOID.SERVER_AUTH, ExtendedKeyUsageOID.CLIENT_AUTH]
            ),
            critical=False,
        )
        .add_extension(
            x509.SubjectAlternativeName([x509.DNSName(common_name)]), critical=False
        )
        .add_extension(
            x509.SubjectKeyIdentifier.from_public_key(leaf_public_key), critical=False
        )
        .add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_public_key(
                issuer_certificate.public_key()
            ),
            critical=False,
        )
        .add_extension(
            x509.UnrecognizedExtension(
                x509.ObjectIdentifier(DELEGATION_EXTENSION_OID),
                canonical_claims_bytes(claims),
            ),
            critical=False,
        )
    )
    return builder.sign(issuer_private_key, hashes.SHA256())


def issue_workload_credential(
    *,
    issuer_cert_pem: bytes,
    issuer_key_pem: bytes,
    claims: WorkloadDelegationClaimsV1,
    leaf_private_key: Optional[ec.EllipticCurvePrivateKey] = None,
    now: Optional[datetime] = None,
) -> WorkloadCredential:
    """Mint a fresh EC P-256 workload key and its leaf signed by the attested boot key, which is
    used for one signature and never copied. Production callers pass neither ``leaf_private_key``
    nor ``now``.
    """

    try:
        issuer_certificate = x509.load_pem_x509_certificate(issuer_cert_pem)
        issuer_private_key = serialization.load_pem_private_key(
            issuer_key_pem, password=None
        )
    except (ValueError, TypeError) as exc:
        raise CredentialIssuanceError(
            f"attested certificate or key is unreadable: {exc}"
        ) from exc
    if not isinstance(
        issuer_private_key, (rsa.RSAPrivateKey, ec.EllipticCurvePrivateKey)
    ):
        raise CredentialIssuanceError("attested key must be RSA or EC")
    if issuer_private_key.public_key().public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
    ) != issuer_certificate.public_key().public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
    ):
        raise CredentialIssuanceError(
            "attested key does not match the attested certificate"
        )
    key = leaf_private_key or ec.generate_private_key(ec.SECP256R1())
    moment = now or datetime.now(timezone.utc)
    leaf = build_workload_leaf(
        issuer_certificate=issuer_certificate,
        issuer_private_key=issuer_private_key,
        leaf_public_key=key.public_key(),
        claims=claims,
        now=moment,
    )
    return WorkloadCredential(
        cert_pem=leaf.public_bytes(serialization.Encoding.PEM),
        key_pem=key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ),
        issuer_pem=issuer_certificate.public_bytes(serialization.Encoding.PEM),
        claims=claims,
        claims_sha256=claims_sha256(claims),
        spki_sha256=spki_sha256(leaf),
    )


def issue_measured_pair(
    *,
    issuer_cert_pem: bytes,
    issuer_key_pem: bytes,
    claims: WorkloadDelegationClaimsV1,
    now: Optional[datetime] = None,
) -> tuple[WorkloadCredential, WorkloadCredential]:
    """Mint one placement's leaf pair ``(W, G)`` under one boot-key load, each with its own key.

    W, the container leaf, carries ``claims`` (odd serial n); G, the measured leaf, the same claims
    with serial n + 1. W's key goes to the container, G's only to measured guest components (relay,
    ingress gate, private-mount helper), so the key the validator pins is one the workload never
    holds.
    """

    if claims.delegation_serial % 2 != 1:
        raise CredentialIssuanceError(
            "measured leaf pair requires an odd container-leaf serial"
        )
    measured_claims = parse_claims_document(
        {
            **claims.model_dump(mode="json"),
            "delegation_serial": claims.delegation_serial + 1,
        }
    )
    container_document = claims.model_dump(mode="json")
    measured_document = measured_claims.model_dump(mode="json")
    if measured_claims.delegation_serial != claims.delegation_serial + 1 or {
        **container_document,
        "delegation_serial": None,
    } != {**measured_document, "delegation_serial": None}:
        raise CredentialIssuanceError("measured leaf pair claims differ")
    try:
        issuer_certificate = x509.load_pem_x509_certificate(issuer_cert_pem)
        issuer_private_key = serialization.load_pem_private_key(
            issuer_key_pem, password=None
        )
    except (ValueError, TypeError) as exc:
        raise CredentialIssuanceError(
            f"attested certificate or key is unreadable: {exc}"
        ) from exc
    if not isinstance(
        issuer_private_key, (rsa.RSAPrivateKey, ec.EllipticCurvePrivateKey)
    ):
        raise CredentialIssuanceError("attested key must be RSA or EC")
    if issuer_private_key.public_key().public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
    ) != issuer_certificate.public_key().public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
    ):
        raise CredentialIssuanceError(
            "attested key does not match the attested certificate"
        )
    moment = now or datetime.now(timezone.utc)
    issued = []
    for leaf_claims in (claims, measured_claims):
        key = ec.generate_private_key(ec.SECP256R1())
        leaf = build_workload_leaf(
            issuer_certificate=issuer_certificate,
            issuer_private_key=issuer_private_key,
            leaf_public_key=key.public_key(),
            claims=leaf_claims,
            now=moment,
        )
        issued.append(
            WorkloadCredential(
                cert_pem=leaf.public_bytes(serialization.Encoding.PEM),
                key_pem=key.private_bytes(
                    serialization.Encoding.PEM,
                    serialization.PrivateFormat.PKCS8,
                    serialization.NoEncryption(),
                ),
                issuer_pem=issuer_certificate.public_bytes(serialization.Encoding.PEM),
                claims=leaf_claims,
                claims_sha256=claims_sha256(leaf_claims),
                spki_sha256=spki_sha256(leaf),
            )
        )
    container, measured = issued
    if container.spki_sha256 == measured.spki_sha256:
        raise CredentialIssuanceError("measured leaf pair shares one key")
    return container, measured


# --- per-boot serial, delegation records, key hand-off file ------------------------------------


def _atomic_write(path: Path, payload: bytes, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        os.fchmod(descriptor, mode)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def _config_component(config_id: str) -> str:
    if (
        not isinstance(config_id, str)
        or not config_id
        or config_id in {".", ".."}
        or "/" in config_id
        or config_id.startswith(".")
    ):
        raise CredentialIssuanceError("config_id is not a single path component")
    return config_id


def next_delegation_serial(directory: str, issuer_spki_sha256: str) -> int:
    """Allocate the next per-boot serial for ``issuer_spki_sha256`` (0600 ``<dir>/serial``). A new
    issuing key restarts at 1, as the validator expects; the counter lives on the per-boot tmpfs.
    """

    path = Path(directory) / _SERIAL_FILE
    current = 0
    try:
        document = json.loads(path.read_text("ascii"))
        if (
            isinstance(document, dict)
            and document.get("issuer_spki_sha256") == issuer_spki_sha256
            and isinstance(document.get("serial"), int)
            and not isinstance(document.get("serial"), bool)
            and document["serial"] >= 0
        ):
            current = document["serial"]
    except FileNotFoundError:
        pass
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        raise CredentialIssuanceError("delegation serial state is unreadable")
    allocated = current + 1
    _atomic_write(
        path,
        json.dumps(
            {"issuer_spki_sha256": issuer_spki_sha256, "serial": allocated},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("ascii")
        + b"\n",
    )
    return allocated


def next_delegation_pair(directory: str, issuer_spki_sha256: str) -> tuple[int, int]:
    """Allocate a leaf pair's serials ``(n, n + 1)`` with ``n`` odd from the per-issuer counter, so W
    always takes an odd serial and G the next even one."""

    first = next_delegation_serial(directory, issuer_spki_sha256)
    if first % 2 == 0:
        first = next_delegation_serial(directory, issuer_spki_sha256)
    second = next_delegation_serial(directory, issuer_spki_sha256)
    if first % 2 != 1 or second != first + 1:
        raise CredentialIssuanceError(
            "delegation serial pair allocation is inconsistent"
        )
    return first, second


def record_delegation(
    directory: str,
    config_id: str,
    *,
    serial: int,
    spki_sha256: str,
    claims_sha256: str,
    issued_at: str,
) -> Path:
    """Persist the public facts of one delegation (0600 JSON). NEVER the private key."""

    path = Path(directory) / f"{_config_component(config_id)}{_RECORD_SUFFIX}"
    _atomic_write(
        path,
        json.dumps(
            {
                "config_id": config_id,
                "serial": serial,
                "spki_sha256": spki_sha256,
                "claims_sha256": claims_sha256,
                "issued_at": issued_at,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("ascii")
        + b"\n",
    )
    return path


def retire_delegation(directory: str, config_id: str) -> bool:
    """Remove the delegation record (and any stale key or launch env-file) for ``config_id``;
    idempotent."""

    try:
        component = _config_component(config_id)
    except CredentialIssuanceError:
        return False
    removed = False
    for suffix in (_RECORD_SUFFIX, _ENV_SUFFIX, _LAUNCH_ENV_SUFFIX):
        path = Path(directory) / f"{component}{suffix}"
        try:
            path.unlink()
            removed = True
        except FileNotFoundError:
            pass
    return removed


def write_key_env_file(directory: str, config_id: str, key_pem: bytes) -> Path:
    """The private key travels to ``podman run`` through a 0600 ``--env-file``, never ``-e``, which
    would expose it in ``/proc/<pid>/cmdline``."""

    path = Path(directory) / f"{_config_component(config_id)}{_ENV_SUFFIX}"
    payload = (
        f"{KEY_ENV_VARIABLE}={base64.b64encode(key_pem).decode('ascii')}\n".encode(
            "ascii"
        )
    )
    _atomic_write(path, payload)
    return path


def write_launch_env_file(directory: str, config_id: str, token: str) -> Path:
    """The launch JWT travels to ``podman create`` through its own 0600 ``--env-file``, never ``-e``;
    the key env-file is read by the relay as one ``KEY=VALUE`` line, so it cannot share it. A token
    carrying CR, LF, NUL or a non-ASCII byte is refused before anything is written.
    """

    if (
        not isinstance(token, str)
        or not token
        or not token.isascii()
        or any(char in token for char in "\r\n\x00")
    ):
        raise CredentialIssuanceError("launch token cannot be carried by an env-file")
    path = Path(directory) / f"{_config_component(config_id)}{_LAUNCH_ENV_SUFFIX}"
    _atomic_write(path, f"{LAUNCH_ENV_VARIABLE}={token}\n".encode("ascii"))
    return path


@dataclass(frozen=True)
class SweepReport:
    removed_env_files: tuple[str, ...]
    retired_records: tuple[str, ...]
    kept_records: tuple[str, ...]


def sweep_delegations(
    directory: str, running_config_ids: Optional[Iterable[str]]
) -> SweepReport:
    """Startup hygiene: unlink every ``*.env`` and retire records whose container is not running.
    With ``running_config_ids=None`` (inventory unknown) records are kept.
    """

    root = Path(directory)
    if not root.is_dir():
        return SweepReport((), (), ())
    running = None if running_config_ids is None else set(running_config_ids)
    removed_env: list[str] = []
    retired: list[str] = []
    kept: list[str] = []
    for path in sorted(root.iterdir()):
        if path.name == _SERIAL_FILE or path.name.startswith("."):
            continue
        if path.suffix == _ENV_SUFFIX:
            try:
                path.unlink()
                removed_env.append(path.name)
            except FileNotFoundError:
                pass
            continue
        if path.suffix != _RECORD_SUFFIX:
            continue
        config_id = path.name[: -len(_RECORD_SUFFIX)]
        if running is not None and config_id not in running:
            try:
                path.unlink()
                retired.append(config_id)
            except FileNotFoundError:
                pass
        else:
            kept.append(config_id)
    return SweepReport(tuple(removed_env), tuple(retired), tuple(kept))


def parse_claims_document(document: dict) -> WorkloadDelegationClaimsV1:
    try:
        return WorkloadDelegationClaimsV1.model_validate(document)
    except ValidationError as exc:
        raise CredentialIssuanceError(f"delegation claims are invalid: {exc}") from exc
