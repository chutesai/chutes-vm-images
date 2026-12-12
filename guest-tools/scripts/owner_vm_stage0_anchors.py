"""The guest images' dev-anchor deny list and the owner-VM stage 0's production anchor check.

Two committed files in ``guest-tools/owner-vm-stage0-anchors/`` decide whether a stage-0 identity's
``trust_anchors`` are production anchors: ``production-reference.json`` (the production anchors per
backend; ``state: none`` refuses every production build) and ``dev-anchors.json`` (sha256 digests of
the development anchors; a production identity naming any, or a missing list, is refused). Managed
CPU-family builds read the deny list too: any hit records ``dev_identity: true``. Standard library only
(it runs under the build host's system ``python3``).
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import re
from typing import Any, Mapping, NoReturn, Optional

ANCHORS_DIRECTORY = "guest-tools/owner-vm-stage0-anchors"
REFERENCE_PATH = f"{ANCHORS_DIRECTORY}/production-reference.json"
DENY_LIST_PATH = f"{ANCHORS_DIRECTORY}/dev-anchors.json"
REFERENCE_SCHEMA = "chutes.owner-vm-stage0-production-anchors"
DENY_LIST_SCHEMA = "chutes.owner-vm-stage0-dev-anchors"
DENY_LIST_VERSION = 2
BACKENDS = ("gcp", "bare-metal")
REFERENCE_STATES = ("none", "issued")
ANCHOR_KEYS = (
    "claim_token_keys",
    "launch_public_key_id",
    "launch_public_key_sha256",
    "api_ca_sha256",
    "managed_control_url",
)
BARE_METAL_ONLY = ANCHOR_KEYS[1:]
DENY_LIST_KEYS = (
    "key_ids",
    "key_file_sha256",
    "api_ca_sha256",
    "api_ca_certificate_sha256",
    # The development control origins, the development validator's hosts (any port: its control,
    # socket and registry endpoints) and its ss58s, each as the sha256 of its canonical form
    # (deny_digest), and the client-cert header posture it needs (the header forward, true).
    "managed_control_url_sha256",
    "validator_host_sha256",
    "validator_ss58_sha256",
    "send_client_cert_header",
)
_HEX64 = re.compile(r"[0-9a-f]{64}")
# cpu-build-identity.py's MANAGED_CONTROL_URL_RE (the chutes-agent role's grammar), with its parts.
_CONTROL_URL = re.compile(r"https://([A-Za-z0-9.-]+)(?::([0-9]+))?")
# The chutes-agent role's socket-origin and registry grammars (cpu-build-identity.py), with their parts.
_SOCKET_URL = re.compile(r"wss://([A-Za-z0-9.-]+)(?::([0-9]+))?")
_REGISTRY = re.compile(r"([A-Za-z0-9.-]+)(?::([0-9]+))?")
_CERTIFICATE = re.compile(
    rb"-----BEGIN CERTIFICATE-----(.*?)-----END CERTIFICATE-----", re.S
)
# Every PEM boundary of a CA file, whatever its label (OpenSSL's trust-store reader also
# loads "TRUSTED CERTIFICATE" and "X509 CERTIFICATE" blocks, which the digest above would not see).
_PEM_BOUNDARY = re.compile(rb"-----(BEGIN|END)([^\r\n]*?)-----")


class AnchorError(ValueError):
    pass


def _fail(message: str) -> NoReturn:
    raise AnchorError(message)


def _is_hex64(value: Any) -> bool:
    return isinstance(value, str) and _HEX64.fullmatch(value) is not None


def _refuse_repeated_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    document: dict[str, Any] = {}
    for key, value in pairs:
        if key in document:
            _fail(f"repeated key {key!r}")
        document[key] = value
    return document


def _refuse_constant(name: str) -> Any:
    raise AnchorError(f"the non-JSON constant {name}")


def deny_digest(value: str) -> str:
    """The deny list's form of a control origin (``control_origin``), a host (``endpoint_host``) or an
    ss58: the sha256 of its UTF-8 bytes, so the list names no dev endpoint or address in clear.
    """

    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _document(
    payload: bytes, label: str, schema: str, version: int = 1
) -> dict[str, Any]:
    try:
        document = json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=_refuse_repeated_keys,
            parse_constant=_refuse_constant,
        )
    except (UnicodeDecodeError, ValueError) as exc:
        raise AnchorError(f"the {label} is not valid JSON: {exc}") from exc
    if (
        not isinstance(document, dict)
        or document.get("schema") != schema
        or type(document.get("version")) is not int
        or document["version"] != version
    ):
        _fail(f"the {label} is not a {schema} v{version} document")
    return document


def control_origin(url: str) -> str:
    """The origin a control URL names, for comparison: lower-case host without a trailing dot, the
    port only when it is not 443."""

    match = _CONTROL_URL.fullmatch(url)
    if match is None:
        _fail(f"not an https://host[:port] control origin: {url!r}")
    host, port = match.group(1).lower().rstrip("."), match.group(2)
    if not host:
        _fail(f"not an https://host[:port] control origin: {url!r}")
    if port is None or int(port) == 443:
        return f"https://{host}"
    return f"https://{host}:{int(port)}"


def endpoint_host(value: str, pattern: re.Pattern[str], label: str) -> str:
    """The host an https control URL, a wss socket origin or a registry names (``pattern`` is the role's
    grammar for it), lower case without a trailing dot: the deny list matches a dev host on any port.
    """

    match = pattern.fullmatch(value) if isinstance(value, str) else None
    host = match.group(1).lower().rstrip(".") if match is not None else ""
    if not host:
        _fail(f"not a {label}: {value!r}")
    return host


def certificate_digests(pem: bytes) -> list[str]:
    """sha256 of the DER of every certificate in a PEM file (the same CA re-encoded keeps them). A file
    with any PEM block other than ``CERTIFICATE`` is refused (fail closed): a certificate under another
    label is still a trust anchor to OpenSSL but would escape the deny list."""

    labels = {label for _kind, label in _PEM_BOUNDARY.findall(pem)}
    if labels - {b" CERTIFICATE"}:
        _fail(
            "a CA file holds only CERTIFICATE PEM blocks; it names "
            + ", ".join(
                sorted(
                    repr(label.decode("ascii", "replace").strip()) for label in labels
                )
            )
        )
    digests = []
    for block in _CERTIFICATE.finditer(pem):
        try:
            der = base64.b64decode(b"".join(block.group(1).split()), validate=True)
        except (binascii.Error, ValueError) as exc:
            raise AnchorError(
                "the managed-control API CA holds a certificate block that is not base64"
            ) from exc
        digests.append(hashlib.sha256(der).hexdigest())
    return digests


def load_deny_list(payload: Optional[bytes]) -> dict[str, frozenset[Any]]:
    """The committed dev-anchor deny list: each list sorted, distinct and non-empty."""

    if payload is None:
        _fail(
            f"there is no committed dev-anchor deny list ({DENY_LIST_PATH}): a production stage 0 is refused"
        )
    document = _document(
        payload, "dev-anchor deny list", DENY_LIST_SCHEMA, DENY_LIST_VERSION
    )
    if set(document) != {"schema", "version", *DENY_LIST_KEYS}:
        _fail("the dev-anchor deny list does not carry exactly its keys")
    deny: dict[str, frozenset[Any]] = {}
    for key in DENY_LIST_KEYS:
        values = document[key]
        member = bool if key == "send_client_cert_header" else str
        if (
            not isinstance(values, list)
            or not values
            or not all(type(value) is member for value in values)
            or values != sorted(set(values))
        ):
            _fail(
                f"the dev-anchor deny list's {key} is not a sorted, distinct, non-empty list"
            )
        if key == "send_client_cert_header":
            if values != [True]:
                _fail(
                    "the dev-anchor deny list's send_client_cert_header is [true]: the header forward is the "
                    "dev validator's posture"
                )
        elif not all(_is_hex64(value) for value in values):
            _fail(f"the dev-anchor deny list's {key} are not sha256 digests")
        deny[key] = frozenset(values)
    return deny


def _control_url_hit(url: str, deny: Mapping[str, frozenset[Any]]) -> bool:
    return (
        deny_digest(control_origin(url)) in deny["managed_control_url_sha256"]
        or deny_digest(endpoint_host(url, _CONTROL_URL, "control origin"))
        in deny["validator_host_sha256"]
    )


def dev_anchor_hits(
    anchors: Mapping[str, Any],
    deny: Mapping[str, frozenset[str]],
    api_ca_pem: Optional[bytes] = None,
) -> list[str]:
    """The anchors of a ``trust_anchors`` block that are on the deny list, by name."""

    hits = []
    keys = anchors.get("claim_token_keys") or []
    for index, key in enumerate(keys):
        if key.get("key_id") in deny["key_ids"]:
            hits.append(f"claim_token_keys[{index}].key_id")
        if key.get("sha256") in deny["key_file_sha256"]:
            hits.append(f"claim_token_keys[{index}].sha256")
    if anchors.get("launch_public_key_id") in deny["key_ids"]:
        hits.append("launch_public_key_id")
    if anchors.get("launch_public_key_sha256") in deny["key_file_sha256"]:
        hits.append("launch_public_key_sha256")
    if anchors.get("api_ca_sha256") in deny["api_ca_sha256"]:
        hits.append("api_ca_sha256")
    if api_ca_pem is not None and set(certificate_digests(api_ca_pem)) & set(
        deny["api_ca_certificate_sha256"]
    ):
        hits.append("the API CA's certificate")
    url = anchors.get("managed_control_url")
    if url is not None and _control_url_hit(url, deny):
        hits.append("managed_control_url")
    return hits


def managed_dev_anchor_hits(
    anchors: Mapping[str, Any],
    deny: Mapping[str, frozenset[Any]],
    *,
    validator_ca_pem: Optional[bytes],
    cosign_public_key_id: Optional[str],
    send_client_cert_header: bool,
) -> list[str]:
    """The anchors of a managed CPU-family ``trust_anchors`` block (``chutes.cpu-build-identity``)
    that are on the deny list, by name, plus the baked inputs the block records only by file digest: the
    validator CA's certificates (``validator_ca_pem``; ``None`` for a CA-less build), the cosign key's
    SubjectPublicKeyInfo sha256 (``None`` when the file is not a PEM public key) and the client-cert header.
    """

    hits = []
    if anchors.get("launch_public_key_id") in deny["key_ids"]:
        hits.append("launch_public_key_id")
    if anchors.get("launch_public_key_sha256") in deny["key_file_sha256"]:
        hits.append("launch_public_key_sha256")
    if anchors.get("validator_ca_sha256") in deny["api_ca_sha256"]:
        hits.append("validator_ca_sha256")
    if validator_ca_pem is not None and set(
        certificate_digests(validator_ca_pem)
    ) & set(deny["api_ca_certificate_sha256"]):
        hits.append("the validator CA's certificate")
    if anchors.get("cosign_public_key_sha256") in deny["key_file_sha256"]:
        hits.append("cosign_public_key_sha256")
    if cosign_public_key_id is not None and cosign_public_key_id in deny["key_ids"]:
        hits.append("the cosign public key")
    if _control_url_hit(anchors["managed_control_url"], deny):
        hits.append("managed_control_url")
    ss58 = anchors.get("validator_ss58")
    if isinstance(ss58, str) and deny_digest(ss58) in deny["validator_ss58_sha256"]:
        hits.append("validator_ss58")
    for name, pattern, label in (
        ("validator_socket_url", _SOCKET_URL, "socket origin"),
        ("validator_registry", _REGISTRY, "registry"),
    ):
        host = endpoint_host(anchors[name], pattern, label)
        if deny_digest(host) in deny["validator_host_sha256"]:
            hits.append(name)
    if send_client_cert_header in deny["send_client_cert_header"]:
        hits.append("chutes_send_client_cert_header")
    return hits


def _validate_block(backend: str, block: Any) -> None:
    """One backend's anchors, in exactly the ``trust_anchors`` grammar the identity tool records."""

    if not isinstance(block, dict) or set(block) != set(ANCHOR_KEYS):
        _fail(
            f"the production anchor reference's {backend} block does not carry exactly the identity's anchors"
        )
    keys = block["claim_token_keys"]
    if (
        not isinstance(keys, list)
        or not keys
        or any(
            not isinstance(key, dict)
            or set(key) != {"key_id", "sha256"}
            or not _is_hex64(key["key_id"])
            or not _is_hex64(key["sha256"])
            for key in keys
        )
    ):
        _fail(
            f"the production anchor reference's {backend} block names no valid claim-token key"
        )
    ids = [key["key_id"] for key in keys]
    if ids != sorted(set(ids)):
        _fail(
            f"the production anchor reference's {backend} claim-token keys are not sorted and distinct"
        )
    if backend == "gcp":
        if any(block[name] is not None for name in BARE_METAL_ONLY):
            _fail(
                "the production anchor reference's gcp block names a bare-metal anchor"
            )
        return
    if not all(
        _is_hex64(block[name])
        for name in (
            "launch_public_key_id",
            "launch_public_key_sha256",
            "api_ca_sha256",
        )
    ):
        _fail(
            "the production anchor reference's bare-metal launch key and API CA are not sha256 digests"
        )
    url = block["managed_control_url"]
    if not isinstance(url, str) or _CONTROL_URL.fullmatch(url) is None:
        _fail(
            "the production anchor reference's bare-metal managed_control_url is not https://host[:port]"
        )


def load_reference(
    payload: Optional[bytes], deny: Mapping[str, frozenset[str]]
) -> dict[str, Any]:
    """The committed production anchor reference, none of whose anchors is a dev anchor."""

    if payload is None:
        _fail(
            f"there is no committed production anchor reference ({REFERENCE_PATH}): a production stage 0 "
            "is refused"
        )
    document = _document(payload, "production anchor reference", REFERENCE_SCHEMA)
    if set(document) != {"schema", "version", "state", "backends"}:
        _fail("the production anchor reference does not carry exactly its keys")
    state, backends = document["state"], document["backends"]
    if state not in REFERENCE_STATES or not isinstance(backends, dict):
        _fail(
            "the production anchor reference's state is none or issued, with a backends map"
        )
    if state == "none":
        if backends:
            _fail("a production anchor reference in state none names no backend")
        return document
    if not backends or not set(backends) <= set(BACKENDS):
        _fail(
            "an issued production anchor reference names the anchors of gcp and/or bare-metal"
        )
    for backend, block in backends.items():
        _validate_block(backend, block)
        hits = dev_anchor_hits(block, deny)
        if hits:
            _fail(
                f"the production anchor reference's {backend} block names dev anchors: {', '.join(hits)}"
            )
    return document


def require_production_anchors(
    anchors: Mapping[str, Any],
    backend: str,
    *,
    reference: Optional[bytes],
    deny_list: Optional[bytes],
    api_ca_pem: Optional[bytes] = None,
) -> None:
    """Refuse a production stage-0 identity whose anchors are dev anchors or are not the reference's.

    The deny list is checked first, so dev anchors are refused whatever the reference holds (also when it
    is missing or names no production anchors)."""

    deny = load_deny_list(deny_list)
    hits = dev_anchor_hits(anchors, deny, api_ca_pem)
    if hits:
        _fail(
            "a production stage 0 bakes dev anchors (the dev-anchor deny list names them): "
            + ", ".join(hits)
        )
    document = load_reference(reference, deny)
    if document["state"] == "none":
        _fail(
            "the committed production anchor reference has no production anchors (state none): every "
            "production stage 0 is refused until the site's anchors are committed"
        )
    expected = document["backends"].get(backend)
    if expected is None:
        _fail(f"the committed production anchor reference names no {backend} anchors")
    differ = _differences(anchors, expected)
    if differ:
        _fail(
            "a production stage 0's anchors differ from the committed production anchor reference: "
            + ", ".join(differ)
        )


def _differences(anchors: Mapping[str, Any], expected: Mapping[str, Any]) -> list[str]:
    return [
        name
        for name in sorted(set(anchors) | set(expected))
        if anchors.get(name, KeyError) != expected.get(name, KeyError)
    ]
