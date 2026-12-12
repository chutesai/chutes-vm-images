"""The sandbox inventories' identity guard: the production twins measure chutes production's validator
identity, each vms.chutes.ai sandbox site inventory is exactly its twin apart from the site keys and
its build_env, the OpenShell variant's site inventory is exactly its site inventory apart from the
variant's keys, the site values are the committed site identity, every trust file is the committed
public file, and no sandbox inventory carries a dev or staging anchor or a dev diagnostic.

The site values and the dev and staging anchors are held by sha256, so this file publishes none of
them. Function-based tests.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml
from chutes_agent.measured_validator import (
    MEASURED_SOCKET_ORIGIN_RE,
    VALIDATOR_REGISTRY_RE,
    VALIDATOR_SS58_RE,
)
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

REPO = Path(__file__).resolve().parents[3]
GUEST = REPO / "ansible" / "guest"
TRUST = REPO / "guest-tools" / "sbx-site-trust"

# chutes production's validator identity, which every production twin measures.
PRODUCTION_HOTKEY = "5Dt7HZ7Zpw4DppPxFM7Ke3Cm7sDAWhsZXmM5ZAmE7dSVJbcQ"
PRODUCTION_SOCKET_URL = "wss://ws.chutes.ai"
PRODUCTION_REGISTRY = "registry.chutes.ai"
PRODUCTION_BASE_URL = "https://api.chutes.ai"

# Each vms.chutes.ai sandbox site inventory and its production twin.
SITE_TWINS = {
    "inventory.sandbox-tdx-gcp-vms.yml": "inventory.sandbox-tdx-gcp.yml",
    "inventory.sandbox-snp-gcp-vms.yml": "inventory.sandbox-snp-gcp.yml",
}
# The OpenShell variant's site inventory and the site inventory it keeps.
VARIANT_SITES = {
    "inventory.sandbox-openshell-tdx-gcp-vms.yml": "inventory.sandbox-tdx-gcp-vms.yml",
}
VARIANT_KEYS = {"sandbox_openshell"}
SANDBOX_INVENTORIES = sorted({*SITE_TWINS, *SITE_TWINS.values(), *VARIANT_SITES})

# What a site inventory commits that its twin takes from the overlays: the identity (each in the
# grammar the chutes-agent role asserts), the trust files (each a committed file under
# guest-tools/sbx-site-trust/, named from playbook_dir, which an extra-var cannot re-point) and the
# sandbox endpoints.
SITE_IDENTITY = {
    "validator": VALIDATOR_SS58_RE,
    "validator_socket_url": MEASURED_SOCKET_ORIGIN_RE,
    "validator_registry": VALIDATOR_REGISTRY_RE,
    "chutes_managed_control_url": re.compile(r"https://[A-Za-z0-9.-]+(?::[0-9]+)?"),
}
SITE_TRUST = (
    "chutes_validator_ca_src",
    "chutes_validator_pubkey_src",
    "chutes_cosign_pubkey_src",
    "chutes_sandbox_client_cert_src",
)
SITE_TRUST_FILE = re.compile(
    r"\{\{ playbook_dir \}\}/\.\./\.\./\.\./"
    r"(guest-tools/sbx-site-trust/[A-Za-z0-9][A-Za-z0-9._-]*)"
)
SITE_ENDPOINTS = {
    "sandbox_platform_endpoint_names": list,
    "sandbox_platform_endpoint_cidrs": list,
    "sandbox_dns_upstreams": list,
    "sandbox_mirror_endpoint": str,
    "sandbox_api_endpoint": str,
}
SITE_KEYS = {
    *SITE_IDENTITY,
    *SITE_TRUST,
    *SITE_ENDPOINTS,
    "chutes_send_client_cert_header",
}
# The site inventory whose relay ingress (the sandbox-node role's sandbox_relay_ingress_from)
# accepts the model relay port from the member network (one of its platform endpoint networks).
SITE_RELAY = {"inventory.sandbox-tdx-gcp-vms.yml"}
# The committed site identity: the sha256 of the canonical JSON of the site values (every site key
# but the trust files), as the identity commit filled them.
SITE_VALUE_KEYS = sorted(set(SITE_KEYS) - set(SITE_TRUST))
SITE_VALUES_SHA256 = "0683927d204cc0d9910a23c6b001445320c9964ad76fe7d3bc4f6e999672e1ef"
# Each trust file the site bakes: (its file under guest-tools/sbx-site-trust/, the file's sha256, the
# sha256 of its SubjectPublicKeyInfo DER). Public halves only.
SITE_TRUST_FILES = {
    "chutes_validator_ca_src": (
        "sbx-ca.crt",
        "8349b68c6f8e778a40b6e69ce1c33d701f1e62be80a543fdc7a981b8344428c3",
        "0a5bb59a29cb12a853c7cc44780e4f9e20a8d1dac169b94ff37f19146f502d25",
    ),
    "chutes_validator_pubkey_src": (
        "sbx-validator-launch.pub",
        "5f32ea2ee1677d7e2c4c9d5e7b8658998dca650b72839fead94b3f189284cf80",
        "c34e2630f70b3e94c63b0e5e637171e8a1d5791b3333312c8f2b1d6eb35ac65c",
    ),
    "chutes_cosign_pubkey_src": (
        "sbx-chute-image-cosign.pub",
        "09fba5401058e2146c57294200144adb42b5c63b53c4df7da567e72094f0474b",
        "ecb327cfc30522152a7f557298c790483ca4e4471accb8c16be0dec1a3e45c06",
    ),
    "chutes_sandbox_client_cert_src": (
        "sbx-sandboxd-client.crt",
        "a91fe6c68363a2f040c1d6c0eaa1dbefd7aa4e10dbbec37180428f716ae0def7",
        "c36bf6f69f326f5bc38eea66dad8f24f96287cd2e8c7af97532eaa8d710d8215",
    ),
}
# The dev and staging anchors, addresses and names a sandbox inventory must never carry, held by
# sha256: a public file by the file's sha256 and by its key's SubjectPublicKeyInfo sha256 (a
# re-issued certificate keeps its key), an identifying string by the sha256 of its text, and the
# dev overlays' identity values (and their hosts) by the sha256 of each.
DEV_STAGING_ANCHORS = {
    "df2f37137c65ca4ef9477553e9ddf22860cb65f31e00ba4efb6e9d048a9b2394": "dev validator CA (r1)",
    "c1ad38e36f432f2533bba44bf226e18596300e99691876afa94429046ed7b23d": "dev validator CA (r2)",
    "e6e2eb15bdb1f7af7b5b28faca77629dc5c922c931d6b069a2fe957f402b5ba0": "dev validator CA key",
    "44d04f3c66264107cd44d7e90b37b4c79b5cdfc4f25d795cb49889f5af41d048": "dev server leaf (r1)",
    "d41ca8252a5353fca4db695df1ddb429c1c7617384d49a1304e46b5c7753f1a0": "dev server leaf (r2)",
    "53f3939ed244075ea1838d034ff65e5abb5781f87fd305c12f08308ad69245d1": "dev server leaf key",
    "1e40b2d5f6b4e5d48e1dc039aa133282ad8193f1edbed541358400e1fa0322ed": "dev launch public key",
    "0c349be055e965abd5ce4e33982aa447ab90a602ea1f426f03640c79f0a0f13b": "dev launch key",
    "dcb334c1cc585ea9a66469cdf6132bbbc0eba4fccdc54fd19799066cecc38c03": "dev cosign public key",
    "9aa49a7fc848013742c2437852d7ff7c03299c1a9cc36a3374f4529109586ad1": "dev cosign key",
    "abb62e5c40dc6548f364fcf391cc23d729a5f70c2e6c86cac81dbe9cf2de65df": "dev sandboxd client cert",
    "3bc308bc03296684c519800651fca5945dce0a7a2e641aa6343f724889119efe": "dev sandboxd client key",
    "ebadaeabc5b54b58b53cc0023041931fe187e872a9d00b7fd997dbf6989ab27a": "dev sandbox launch pub",
    "d6d12402b0fc63587e72f6f1255fbe707e5ea135f7366c551a611fd8336d9d2b": "dev sandbox launch key",
    "c48c2a520dbe9aeed764ffb4a57c998395cfadcc44f0ade18d465a5db2fe697d": "dev validator hotkey",
    "227bfbfbacc2fddb878eb2ef10c4ac48872df4afd8ba367f6728e03514df12c6": "dev API address",
    "17d21ec48cee55dc3cd97ba8441637bce4e0ac7f57b049e2a68709ae61ff30b8": "dev public name",
    "44a963645ae308b72589eda143611990652cea4bb7c246bcc55d77d28113719e": "staging API address",
    "255062fd85223c1884559b1f621e7bd1edca54f568b1e16730477e6d7205e234": "dev overlay validator",
    "2630afe0bff17b9dd086accd916b5610f93562c0b052d80cb733712875ba276d": "dev overlay registry",
    "49e329faa9de694d7a20172504d149733b4c9f4d61507652aff33d3507eeb670": "dev overlay registry host",
    "ed30496d1c99d54d3aa3a9c5b5773a9f253dc4735a80c3a45a77bb388d95de5c": "dev overlay socket origin",
    "1a793285b0fffcd3d03178c2e1ed061ef4a8f6dd792013d4f696b72031a04c96": "dev overlay API origin",
    "e842d3448898e17e3de3f94b9b641f9e6dffe69280208852ae4e8990764dd8d7": "role's dev cosign key",
    "29e6c099a3824cf0d878a511959ef5571c7a4167c0e1c02ed0f1a6582888b4c0": "role's dev cosign key",
}
# The value every site key carried until the identity commit; it is refused.
PENDING_IDENTITY = "PENDING_VMS_SBX_IDENTITY"
# Dev diagnostics no inventory turns on.
DEV_FLAGS = (
    "gpu_debug_console",
    "gpu_guest_serial_journal",
    "gpu_allow_nonverity_debug",
)
PRODUCTION_IDENTITY = (
    PRODUCTION_HOTKEY,
    PRODUCTION_BASE_URL,
    PRODUCTION_SOCKET_URL,
    PRODUCTION_REGISTRY,
)
# The pieces of a value an anchor can hide in: a URL's scheme and host, an endpoint's host and port,
# a CIDR's address and prefix length.
VALUE_PIECES = re.compile(r"[/:@]+")
TELEMETRY_NAME = "telemetry.data.nvidia.com"


def _document(name: str) -> dict:
    return yaml.safe_load((GUEST / name).read_text(encoding="utf-8"))["all"]


def _vars(name: str) -> dict:
    return _document(name)["vars"]


def _build_host(document: dict) -> dict:
    hosts = (document.get("children", {}).get("host") or {}).get("hosts") or {}
    return hosts.get("localhost") or {}


def _hosts(document: dict) -> dict:
    """The document's children with the build host's release label left out (each sandbox
    inventory may set its own; test_inventory holds the labels)."""

    children = json.loads(json.dumps(document.get("children", {})))
    hosts = (children.get("host") or {}).get("hosts") or {}
    for variables in hosts.values():
        if isinstance(variables, dict):
            variables.pop("vm_version", None)
    return children


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _spki_sha256(payload: bytes) -> str | None:
    """The sha256 of the SubjectPublicKeyInfo DER of a PEM certificate or public key (None for
    anything else)."""

    try:
        if b"-----BEGIN CERTIFICATE-----" in payload:
            key = x509.load_pem_x509_certificate(payload).public_key()
        else:
            key = serialization.load_pem_public_key(payload)
    except ValueError:
        return None
    return _sha256(
        key.public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )


def _strings(value) -> list[str]:
    """Every string a value carries (list items and mapping values included), each with its
    pieces."""

    if isinstance(value, str):
        return [value, *(piece for piece in VALUE_PIECES.split(value) if piece)]
    if isinstance(value, dict):
        return [string for item in value.values() for string in _strings(item)]
    if isinstance(value, list):
        return [string for item in value for string in _strings(item)]
    return []


def _anchor_problems(key: str, value, forbidden: dict[str, str]) -> list[str]:
    return [
        f"{key} carries the {forbidden[digest]}"
        for digest in sorted({_sha256(string.encode()) for string in _strings(value)})
        if digest in forbidden
    ]


def _trust_payload_problems(
    key: str, payload: bytes, forbidden: dict[str, str]
) -> list[str]:
    problems = [
        f"{key} is the {forbidden[digest]}"
        for digest in (_sha256(payload), _spki_sha256(payload))
        if digest in forbidden
    ]
    if _spki_sha256(payload) is None:
        problems.append(f"{key} holds no PEM certificate or public key")
    return problems


def _site_value_problems(
    key: str, value, forbidden: dict[str, str] = DEV_STAGING_ANCHORS
) -> list[str]:
    """Why a site inventory's value is not acceptable: [] only for a value of the key's final form
    that carries no dev or staging anchor."""

    if value == PENDING_IDENTITY:
        return [f"{key} is still {PENDING_IDENTITY}"]
    if key in SITE_IDENTITY:
        problems = []
        if not (isinstance(value, str) and SITE_IDENTITY[key].fullmatch(value)):
            problems.append(f"{key} does not follow the role's grammar: {value!r}")
        if value in PRODUCTION_IDENTITY:
            problems.append(f"{key} is chutes production's {value!r}")
        return problems + _anchor_problems(key, value, forbidden)
    if key in SITE_TRUST:
        match = SITE_TRUST_FILE.fullmatch(value) if isinstance(value, str) else None
        if match is None:
            return [f"{key} names no file of guest-tools/sbx-site-trust/: {value!r}"]
        if not (REPO / match.group(1)).is_file():
            return [f"{key}: {match.group(1)} is not committed"]
        return _trust_payload_problems(
            key, (REPO / match.group(1)).read_bytes(), forbidden
        )
    if key in SITE_ENDPOINTS:
        if not (isinstance(value, SITE_ENDPOINTS[key]) and value):
            return [f"{key}: {value!r}"]
        return _anchor_problems(key, value, forbidden)
    return [f"{key} is not a site key"]


def test_every_sandbox_inventory_exists():
    names = {path.name for path in GUEST.glob("inventory.*.yml")}
    assert set(SANDBOX_INVENTORIES) <= names
    assert {name for name in names if name.startswith("inventory.sandbox-")} == set(
        SANDBOX_INVENTORIES
    )


@pytest.mark.parametrize("twin", sorted(SITE_TWINS.values()))
def test_a_production_twin_measures_the_production_validator_identity(twin: str):
    variables = _vars(twin)
    assert variables["validator"] == PRODUCTION_HOTKEY
    assert variables["validator_socket_url"] == PRODUCTION_SOCKET_URL
    assert variables["validator_registry"] == PRODUCTION_REGISTRY
    for key in (
        *SITE_TRUST,
        *SITE_ENDPOINTS,
        "chutes_managed_control_url",
        "sandbox_relay_ingress_from",
    ):
        assert key not in variables, (twin, key)
    assert _anchor_problems(twin, variables, DEV_STAGING_ANCHORS) == []


@pytest.mark.parametrize("inventory", SANDBOX_INVENTORIES)
def test_no_sandbox_inventory_turns_a_dev_diagnostic_on(inventory: str):
    variables = _vars(inventory)
    for flag in DEV_FLAGS:
        assert variables.get(flag, False) is False, (inventory, flag)
    assert variables.get("debug_build") is False
    assert PENDING_IDENTITY not in (GUEST / inventory).read_text(encoding="utf-8")


@pytest.mark.parametrize("site", sorted(SITE_TWINS))
def test_a_site_inventory_is_its_twin_apart_from_the_site_keys(site: str):
    """A sandbox site inventory differs from its twin only in the site keys (every one present),
    the relay network on the TDX site, and its own build_env (``<twin's>-vms``); its shapes and
    slot ports are the twin's. The twin takes none of the trust files or endpoints."""

    site_document, twin_document = _document(site), _document(SITE_TWINS[site])
    assert _hosts(site_document) == _hosts(twin_document)
    site_vars, twin_vars = site_document["vars"], twin_document["vars"]
    assert site_vars["build_env"] == twin_vars["build_env"] + "-vms"
    relay = {"sandbox_relay_ingress_from"} if site in SITE_RELAY else set()
    assert SITE_KEYS | relay <= set(site_vars)
    assert set(site_vars) - set(twin_vars) == (SITE_KEYS | relay) - set(twin_vars)
    assert set(twin_vars) - set(site_vars) == set()
    for key in sorted(set(twin_vars) - SITE_KEYS - {"build_env"}):
        assert site_vars[key] == twin_vars[key], (site, key)
    assert len(site_vars["gcp_prediction_rows"]) == 2
    assert site_vars["chutes_ingress_slot_tcp"].startswith("8100-")
    if relay:
        # The relay network is one of the site's platform endpoint networks (the member network).
        assert (
            site_vars["sandbox_relay_ingress_from"]
            in site_vars["sandbox_platform_endpoint_cidrs"]
        )
    assert site_vars["chutes_send_client_cert_header"] is False


@pytest.mark.parametrize("variant", sorted(VARIANT_SITES))
def test_the_variant_inventory_is_its_site_inventory_apart_from_the_variant(
    variant: str,
):
    variant_document = _document(variant)
    site_document = _document(VARIANT_SITES[variant])
    assert _hosts(variant_document) == _hosts(site_document)
    variant_vars, site_vars = variant_document["vars"], site_document["vars"]
    assert set(variant_vars) - set(site_vars) == VARIANT_KEYS
    # Neither the slot ports nor the model relay port: a variant member is never a runner.
    assert set(site_vars) - set(variant_vars) == {
        "chutes_ingress_slot_tcp",
        "sandbox_relay_ingress_from",
    }
    for key in sorted(SITE_KEYS - {"sandbox_platform_endpoint_names"}):
        assert variant_vars[key] == site_vars[key], (variant, key)
    assert variant_vars["sandbox_platform_endpoint_names"] == sorted(
        site_vars["sandbox_platform_endpoint_names"] + [TELEMETRY_NAME]
    )
    assert variant_vars["build_env"] == "sandbox-openshell-gcp-tdx-vms"
    assert variant_vars["gcp_prediction_rows"] == ["4=c3-standard-4"]
    assert variant_vars["sandbox_openshell"] is True
    # The release labels, where the inventories set them: the variant's is the site's with -os<N>.
    variant_host, site_host = _build_host(variant_document), _build_host(site_document)
    assert ("vm_version" in variant_host) is ("vm_version" in site_host)
    if "vm_version" in site_host:
        assert re.fullmatch(
            re.escape(str(site_host["vm_version"])) + r"-os[0-9]+",
            str(variant_host["vm_version"]),
        )


@pytest.mark.parametrize("site", sorted(SITE_TWINS))
def test_a_site_inventory_carries_the_site_values_in_their_final_form(site: str):
    site_vars = _vars(site)
    problems = [
        problem
        for key in sorted(SITE_KEYS - {"chutes_send_client_cert_header"})
        for problem in _site_value_problems(key, site_vars[key])
    ]
    assert problems == []
    text = (GUEST / site).read_text(encoding="utf-8")
    for marker in PRODUCTION_IDENTITY:
        assert marker not in text, (site, marker)


@pytest.mark.parametrize("site", [*sorted(SITE_TWINS), *sorted(VARIANT_SITES)])
def test_a_site_inventory_commits_the_site_identity(site: str):
    """The site values are the committed site identity (by digest), and each trust file is the
    site's public file (its sha256 and its key's), named from playbook_dir."""

    site_vars = _vars(site)
    assert set(SITE_VALUE_KEYS) | set(SITE_TRUST_FILES) == SITE_KEYS
    values = {key: site_vars[key] for key in SITE_VALUE_KEYS}
    if site in VARIANT_SITES:
        values["sandbox_platform_endpoint_names"] = [
            name
            for name in values["sandbox_platform_endpoint_names"]
            if name != TELEMETRY_NAME
        ]
    canonical = json.dumps(values, sort_keys=True, separators=(",", ":")).encode()
    assert _sha256(canonical) == SITE_VALUES_SHA256, site
    for key, (name, file_sha256, spki_sha256) in SITE_TRUST_FILES.items():
        relative = f"guest-tools/sbx-site-trust/{name}"
        assert site_vars[key] == "{{ playbook_dir }}/../../../" + relative, (site, key)
        payload = (REPO / relative).read_bytes()
        assert _sha256(payload) == file_sha256, relative
        assert _spki_sha256(payload) == spki_sha256, relative


def test_the_trust_directory_holds_the_four_public_files_only():
    names = sorted(path.name for path in TRUST.iterdir())
    assert names == sorted(name for name, _, _ in SITE_TRUST_FILES.values())
    for path in TRUST.iterdir():
        assert b"PRIVATE" not in path.read_bytes(), path.name


def test_the_site_value_check_refuses_off_form_values():
    accepted = {
        "validator": "5" + "A" * 47,
        "validator_socket_url": "wss://10.0.0.1",
        "validator_registry": "10.0.0.1:5000",
        "chutes_managed_control_url": "https://10.0.0.1",
        "sandbox_platform_endpoint_names": ["api"],
        "sandbox_platform_endpoint_cidrs": ["10.0.0.0/20"],
        "sandbox_dns_upstreams": [{"address": "192.0.2.1", "port": 853}],
        "sandbox_mirror_endpoint": "10.0.0.1:5002",
        "sandbox_api_endpoint": "10.0.0.1:9443",
    }
    for key, value in accepted.items():
        assert _site_value_problems(key, value) == [], key
        assert _site_value_problems(key, PENDING_IDENTITY) != [], key
    for key in SITE_TRUST:
        assert _site_value_problems(key, PENDING_IDENTITY) != [], key
    trust = "{{ playbook_dir }}/../../../guest-tools/sbx-site-trust/"
    for key, value in (
        ("validator", PRODUCTION_HOTKEY),
        ("validator", "PENDING"),
        ("validator_socket_url", PRODUCTION_SOCKET_URL),
        ("validator_socket_url", "https://10.0.0.1"),
        ("validator_registry", PRODUCTION_REGISTRY),
        ("validator_registry", "10.0.0.1/registry"),
        ("chutes_managed_control_url", "https://10.0.0.1/"),
        ("chutes_validator_ca_src", "/srv/identity/validator-ca.crt"),
        ("chutes_validator_ca_src", "{{ repo_root }}/guest-tools/sbx-site-trust/ca.crt"),
        ("chutes_validator_ca_src", trust + "absent.crt"),
        ("chutes_sandbox_client_cert_src", ""),
        ("sandbox_platform_endpoint_cidrs", []),
        ("sandbox_mirror_endpoint", ""),
        ("sandbox_api_endpoint", ["10.0.0.1:9443"]),
        ("not_a_site_key", "x"),
    ):
        assert _site_value_problems(key, value) != [], (key, value)


def _certificate(key, serial: int) -> bytes:
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "synthetic dev CA")])
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(serial)
        .not_valid_before(datetime(2026, 1, 1, tzinfo=timezone.utc))
        .not_valid_after(datetime(2027, 1, 1, tzinfo=timezone.utc))
        .sign(key, hashes.SHA256())
    )
    return certificate.public_bytes(serialization.Encoding.PEM)


def test_the_site_value_check_refuses_dev_and_staging_anchors():
    """An anchor is refused wherever a site value carries it: an identity value, a URL's or an
    endpoint's host, a CIDR's address, a DNS upstream's address, a trust file by its bytes and a
    re-issued certificate by its key."""

    assert all(re.fullmatch(r"[0-9a-f]{64}", digest) for digest in DEV_STAGING_ANCHORS)
    address, name, hotkey = "198.51.100.7", "dev-api.example", "5" + "D" * 47
    ca_key = ec.generate_private_key(ec.SECP256R1())
    first = _certificate(ca_key, 1)
    forbidden = {
        _sha256(address.encode()): "synthetic dev address",
        _sha256(name.encode()): "synthetic dev name",
        _sha256(hotkey.encode()): "synthetic dev hotkey",
        _sha256(first): "synthetic dev CA",
        _spki_sha256(first): "synthetic dev CA key",
    }
    upstream = {"address": address, "port": 853, "server_name": "dns.example"}
    for key, value in (
        ("validator", hotkey),
        ("validator_socket_url", f"wss://{address}"),
        ("validator_registry", f"{name}:5000"),
        ("chutes_managed_control_url", f"https://{address}:443"),
        ("sandbox_platform_endpoint_names", ["internal", name]),
        ("sandbox_platform_endpoint_cidrs", ["192.0.2.0/24", f"{address}/32"]),
        ("sandbox_dns_upstreams", [upstream]),
        ("sandbox_mirror_endpoint", f"{address}:5002"),
        ("sandbox_api_endpoint", f"{address}:9443"),
    ):
        problems = _site_value_problems(key, value, forbidden)
        assert problems and all("synthetic dev" in p for p in problems), (key, problems)
    reissued = _certificate(ca_key, 2)
    assert _trust_payload_problems("chutes_validator_ca_src", first, forbidden) == [
        "chutes_validator_ca_src is the synthetic dev CA",
        "chutes_validator_ca_src is the synthetic dev CA key",
    ]
    assert _trust_payload_problems("chutes_validator_ca_src", reissued, forbidden) == [
        "chutes_validator_ca_src is the synthetic dev CA key"
    ]
    other = _certificate(ec.generate_private_key(ec.SECP256R1()), 1)
    assert _trust_payload_problems("chutes_validator_ca_src", other, forbidden) == []
    assert _trust_payload_problems("chutes_validator_ca_src", b"x\n", forbidden) != []
    site_vars = _vars("inventory.sandbox-tdx-gcp-vms.yml")
    for key in sorted(SITE_KEYS - {"chutes_send_client_cert_header"}):
        assert _site_value_problems(key, site_vars[key], forbidden) == []


def test_the_build_identity_counts_every_sandbox_package_tree():
    """cpu-build-identity.py counts the ignored files of every source tree an image role copies,
    so its COPIED_SOURCE_TREES names each package the sandbox-node role copies (a file left there
    would otherwise land in the image unseen)."""

    script = (REPO / "guest-tools/scripts/cpu-build-identity.py").read_text(
        encoding="utf-8"
    )
    body = re.search(r"COPIED_SOURCE_TREES = \((.*?)\n\)", script, re.S)
    assert body is not None
    trees = set(re.findall(r"[\"']([^\"']+)[\"']", body.group(1)))
    defaults = yaml.safe_load(
        (GUEST / "roles/sandbox-node/defaults/main.yml").read_text(encoding="utf-8")
    )
    packages = {item["src"] for item in defaults["sandbox_node_packages"]}
    assert packages, "the role copies no package"
    for package in sorted(packages):
        assert f"src/{package}" in trees, package
