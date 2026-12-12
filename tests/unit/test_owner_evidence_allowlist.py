"""The GPU owner-evidence nginx serves exactly the owner and verifier routes.

A text guard (no nginx where these tests run): the one location allowlists the tokenless public
quote and event log and the GPU owner evidence; everything else 404s.
The listener is rendered from the image's TEE file (TDX or SEV-SNP), never both.
"""

import re
from pathlib import Path

import pytest

FILES = (
    Path(__file__).resolve().parents[2]
    / "ansible"
    / "guest"
    / "roles"
    / "attestation-service"
    / "files"
)
CONF = FILES / "standalone-proxy" / "chutes-owner-evidence.conf"
SNP_CONF = FILES / "sev-snp" / "chutes-owner-evidence.conf"
PROBES = (
    "/tdx/quote",
    "/tdx/event-log",
    "/gpu/owner-evidence",
    "/statement",
    "/attest",
    "/server/statement",
    "/devices",
    "/nvtrust/evidence",
    "/snp/report",
    "/snp/cert-chain",
    "/statement/",
)
RENDERS = {
    "tdx": (
        CONF,
        "~ ^/(tdx/(quote|event-log)|gpu/owner-evidence)$",
        {"/tdx/quote", "/tdx/event-log", "/gpu/owner-evidence"},
    ),
    "sev-snp": (
        SNP_CONF,
        "~ ^/(snp/report|gpu/owner-evidence)$",
        {"/snp/report", "/gpu/owner-evidence"},
    ),
}


@pytest.mark.parametrize("tee", sorted(RENDERS))
def test_owner_nginx_serves_only_owner_and_verifier_routes(tee):
    conf, location, expected = RENDERS[tee]
    text = conf.read_text(encoding="utf-8")
    locations = re.findall(r"^\s*location\s+(.+?)\s*\{", text, flags=re.MULTILINE)
    assert locations == [location, "/"]
    pattern = re.compile(location.removeprefix("~ "))
    served = {path for path in PROBES if pattern.fullmatch(path)}
    assert served == expected
    # Never both TEEs' quote routes.
    assert not ({"/tdx/quote", "/tdx/event-log"} <= served and "/snp/report" in served)
    assert re.search(r"location / \{ return 404; \}", text)
    assert "limit_except GET { deny all; }" in text
    assert "limit_req zone=chutes_owner_evidence burst=3 nodelay;" in text
    header = text.split("limit_req_zone", 1)[0]
    assert "provisioning token" in header


@pytest.mark.parametrize("tee", sorted(RENDERS))
def test_owner_nginx_accepts_tls13_only(tee):
    """The boot-key listener negotiates TLS 1.3 only (the shipped owner
    tooling is Python/OpenSSL 3); the TDX and SEV-SNP files carry the identical directive.
    """
    conf, _location, _expected = RENDERS[tee]
    text = conf.read_text(encoding="utf-8")
    protocols = re.findall(r"^\s*ssl_protocols\s+([^;]+);", text, flags=re.MULTILINE)
    assert protocols == ["TLSv1.3"]
    assert "TLSv1.2" not in text


def test_the_snp_listener_differs_from_the_tdx_file_only_in_routes_and_their_description():
    tdx = CONF.read_text(encoding="utf-8")
    snp = SNP_CONF.read_text(encoding="utf-8")
    tdx_body = tdx.split("limit_req_zone", 1)[1]
    snp_body = snp.split("limit_req_zone", 1)[1]
    assert snp_body == tdx_body.replace(
        "tdx/(quote|event-log)|gpu/owner-evidence",
        "snp/report|gpu/owner-evidence",
    )
