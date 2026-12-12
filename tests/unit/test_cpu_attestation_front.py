"""Managed CPU images front the attestation socket with a measured nginx route allowlist.

``templates/chutes-cpu-attestation.conf.j2``, rendered from the image's TEE and provider, serves
exactly ``/health`` and that TEE's public quote routes (TLS 1.3, GET only,
rate-limited); every other path is 404. The template is rendered with jinja2 here.
"""

import ast
import re
from pathlib import Path

import pytest
import yaml
from jinja2 import Environment, StrictUndefined

_REPO = Path(__file__).resolve().parents[2]
_GUEST = _REPO / "ansible/guest"
_ROLE = _GUEST / "roles/attestation-service"
_TEMPLATE = _ROLE / "templates/chutes-cpu-attestation.conf.j2"
_FRONT_TASK = _ROLE / "tasks/deploy-cpu-attestation-front.yml"
_SERVICE = _REPO / "src/chutes-guest-services/chutes_guest_services/services/attestation.py"
MANAGED_CPU_WHEN = "(attestation_user_facing | default(false)) and not (chutes_byovm | default(false) | bool)"
# Text of client-certificate verification against a baked CA (case-insensitive); the front's files
# carry none of it.
CLIENT_CERT_NEEDLES = (
    "ssl_client_certificate",
    "pins this ca",
    "ca-sign",
    "signing ca",
    "baked chutes attestation ca",
)

TDX_ROUTES = {"/health", "/tdx/quote", "/tdx/event-log"}
SNP_ROUTES = {"/health", "/snp/report", "/snp/cert-chain"}


def _environment():
    environment = Environment(undefined=StrictUndefined)
    environment.filters["bool"] = lambda value: (
        value if isinstance(value, bool) else str(value).lower() in {"true", "yes", "1"}
    )
    return environment


def render_front(**variables) -> str:
    return _environment().from_string(_TEMPLATE.read_text()).render(**variables)


def _service_routes() -> set[str]:
    """Every route the attestation service registers (``_setup_routes``)."""

    tree = ast.parse(_SERVICE.read_text())
    routes = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_api_route"
            and node.args
            and isinstance(node.args[0], ast.Constant)
        ):
            routes.add(node.args[0].value)
    assert {"/attest", "/devices", "/nvtrust/evidence", "/gpu/owner-evidence"} <= routes
    return routes


def _inventory_vars(name: str) -> dict:
    document = yaml.safe_load((_GUEST / name).read_text())
    return dict(document["all"]["vars"])


VARIANTS = {
    "tdx-bare-metal": (
        {"tee_type": "tdx", "provider": "bare-metal"},
        "~ ^/(health|tdx/(quote|event-log))$",
        TDX_ROUTES,
    ),
    "tdx-gcp": (
        {"tee_type": "tdx", "provider": "gcp"},
        "~ ^/(health|tdx/(quote|event-log))$",
        TDX_ROUTES,
    ),
    "sev-snp-bare-metal": (
        {"tee_type": "sev-snp", "provider": "bare-metal"},
        "~ ^/(health|snp/(report|cert-chain))$",
        SNP_ROUTES,
    ),
    # The GCP SEV-SNP front also serves the vTPM event log.
    "sev-snp-gcp": (
        {"tee_type": "sev-snp", "provider": "gcp"},
        "~ ^/(health|snp/(report|cert-chain)|vtpm/(quote|event-log))$",
        SNP_ROUTES | {"/vtpm/quote", "/vtpm/event-log"},
    ),
    # Runtime events: the log route beside the quote routes where a runtime register exists (TDX,
    # GCP SEV-SNP); bare-metal SEV-SNP has none and serves no log.
    "tdx-runtime-events": (
        {"tee_type": "tdx", "provider": "gcp", "chutes_runtime_events": True},
        "~ ^/(health|tdx/(quote|event-log)|runtime-events/event-log)$",
        TDX_ROUTES | {"/runtime-events/event-log"},
    ),
    "sev-snp-gcp-runtime-events": (
        {"tee_type": "sev-snp", "provider": "gcp", "chutes_runtime_events": "true"},
        "~ ^/(health|snp/(report|cert-chain)|vtpm/(quote|event-log)|runtime-events/event-log)$",
        SNP_ROUTES | {"/vtpm/quote", "/vtpm/event-log", "/runtime-events/event-log"},
    ),
    "sev-snp-bare-metal-runtime-events": (
        {"tee_type": "sev-snp", "provider": "bare-metal", "chutes_runtime_events": True},
        "~ ^/(health|snp/(report|cert-chain))$",
        SNP_ROUTES,
    ),
    # inventory.snp.yml (bare-metal SEV-SNP CPU) and inventory.storage-snp.yml define no
    # provider; the template must render their variable set under StrictUndefined.
    "inventory.snp.yml": (
        _inventory_vars("inventory.snp.yml"),
        "~ ^/(health|snp/(report|cert-chain))$",
        SNP_ROUTES,
    ),
    "inventory.storage-snp.yml": (
        _inventory_vars("inventory.storage-snp.yml"),
        "~ ^/(health|snp/(report|cert-chain))$",
        SNP_ROUTES,
    ),
}


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_the_front_serves_exactly_the_tee_owner_routes(variant):
    variables, location, expected = VARIANTS[variant]
    if variant.startswith("inventory."):
        # These SEV-SNP inventories define no provider at all.
        assert "provider" not in variables and variables["tee_type"] == "sev-snp"
    text = render_front(**variables)
    locations = re.findall(r"^\s*location\s+(.+?)\s*\{", text, flags=re.MULTILINE)
    assert locations == [location, "/"]
    pattern = re.compile(location.removeprefix("~ "))
    probes = _service_routes() | {path + "/" for path in _service_routes()}
    served = {path for path in probes if pattern.fullmatch(path)}
    assert served == expected
    for withheld in ("/attest", "/devices", "/nvtrust/evidence", "/gpu/owner-evidence"):
        assert withheld not in served
    assert re.search(r"location / \{ return 404; \}", text)


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_the_front_is_bounded_tls13_and_proxies_the_socket(variant):
    text = render_front(**VARIANTS[variant][0])
    for needle in (
        "limit_req_zone $binary_remote_addr zone=chutes_cpu_attestation:1m rate=1r/s;",
        "listen 0.0.0.0:8443 ssl;",
        "listen [::]:8443 ssl;",
        "ssl_certificate /etc/attestation-service/certs/server.crt;",
        "ssl_certificate_key /etc/attestation-service/certs/server.key;",
        "ssl_protocols TLSv1.3;",
        "client_max_body_size 1k;",
        "client_header_timeout 5s;",
        "client_body_timeout 5s;",
        "keepalive_timeout 5s;",
        "access_log off;",
        "limit_except GET { deny all; }",
        "limit_req zone=chutes_cpu_attestation burst=3 nodelay;",
        "proxy_pass http://unix:/run/attestation-service/attestation.sock;",
        "proxy_http_version 1.1;",
        "proxy_connect_timeout 3s;",
        "proxy_read_timeout 120s;",
        "proxy_send_timeout 5s;",
    ):
        assert needle in text, needle
    assert "TLSv1.2" not in text
    assert len(re.findall(r"^\s*ssl_protocols", text, flags=re.MULTILINE)) == 1


def test_the_rendered_port_follows_attestation_user_port():
    text = render_front(
        tee_type="tdx", provider="bare-metal", attestation_user_port=9443
    )
    assert "listen 0.0.0.0:9443 ssl;" in text
    assert "listen [::]:9443 ssl;" in text
    assert "8443" not in text


def test_the_front_is_installed_on_managed_cpu_images_only():
    tasks = yaml.safe_load((_ROLE / "tasks/main.yml").read_text())
    names = [task["name"] for task in tasks]
    front = next(
        task
        for task in tasks
        if task.get("ansible.builtin.include_tasks")
        == "deploy-cpu-attestation-front.yml"
    )
    standalone = next(
        task
        for task in tasks
        if task.get("ansible.builtin.include_tasks")
        == "deploy-standalone-attestation-proxy.yml"
    )
    assert names.index(front["name"]) > names.index(standalone["name"])
    assert front["when"] == MANAGED_CPU_WHEN
    expression = _environment().compile_expression(MANAGED_CPU_WHEN)
    managed_cpu = {"attestation_user_facing": True}
    assert expression(**managed_cpu) is True
    assert expression(**managed_cpu, chutes_byovm=False) is True
    assert expression(**managed_cpu, chutes_byovm=True) is False  # CPU owner image
    assert expression(**managed_cpu, chutes_byovm="true") is False
    assert expression(attestation_user_facing=False) is False  # GPU images
    assert expression() is False


def test_the_front_task_installs_the_template_and_refuses_an_unknown_tee():
    tasks = yaml.safe_load(_FRONT_TASK.read_text())
    template = next(task for task in tasks if "ansible.builtin.template" in task)
    assert template["ansible.builtin.template"] == {
        "src": "chutes-cpu-attestation.conf.j2",
        "dest": "/etc/nginx/conf.d/chutes-cpu-attestation.conf",
        "owner": "root",
        "group": "root",
        "mode": "0644",
    }
    copies = {
        task["ansible.builtin.copy"]["dest"]: task["ansible.builtin.copy"]["src"]
        for task in tasks
        if "ansible.builtin.copy" in task
    }
    assert (
        copies["/etc/systemd/system/nginx.service.d/10-chutes-attestation-proxy.conf"]
        == "standalone-proxy/nginx-chutes-attestation-proxy.conf"
    )
    assert any(
        task.get("ansible.builtin.file", {}).get("path")
        == "/etc/nginx/sites-enabled/default"
        and task["ansible.builtin.file"]["state"] == "absent"
        for task in tasks
    )
    enable = next(task for task in tasks if "ansible.builtin.systemd" in task)
    assert enable["ansible.builtin.systemd"]["name"] == "nginx"
    assert enable["ansible.builtin.systemd"]["enabled"] is True
    refuse = tasks[0]["ansible.builtin.assert"]
    (that,) = refuse["that"]
    check = _environment().compile_expression(that)
    for tee in ("tdx", "sev-snp", "snp", "amd-snp"):
        assert check(tee_type=tee) is True
    assert check() is True
    for tee in ("sev", "none", "tdx2"):
        assert check(tee_type=tee) is False


def test_the_role_files_carry_none_of_the_client_cert_needles():
    for path in (
        _TEMPLATE,
        _FRONT_TASK,
        _ROLE / "files/attestation-service-cpu-front.conf",
    ):
        if not path.exists():  # a file this checkout does not carry has nothing to scan
            continue
        text = path.read_text().lower()
        for needle in CLIENT_CERT_NEEDLES:
            assert needle not in text, (path.name, needle)
        assert "public_routes_only" not in text
