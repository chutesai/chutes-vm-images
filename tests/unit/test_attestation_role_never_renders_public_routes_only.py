"""The measured attestation-service role never sets PUBLIC_ROUTES_ONLY.

The posture is derived from the transport and the image; ``PUBLIC_ROUTES_ONLY=false`` is a dev-only
escape that must never be templated into a measured image.
"""

from pathlib import Path

import pytest
from jinja2 import Environment, StrictUndefined

_ROLE = (
    Path(__file__).resolve().parents[2]
    / "ansible"
    / "guest"
    / "roles"
    / "attestation-service"
)
_TOKEN = "PUBLIC_ROUTES_ONLY"


def _role_files():
    files = sorted(path for path in _ROLE.rglob("*") if path.is_file())
    assert files, f"attestation-service role missing at {_ROLE}"
    return files


def _is_comment(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("#") or stripped.startswith("{#")


def test_role_never_sets_public_routes_only():
    offenders = []
    mentions = 0
    for path in _role_files():
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for number, line in enumerate(text.splitlines(), 1):
            if _TOKEN in line:
                mentions += 1
                if not _is_comment(line):
                    offenders.append(
                        f"{path.relative_to(_ROLE)}:{number}: {line.strip()}"
                    )
    assert not offenders, "PUBLIC_ROUTES_ONLY set outside a comment:\n" + "\n".join(
        offenders
    )
    assert (
        mentions >= 1
    ), "no comment in the role documents that PUBLIC_ROUTES_ONLY is never set"


@pytest.mark.parametrize("user_facing", [False, True])
@pytest.mark.parametrize("cpu_only", [False, True])
def test_every_template_branch_renders_the_socket_and_no_tcp_listener(
    user_facing, cpu_only
):
    """Every render binds the Unix socket and declares no TCP listener or TLS
    material (the managed CPU network listener is the nginx front); CPU_ONLY follows cpu_only."""
    template = (_ROLE / "templates" / "attestation-service.env.j2").read_text(
        encoding="utf-8"
    )
    rendered = (
        Environment(undefined=StrictUndefined)
        .from_string(template)
        .render(
            inventory_hostname="td",
            cpu_only=cpu_only,
            attestation_user_facing=user_facing,
        )
    )
    settings = [
        line.split("=", 1)[0]
        for line in rendered.splitlines()
        if line.strip() and not _is_comment(line)
    ]
    assert "UDS_PATH=/run/attestation-service/attestation.sock" in rendered.splitlines()
    assert settings == ["HOSTNAME", *(["CPU_ONLY"] if cpu_only else []), "UDS_PATH"]
    for key in ("BIND_ADDRESS", "PORT", "REQUIRE_TLS", "TLS_CERT_PATH", "TLS_KEY_PATH"):
        assert key not in settings
