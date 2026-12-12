"""The renderer's output is accepted by the real netplan backend writer.

Every shape ``chutes_guest_common.config_volume.render_netplan`` emits (tap and user/NAT
addressing, with and without a search list, either nameserver family) is accepted, and the
networkd unit carries the address, gateway and DNS. The writer is run directly because the
``netplan generate`` CLI reloads the host's udev daemon on every run, ``--root-dir`` included. The
tests skip on a host without the writer (netplan.io) and fail there under ``CHUTES_REQUIRE_TOOLING``.
"""

import os
import subprocess

import pytest
from chutes_guest_common.config_volume import render_netplan

_CANDIDATES = (
    # netplan >= 1.0: the backend writer the CLI's `generate` command runs (utils.get_configure_path()).
    "/usr/libexec/netplan/configure",
    # netplan 1.0 and 1.1 (Ubuntu 24.04) name that writer generate.
    "/usr/libexec/netplan/generate",
    # netplan < 1.0: one binary writes the backend files directly.
    "/lib/netplan/generate",
    "/usr/lib/netplan/generate",
)

_TAP = ("192.168.100.16", "192.168.100.1", "8.8.8.8")
_USER_NAT = ("10.0.2.15", "10.0.2.2", "10.0.2.3")


def _writer() -> str:
    for candidate in _CANDIDATES:
        if os.access(candidate, os.X_OK):
            return candidate
    reason = "the netplan backend writer is unavailable: none of " + ", ".join(
        _CANDIDATES
    )
    if os.environ.get("CHUTES_REQUIRE_TOOLING"):
        pytest.fail(f"{reason} (CHUTES_REQUIRE_TOOLING is set)")
    pytest.skip(reason)


def _producer_document(ip, gateway, dns, search=()):
    # The network-config.yaml the L0's config-volume writer produces (not in this repository).
    lines = [
        "network:",
        "  version: 2",
        "  ethernets:",
        "    any-ethernet:",
        "      match:",
        '        name: "en*"',
        "      addresses:",
        f"        - {ip}/24",
        "      routes:",
        "        - to: default",
        f"          via: {gateway}",
        "      nameservers:",
        "        addresses:",
        f"          - {dns}",
    ]
    if search:
        lines.append("        search:")
        lines.extend(f"          - {domain}" for domain in search)
    return ("\n".join(lines) + "\n").encode("ascii")


@pytest.mark.parametrize(
    "ip,gateway,dns,search",
    [
        (*_TAP, ()),
        (*_TAP, ("example.internal", "td.example.org")),
        (*_USER_NAT, ()),
        (*_USER_NAT, ("example.internal",)),
        (_TAP[0], _TAP[1], "2001:db8::53", ()),
        (_TAP[0], _TAP[1], "0.0.0.0", ()),
    ],
    ids=[
        "tap",
        "tap-search",
        "user-nat",
        "user-nat-search",
        "ipv6-dns",
        "unspecified-dns",
    ],
)
def test_rendered_honest_documents_pass_the_real_netplan_writer(
    tmp_path, ip, gateway, dns, search
):
    writer = _writer()
    root = tmp_path / "root"
    netplan_dir = root / "etc/netplan"
    netplan_dir.mkdir(parents=True)
    rendered = render_netplan(_producer_document(ip, gateway, dns, search))
    target = netplan_dir / "60-chutes-config.yaml"
    target.write_bytes(rendered)
    target.chmod(0o600)
    for directory in ("generator", "generator.early", "generator.late"):
        (root / "run/systemd" / directory).mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [writer, "--root-dir", str(root)],
        capture_output=True,
        text=True,
        timeout=60,
        env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"},
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    networks = sorted((root / "run/systemd/network").glob("*.network"))
    assert [path.name for path in networks] == ["10-netplan-any-ethernet.network"]
    unit = networks[0].read_text().splitlines()
    assert "Name=en*" in unit
    assert f"Address={ip}/24" in unit
    assert f"Gateway={gateway}" in unit
    assert f"DNS={dns}" in unit
    if search:
        assert f"Domains={' '.join(search)}" in unit
    else:
        assert not any(line.startswith("Domains=") for line in unit)


def test_the_real_netplan_writer_refuses_a_zone_id_nameserver_as_the_renderer_does(
    tmp_path,
):
    """The renderer refuses a nameserver carrying an IPv6 zone id; the real
    writer refuses the same producer-shaped document ("malformed address"), so the refusal costs no
    configuration that could have booted."""

    from chutes_guest_common.config_volume import ConfigVolumeError

    writer = _writer()
    for dns in ("fe80::1%ens3", "fe80::1%a 8.8.4.4"):
        document = _producer_document(_TAP[0], _TAP[1], dns)
        with pytest.raises(ConfigVolumeError, match="without an IPv6 zone id"):
            render_netplan(document)
        root = tmp_path / dns.replace("%", "-").replace(" ", "_").replace(":", "_")
        netplan_dir = root / "etc/netplan"
        netplan_dir.mkdir(parents=True)
        target = netplan_dir / "60-chutes-config.yaml"
        target.write_bytes(document)
        target.chmod(0o600)
        for directory in ("generator", "generator.early", "generator.late"):
            (root / "run/systemd" / directory).mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            [writer, "--root-dir", str(root)],
            capture_output=True,
            text=True,
            timeout=60,
            env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"},
        )
        assert proc.returncode != 0, proc.stdout + proc.stderr
        assert "malformed address" in proc.stdout + proc.stderr
