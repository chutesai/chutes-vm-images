"""The host-chosen hostname never reaches a sed program, the measured env file or the attested
certificate unvalidated.

``setup-tls-certs.sh`` accepts the kernel hostname only as one DNS name and computes it once with
``|| exit 1`` (a refusal inside ``local x=$(...)`` would be ignored by ``set -e``).
"""

import re
import stat
import subprocess
from pathlib import Path

import pytest
import yaml

_ROLE = Path(__file__).resolve().parents[2] / "ansible/guest/roles/attestation-service"
_SCRIPT = _ROLE / "files/service-init/setup-tls-certs.sh"
_INIT_UNIT = _ROLE / "files/attestation-service-init.service"
_INIT_TASKS = _ROLE / "tasks/install-attestation-init-service.yml"
_ENV_TEMPLATE = _ROLE / "templates/attestation-service.env.j2"


def _get_hostname(tmp_path, content: bytes) -> subprocess.CompletedProcess:
    source = tmp_path / "kernel-hostname"
    source.write_bytes(content)
    return subprocess.run(
        ["bash", "-c", f'source "{_SCRIPT}"; get_hostname'],
        env={"PATH": "/usr/bin:/bin", "CHUTES_KERNEL_HOSTNAME_FILE": str(source)},
        capture_output=True,
        text=True,
        timeout=60,
    )


@pytest.mark.parametrize(
    "name",
    [
        "chute-0123456789abcdef0123456789abcdef",
        "chute-stor0123abcd",
        "instance-1.c.project.internal",
        "a",
        ".".join(["a" * 63] * 3) + "." + "b" * 61,  # 253 characters
    ],
)
def test_get_hostname_echoes_one_dns_name_from_the_kernel_hostname(tmp_path, name):
    proc = _get_hostname(tmp_path, name.encode("ascii") + b"\n")
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == name + "\n"


@pytest.mark.parametrize(
    "content",
    [
        b"a/;e id;#\n",
        b"a b\n",
        b"a\nb\n",
        b"x;y\n",
        b"\n",
        b"",
        b"-lead\n",
        b"trail-.example\n",
        b"a..b\n",
        b"under_score\n",
        ".".join(["a" * 63] * 4).encode("ascii") + b"\n",
    ],
    ids=[
        "slash-semicolon",
        "space",
        "newline",
        "semicolon",
        "empty-line",
        "empty",
        "leading-hyphen",
        "trailing-hyphen-label",
        "empty-label",
        "underscore",
        "255-characters",
    ],
)
def test_get_hostname_refuses_anything_else(tmp_path, content):
    proc = _get_hostname(tmp_path, content)
    assert proc.returncode != 0
    assert proc.stdout == ""


def test_get_hostname_refuses_254_characters(tmp_path):
    name = ".".join(["a" * 63] * 3) + "." + "b" * 62
    assert len(name) == 254
    proc = _get_hostname(tmp_path, name.encode("ascii") + b"\n")
    assert proc.returncode != 0


_OPENSSL_STUB = """#!/bin/bash
# Writes an empty file for every -out argument (the script's genrsa, req and x509 steps).
while [ $# -gt 0 ]; do
    if [ "$1" = "-out" ]; then : > "$2"; shift; fi
    shift
done
exit 0
"""


def _generate(
    tmp_path, kernel_hostname: bytes, *, existing: dict[str, bytes] | None = None
) -> tuple[subprocess.CompletedProcess, Path]:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for name, body in (
        ("openssl", _OPENSSL_STUB),
        ("ip", "#!/bin/bash\nexit 0\n"),
        ("curl", "#!/bin/bash\nexit 1\n"),
        ("hostname", "#!/bin/bash\necho resolver-chosen.example\n"),
    ):
        path = bindir / name
        path.write_text(body)
        path.chmod(path.stat().st_mode | stat.S_IEXEC)
    certs = tmp_path / "certs"
    certs.mkdir()
    for name, content in (existing or {}).items():
        (certs / name).write_bytes(content)
    (tmp_path / "kernel-hostname").write_bytes(kernel_hostname)
    driver = f"""
set -euo pipefail
source "{_SCRIPT}"
log() {{ printf '%s\\n' "$1" >> "{tmp_path}/log"; }}
chown() {{ :; }}
CERT_DIR="{certs}"
CERT_KEY="$CERT_DIR/server.key"
CERT_CRT="$CERT_DIR/server.crt"
CERT_CSR="$CERT_DIR/server.csr"
OPENSSL_CNF="$CERT_DIR/openssl.cnf"
ATTEST_CA_CRT="$CERT_DIR/attest-ca.crt"
ATTEST_CA_KEY="$CERT_DIR/attest-ca.key"
generate_certificates
"""
    proc = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", driver],
        env={
            "PATH": f"{bindir}:/usr/bin:/bin",
            "CHUTES_KERNEL_HOSTNAME_FILE": str(tmp_path / "kernel-hostname"),
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    return proc, certs / "openssl.cnf"


@pytest.mark.parametrize(
    "kernel_hostname",
    [b"a/;e id;#\n", b"evil\nDNS.9 = attacker.example\n", b"\n", b"x y\n"],
    ids=["sed-program", "openssl-config-line", "empty", "space"],
)
def test_an_invalid_kernel_hostname_stops_generation_before_any_openssl_config(
    tmp_path, kernel_hostname
):
    proc, openssl_cnf = _generate(tmp_path, kernel_hostname)
    assert proc.returncode != 0
    assert not openssl_cnf.exists()
    log = (tmp_path / "log").read_text()
    assert "FAILED: the kernel hostname is not one DNS name" in log
    assert "attacker" not in log and "e id" not in log


@pytest.mark.parametrize(
    "name", ["chute-0123456789abcdef0123456789abcdef", "instance-1.c.project.internal"]
)
def test_a_valid_kernel_hostname_becomes_the_dns3_san(tmp_path, name):
    proc, openssl_cnf = _generate(tmp_path, name.encode("ascii") + b"\n")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    config = openssl_cnf.read_text()
    assert f"DNS.3 = {name}\n" in config
    # The resolver's answer (`hostname -f`) never reaches the certificate.
    assert "resolver-chosen" not in config
    assert f"Hostname: {name}" in (tmp_path / "log").read_text()


def test_get_hostname_is_called_once_at_top_level_and_feeds_dns3_only():
    script = "\n".join(
        line
        for line in _SCRIPT.read_text().splitlines()
        if not line.lstrip().startswith("#")
    )
    assert "hostname -f" not in script
    assert not re.search(r"\$\(\s*hostname\b", script)
    calls = [line.strip() for line in script.splitlines() if "$(get_hostname)" in line]
    assert calls == ["hostname=$(get_hostname) || {"]
    assert not re.search(r"local\s+\w+=\$\(get_hostname\)", script)
    assert not re.search(r'log "[^"]*\$\(get_hostname\)', script)
    assert script.count("DNS.3 = $hostname") == 1
    assert 'display_network_info "$hostname"' in script
    assert (
        'KERNEL_HOSTNAME_FILE="${CHUTES_KERNEL_HOSTNAME_FILE:-/proc/sys/kernel/hostname}"'
        in script
    )


def test_no_hostname_rewrite_script_is_installed():
    assert not (_ROLE / "files/service-init/setup-environment.sh").exists()
    unit = _INIT_UNIT.read_text()
    exec_starts = [line for line in unit.splitlines() if line.startswith("ExecStart=")]
    assert exec_starts == [
        "ExecStart=/etc/attestation-service/scripts/setup-tls-certs.sh"
    ]
    tasks = yaml.safe_load(_INIT_TASKS.read_text())
    assert not any("setup-environment" in str(task) for task in tasks)
    for path in _ROLE.rglob("*"):
        if not path.is_file():
            continue
        text = path.read_text(errors="replace")
        assert not re.search(r"\bsed\b[^\n]*\$\(?\s*\{?hostname", text), path
        assert '>> "$ENV_CONFIG_FILE"' not in text, path
        assert "setup-environment.sh" not in text, path
    assert (
        _ENV_TEMPLATE.read_text()
        .splitlines()[2]
        .startswith("HOSTNAME={{ inventory_hostname }} ")
    )


def test_the_root_run_init_scripts_and_their_directory_are_root_owned():
    tasks = {task["name"]: task for task in yaml.safe_load(_INIT_TASKS.read_text())}
    directory = tasks["Create attestation service scripts directory"][
        "ansible.builtin.file"
    ]
    assert (directory["path"], directory["owner"], directory["group"]) == (
        "/etc/attestation-service/scripts",
        "root",
        "root",
    )
    script = tasks["Copy TLS certificate setup script"]["ansible.builtin.copy"]
    assert (script["dest"], script["owner"], script["group"], script["mode"]) == (
        "/etc/attestation-service/scripts/setup-tls-certs.sh",
        "root",
        "root",
        "0755",
    )


def test_a_key_or_certificate_already_present_is_never_reused(tmp_path):
    """A stale key (with or without its certificate) is discarded and a fresh key generated."""
    proc, _ = _generate(
        tmp_path,
        b"chute-0123456789abcdef0123456789abcdef\n",
        existing={"server.key": b"stale-key", "server.csr": b"stale-csr"},
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    certs = tmp_path / "certs"
    # The stub openssl writes an empty file for every -out: the stale bytes are gone.
    assert (certs / "server.key").read_bytes() == b""
    assert (certs / "server.crt").read_bytes() == b""
    log = (tmp_path / "log").read_text()
    assert "Generating private key" in log
    assert "already exist" not in log


def test_no_public_address_is_fetched_from_a_third_party():
    script = _SCRIPT.read_text()
    for needle in (
        "curl",
        "wget",
        "ifconfig.me",
        "icanhazip",
        "ipecho",
        "checkip",
        "INCLUDE_PUBLIC_IP",
        "get_public_ip",
        "FORCE_REGENERATE",
    ):
        assert needle not in script, needle


def test_the_key_lives_on_its_own_tmpfs_mounted_before_generation():
    script = _SCRIPT.read_text()
    main = script[script.index("main() {") :]
    assert main.index("mount_cert_tmpfs") < main.index("generate_certificates")
    mount = script[script.index("mount_cert_tmpfs() {") : script.index("restart_service_if_running() {")]
    assert 'mount -t tmpfs -o mode=0750,size=1m,nosuid,nodev,noexec tmpfs "$CERT_DIR"' in mount
    assert 'findmnt -n -o FSTYPE --mountpoint "$CERT_DIR")" != tmpfs' in mount


def test_no_image_carries_a_certificate_setting_or_key_material():
    tasks = yaml.safe_load(_INIT_TASKS.read_text())
    assert "cert-config.env" not in str(tasks)
    roles = _ROLE.parent
    scrub = yaml.safe_load(
        (roles / "cleanup-orchestration/tasks/cleanup-attestation-service.yml").read_text()
    )
    assert all("rescue" not in task and "block" not in task for task in scrub)
    seal = (roles / "dm-verity/tasks/main.yml").read_text()
    assert '[ -n "$(find "$root/etc/attestation-service/certs" -mindepth 1 -print -quit)" ]' in seal


def test_the_build_scrub_unmounts_the_certificate_tmpfs_before_removing_the_directory():
    """A build that starts the service runs the init unit, which mounts the certificate tmpfs: the
    scrub stops both units and unmounts the tmpfs before it removes the directory."""
    scrub = yaml.safe_load(
        (_ROLE.parent / "cleanup-orchestration/tasks/cleanup-attestation-service.yml").read_text()
    )
    steps = []
    for task in scrub:
        if "ansible.builtin.systemd" in task:
            steps.append(("stop", task["ansible.builtin.systemd"]["name"]))
            assert task["ansible.builtin.systemd"]["state"] == "stopped"
        elif "ansible.posix.mount" in task:
            steps.append(("unmount", task["ansible.posix.mount"]["path"]))
            assert task["ansible.posix.mount"]["state"] == "unmounted"
        elif "ansible.builtin.file" in task:
            steps.append(("remove", task["ansible.builtin.file"]["path"]))
            assert task["ansible.builtin.file"]["state"] == "absent"
    assert steps == [
        ("stop", "attestation-service"),
        ("stop", "attestation-service-init"),
        ("unmount", "/etc/attestation-service/certs"),
        ("remove", "/etc/attestation-service/certs"),
    ]
    assert 'CERT_DIR="/etc/attestation-service/certs"' in _SCRIPT.read_text()
