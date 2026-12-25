"""On the owner images networkd applies only the owner boot gate's static definition to the NIC; no
other netplan definition enables DHCP or adds a route.

networkd applies the first matching ``.network`` file in file-name order (``systemd.network(5)``),
so the gate's ``10-netplan-any-ethernet`` file wins only because ``any-ethernet`` sorts before
``chutes-primary`` and every NIC name; nothing else pins that order. The test runs the gate's real
entry with the real netplan writer over every netplan document the guest roles install (and
cloud-init's leftover, modelled here) and checks, for each candidate link, that the gate's static
file is the one networkd applies. The tests skip on a host without the writer (netplan.io) and fail
there under ``CHUTES_REQUIRE_TOOLING``.
"""

import base64
import fnmatch
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
import yaml
from chutes_vm_guest import boot, gpu, service
from chutes_vm_guest.claims import canonical

_TREE = Path(__file__).resolve().parents[2]
_ROLES = _TREE / "ansible/guest/roles"
_WRITERS = (
    # netplan >= 1.0: the backend writer the CLI's `generate` command runs.
    "/usr/libexec/netplan/configure",
    # netplan 1.0 and 1.1 (Ubuntu 24.04) name that writer generate.
    "/usr/libexec/netplan/generate",
    # netplan < 1.0: one binary writes the backend files directly.
    "/lib/netplan/generate",
    "/usr/lib/netplan/generate",
)
_NETPLAN_DIRECTORIES = (
    "/etc/netplan/",
    "/lib/netplan/",
    "/usr/lib/netplan/",
    "/run/netplan/",
)
_ADDRESS, _GATEWAY, _DNS = "192.168.100.16/24", "192.168.100.1", "8.8.8.8"
_GATE_FILE = "10-netplan-any-ethernet.network"
_HOST_MAC = "52:54:00:12:34:56"
_DRIVER = "virtio_net"
_MATCH_KEYS = {"Name", "MACAddress", "PermanentMACAddress", "Driver"}


def _writer():
    for candidate in _WRITERS:
        if os.access(candidate, os.X_OK):
            return candidate
    reason = "the netplan backend writer is unavailable: none of " + ", ".join(_WRITERS)
    if os.environ.get("CHUTES_REQUIRE_TOOLING"):
        pytest.fail(f"{reason} (CHUTES_REQUIRE_TOOLING is set)")
    pytest.skip(reason)


def _build_vm_mac():
    defaults = yaml.safe_load((_ROLES / "run-vm/defaults/main.yml").read_text())
    return defaults["build_vm_mac"].lower()


def _tasks(entries):
    for entry in entries or []:
        if not isinstance(entry, dict):
            continue
        yield entry
        for key in ("block", "rescue", "always"):
            yield from _tasks(entry.get(key))


def _role_netplan_documents():
    """Every netplan document a guest role installs: {destination: bytes}."""

    documents = {}
    for task_file in sorted(_ROLES.glob("*/tasks/*.yml")):
        role = task_file.parent.parent
        for task in _tasks(yaml.safe_load(task_file.read_text())):
            for module in (
                "ansible.builtin.copy",
                "copy",
                "ansible.builtin.template",
                "template",
            ):
                arguments = task.get(module)
                if not isinstance(arguments, dict):
                    continue
                destination = str(arguments.get("dest", ""))
                if not destination.startswith(_NETPLAN_DIRECTORIES):
                    continue
                assert module.endswith("copy") and "src" in arguments, (
                    f"{task_file}: a netplan document installed by {module} -- extend this test "
                    "to render it"
                )
                documents[destination] = (
                    role / "files" / arguments["src"]
                ).read_bytes()
    return documents


def _cloud_init_leftover(name):
    """cloud-init's fallback network document (``generate_fallback_config``) for the build NIC."""

    return yaml.safe_dump(
        {
            "network": {
                "version": 2,
                "ethernets": {
                    name: {
                        "dhcp4": True,
                        "dhcp6": True,
                        "set-name": name,
                        "match": {"macaddress": _build_vm_mac(), "driver": _DRIVER},
                    }
                },
            }
        }
    ).encode("ascii")


def _image_class(label):
    """The baked netplan documents of an owner image class: {destination: bytes}."""

    if label == "gpu-owner":
        return _role_netplan_documents()
    if label.startswith("cpu-owner-"):
        name = label.removeprefix("cpu-owner-")
        return {"/etc/netplan/50-cloud-init.yaml": _cloud_init_leftover(name)}
    assert label == "every-document"
    return {
        **_role_netplan_documents(),
        "/etc/netplan/50-cloud-init.yaml": _cloud_init_leftover("enp1s0"),
        "/etc/netplan/51-cloud-init.yaml": _cloud_init_leftover("ens3"),
    }


def _owner_disk(directory, lease_id):
    """The entries the GPU owner gate reads after its claim verification, in the forms the L0's
    config-volume writer produces."""

    directory.mkdir()
    entries = {
        "chutes-byovm-mounts-b64": base64.b64encode(canonical([])),
        "chutes-launch-reservation": f"{lease_id}.lease-token".encode("ascii"),
        "chutes-tee-endpoints": json.dumps(
            {
                "host": "203.0.113.7",
                "attest_port": 31003,
                "provision_port": 31004,
                "wg_port": 31006,
            }
        ).encode("ascii"),
        "network-config.yaml": (
            "network:\n"
            "  version: 2\n"
            "  ethernets:\n"
            "    any-ethernet:\n"
            "      match:\n"
            '        name: "en*"\n'
            "      addresses:\n"
            f"        - {_ADDRESS}\n"
            "      routes:\n"
            "        - to: default\n"
            f"          via: {_GATEWAY}\n"
            "      nameservers:\n"
            "        addresses:\n"
            f"          - {_DNS}\n"
        ).encode("ascii"),
    }
    for name, data in entries.items():
        (directory / name).write_bytes(data)
    return directory


def _run_gate(monkeypatch, tmp_path, baked):
    """The owner gate's real entry with the host boundaries redirected into ``tmp_path/root`` and its
    ``netplan generate`` run by the real backend writer on that root; returns the root.
    """

    from chutes_agent.gpu_workload_claims import OWNER_WORKLOAD_CLAIMS_SCHEMA

    writer = _writer()
    root = tmp_path / "root"
    (root / "etc/chutes-vm").mkdir(parents=True)
    for directory in ("generator", "generator.early", "generator.late"):
        (root / "run/systemd" / directory).mkdir(parents=True)
    measured = {"gpu_enabled": True, "dns_server": _DNS, "ssh_enabled": True}
    (root / "etc/chutes-vm/config.json").write_text(json.dumps(measured))
    for destination, data in baked.items():
        target = root / destination.lstrip("/")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        target.chmod(0o600)
    lease_id = str(uuid4())
    claims = {
        "schema": OWNER_WORKLOAD_CLAIMS_SCHEMA,
        "lease_id": lease_id,
        "mount_declarations_sha256": hashlib.sha256(canonical([])).hexdigest(),
        "guest_integration_version": boot.INTEGRATION_VERSION,
        "ssh_enabled": True,
    }
    disk = _owner_disk(tmp_path / "disk", lease_id)
    real_path, real_read = boot.Path, boot.read_regular

    def redirect(value):
        text = os.fspath(value)
        if text.startswith(("/etc/chutes-vm/", "/run/")):
            return str(root) + text
        return text

    commands = []

    def run(argv, **kwargs):
        commands.append(list(argv))
        if argv[0] == "mount":
            for entry in disk.iterdir():
                shutil.copy2(entry, real_path(argv[-1]) / entry.name)
        if argv == ["netplan", "generate"]:
            proc = subprocess.run(
                [writer, "--root-dir", str(root)],
                capture_output=True,
                text=True,
                timeout=60,
                env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"},
            )
            assert proc.returncode == 0, proc.stdout + proc.stderr
        return subprocess.CompletedProcess(argv, 0, b"", b"")

    monkeypatch.setattr(
        gpu,
        "consume_gpu_config",
        lambda directory, measured: (claims, {"claims": claims}, {"CHUTES_X": "1"}),
    )
    monkeypatch.setattr(
        boot, "Path", lambda *parts: real_path(redirect(real_path(*parts)))
    )
    monkeypatch.setattr(
        boot,
        "read_regular",
        lambda path, limit=262144: real_read(redirect(path), limit),
    )
    monkeypatch.setattr(boot, "subprocess", SimpleNamespace(run=run))
    monkeypatch.setattr(boot, "startup_status", lambda stage: None)
    monkeypatch.setattr(service, "startup_status", lambda stage: None)
    monkeypatch.setattr("sys.argv", ["chutes-vm-guest", "boot-gate"])
    service.main()
    assert [command[0] for command in commands] == ["mount", "umount", "netplan"]
    return root


def _units(directory, suffix):
    """Generated systemd-networkd units in file-name order: [(name, [(section, {key: [values]})])]."""

    units = []
    for path in sorted(directory.glob(f"*{suffix}"), key=lambda item: item.name):
        sections = []
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith(("#", ";")):
                continue
            if line.startswith("[") and line.endswith("]"):
                sections.append((line[1:-1], {}))
                continue
            key, _, value = line.partition("=")
            sections[-1][1].setdefault(key, []).append(value)
        units.append((path.name, sections))
    return units


def _section(sections, name):
    return [entries for section, entries in sections if section == name]


def _matches(sections, link):
    for match in _section(sections, "Match"):
        for key, values in match.items():
            assert (
                key in _MATCH_KEYS
            ), f"this test's networkd model does not know [Match] {key}="
            words = " ".join(values).split()
            if key == "Name":
                found = any(fnmatch.fnmatchcase(link.name, word) for word in words)
            elif key == "Driver":
                found = any(fnmatch.fnmatchcase(link.driver, word) for word in words)
            else:
                found = link.mac in {word.lower() for word in words}
            if not found:
                return False
    return True


def _applied(network_directory, link):
    """The (.link, .network) networkd applies to ``link``: the first matching file of each kind."""

    links = _units(network_directory, ".link")
    named = next((sections for _, sections in links if _matches(sections, link)), None)
    if named is not None:
        for entries in _section(named, "Link"):
            if "Name" in entries:
                link = SimpleNamespace(**{**vars(link), "name": entries["Name"][-1]})
    networks = _units(network_directory, ".network")
    applied = next(
        (name for name, sections in networks if _matches(sections, link)), None
    )
    return link, applied, dict(networks)


def _candidate_links():
    for name in ("enp1s0", "ens3", "enp0s3", "ens4"):
        for mac in (_HOST_MAC, _build_vm_mac()):
            yield SimpleNamespace(name=name, mac=mac, driver=_DRIVER)


def _dhcp_enabled(sections):
    return any(
        value.lower() not in {"no", "false", "0"}
        for entries in _section(sections, "Network")
        for value in entries.get("DHCP", [])
    )


def test_the_check_finds_the_baked_dhcp_definition():
    documents = _role_netplan_documents()
    assert "/etc/netplan/00-chutes.yaml" in documents
    agent = yaml.safe_load(documents["/etc/netplan/00-chutes.yaml"])
    assert agent["network"]["ethernets"]["chutes-primary"]["dhcp4"] is True


@pytest.mark.parametrize(
    "image_class", ["gpu-owner", "cpu-owner-enp1s0", "cpu-owner-ens3", "every-document"]
)
def test_networkd_applies_only_the_owner_gate_definition_to_the_nic(
    monkeypatch, tmp_path, image_class
):
    root = _run_gate(monkeypatch, tmp_path, _image_class(image_class))
    network_directory = root / "run/systemd/network"
    networks = dict(_units(network_directory, ".network"))
    # The competing definitions are really there: DHCP on en* (or on the build MAC), after the gate's.
    names = sorted(networks)
    competing = [name for name in names if name != _GATE_FILE]
    assert competing and all(_dhcp_enabled(networks[name]) for name in competing), names
    assert (
        names[0] == _GATE_FILE
    ), f"a definition sorts before the owner gate's: {names}"
    for link in _candidate_links():
        final, applied, units = _applied(network_directory, link)
        assert fnmatch.fnmatchcase(final.name, "en*"), (link, final.name)
        assert applied == _GATE_FILE, (link, final.name, applied)
        sections = units[applied]
        assert not _dhcp_enabled(sections)
        assert not _section(sections, "DHCP") and not _section(sections, "DHCPv4")
        (network,) = _section(sections, "Network")
        assert network["Address"] == [_ADDRESS]
        assert network["DNS"] == [_DNS]
        assert "Gateway" not in network
        routes = _section(sections, "Route")
        assert routes == [{"Destination": ["0.0.0.0/0"], "Gateway": [_GATEWAY]}]


def test_the_check_fails_when_a_definition_sorts_before_the_gate(
    monkeypatch, tmp_path
):
    """Sensitivity: a baked DHCP definition whose netdef id sorts before ``any-ethernet`` is the file
    networkd would apply: the change the check above refuses."""

    early = yaml.safe_dump(
        {
            "network": {
                "version": 2,
                "ethernets": {"aa-early": {"match": {"name": "en*"}, "dhcp4": True}},
            }
        }
    ).encode("ascii")
    root = _run_gate(
        monkeypatch,
        tmp_path,
        {**_role_netplan_documents(), "/etc/netplan/01-early.yaml": early},
    )
    network_directory = root / "run/systemd/network"
    for link in _candidate_links():
        _final, applied, units = _applied(network_directory, link)
        assert applied == "10-netplan-aa-early.network"
        assert _dhcp_enabled(units[applied])
