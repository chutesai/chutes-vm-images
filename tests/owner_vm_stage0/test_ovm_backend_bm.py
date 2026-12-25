"""Bare metal: the boot gate's owner-VM launch rules, HOST_DATA, and the heartbeat / ready / seal
bodies."""

import base64
import copy
import hashlib
import json
import stat
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from chutes_owner_vm_stage0 import backend_bm, events
from chutes_vm_guest.claims import canonical
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

KEY_SET = "ab" * 32


def declaration(**changes):
    value = {
        "name": "os",
        "kind": "persistent",
        "mount_point": "/",
        "size_gb": 64,
        "required": True,
        "key_custody": "owner",
        "volume_id": str(uuid4()),
        "mode": "rw",
        "role": "os",
        "claim_key_set_sha256": KEY_SET,
    }
    value.update(changes)
    return value


@pytest.fixture
def launch(tmp_path):
    key = ec.generate_private_key(ec.SECP256R1())
    public = key.public_key()
    key_id = hashlib.sha256(
        public.public_bytes(
            serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
        )
    ).hexdigest()
    key_directory = tmp_path / "validator-launch.d"
    key_directory.mkdir()
    (key_directory / f"{key_id}.pub").write_bytes(
        public.public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        )
    )
    mounts = [declaration()]
    process = str(uuid4())
    now = datetime.now(timezone.utc)
    claims = {
        "schema": "chutes.td-launch-reservation",
        "version": 4,
        "reservation_id": str(uuid4()),
        "token_id": str(uuid4()),
        "owner_hotkey": "miner",
        "host_id": "cpu-host",
        "host_key_generation": 1,
        "server_id": "vm-" + process,
        "role": "vm",
        "compute_type": "cpu",
        "tee_type": "tdx",
        "process_incarnation": process,
        "boot_generation": 1,
        "image_sha256": "a" * 64,
        "image_version": "1.14.0",
        "profile_id": "vm-owner-tdx-4vcpu-16384m",
        "launch_nonce": base64.b64encode(b"n" * 32).decode(),
        "release_target_sha256": "b" * 64,
        "issued_at": now.isoformat(),
        "expires_at": (now + timedelta(minutes=10)).isoformat(),
        "vm_workload_id": str(uuid4()),
        "vm_artifact_id": str(uuid4()),
        "workload_owner_user_id": str(uuid4()),
        "vm_launch_generation": 3,
        "artifact_root_sha256": "a" * 64,
        "artifact_kernel_sha256": "c" * 64,
        "artifact_initrd_sha256": "d" * 64,
        "artifact_cmdline_sha256": "e" * 64,
        "verity_root_hash": "f" * 64,
        "boot_config_sha256": "1" * 64,
        "mount_declarations_sha256": hashlib.sha256(canonical(mounts)).hexdigest(),
        "guest_integration_version": "2.0.0",
        "platform_release_channel": "test",
        "platform_release_id": str(uuid4()),
        "platform_contract_sha256": "2" * 64,
        "requested_vcpus": 4,
        "requested_memory_mib": 16384,
        "requested_scratch_gb": 1,
        "allow_external_egress": True,
        "allowed_custody_policy_ids": [],
        "ssh_enabled": False,
    }

    def disk(claims_=None, mounts_=None, directory=None):
        claims_ = claims_ or claims
        mounts_ = mounts if mounts_ is None else mounts_
        envelope = {
            "schema": "chutes.vm-signed-launch-claims.v1",
            "version": 1,
            "key_id": key_id,
            "key_epoch": 1,
            "claims": copy.deepcopy(claims_),
            "claims_sha256": hashlib.sha256(canonical(claims_)).hexdigest(),
            "signature": base64.b64encode(
                key.sign(canonical(claims_), ec.ECDSA(hashes.SHA256()))
            ).decode(),
        }
        directory = directory or tmp_path / f"disk-{uuid4().hex[:6]}"
        directory.mkdir()
        entries = {
            "chutes-byovm-signed-claims-b64": base64.b64encode(canonical(envelope)),
            "chutes-byovm-mounts-b64": base64.b64encode(canonical(mounts_)),
            "chutes-launch-reservation": (
                claims_["reservation_id"] + ".token"
            ).encode(),
            "chutes-tee-endpoints": json.dumps(
                {"attest_port": 31003, "provision_port": 31004, "wg_port": 31006}
            ).encode(),
            "network-config.yaml": (
                "network:\n  version: 2\n  ethernets:\n    any-ethernet:\n      match: {name: 'en*'}\n"
                "      addresses: ['192.0.2.10/24']\n      routes: [{to: default, via: 192.0.2.1}]\n"
            ).encode(),
        }
        for name, data in entries.items():
            (directory / name).write_bytes(data)
        return directory, envelope

    settings = {
        "launch_key_directory": str(key_directory),
        "minimum_key_epoch": 1,
        "dns_server": "8.8.8.8",
        "tee_type": "tdx",
    }
    return claims, mounts, disk, settings


def test_the_owner_launch_passes_and_writes_a_critical_static_netplan(launch):
    claims, mounts, disk, settings = launch
    directory, envelope = disk()
    verified, netplan = backend_bm.consume_config(directory, settings)
    assert verified["claims"] == claims
    assert verified["declaration"] == mounts[0]
    ethernet = netplan["network"]["ethernets"]["any-ethernet"]
    assert ethernet["addresses"] == ["192.0.2.10/24"] and ethernet["critical"] is True
    assert ethernet["nameservers"] == {"addresses": ["8.8.8.8"]}


@pytest.mark.parametrize(
    "change",
    [
        {"guest_integration_version": "1.0.0"},
        {"ssh_enabled": True},
        {"allow_external_egress": False},
        {"requested_scratch_gb": 10},
        {"allowed_custody_policy_ids": ["c" * 64]},
        {"tee_type": "sev-snp"},
    ],
)
def test_a_launch_that_is_not_an_owner_vm_is_refused(launch, change):
    claims, mounts, disk, settings = launch
    directory, _ = disk(claims_={**claims, **change})
    with pytest.raises(ValueError):
        backend_bm.consume_config(directory, settings)


@pytest.mark.parametrize(
    "mounts",
    [
        [],
        [declaration(), declaration(name="data")],
        [declaration(mount_point="/mnt/data")],
        [declaration(role="data")],
        [declaration(key_custody="independent")],
        [declaration(size_gb=10)],
        [declaration(size_gb=513)],
        [declaration(claim_key_set_sha256="AB")],
        [{**declaration(), "chutefs": True}],
    ],
)
def test_only_the_owner_os_declaration_is_admitted(launch, mounts):
    claims, _mounts, disk, settings = launch
    claims = {
        **claims,
        "mount_declarations_sha256": hashlib.sha256(canonical(mounts)).hexdigest(),
    }
    directory, _ = disk(claims_=claims, mounts_=mounts)
    with pytest.raises(ValueError):
        backend_bm.consume_config(directory, settings)


def test_declarations_that_differ_from_the_signed_hash_are_refused(launch):
    claims, mounts, disk, settings = launch
    directory, _ = disk(
        mounts_=[declaration()]
    )  # another volume id than the signed hash names
    with pytest.raises(ValueError):
        backend_bm.consume_config(directory, settings)


def test_the_boot_gate_mounts_ext4_read_only_and_writes_0600(
    launch, tmp_path, monkeypatch
):
    claims, mounts, disk, settings = launch
    secrets = tmp_path / "chutes-vm"
    monkeypatch.setattr(backend_bm, "SECRETS", secrets)
    monkeypatch.setattr(backend_bm, "VERIFIED", secrets / "verified.json")
    written = []
    monkeypatch.setattr(
        backend_bm.network, "write_netplan", lambda document: written.append(document)
    )
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        if argv[0] == "mount":
            disk(
                directory=secrets / "config-volume" / "x"
            )  # the disk's entries below the mount point
            for entry in (secrets / "config-volume" / "x").iterdir():
                entry.rename(secrets / "config-volume" / entry.name)

    import subprocess

    monkeypatch.setattr(subprocess, "run", run)
    backend_bm.run_boot_gate(settings)
    assert calls[0] == [
        "mount",
        "-o",
        "ro,nosuid,nodev,noexec,nosymfollow",
        "-t",
        "ext4",
        "/dev/disk/by-label/tdx-config",
        str(secrets / "config-volume"),
    ]
    assert calls[1] == ["umount", str(secrets / "config-volume")]
    assert calls[2] == ["netplan", "generate"]
    assert stat.S_IMODE((secrets / "verified.json").stat().st_mode) == 0o600
    assert (
        written
        and written[0]["network"]["ethernets"]["any-ethernet"]["critical"] is True
    )


def test_host_data_is_the_host_agents_value(launch):
    claims, mounts, disk, settings = launch
    directory, envelope = disk()
    verified, _ = backend_bm.consume_config(directory, settings)
    backend = backend_bm.BareMetalBackend(
        {**settings, "tee_type": "sev-snp"},
        {**verified, "claims": {**claims, "tee_type": "sev-snp"}},
    )
    assert backend.expected_host_data() == events.snp_host_data(
        KEY_SET, claims["vm_workload_id"], 3
    )
    tdx = backend_bm.BareMetalBackend(settings, verified)
    assert tdx.expected_host_data() is None
    assert (
        tdx.audience,
        tdx.vm_id,
        tdx.claim_key_set_sha256,
        tdx.launch_generation,
    ) == (
        claims["server_id"],
        claims["vm_workload_id"],
        KEY_SET,
        3,
    )


@pytest.mark.asyncio
async def test_start_refuses_a_report_with_another_host_data(launch, monkeypatch):
    claims, mounts, disk, settings = launch
    directory, _ = disk()
    verified, _ = backend_bm.consume_config(directory, settings)
    snp = {**verified, "claims": {**claims, "tee_type": "sev-snp"}}
    backend = backend_bm.BareMetalBackend({**settings, "tee_type": "sev-snp"}, snp)
    registered = []

    async def register(spki):
        registered.append(spki)

    monkeypatch.setattr(backend, "register", register)
    good = bytearray(1184)
    good[0xC0:0xE0] = backend.expected_host_data()

    async def quote_good():
        return bytes(good)

    async def quote_bad():
        return bytes(1184)

    assert await backend.start("spki", quote=quote_good) is None
    assert await backend.start("spki", quote=quote_bad) == "host_data_mismatch"
    assert registered == ["spki", "spki"]


@pytest.mark.asyncio
async def test_bare_metal_snp_admits_only_this_launchs_host_data(launch, monkeypatch):
    """On bare-metal SEV-SNP, stage 0 recomputes HOST_DATA from its verified claims (H(set), vm_id, launch
    generation) and refuses its own report before any listener when the host set anything else; it
    registers either way (the heartbeat reports the refusal) and reports the launch generation.
    """
    claims, mounts, disk, settings = launch
    directory, _ = disk()
    verified, _ = backend_bm.consume_config(directory, settings)
    snp = {**verified, "claims": {**claims, "tee_type": "sev-snp"}}
    backend = backend_bm.BareMetalBackend({**settings, "tee_type": "sev-snp"}, snp)

    async def register(spki):
        return None

    monkeypatch.setattr(backend, "register", register)
    vm_id, generation = claims["vm_workload_id"], claims["vm_launch_generation"]
    assert backend.launch_generation == generation == 3

    def report(host_data: bytes, length: int = 1184):
        value = bytearray(length)
        value[0xC0 : 0xC0 + len(host_data)] = host_data
        return bytes(value[:length])

    def quoting(value):
        async def quote():
            return value

        return quote

    own = events.snp_host_data(KEY_SET, vm_id, generation)
    assert await backend.start("spki", quote=quoting(report(own))) is None
    for other in (
        events.snp_host_data(KEY_SET, vm_id, generation - 1),
        events.snp_host_data(KEY_SET, vm_id, generation + 1),
        events.snp_host_data("cd" * 32, vm_id, generation),
        events.snp_host_data(KEY_SET, str(uuid4()), generation),
    ):
        refusal = await backend.start("spki", quote=quoting(report(other)))
        assert refusal == "host_data_mismatch"
    short = report(own, length=0xD0)  # the report ends inside HOST_DATA
    assert await backend.start("spki", quote=quoting(short)) == "host_data_mismatch"


@pytest.mark.asyncio
async def test_heartbeat_ready_and_seal_bodies(launch, monkeypatch):
    claims, mounts, disk, settings = launch
    directory, _ = disk()
    verified, _ = backend_bm.consume_config(directory, settings)
    backend = backend_bm.BareMetalBackend(settings, verified)
    sent = []

    async def api(path, body):
        sent.append((path, body))
        return {"desired_state": "running", "sealed": True}

    monkeypatch.setattr(backend, "api", api)
    await backend.heartbeat("generation_stale")
    path, body = sent[-1]
    assert path == f"/vm/guest/{claims['vm_workload_id']}/heartbeat"
    assert body["stage0_refusal"] == "generation_stale"
    assert (body["mounts_ok"], body["app_unit_state"], body["launch_generation"]) == (
        False,
        "inactive",
        3,
    )
    # An unlock that runs is told: the validator then ends no wait.
    await backend.heartbeat(None, True, "preparing")
    assert sent[-1][1]["app_unit_state"] == "activating"
    assert "disk" not in sent[-1][1]  # a CPU VM's validator may not know the field
    entry = {"name": "os", "mounted": True}
    await backend.ready(entry)
    assert sent[-1] == (
        f"/vm/guest/{claims['vm_workload_id']}/ready",
        {
            "launch_generation": 3,
            "mounts": [entry],
            "guest_integration_version": "2.0.0",
        },
    )
    assert backend.sealed
    await backend.seal()
    assert sent[-1] == (
        f"/vm/guest/{claims['vm_workload_id']}/seal",
        {"launch_generation": 3},
    )
    identity = backend.identity_document()
    assert identity["vm_id"] == claims["vm_workload_id"]
    assert identity["owner_user_id"] == claims["workload_owner_user_id"]
    assert identity["launch_generation"] == 3
    assert identity["signed_claims"]["claims"] == claims


@pytest.mark.asyncio
async def test_a_withdrawn_ready_is_not_a_seal(launch, monkeypatch):
    claims, mounts, disk, settings = launch
    directory, _ = disk()
    verified, _ = backend_bm.consume_config(directory, settings)
    backend = backend_bm.BareMetalBackend(settings, verified)

    async def api(path, body):
        return {"desired_state": "stopping"}

    monkeypatch.setattr(backend, "api", api)
    with pytest.raises(RuntimeError):
        await backend.ready({})
    assert not backend.sealed


@pytest.mark.asyncio
async def test_the_heartbeat_loop_never_stops_stage0_and_ends_when_sealed(
    launch, monkeypatch
):
    claims, mounts, disk, settings = launch
    directory, _ = disk()
    verified, _ = backend_bm.consume_config(directory, settings)
    backend = backend_bm.BareMetalBackend(settings, verified)
    beats = []

    async def heartbeat(refusal, working, disk):
        beats.append((refusal, working, disk))
        if len(beats) == 1:
            raise OSError("api down")
        backend.sealed = True

    async def no_sleep(_seconds):
        return None

    monkeypatch.setattr(backend, "heartbeat", heartbeat)
    monkeypatch.setattr(backend_bm.asyncio, "sleep", no_sleep)
    await backend.heartbeat_loop(lambda: "luks_policy", lambda: True, lambda: "ready")
    assert beats == [("luks_policy", True, "ready")] * 2


def test_the_owner_volume_is_the_declared_scsi_serial(launch, monkeypatch):
    claims, mounts, disk, settings = launch
    directory, _ = disk()
    verified, _ = backend_bm.consume_config(directory, settings)
    backend = backend_bm.BareMetalBackend(settings, verified)
    seen = []
    import contextlib

    @contextlib.contextmanager
    def devices(serials):
        seen.append(serials)
        yield {mounts[0]["volume_id"]: 42}

    import chutes_vm_guest.block_devices as block_devices

    monkeypatch.setattr(block_devices, "open_volume_devices", devices)
    import asyncio

    with contextlib.ExitStack() as stack:
        assert asyncio.run(backend.resolve_volume(stack)) == 42
    from chutes_guest_common.vm_volumes import vm_volume_serial

    assert seen == [{mounts[0]["volume_id"]: vm_volume_serial(mounts[0]["volume_id"])}]


@pytest.mark.asyncio
async def test_a_final_validator_refusal_raises_and_everything_else_is_retryable(
    launch, monkeypatch
):
    from chutes_owner_vm_stage0 import protocol

    claims, mounts, disk, settings = launch
    directory, _ = disk()
    verified, _ = backend_bm.consume_config(directory, settings)
    backend = backend_bm.BareMetalBackend(settings, verified)
    answers = []

    async def post(path, body):
        return answers.pop(0)

    monkeypatch.setattr(backend, "_post", post)
    final = {
        "detail": {
            "schema": "chutes-owner-vm/v1/guest-refusal",
            "code": "vm_mount_generation_stale",
            "final": True,
        }
    }
    answers.append((409, json.dumps(final).encode()))
    with pytest.raises(protocol.LaunchRefused) as caught:
        await backend.ready({"name": "os"})
    assert (caught.value.api_code, caught.value.refusal) == (
        "vm_mount_generation_stale",
        "generation_stale",
    )
    assert not backend.sealed
    for status, body in (
        (409, b'{"detail": {"code": "vm_generation_stale"}}'),
        (503, b""),
        (403, b'{"detail": "x"}'),
    ):
        answers.append((status, body))
        with pytest.raises(RuntimeError):
            await backend.seal()
    answers.append((200, b'{"ok": true}'))
    await backend.seal()
    assert backend.sealed
