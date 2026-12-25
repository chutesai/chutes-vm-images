"""A GPU stage 0 at its boot: the signed GPU launch, the device gate, the registration and the owner's
evidence. The GPU guests' own tests cover what those shared checks refuse; here is what stage 0 adds."""

import asyncio
import base64
import hashlib
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
import yaml
from chutes_agent import gpu_boot_gate, gpu_cc_state, gpu_devices, registration
from chutes_agent.gpu_workload_claims import workload_gpu_subset_digest
from chutes_owner_vm_stage0 import backend_bm, gpu, gpu_launch, service
from chutes_vm_guest import boot
from chutes_vm_guest.claims import canonical

from tests.unit.gpu_cc_state_fakes import compliant_state
from tests.unit.test_gpu_artifact_gate import _workload_fixture

from .conftest import REPO_ROOT, FakeBackend
from .test_ovm_backend_bm import declaration

ROOT_HASH = "a" * 64
CLAIMS = {
    "guest_integration_version": "2.0.0",
    "scratch_gb": 1,
    "ssh_enabled": False,
    "allow_external_egress": True,
    "allowed_custody_policy_ids": [],
}
NONCE = "5c" * 32
ROLE = REPO_ROOT / "ansible/guest/roles/owner-vm-stage0-gpu"


def _h200(shape_id):
    """(claims, measured record) of an H200 size, from the committed platform contract."""
    contract = (
        REPO_ROOT / "host-tools/scripts/chutes/guest/gpu-platform-launch-profiles.json"
    ).read_bytes()
    ((profile, shape),) = [
        (profile, shape)
        for profile in json.loads(contract)["profiles"]
        for shape in profile["shapes"]
        if shape["shape_id"] == shape_id
    ]
    count = shape["gpu_count"]
    uuids = [f"GPU-0000000{n}-aaaa-bbbb-cccc-dddddddd000{n}" for n in range(1, count + 1)]
    bdfs = [f"0000:{bus:02x}:00.0" for bus in range(0x19, 0x19 + count)]
    switches = shape.get("guest_nvswitch_slot_map")
    claims = {
        "profile_id": profile["profile_id"],
        "shape_id": shape_id,
        "profile_contract_sha256": hashlib.sha256(contract).hexdigest(),
        "gpu_uuids": uuids,
        "gpu_bdfs": bdfs,
        "gpu_identifiers": ["h200"] * count,
        "expected_guest_pci_slots": shape["guest_pci_slot_map"],
        "subset_digest": workload_gpu_subset_digest(uuids, bdfs),
        "vcpus": shape["vcpus"],
        "memory_mib": shape["memory_mib"],
        **({"expected_guest_nvswitch_slots": switches} if switches else {}),
    }
    return claims, {
        "status": "active",
        "multi_gpu_mode": profile.get("multi_gpu_mode", "none"),
        "nvswitch_count": profile.get("nvswitch_count", 0),
        "expected_gpu_identifiers": ["h200"],
    }


@pytest.fixture
def launch(tmp_path, monkeypatch):
    """``start(**changes)``: the config disk and image of one GPU launch, then the boot gate's result."""

    def start(
        *,
        mounts=None,
        roothash=ROOT_HASH,
        lock=gpu_boot_gate.KERNEL_LOCK_TOKENS,
        epoch=1,
        h200=None,
        **claims,
    ):
        mounts = [declaration()] if mounts is None else mounts
        now = datetime.now(timezone.utc).replace(microsecond=0)
        shape, record = _h200(h200) if h200 else ({}, None)
        claims = {
            **CLAIMS,
            **shape,
            "issued_at": now.isoformat().replace("+00:00", "Z"),
            "expires_at": (now + timedelta(minutes=15))
            .isoformat()
            .replace("+00:00", "Z"),
            "mount_declarations_sha256": hashlib.sha256(canonical(mounts)).hexdigest(),
            **claims,
        }
        case = tmp_path / uuid4().hex[:8]
        case.mkdir()
        claims, line, disk, public_key, source, (absence, absence_root) = (
            _workload_fixture(
                case,
                image_version="1.14.0",
                owner_vm=True,
                roothash=roothash,
                claims_update=claims,
                kernel_lock=lock,
                profile_record=record,
            )
        )
        key_id = json.loads(source.read_text())["launch_public_key_id"]
        keys = case / "keys"
        keys.mkdir()
        (keys / f"{key_id}.pub").write_bytes(public_key.read_bytes())
        for name, data in {
            "chutes-byovm-mounts-b64": base64.b64encode(canonical(mounts)),
            "chutes-launch-reservation": (claims["lease_id"] + ".token").encode(),
            "chutes-tee-endpoints": json.dumps(
                {"attest_port": 31003, "provision_port": 31004, "wg_port": 31006}
            ).encode(),
            "network-config.yaml": (
                b"network: {version: 2, ethernets: {any-ethernet: {match: {name: 'en*'}, "
                b"addresses: ['192.0.2.10/24'], routes: [{to: default, via: 192.0.2.1}]}}}"
            ),
        }.items():
            (disk / name).write_bytes(data)
        real = boot.read_regular
        monkeypatch.setattr(
            boot,
            "read_regular",
            lambda path, *limit: (
                line.encode() + b"\n"
                if str(path) == "/proc/cmdline"
                else real(path, *limit)
            ),
        )
        monkeypatch.setattr(gpu_launch, "SOURCE", source)
        monkeypatch.setattr(gpu_boot_gate, "device_tee_type", lambda *, root: "tdx")
        monkeypatch.setattr(
            gpu_boot_gate, "enforce_miner_absence", lambda _path, *, root: None
        )
        settings = {
            "launch_key_directory": str(keys),
            "minimum_key_epoch": epoch,
            "dns_server": "8.8.8.8",
            "tee_type": "tdx",
        }
        verified, netplan = backend_bm.consume_config(disk, settings)
        return verified, netplan, claims

    return start


def test_the_signed_gpu_launch_passes_with_the_owner_vm_rules(launch):
    verified, netplan, claims = launch()
    assert verified["claims"] == claims
    assert verified["declaration"]["role"] == "os"
    assert verified["launch_reservation"] == claims["lease_id"] + ".token"
    assert verified["gpu_environment"]["CHUTES_GPU_LEASE_ID"] == claims["lease_id"]
    ethernet = netplan["network"]["ethernets"]["any-ethernet"]
    assert ethernet["addresses"] == ["192.0.2.10/24"]
    # The boot gate keeps the launch as canonical JSON.
    assert json.loads(canonical(verified)) == verified


@pytest.mark.parametrize(
    "change",
    [
        {"guest_integration_version": "1.0.0"},
        {"ssh_enabled": True},
        {"allow_external_egress": False},
        {"scratch_gb": 384},
        {"allowed_custody_policy_ids": ["c" * 64]},
        {"mount_declarations_sha256": "1" * 64},
        {"roothash": "b" * 64},
        {"epoch": 2},
        {"lock": ()},
        {"mounts": [declaration(), declaration(name="data")]},
    ],
)
def test_a_gpu_launch_that_is_not_an_owner_vm_of_this_image_is_refused(launch, change):
    with pytest.raises((ValueError, gpu_boot_gate.GpuBootGateError)):
        launch(**change)


@pytest.mark.parametrize("gpus, max_gb", [(0, 512), (1, 1024), (8, 4096)])
def test_the_largest_disk_follows_the_gpus_of_the_claims(gpus, max_gb):
    claims = {"gpu_uuids": [f"GPU-{n}" for n in range(gpus)]} if gpus else {}
    assert backend_bm.os_volume_max_gb(claims) == max_gb
    backend_bm.owner_declaration([declaration(size_gb=max_gb)], max_gb=max_gb)
    with pytest.raises(ValueError):
        backend_bm.owner_declaration([declaration(size_gb=max_gb + 1)], max_gb=max_gb)


def test_a_disk_larger_than_a_cpu_vms_passes_the_boot_gate_with_gpus(launch):
    verified, _netplan, _claims = launch(mounts=[declaration(size_gb=4096)])
    assert verified["declaration"]["size_gb"] == 4096
    with pytest.raises(ValueError):
        launch(mounts=[declaration(size_gb=4097)])


@pytest.mark.asyncio
async def test_the_registration_is_the_gpu_leases(launch, tmp_path, monkeypatch):
    verified, _netplan, claims = launch()
    ca = tmp_path / "ca.pem"
    ca.write_text("ca")
    seen = []

    async def register_once(config, keypair, server_id):
        seen.append((config, keypair, server_id))
        return {"status": "registered"}

    monkeypatch.setattr(registration, "register_once", register_once)
    backend = backend_bm.BareMetalBackend(
        {"managed_control_url": "https://control.example", "api_ca_path": str(ca)},
        verified,
        secrets=tmp_path,
    )
    assert backend.tee_type == "tdx" and backend.gpu
    with pytest.raises(OSError):  # nothing says that the GPUs were proven
        await backend.start("ab" * 32)
    assert seen == []
    gpu_launch.record_result(tmp_path, None)
    assert await backend.start("ab" * 32) is None
    ((config, keypair, server_id),) = seen
    # AgentConfig itself refuses a setting that differs from the signed claims.
    assert keypair is None and server_id == claims["server_id"]
    assert config.compute_type == "gpu"
    assert config.gpu_reservation_claims == claims
    assert config.launch_reservation == claims["lease_id"] + ".token"
    assert config.boot_generation == claims["host_boot_generation"]
    # The signed request with its one-use token stays in the tmpfs that the handover drops.
    assert config.gpu_registration_attempt_path.startswith(str(tmp_path))
    identity = backend.identity_document()
    assert identity["compute_type"] == "gpu"
    assert identity["gpu_workload_lease_id"] == claims["lease_id"]


# --- an H200 launch through the whole boot stage --------------------------------------------------------


class Machine:
    """The VM's side of an H200 launch: what nvidia-smi, sysfs and NVIDIA's libraries answer."""

    def __init__(self, tmp_path, monkeypatch, claims):
        self.claims, self.steps = claims, []
        self.view = gpu_devices.expected_guest_device_view(claims)
        self.switches = claims.get("expected_guest_nvswitch_slots") or []
        self.mode = "protected-pcie" if self.switches else "none"
        self.fabric = "Completed, Success" if self.switches else "Not Started, N/A"
        self.ecc, self.locked, self.manager = "Enabled, Enabled", 3, bool(self.switches)
        self.model, self.evidence = "NVIDIA H200", True
        pci = tmp_path / "pci"
        for slot in self.switches:
            (pci / slot).mkdir(parents=True)
            (pci / slot / "vendor").write_text("0x10de\n")
            (pci / slot / "device").write_text("0x22a3\n")
        pci.mkdir(exist_ok=True)
        clock = iter(range(0, 10**9, 60))
        monkeypatch.setattr(gpu_devices, "PCI_DEVICES_ROOT", pci)
        monkeypatch.setattr(gpu_devices, "_run", self.smi)
        monkeypatch.setattr(gpu_devices, "_monotonic", lambda: next(clock))
        monkeypatch.setattr(gpu_devices, "_sleep", lambda _seconds: None)
        monkeypatch.setattr(gpu_devices, "_nvswitch_state", self.nscq)
        monkeypatch.setattr(gpu_devices, "_nvml_index_uuids", lambda: claims["gpu_uuids"])
        monkeypatch.setattr(gpu_cc_state, "read_guest_cc_state", self.cc_state)
        monkeypatch.setattr(registration, "_gpu_evidence", self.gpu_evidence)
        monkeypatch.setattr(registration, "_gpu_fabric_evidence", self.board_evidence)
        monkeypatch.setattr(gpu, "start", lambda *, stage: len(self.view))
        monkeypatch.setattr(gpu, "fabric_manager_active", lambda: self.manager)
        monkeypatch.setattr(backend_bm, "SECRETS", tmp_path)
        monkeypatch.setattr(boot, "startup_status", self.steps.append)

    def smi(self, argv, **_kwargs):
        rows = {
            "--query-gpu=pci.bus_id,uuid,driver_version,name": lambda item: (
                f"{item['guest_pci_slot']}, {item['gpu_uuid']}, 595.112.13, {self.model}"
            ),
            "--query-gpu=uuid,fabric.state,fabric.status": lambda item: (
                f"{item['gpu_uuid']}, {self.fabric}"
            ),
            "--query-gpu=uuid,ecc.mode.current,ecc.mode.pending": lambda item: (
                f"{item['gpu_uuid']}, {self.ecc}"
            ),
        }[argv[1]]
        return "\n".join(rows(item) for item in self.view)

    def nscq(self, count):
        return [{"uuid": f"SWX-{n}", "tnvl_status": self.locked} for n in range(count)]

    def cc_state(self, *, multi_gpu_mode, nvswitch_count, gpu_uuids):
        assert (multi_gpu_mode, nvswitch_count) == (self.mode, len(self.switches))
        return compliant_state(self.mode, gpu_uuids)

    async def gpu_evidence(self, _server_id, _nonce, uuids):
        if not self.evidence:
            raise RuntimeError("no evidence")
        return [{"certificate": base64.b64encode(uuid.encode()).decode()} for uuid in uuids]

    async def board_evidence(self, server_id, nonce, uuids, switches):
        assert switches == 4
        return await self.gpu_evidence(server_id, nonce, uuids), [{"evidence": "s"}] * switches


SIZES = [
    ("h200-8gpu-spt-1gpu-n0", 1),
    ("h200-8gpu-spt-1gpu-n1", 1),
    ("h200-8gpu-8gpu-n00001111", 8),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("size, gpus", SIZES)
async def test_an_h200_launch_goes_through_the_whole_boot_stage(
    launch, tmp_path, monkeypatch, size, gpus
):
    """Signed launch, driver, device gate, result, registration: each H200 size, the real checks."""
    verified, _netplan, claims = launch(h200=size)
    assert len(claims["gpu_uuids"]) == gpus
    machine = Machine(tmp_path, monkeypatch, claims)
    monkeypatch.setattr(backend_bm, "load_verified", lambda: verified)
    assert await asyncio.to_thread(_main) == 0
    assert machine.steps == [
        "gpu.inventory",
        "gpu.fabric",
        "gpu.identity",
        "gpu.ecc",
        "gpu.nvswitch",
        "gpu.cc_state",
        "gpu.evidence",
        "gpu.evidence_binding",
    ]
    ca = tmp_path / "ca.pem"
    ca.write_text("ca")
    seen = []

    async def register_once(config, _keypair, _server_id):
        seen.append(config)
        return {"status": "registered"}

    monkeypatch.setattr(registration, "register_once", register_once)
    settings = {"managed_control_url": "https://control.example", "api_ca_path": str(ca)}
    backend = backend_bm.BareMetalBackend(settings, verified, secrets=tmp_path)
    assert await backend.start("ab" * 32) is None
    assert seen[0].assigned_gpu_uuids == claims["gpu_uuids"]
    assert seen[0].gpu_reservation_claims == claims
    assert backend_bm.os_volume_max_gb(claims) == (1024 if gpus == 1 else 4096)


def _main():
    """``owner-vm-gpu.service`` in a thread of the test, where no signal can be set."""
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(gpu.signal, "signal", lambda *_args: None)
        patched.setattr(gpu.signal, "alarm", lambda _seconds: None)
        return gpu.main(["start"])


@pytest.mark.parametrize(
    "size, trouble, step, code",
    [
        (SIZES[0][0], {"model": "NVIDIA B200"}, "gpu.identity", "gpu_missing"),
        (SIZES[0][0], {"ecc": "Disabled, Enabled"}, "gpu.ecc", "gpu_ecc_off"),
        (SIZES[0][0], {"ecc": "[N/A], [N/A]"}, "gpu.ecc", "gpu_ecc_unreadable"),
        (SIZES[0][0], {"ecc": "Enabled, [Unknown Error]"}, "gpu.ecc", "gpu_ecc_unreadable"),
        (SIZES[0][0], {"mode": "protected-pcie"}, "gpu.cc_state", "gpu_mode_wrong"),
        (SIZES[0][0], {"evidence": False}, "gpu.evidence", "gpu_evidence_failed"),
        (SIZES[2][0], {"view": []}, "gpu.inventory", "gpu_missing"),
        (SIZES[2][0], {"manager": False}, "gpu.fabric", "gpu_links_down"),
        (SIZES[2][0], {"locked": 1}, "gpu.nvswitch", "gpu_links_down"),
    ],
)
def test_a_gpu_that_is_not_the_launchs_ends_the_start_with_its_code(
    launch, tmp_path, monkeypatch, capsys, size, trouble, step, code
):
    verified, _netplan, claims = launch(h200=size)
    machine = Machine(tmp_path, monkeypatch, claims)
    monkeypatch.setattr(backend_bm, "load_verified", lambda: verified)
    if "mode" in trouble:
        wrong = compliant_state("protected-pcie", claims["gpu_uuids"])
        monkeypatch.setattr(gpu_cc_state, "read_guest_cc_state", lambda **_kwargs: wrong)
    for name, value in trouble.items():
        setattr(machine, name, value)
    assert _main() == 0
    assert machine.steps[-1] == step
    assert gpu_launch.start_failure(tmp_path) == code
    assert f"owner-vm gpu: {step}: " in capsys.readouterr().err


# --- without the validator, and without the GPUs ----------------------------------------------------------


@pytest.fixture
def backend(launch, tmp_path, monkeypatch):
    """``make(**claims)``: a backend whose clock runs only in its own sleeps, and what it sleeps."""
    slept = []

    async def sleep(seconds):
        slept.append(seconds)

    def make(**claims):
        verified, _netplan, _claims = launch(h200=SIZES[0][0], **claims)
        settings = {"managed_control_url": "https://control.example", "api_ca_path": "ca"}
        made = backend_bm.BareMetalBackend(settings, verified, secrets=tmp_path)
        made.config = object()
        return made

    monkeypatch.setattr(backend_bm.asyncio, "sleep", sleep)
    return make, slept


def _status(code):
    request = httpx.Request("POST", "https://control.example")
    return httpx.HTTPStatusError(
        "", request=request, response=httpx.Response(code, request=request)
    )


@pytest.mark.asyncio
async def test_an_unanswered_registration_goes_on_with_the_same_attempt(backend):
    make, slept = backend
    answers = [httpx.ConnectError(""), _status(500), _status(429), httpx.ReadTimeout("")]
    configs = []

    async def register_once(config, _keypair, _server_id):
        configs.append(config)
        if answers:
            raise answers.pop(0)
        return {"status": "registered"}

    stage0 = make()
    assert await stage0._register_until_expiry(register_once) == {"status": "registered"}
    assert slept == [5, 10, 20, 30]
    assert configs == [stage0.config] * 5  # its state file has the attempt


@pytest.mark.asyncio
@pytest.mark.parametrize("problem", [_status(409), _status(401), RuntimeError("refused")])
async def test_an_answer_is_final(backend, problem):
    make, slept = backend

    async def register_once(*_args):
        raise problem

    with pytest.raises(type(problem)):
        await make()._register_until_expiry(register_once)
    assert slept == []


@pytest.mark.asyncio
async def test_the_registration_ends_with_the_launch_and_a_cpu_vm_asks_once(backend):
    make, slept = backend
    asked = []

    async def register_once(*_args):
        asked.append(True)
        raise httpx.ConnectError("")

    stage0 = make()
    stage0.claims = {**stage0.claims, "expires_at": "2026-01-01T00:00:00Z"}
    with pytest.raises(httpx.ConnectError):
        await stage0._register_until_expiry(register_once)
    del stage0.verified["gpu_environment"]
    stage0.claims = {**stage0.claims, "expires_at": "2999-01-01T00:00:00Z"}
    with pytest.raises(httpx.ConnectError):
        await stage0._register_until_expiry(register_once)
    assert len(asked) == 2 and slept == []


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["gpu_links_down", None])
async def test_the_validator_hears_why_the_vm_ends(backend, tmp_path, monkeypatch, failure):
    make, slept = backend
    stage0, posts = make(), []
    answers = [httpx.ConnectError(""), (503, b""), (204, b"")]

    async def post(path, body):
        posts.append((path, body))
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    async def refused(_spki):
        assert failure is None, "a VM without its GPUs registers never"
        raise RuntimeError("the validator refused the evidence")

    monkeypatch.setattr(stage0, "_post", post)
    monkeypatch.setattr(stage0, "register", refused)
    gpu_launch.record_result(tmp_path, failure)
    code = failure or "gpu_registration_failed"
    with pytest.raises(RuntimeError, match=code):
        await stage0.start("ab" * 32)
    body = {
        "launch_reservation": stage0.verified["launch_reservation"],
        "server_id": stage0.claims["server_id"],
        "code": code,
    }
    assert posts == [("/servers/gpu/registration/attempts/start-failure", body)] * 3
    assert slept == [5, 5]


class OneClock:
    """The time of a start that hangs: for the boot gate's note, the checks' alarm, the report's pauses and the
    validator. In the place of ``signal``, ``time`` and ``datetime``."""

    SIGALRM = "alarm"
    fromisoformat = staticmethod(datetime.fromisoformat)

    def __init__(self, issued, age):
        self.issued, self.age, self.error = issued, age, 0

    def signal(self, _signal, handler):
        self.expire = handler

    def alarm(self, seconds):
        self.ends = self.age + seconds

    def monotonic(self):  # starts long after the issue: the host and the memory took their time
        return self.age - 150

    def now(self, _zone):
        return self.issued + timedelta(seconds=self.age + self.error)

    def hang(self, *, stage):
        stage("gpu.persistence")
        self.age = self.ends
        self.expire(None, None)

    async def sleep(self, seconds):
        self.age += seconds


# After the boot gate the wall clock stays right, steps before the launch's issue, or steps after its end.
@pytest.mark.parametrize("step", [0, -315_360_000, 315_360_000])
# The launch's age at the boot gate: a slow start with one GPU, and with eight.
@pytest.mark.parametrize("shape_id, age", [(SIZES[0][0], 300), (SIZES[2][0], 1100)])
@pytest.mark.asyncio
async def test_the_validator_hears_the_reason_before_it_ends_the_launch(
    launch, tmp_path, monkeypatch, shape_id, age, step
):
    """A driver that never comes up, and a validator that answers only at the third try."""
    issued = datetime.now(timezone.utc).replace(microsecond=0)
    shape, _record = _h200(shape_id)
    length = 900 + shape["memory_mib"] // 1024  # the validator's rule
    clock = OneClock(issued, age)
    for module, names in ((gpu_launch, ("time", "datetime")), (gpu, ("signal", "time"))):
        for name in names:
            monkeypatch.setattr(module, name, clock)
    verified, _netplan, _claims = launch(
        h200=shape_id,
        issued_at=issued.isoformat().replace("+00:00", "Z"),
        expires_at=(issued + timedelta(seconds=length)).isoformat().replace("+00:00", "Z"),
    )
    assert verified["launch_age"] == {"seconds": age, "uptime": age - 150}
    clock.age, clock.error = clock.age + 10, step
    monkeypatch.setattr(backend_bm.asyncio, "sleep", clock.sleep)
    monkeypatch.setattr(gpu, "start", clock.hang)
    monkeypatch.setattr(backend_bm, "SECRETS", tmp_path)
    monkeypatch.setattr(backend_bm, "load_verified", lambda: verified)
    assert gpu.main(["start"]) == 0

    settings = {"managed_control_url": "https://control.example", "api_ca_path": "ca"}
    stage0, heard = backend_bm.BareMetalBackend(settings, verified, secrets=tmp_path), []

    async def post(_path, body):
        heard.append((clock.age, body["code"]))
        return (204 if len(heard) == 3 else 503), b""

    monkeypatch.setattr(stage0, "_post", post)
    with pytest.raises(RuntimeError, match="gpu_driver_failed"):
        await stage0.start("ab" * 32)
    assert [code for _age, code in heard] == ["gpu_driver_failed"] * 3
    # The report may take its whole time and still comes before the end.
    assert heard[-1][0] <= heard[0][0] + backend_bm.REPORT_SECONDS < length


@pytest.mark.parametrize("minutes", [5, -20])
def test_a_clock_outside_the_launchs_times_ends_at_the_boot_gate(launch, minutes):
    """Issued only in five minutes, and over since five: so every start that is checked has an age."""
    issued = datetime.now(timezone.utc).replace(microsecond=0) + timedelta(minutes=minutes)
    times = {"issued_at": issued, "expires_at": issued + timedelta(minutes=15)}
    with pytest.raises(gpu_boot_gate.GpuBootGateError, match="not currently valid"):
        launch(**{name: at.isoformat().replace("+00:00", "Z") for name, at in times.items()})


def test_only_the_running_fabric_manager_counts():
    def systemd(state):
        def run(argv, **_kwargs):
            assert argv[-1] == gpu.FABRIC_UNIT
            return SimpleNamespace(returncode=0, stdout=state + "\n", stderr="")

        return run

    assert gpu.fabric_manager_active(runner=systemd("active"))
    for state in ("inactive", "activating", "failed"):
        assert not gpu.fabric_manager_active(runner=systemd(state))


@pytest.mark.asyncio
async def test_a_validator_that_never_finishes_its_answer_holds_no_machine(
    backend, monkeypatch, caplog
):
    make, _slept = backend
    stage0 = make()

    async def post(_path, _body):
        await asyncio.Event().wait()

    monkeypatch.setattr(stage0, "_post", post)
    monkeypatch.setattr(backend_bm, "REPORT_SECONDS", 0.05)
    await asyncio.wait_for(stage0.report_start_failure("gpu_missing"), 5)
    assert "did not hear" in caplog.text


@pytest.mark.asyncio
async def test_the_heartbeat_of_a_gpu_vm_says_what_the_disk_does(backend, monkeypatch):
    stage0, sent = backend[0](), []

    async def api(_path, body):
        sent.append(body.get("disk", "no word"))

    monkeypatch.setattr(stage0, "api", api)
    for disk in (None, "preparing", "ready"):
        await stage0.heartbeat(None, True, disk)
    assert sent == ["no word", "preparing", "ready"]


@pytest.mark.asyncio
async def test_only_an_unlock_that_runs_counts_as_one():
    waiting = asyncio.create_task(asyncio.Event().wait())
    ended = asyncio.create_task(asyncio.sleep(0))
    await ended
    for task, over_ssh, running in (
        (None, None, False),
        (ended, None, False),
        (waiting, None, True),
        (None, SimpleNamespace(task=None), False),
        (None, SimpleNamespace(task=waiting), True),
    ):
        stage0 = SimpleNamespace(task=task, phrase=over_ssh)
        assert service.Stage0.unlocking(stage0) is running
    waiting.cancel()


# --- the owner's evidence on 8443 ---------------------------------------------------------------------


@pytest.fixture
def listener(owner, issuer, launch):
    """GET on the attestation listener of a GPU stage 0 (or, without a launch, a CPU one)."""
    verified, _netplan, claims = launch()

    def app(with_gpus=True):
        backend = FakeBackend(key_set_sha256=owner.key_set_sha256)
        backend.gpu, backend.claims = with_gpus, claims
        stage0 = service.Stage0(
            release="s0-1",
            backend=backend,
            event_log=None,
            owner_volume=None,
            spki_sha256="ab" * 32,
            boot_id="boot",
            token_keys=issuer.keys,
            seed_path="",
        )
        served = service.attestation_app(
            stage0, tee_type="tdx", cert_path="/x", gcp=False
        )
        token = issuer.token(aud=backend.audience, key_set_sha256=owner.key_set_sha256)

        async def get(nonce=NONCE, authorized=True):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=served), base_url="https://vm"
            ) as client:
                headers = {"Authorization": f"Bearer {token}"} if authorized else {}
                return await client.get(
                    "/gpu/owner-evidence", params={"nonce": nonce}, headers=headers
                )

        return get

    return app, claims


@pytest.mark.asyncio
async def test_the_owner_reads_fresh_evidence_bound_to_this_boot(listener, monkeypatch):
    app, claims = listener
    get, asked = app(), []

    async def gpu_evidence(server_id, nonce, uuids):
        asked.append((server_id, nonce, uuids))
        return [{"certificate": "Yw==", "evidence": "ZQ==", "arch": "HOPPER"}] * 2

    slots = gpu_devices.expected_guest_device_view(claims)
    monkeypatch.setattr(registration, "_gpu_evidence", gpu_evidence)
    monkeypatch.setattr(
        registration,
        "_actual_gpu_inventory",
        lambda: [(item["guest_pci_slot"], item["gpu_uuid"]) for item in slots],
    )
    monkeypatch.setattr(
        "chutes_agent.owner_evidence._measured_fabric", lambda _claims: ("none", 0)
    )
    answer = await get()
    assert answer.status_code == 200
    document = answer.json()
    bound = hashlib.sha256(
        b"chutes-gpu-owner-v1\0" + bytes.fromhex(NONCE) + bytes.fromhex("ab" * 32)
    ).hexdigest()
    assert document["gpu_nonce"] == bound == asked[0][1]
    assert document["placement_binding"]["cert_spki_sha256"] == "ab" * 32
    assert document["placement_binding"]["lease_id"] == claims["lease_id"]
    assert document["gpu_uuids"] == claims["gpu_uuids"]
    assert document["nvswitch_evidence"] == []


@pytest.mark.asyncio
async def test_only_the_owner_asks_for_evidence_and_failures_carry_no_detail(
    listener, monkeypatch
):
    app, _claims = listener
    get = app()

    class NVMLError(Exception):
        """NVIDIA's library has a base class of its own."""

    async def fail(*_args):
        raise NVMLError("driver text")

    monkeypatch.setattr("chutes_agent.owner_evidence.evidence_document", fail)
    assert (await get(authorized=False)).status_code == 401
    refused = await get()
    assert refused.status_code == 409 and "driver text" not in refused.text
    monkeypatch.undo()
    assert (await get(nonce="AB" * 32)).status_code == 400
    assert (await app(with_gpus=False)()).status_code == 404


@pytest.mark.asyncio
async def test_requests_beyond_two_do_not_queue(listener, monkeypatch):
    _app, claims = listener
    monkeypatch.setattr(gpu_launch, "_REQUESTS", asyncio.Semaphore(1))
    async with gpu_launch._REQUESTS:
        with pytest.raises(RuntimeError, match="being collected"):
            await gpu_launch.evidence(claims, "ab" * 32, NONCE)


# --- the image ----------------------------------------------------------------------------------------


def _tasks():
    return yaml.safe_load((ROLE / "tasks/main.yml").read_text())


def test_the_measured_record_names_the_installed_driver_and_the_guests_version():
    defaults = yaml.safe_load((ROLE / "defaults/main.yml").read_text())
    (render,) = [
        task["ansible.builtin.script"]["cmd"]
        for task in _tasks()
        if "gpu-artifact-source.py" in str(task.get("ansible.builtin.script"))
    ]
    assert "--nvidia-driver-version {{ owner_vm_stage0_gpu_driver_version }}" in render
    assert "--source-identity {{ owner_vm_stage0_gpu_platform_version }}" in render
    assert f"--output {gpu_launch.SOURCE}" in render
    assert "--debug-console false --serial-journal false" in " ".join(render.split())
    # The signed launch names the version of the GPU release, which the GPU guest's build pins.
    assert defaults["owner_vm_stage0_gpu_platform_version"] == "1.14.0"
    toolkit = {item["name"]: item for item in defaults["owner_vm_stage0_gpu_packages"]}[
        "nvidia-container-toolkit-base"
    ]
    assert f"_{defaults['owner_vm_stage0_gpu_toolkit_version']}_" in toolkit["file"]


def test_both_units_find_the_drivers_programs_and_libraries():
    tree = str(gpu.TREE)
    for name in ("owner-vm-gpu.service", "20-owner-vm-gpu.conf"):
        text = (ROLE / "files" / name).read_text()
        assert f"Environment=LD_LIBRARY_PATH={tree}/{gpu.LIBRARIES}\n" in text
        (path,) = [
            line.removeprefix("Environment=PATH=").split(":")
            for line in text.splitlines()
            if line.startswith("Environment=PATH=")
        ]
        assert (
            "LogsDirectory=attestation-service\n" in text
        )  # the collector's directory
        # The system's programs first: the tree adds NVIDIA's only.
        assert path[-1] == f"{tree}/{gpu.PROGRAMS}" and "/usr/local/bin" in path[:-1]


def test_the_evidence_runtime_is_the_gpu_guests_locked_one():
    book = (REPO_ROOT / "ansible/guest/playbooks/owner-vm-stage0.yml").read_text()
    assert "gpu-1.14.0.json" in book and "cpython-3.12-archive" in book
    roles = [
        (item["name"], item.get("tasks_from"), task.get("when"))
        for play in yaml.safe_load(book)
        for task in play["tasks"]
        if (item := task.get("ansible.builtin.include_role"))
    ]
    evidence = (
        "guest-services",
        "install-nvevidence-cli.yml",
        "owner_vm_stage0_gpu | bool",
    )
    assert roles.index(evidence) < roles.index(("owner-vm-stage0", None, None))
