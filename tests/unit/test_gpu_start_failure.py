"""The containers' guest tells the validator why its GPU check failed, and switches off all the same.

The validator may not know the route, may know it for owner VMs only, or may not answer at all: every
one of these ends like a guest that says nothing, within the unit's time.
"""

from __future__ import annotations

import json
import os
import re
import ssl
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from chutes_agent import gpu_devices, gpu_start_failure
from chutes_agent.gpu_start_failure import CODES, START_FAILURES, _identity, failure_code

ROOT = Path(__file__).resolve().parents[2]
UNIT = ROOT / "ansible/guest/roles/gpu-artifact/files/chutes-gpu-device-cdi.service"
TASKS = ROOT / "ansible/guest/roles/gpu-artifact/tasks/main.yml"
CLAIMS = ROOT / "tests/fixtures/gpu_workload_launch_claims_v1.json"
# The codes the validator takes.
VALIDATOR_CODES = {
    "gpu_missing",
    "gpu_driver_failed",
    "gpu_links_down",
    "gpu_mode_wrong",
    "gpu_ecc_off",
    "gpu_ecc_unreadable",
    "gpu_evidence_failed",
    "gpu_registration_failed",
}
TOKEN = "gwl1." + "a" * 70
UUIDS = [f"GPU-0000000{index}-0000-4000-8000-000000000000" for index in range(8)]


class Validator:
    """A TLS server that wants a client certificate, as the validator's edge does. The edge takes the
    guests' self-signed ones; this server knows only its own, which the tests give the guest."""

    def __init__(self, directory: Path, status):
        directory.mkdir()
        self.identity = self.certificate, key = _identity(directory)
        self.requests = requests = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                requests.append((self.path, json.loads(body), self.connection.getpeercert(True), dict(self.headers)))
                if status is None:
                    time.sleep(30)
                self.send_response(status)
                self.end_headers()

            def log_message(self, *_args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(self.certificate, key)
        context.verify_mode = ssl.CERT_REQUIRED
        context.load_verify_locations(cafile=self.certificate)
        context.verify_flags |= ssl.VERIFY_X509_PARTIAL_CHAIN
        self.server.socket = context.wrap_socket(self.server.socket, server_side=True)
        self.url = f"https://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def guest(tmp_path, monkeypatch):
    """The files a containers' guest has when its GPU check fails."""
    monkeypatch.setattr(gpu_start_failure, "LAST_STEP", tmp_path / "last-step.json")
    monkeypatch.setattr(gpu_start_failure, "VERIFIED", tmp_path / "verified-claims.json")
    settings = tmp_path / "runtime.env", tmp_path / "agent.env", tmp_path / "absent.env"
    monkeypatch.setattr(gpu_start_failure, "SETTINGS", settings)
    settings[0].write_text(f"CHUTES_LAUNCH_RESERVATION={TOKEN}\nCHUTES_SEND_CLIENT_CERT_HEADER=true\n")
    settings[1].write_text("# measured\nCHUTES_SEND_CLIENT_CERT_HEADER=false\n")
    (tmp_path / "verified-claims.json").write_text("{}")
    claims = {"server_id": "gpu-server-1", "gpu_uuids": list(UUIDS)}
    monkeypatch.setattr(gpu_devices, "parse_verified_launch_state", lambda _doc: (claims, "c" * 64))
    monkeypatch.setattr(gpu_start_failure, "SEND_SECONDS", 1)
    monkeypatch.setattr(gpu_start_failure, "_switching_off", lambda: False)

    def at(url, identity=None):
        monkeypatch.setattr(
            "chutes_agent.config.AgentConfig.resolved_managed_control_url", lambda _self: url
        )
        if identity is not None:
            monkeypatch.setattr(gpu_start_failure, "_identity", lambda _directory: identity)

    # The names of the test's server are not checked here; the real origin is the image's.
    real = ssl.create_default_context

    def context(*args, **kwargs):
        made = real(*args, **kwargs)
        made.check_hostname, made.verify_mode = False, ssl.CERT_NONE
        return made

    monkeypatch.setattr("chutes_agent.registration.ssl.create_default_context", context)
    at.claims = claims
    return at


@pytest.mark.parametrize("status", [204, 404, 409, 422, 500])
def test_every_answer_ends_the_same(guest, tmp_path, capsys, status):
    """204 from a validator that knows it for containers, the others from one that doesn't."""
    validator = Validator(tmp_path / "validator", status)
    guest(validator.url, validator.identity)
    gpu_start_failure.note("gpu.ecc", gpu_devices.GpuEccOffError("off"))
    assert gpu_start_failure.main() == 0
    ((path, body, certificate, headers),) = validator.requests
    assert certificate and "X-Client-Cert" not in headers
    assert path == "/servers/gpu/registration/attempts/start-failure"
    assert body == {"launch_reservation": TOKEN, "server_id": "gpu-server-1", "code": "gpu_ecc_off"}
    said = capsys.readouterr()
    assert f"GPU check ended at gpu.ecc; the validator answered {status}" in said.out
    assert TOKEN not in said.out + said.err


@pytest.mark.parametrize(
    "claimed, named, sent",
    [
        (8, [3], [3]),
        (8, [6, 1], [1, 6]),  # in the claims' order
        (8, [], None),
        (8, list(range(8)), None),  # every GPU: what the code says without the field
        (1, [0], None),
    ],
)
def test_the_named_gpus_go_along_where_they_tell_something(guest, tmp_path, claimed, named, sent):
    validator = Validator(tmp_path / "validator", 204)
    guest(validator.url, validator.identity)
    guest.claims["gpu_uuids"] = UUIDS[:claimed]
    foreign = "GPU-ffffffff-0000-4000-8000-000000000000"
    problem = gpu_devices.GpuEccOffError("off", gpu_uuids=[*(UUIDS[index] for index in named), foreign])
    gpu_start_failure.note("gpu.ecc", problem)
    assert gpu_start_failure.main() == 0
    ((_path, body, _certificate, _headers),) = validator.requests
    assert body.get("gpu_uuids") == (None if sent is None else [UUIDS[index] for index in sent])


def test_nothing_is_sent_while_the_vm_is_switched_off(guest, tmp_path, monkeypatch, capsys):
    validator = Validator(tmp_path / "validator", 204)
    guest(validator.url, validator.identity)
    gpu_start_failure.note("gpu.nvswitch")
    monkeypatch.setattr(gpu_start_failure, "_switching_off", lambda: True)
    assert gpu_start_failure.main() == 0
    assert validator.requests == [] and "nothing to tell" in capsys.readouterr().out


@pytest.mark.parametrize("state, answer", [("stopping", True), ("running", False), ("starting", False), ("degraded", False)])
def test_only_a_vm_on_its_way_down_is_switching_off(monkeypatch, state, answer):
    def run(argv, **kwargs):
        assert argv == ["systemctl", "is-system-running"] and kwargs["timeout"] == 2
        return subprocess.CompletedProcess(argv, 1, state + "\n", "")

    monkeypatch.setattr(gpu_start_failure, "subprocess", SimpleNamespace(run=run, SubprocessError=subprocess.SubprocessError))
    assert gpu_start_failure._switching_off() is answer


def test_without_an_answer_from_systemd_the_reason_is_sent(monkeypatch):
    def run(argv, **_kwargs):
        raise subprocess.TimeoutExpired(argv, 2)

    monkeypatch.setattr(gpu_start_failure, "subprocess", SimpleNamespace(run=run, SubprocessError=subprocess.SubprocessError))
    assert gpu_start_failure._switching_off() is False


def test_a_validator_without_an_answer_costs_only_the_limit(guest, tmp_path, capsys):
    silent = Validator(tmp_path / "validator", None)
    for url in (silent.url, "https://127.0.0.1:9"):
        guest(url, silent.identity)
        gpu_start_failure.note("gpu.devices")
        begun = time.monotonic()
        assert gpu_start_failure.main() == 0
        assert time.monotonic() - begun < 4
        assert "did not hear why this VM ends" in capsys.readouterr().err
    assert len(silent.requests) == 1


def test_the_certificate_is_new_for_every_request(tmp_path):
    from cryptography import x509

    made = []
    for name in ("one", "two"):
        (tmp_path / name).mkdir()
        certificate, key = _identity(tmp_path / name)
        ssl.create_default_context().load_cert_chain(certificate, key)
        assert Path(key).stat().st_mode & 0o777 == 0o600
        made.append(x509.load_pem_x509_certificate(Path(certificate).read_bytes()))
    assert made[0].public_key() != made[1].public_key()


def test_without_its_files_it_says_so_and_ends(guest, tmp_path, capsys):
    guest("https://127.0.0.1:9")
    assert gpu_start_failure.main() == 0
    assert "did not hear why this VM ends: FileNotFoundError" in capsys.readouterr().err


def test_the_unit_bounds_the_report_and_forces_the_vm_off():
    text = UNIT.read_text()
    assert "\nFailureAction=poweroff-force\n" in text
    (command,) = re.findall(r"^ExecStopPost=(.*)$", text, re.M)
    # "-": its result doesn't count. The kill after 15 s comes before the unit's own limit.
    assert command.startswith("-/bin/sh -c '")
    assert "/usr/bin/timeout --kill-after=1 15 " in command and "\nTimeoutStopSec=20\n" in text
    assert gpu_start_failure.SEND_SECONDS < 15
    # Only after the check's own failure: not at an ordinary end, not when it was stopped from outside.
    script = command.split("'")[1].replace("$$", "$").replace("exec /usr/bin/timeout", "echo exec")
    ends = {"exit-code": True, "timeout": True, "success": False, "signal": False, "core-dump": False}
    for result, runs in ends.items():
        done = subprocess.run(["/bin/sh", "-c", script], env={"SERVICE_RESULT": result}, capture_output=True, text=True)
        assert ("exec" in done.stdout) is runs, result


def test_every_code_is_one_the_validator_takes():
    assert CODES == VALIDATOR_CODES
    source = Path(gpu_devices.__file__).read_text()
    steps = set(re.findall(r'stage\("(gpu\.[a-z_]+)"\)', source)) - {"gpu.ready"}
    assert steps and steps <= set(START_FAILURES)
    # A step that hung, a tool that failed, or an answer without a mode never says that ECC is off.
    assert failure_code("gpu.ecc") == "gpu_ecc_unreadable"
    assert failure_code("gpu.ecc", gpu_devices.GpuDeviceGateError("x")) == "gpu_ecc_unreadable"
    assert failure_code("gpu.ecc", gpu_devices.GpuEccOffError("x")) == "gpu_ecc_off"
    assert failure_code("gpu.identity", gpu_devices.GpuDeviceGateError("x")) == "gpu_missing"
    assert failure_code("gpu.identity", gpu_devices.GpuDriverVersionError("x")) == "gpu_driver_failed"
    assert failure_code("gpu.identity", gpu_devices.GpuFabricError("x")) == "gpu_links_down"


@pytest.mark.parametrize("fault", ["hangs", "fails"])
def test_a_tool_that_hangs_or_fails_is_no_ecc_off(fault):
    def runner(argv, **_kwargs):
        if fault == "hangs":
            raise subprocess.TimeoutExpired(argv, 180)
        return subprocess.CompletedProcess(argv, 15, "", "Unable to determine the device handle for GPU: GPU is lost")

    with pytest.raises(gpu_devices.GpuDeviceGateError) as problem:
        gpu_devices._run(["nvidia-smi", "--query-gpu=uuid,ecc.mode.current,ecc.mode.pending"], runner=runner)
    assert failure_code("gpu.ecc", problem.value) == "gpu_ecc_unreadable"


def test_the_check_notes_each_step_and_never_fails_on_it(tmp_path, monkeypatch, capsys):
    noted = tmp_path / "last-step.json"
    monkeypatch.setattr(gpu_start_failure, "LAST_STEP", noted)
    verified, source = tmp_path / "verified.json", tmp_path / "source.json"
    verified.write_text("{}")
    source.write_text("{}")
    monkeypatch.setattr(gpu_devices, "parse_verified_launch_state", lambda _doc: ({}, ""))
    argv = ["--verified-state", str(verified), "--source-manifest", str(source), "--readiness-output", str(tmp_path / "ready.json")]
    seen = []

    def check(_claims, _source, *, stage, ecc):
        assert ecc
        for step in ("gpu.inventory", "gpu.ecc"):
            stage(step)
            seen.append(json.loads(noted.read_text())["step"])
        raise gpu_devices.GpuDeviceGateError("no answer", gpu_uuids=UUIDS[:1])

    monkeypatch.setattr(gpu_devices, "check_devices", check)
    assert gpu_devices.main(argv) == 1
    assert seen == ["gpu.inventory", "gpu.ecc"]
    assert json.loads(noted.read_text()) == {
        "code": "gpu_ecc_unreadable",
        "gpu_uuids": UUIDS[:1],
        "step": "gpu.ecc",
    }
    # Nowhere to note it: the check ends with its own result.
    monkeypatch.setattr(gpu_start_failure, "LAST_STEP", tmp_path / "missing" / "last-step.json")
    assert gpu_devices.main(argv) == 1
    assert "its step can't be noted" in capsys.readouterr().err


def test_a_check_that_hangs_leaves_its_step(tmp_path):
    """The unit's limit kills the check, so the step has to be there before."""
    noted = tmp_path / "last-step.json"
    code = (
        "import sys, time; from pathlib import Path; from chutes_agent import gpu_start_failure as g; "
        f"g.LAST_STEP = Path({str(noted)!r}); g.note('gpu.nvswitch'); print('there', flush=True); time.sleep(60)"
    )
    child = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    assert child.stdout.readline() == "there\n"
    child.kill()
    child.wait()
    assert json.loads(noted.read_text()) == {"code": "gpu_links_down", "gpu_uuids": [], "step": "gpu.nvswitch"}


@pytest.mark.parametrize(
    "ecc, driver, manager, step, code",
    [
        ("Disabled, Disabled", "595.112.13", "inactive", "gpu.ecc", "gpu_ecc_off"),
        ("[N/A], [N/A]", "595.112.13", "inactive", "gpu.ecc", "gpu_ecc_unreadable"),
        ("Enabled, Enabled", "595.71.05", "inactive", "gpu.identity", "gpu_driver_failed"),
        ("Enabled, Enabled", "595.112.13", "active", "gpu.identity", "gpu_links_down"),
    ],
)
def test_the_check_run_as_the_unit_runs_it_names_the_reason(tmp_path, ecc, driver, manager, step, code):
    """``python -m chutes_agent.gpu_devices``, with programs in the place of NVIDIA's and systemd's."""
    fixture = json.loads(CLAIMS.read_text(encoding="ascii"))
    claims = fixture["claims"]
    rows = list(zip(claims["expected_guest_pci_slots"], claims["gpu_uuids"], strict=True))
    answers = {
        "pci.bus_id": [f"{slot}, {uuid}, {driver}, NVIDIA RTX PRO 6000 Blackwell Server Edition" for slot, uuid in rows],
        "fabric.state": [f"{uuid}, [N/A], [N/A]" for _slot, uuid in rows],
        "ecc.mode": [f"{uuid}, {ecc}" for _slot, uuid in rows],
    }
    tools = tmp_path / "tools"
    tools.mkdir()
    for name, body in {
        "nvidia-smi": f"import json, sys\nfor key, rows in json.loads({json.dumps(answers)!r}).items():\n"
        "    if key in sys.argv[1]: print(*rows, sep='\\n')\n",
        "systemctl": f"print({manager!r})\n",
    }.items():
        (tools / name).write_text(f"#!{sys.executable}\n{body}")
        (tools / name).chmod(0o755)
    (tmp_path / "verified.json").write_text(json.dumps(fixture["signed_envelope"]))
    profile = {"status": "active", "multi_gpu_mode": "none", "nvswitch_count": 0, "expected_gpu_identifiers": ["rtxpro6000"]}
    source = {"nvidia_driver_version": "595.112.13", "profiles": {claims["profile_id"]: profile}}
    (tmp_path / "source.json").write_text(json.dumps(source))
    # As -m does it; only the place of the note is the test's.
    run = (
        "import runpy, sys; from pathlib import Path; from chutes_agent import gpu_start_failure as g; "
        "g.LAST_STEP = Path(sys.argv.pop(1)); runpy.run_module('chutes_agent.gpu_devices', run_name='__main__', alter_sys=True)"
    )
    arguments = ["--verified-state", "verified.json", "--source-manifest", "source.json", "--readiness-output", "ready.json"]
    environment = {**os.environ, "PATH": f"{tools}:{os.environ['PATH']}", "PYTHONPATH": os.pathsep.join(filter(None, sys.path))}
    done = subprocess.run(
        [sys.executable, "-c", run, str(tmp_path / "last-step.json"), *arguments],
        cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=60,
    )
    assert done.returncode == 1 and "GPU device/CDI gate failed" in done.stderr, done.stderr
    noted = json.loads((tmp_path / "last-step.json").read_text())
    assert (noted["step"], noted["code"]) == (step, code)


def _driver_units() -> dict[str, str]:
    """The drop-ins of the driver's units, as the role writes them."""
    (task,) = [t for t in yaml.safe_load(TASKS.read_text()) if t["name"] == "Tell the validator why the driver did not come up"]
    copy = task["ansible.builtin.copy"]
    assert copy["dest"] == "/etc/systemd/system/{{ item.unit }}.service.d/40-start-failure.conf"
    return {item["unit"]: copy["content"].replace("{{ item.step }}", item["step"]) for item in task["loop"]}


def test_the_drivers_units_tell_with_a_step_of_their_own():
    units = _driver_units()
    assert set(units) == {"nvidia-persistenced-config", "nvidia-persistenced"}
    for unit, step in (("nvidia-persistenced-config", "gpu.bound"), ("nvidia-persistenced", "gpu.persistence")):
        (command,) = re.findall(r"^ExecStopPost=(.*)$", units[unit], re.M)
        assert command.startswith("-/bin/sh -c '") and f" -m chutes_agent.gpu_start_failure {step} ;;" in command
        assert step in START_FAILURES
        # The report ends by itself, then by "timeout", and only then by the unit.
        (limit,) = re.findall(r"--kill-after=1 (\d+) ", command)
        (stop,) = re.findall(r"^TimeoutStopSec=(\d+)$", units[unit], re.M)
        assert gpu_start_failure.DRIVER_SECONDS + gpu_start_failure.SEND_SECONDS < int(limit) < int(stop)
        script = command.split("'")[1].replace("$$", "$").replace("exec /usr/bin/timeout", "echo exec")
        for result, runs in {"exit-code": True, "timeout": True, "success": False, "signal": False}.items():
            done = subprocess.run(["/bin/sh", "-c", script], env={"SERVICE_RESULT": result}, capture_output=True, text=True)
            assert ("exec" in done.stdout) is runs, (unit, result)


@pytest.fixture
def bus(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_start_failure, "PCI", tmp_path / "pci")

    def device(slot, kind, vendor="0x10de"):
        path = tmp_path / "pci/devices" / slot
        path.mkdir(parents=True)
        (path / "vendor").write_text(vendor + "\n")
        (path / "class").write_text(kind + "\n")

    return device


@pytest.mark.parametrize(
    "unit_step, gpus, loaded, step, code",
    [
        ("gpu.bound", 1, True, "gpu.bound", "gpu_missing"),
        ("gpu.bound", 1, False, "gpu.driver", "gpu_driver_failed"),
        ("gpu.bound", 0, False, "gpu.devices", "gpu_missing"),
        ("gpu.persistence", 1, True, "gpu.persistence", "gpu_driver_failed"),
    ],
)
def test_a_driver_that_did_not_come_up_is_told(guest, bus, tmp_path, unit_step, gpus, loaded, step, code):
    validator = Validator(tmp_path / "validator", 204)
    guest(validator.url, validator.identity)
    bus("0000:00:01.0", "0x060400", "0x8086")
    bus("0000:00:02.0", "0x068000")  # an NVSwitch is no GPU
    for index in range(gpus):
        bus(f"0000:81:0{index}.0", "0x030200")
    if loaded:
        (tmp_path / "pci/drivers/nvidia").mkdir(parents=True)
    assert gpu_start_failure.main([unit_step]) == 0
    ((_path, body, _certificate, _headers),) = validator.requests
    assert body == {"launch_reservation": TOKEN, "server_id": "gpu-server-1", "code": code}
    assert json.loads((tmp_path / "last-step.json").read_text())["step"] == step


@pytest.mark.parametrize("last", ["verified-claims.json", "runtime.env"])
def test_the_drivers_report_waits_for_the_launch_check(guest, tmp_path, monkeypatch, last):
    """The unit can fail before the launch is verified and before its settings are there."""
    validator = Validator(tmp_path / "validator", 204)
    guest(validator.url, validator.identity)
    monkeypatch.setattr(gpu_start_failure, "DRIVER_SECONDS", 20)
    names = sorted(("verified-claims.json", "runtime.env"), key=last.__ne__)  # popitem() takes the last one first
    held = {name: (tmp_path / name).read_text() for name in names}
    for name in held:
        (tmp_path / name).unlink()

    def later(seconds):
        assert validator.requests == []
        name, text = held.popitem()
        (tmp_path / name).write_text(text)

    monkeypatch.setattr(gpu_start_failure, "time", SimpleNamespace(monotonic=time.monotonic, sleep=later))
    assert gpu_start_failure.main(["gpu.persistence"]) == 0
    assert held == {} and len(validator.requests) == 1


def test_the_step_comes_from_the_units_command_line():
    """With a step it waits for the launch; without one it reads what the check noted."""
    # subprocess sleeps for a few milliseconds too, while it waits for a program's end.
    run = "import runpy, sys, time\nreal = time.sleep\ndef sleep(seconds): sys.exit('waits') if seconds >= 0.5 else real(seconds)\ntime.sleep = sleep\nrunpy.run_module('chutes_agent.gpu_start_failure', run_name='__main__', alter_sys=True)"
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, sys.path))}
    for arguments, said in ((["gpu.bound"], "waits"), ([], "FileNotFoundError")):
        done = subprocess.run([sys.executable, "-c", run, *arguments], env=environment, capture_output=True, text=True, timeout=30)
        assert said in done.stderr, arguments


def test_a_launch_that_is_never_verified_ends_the_wait(guest, tmp_path, monkeypatch, capsys):
    guest("https://127.0.0.1:9")
    (tmp_path / "verified-claims.json").unlink()
    monkeypatch.setattr(gpu_start_failure, "DRIVER_SECONDS", 1)
    begun = time.monotonic()
    assert gpu_start_failure.main(["gpu.bound"]) == 0
    assert time.monotonic() - begun < 4
    assert "TimeoutError: the launch was not verified" in capsys.readouterr().err
    assert not (tmp_path / "last-step.json").exists()


def test_after_the_check_began_the_drivers_units_are_silent(guest, tmp_path, capsys):
    """nvidia-persistenced runs as long as the VM; when it ends later that is no failed start."""
    validator = Validator(tmp_path / "validator", 204)
    guest(validator.url, validator.identity)
    gpu_start_failure.note("gpu.ready")
    noted = (tmp_path / "last-step.json").read_text()
    assert gpu_start_failure.main(["gpu.persistence"]) == 0
    assert validator.requests == [] and "the GPU check had begun" in capsys.readouterr().out
    assert (tmp_path / "last-step.json").read_text() == noted
