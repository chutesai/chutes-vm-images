"""Why a GPU guest ends before it registers, told to the Chutes validator.

The steps of the GPU check and the validator's code for each are the same in the containers' guest and
in stage 0 of an owner's VM, which reports in its own way (``backend_bm.report_start_failure``).

In the containers' guest ``chutes-gpu-device-cdi.service`` runs this module after a check that failed
or took too long, and then forces the VM off. The unit bounds the run, and nothing here can keep the VM
on: one request, whose answer is not used. A check that was stopped from outside, as when the host
switches the VM off, says nothing about a GPU, and nothing is sent. The launch's own token is the
credential, as in the registration that now never comes, and the certificate is made for this one
request.

Without the driver the check never starts. The two units that bring it up therefore run this module too,
with the step they stand for (``gpu.bound``, ``gpu.persistence``). They can fail before the launch is
verified and the network is up, so that report waits for both, within a limit of its own.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

START_FAILURE_PATH = "/servers/gpu/registration/attempts/start-failure"
REGISTRATION_FAILED = "gpu_registration_failed"
ECC_OFF = "gpu_ecc_off"
ECC_UNREADABLE = "gpu_ecc_unreadable"
DRIVER_FAILED = "gpu_driver_failed"
LINKS_DOWN = "gpu_links_down"
EVIDENCE_FAILED = "gpu_evidence_failed"
# The step that failed, as the check names it, and the code the validator gets.
START_FAILURES = {
    "gpu.launch": REGISTRATION_FAILED,  # the verified launch can't be read: nothing was asked of a GPU
    "gpu.devices": "gpu_missing",
    "gpu.driver": DRIVER_FAILED,
    "gpu.bound": "gpu_missing",
    "gpu.persistence": DRIVER_FAILED,
    "gpu.links": LINKS_DOWN,
    "gpu.inventory": "gpu_missing",
    "gpu.fabric": LINKS_DOWN,
    "gpu.identity": "gpu_missing",
    "gpu.ecc": ECC_UNREADABLE,  # only a mode that was read says ECC_OFF
    "gpu.nvswitch": LINKS_DOWN,
    "gpu.cc_state": "gpu_mode_wrong",
    "gpu.evidence": EVIDENCE_FAILED,
    "gpu.evidence_binding": EVIDENCE_FAILED,
    "gpu.cdi": DRIVER_FAILED,
}
CODES = frozenset(START_FAILURES.values()) | {ECC_OFF}

LAST_STEP = Path("/run/chutes-gpu/last-step.json")
VERIFIED = Path("/run/chutes-gpu/verified-claims.json")
# The launch's token comes over the host's config disk; the image's own settings win over that file.
SETTINGS = (Path("/etc/chutes-agent/runtime.env"), Path("/etc/chutes-agent/agent.env"))
# One request; while no connection comes about at all, another try within the same time.
SEND_SECONDS = 10
# The same for a unit of the driver, from its failure on: the launch check and the network come meanwhile.
DRIVER_SECONDS = 75
PCI = Path("/sys/bus/pci")


def failure_code(step: str, problem: BaseException | None = None) -> str:
    """What the validator hears of a step that failed."""
    from chutes_agent.gpu_devices import GpuDriverVersionError, GpuEccOffError, GpuFabricError

    if isinstance(problem, GpuEccOffError):
        return ECC_OFF
    if isinstance(problem, GpuDriverVersionError):
        return DRIVER_FAILED
    if isinstance(problem, GpuFabricError):
        return LINKS_DOWN
    return START_FAILURES.get(step, EVIDENCE_FAILED)


def note(step: str, problem: BaseException | None = None, *, path: Path | None = None) -> None:
    """The step the check has reached, and once it failed its code. The check never fails on this."""
    path = LAST_STEP if path is None else path
    document = {
        "code": failure_code(step, problem),
        "gpu_uuids": list(getattr(problem, "gpu_uuids", ())),
        "step": step,
    }
    try:
        descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
        with os.fdopen(descriptor, "w", encoding="ascii") as handle:
            json.dump(document, handle)
        os.replace(temporary, path)
    except OSError as exc:
        print(f"GPU check: its step can't be noted: {exc}", file=sys.stderr)


def _settings() -> dict[str, str]:
    values: dict[str, str] = {}
    for path in SETTINGS:
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                key, separator, value = line.partition("=")
                if separator and not line.startswith("#"):
                    values[key] = value
    return values


def _identity(directory: Path) -> tuple[str, str]:
    """A certificate for this one request: the route wants one, and none exists before the check."""
    from datetime import datetime, timedelta, timezone

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "attestation-service")])
    now = datetime.now(timezone.utc)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(hours=1))
        .sign(key, hashes.SHA256())
    )
    private = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    paths = (directory / "identity.crt", directory / "identity.key")
    for path, content in zip(
        paths, (certificate.public_bytes(serialization.Encoding.PEM), private)
    ):
        with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as out:
            out.write(content)
    return str(paths[0]), str(paths[1])


def _driver_step(step: str) -> str:
    """The step a unit of the driver failed at: no GPU at all, no driver, or as the unit says."""

    def read(path: Path) -> str:
        return path.read_text(encoding="ascii").strip() if path.is_file() else ""

    # A display controller of NVIDIA's; an NVSwitch is a bridge.
    if not any(
        read(device / "vendor") == "0x10de" and read(device / "class").startswith("0x03")
        for device in (PCI / "devices").glob("*")
    ):
        return "gpu.devices"
    return step if (PCI / "drivers/nvidia").is_dir() else "gpu.driver"


def _await_launch(end: float) -> None:
    """Until the launch is verified and its settings are written."""
    while not (VERIFIED.is_file() and "CHUTES_LAUNCH_RESERVATION" in _settings()):
        if time.monotonic() >= end or _switching_off():
            raise TimeoutError("the launch was not verified")
        time.sleep(1)


def report(end: float) -> int:
    """One request to the validator. Returns the HTTP status; every problem raises.

    ``end``: until then another try, while no connection comes about at all."""
    from types import SimpleNamespace
    from urllib.parse import quote

    import httpx

    from chutes_agent.config import AgentConfig
    from chutes_agent.gpu_devices import parse_verified_launch_state
    from chutes_agent.registration import _build_verify

    failed = json.loads(LAST_STEP.read_text(encoding="ascii"))
    claims, _ = parse_verified_launch_state(json.loads(VERIFIED.read_text(encoding="ascii")))
    settings = _settings()
    body = {
        "launch_reservation": settings["CHUTES_LAUNCH_RESERVATION"],
        "server_id": claims["server_id"],
        "code": failed["code"],
    }
    # Only where it tells one GPU of several from the others: a validator that doesn't know the field
    # refuses the message, and without it the code stands for every GPU of the launch.
    named = [uuid for uuid in claims["gpu_uuids"] if uuid in failed["gpu_uuids"]]
    if 0 < len(named) < len(claims["gpu_uuids"]):
        body["gpu_uuids"] = named
    with tempfile.TemporaryDirectory(prefix=".report-", dir=LAST_STEP.parent) as directory:
        certificate, key = _identity(Path(directory))
        headers = {}
        if settings.get("CHUTES_SEND_CLIENT_CERT_HEADER", "").lower() == "true":
            headers["X-Client-Cert"] = quote(Path(certificate).read_text())
        trust = SimpleNamespace(
            ca_path=settings.get("CHUTES_API_CA"), cert_path=certificate, key_path=key
        )
        with httpx.Client(
            base_url=AgentConfig.model_construct().resolved_managed_control_url(),
            verify=_build_verify(trust),
            timeout=SEND_SECONDS,
            follow_redirects=False,
        ) as client:
            while True:
                try:
                    return client.post(START_FAILURE_PATH, json=body, headers=headers).status_code
                except httpx.ConnectError:
                    if time.monotonic() >= end:
                        raise
                    time.sleep(1)


def _switching_off() -> bool:
    """Whether the whole VM is on its way down, so the check ended with it and not by itself."""
    try:
        state = subprocess.run(
            ["systemctl", "is-system-running"], capture_output=True, text=True, timeout=2
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return False
    return state == "stopping"


def main(driver: Sequence[str] = ()) -> int:
    """``driver``: the step a unit of the driver stands for; empty after the check itself."""
    if _switching_off():
        print("GPU check ended because the VM is switched off: nothing to tell", flush=True)
        return 0
    end = time.monotonic() + (DRIVER_SECONDS if driver else SEND_SECONDS)
    try:
        if driver:
            if LAST_STEP.is_file():  # the driver was up and the check began: from there on it tells
                print("the GPU check had begun: nothing to tell of the driver", flush=True)
                return 0
            _await_launch(end)
            note(_driver_step(driver[0]))
        step = json.loads(LAST_STEP.read_text(encoding="ascii"))["step"]
        print(f"GPU check ended at {step}; the validator answered {report(end)}", flush=True)
    except Exception as exc:  # noqa: BLE001 - the VM ends either way
        print(f"the validator did not hear why this VM ends: {type(exc).__name__}: {exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
