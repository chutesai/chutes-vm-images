"""Bare metal: boot gate, claims, registration, heartbeat,
``ready`` and ``seal``.

Shared with ``chutes_vm_guest`` (imported): the offline validator-envelope check
(``parse_exact_signed_vm_claims``), the bounded input reader, the network validators of the config
disk, the per-boot TLS identity (``generate_identity``), ``register_once`` with the launch
reservation, and the attested client of the Chutes validator (the identity as client
certificate). Different for an owner VM: guest integration ``2.0.0``; exactly the owner-OS
declaration (``role: os``, the owner's ``claim_key_set_sha256``) plus the forced 1 GiB scratch;
a GPU stage 0 boots on a GPU lease's claims (``gpu_launch``) and registers with its GPUs' evidence;
``ssh_enabled`` false; public egress; no custody policy ids; ``/vm/identity`` admitted by the claim
token instead of the provision JWT; the heartbeat carries ``stage0_refusal``; ``ready`` carries the
one ``os`` entry and ``seal`` seals guest authority for rescue. No app or SSH units, no sealed nft,
no WireGuard ``PeerState`` stamp.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import os
import ssl
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from chutes_agent.gpu_start_failure import START_FAILURE_PATH
from chutes_owner_vm_stage0 import events, gpu_launch, network

LOG = logging.getLogger("chutes-owner-vm-stage0")
INTEGRATION_VERSION = "2.0.0"
SECRETS = Path("/run/chutes-vm")
VERIFIED = SECRETS / "verified.json"
CONFIG_DISK = Path("/dev/disk/by-label/tdx-config")
HEARTBEAT_SECONDS = 30
RETRY_SECONDS = 5
REPORT_SECONDS = 60
# The largest OS volume of a CPU VM, a VM with one GPU, and a VM with a whole board.
OS_VOLUME_MAX_GB = 512
OS_VOLUME_MAX_GB_GPU = 1024
OS_VOLUME_MAX_GB_GPU_BOARD = 4096
OS_DECLARATION_KEYS = frozenset(
    {
        "name",
        "kind",
        "mount_point",
        "size_gb",
        "required",
        "key_custody",
        "volume_id",
        "mode",
        "role",
        "claim_key_set_sha256",
    }
)


def unanswered(status: int) -> bool:
    """Whether to ask again: the Chutes validator restarts, has a fault or asks for time."""
    return status == 429 or 500 <= status < 600


def os_volume_max_gb(claims: dict) -> int:
    gpus = len(claims.get("gpu_uuids") or [])
    if gpus == 0:
        return OS_VOLUME_MAX_GB
    return OS_VOLUME_MAX_GB_GPU if gpus == 1 else OS_VOLUME_MAX_GB_GPU_BOARD


def owner_declaration(mounts, *, max_gb: int = OS_VOLUME_MAX_GB) -> dict:
    """Exactly one declaration, the owner OS volume."""
    from chutes_owner_vm_stage0 import protocol

    if not isinstance(mounts, list) or len(mounts) != 1:
        raise ValueError("an owner VM declares exactly the owner OS volume")
    decl = mounts[0]
    if not isinstance(decl, dict) or set(decl) != OS_DECLARATION_KEYS:
        raise ValueError("the owner OS declaration does not carry exactly its keys")
    if (
        decl["name"] != "os"
        or decl["kind"] != "persistent"
        or decl["mount_point"] != "/"
        or decl["required"] is not True
        or decl["key_custody"] != "owner"
        or decl["mode"] != "rw"
        or decl["role"] != "os"
        or type(decl["size_gb"]) is not int
        or not 20 <= decl["size_gb"] <= max_gb
        or not protocol.canonical_uuid(decl["volume_id"])
        or not protocol.is_hex64(decl["claim_key_set_sha256"])
    ):
        raise ValueError("the owner OS declaration is not the owner-VM shape")
    return decl


def consume_config(directory: Path, settings: dict):
    """The verified owner-VM launch (claims, envelope, declaration, reservation, endpoints) and the
    boot's static netplan. Every failure raises before networking."""
    from chutes_vm_guest.boot import read_regular
    from chutes_vm_guest.claims import canonical, parse_exact_signed_vm_claims
    from chutes_vm_guest.gpu import placement_id, tee_type
    from chutes_guest_common.config_volume import _gateway, _interface_address

    root = Path(directory)
    gpu_environment = None
    if gpu_launch.in_image():
        claims, envelope, gpu_environment = gpu_launch.verified_launch(root, settings)
        scratch_gb = claims["scratch_gb"]
    else:
        envelope = json.loads(
            base64.b64decode(
                read_regular(root / "chutes-byovm-signed-claims-b64").strip(),
                validate=True,
            )
        )
        keyid = envelope.get("key_id", "")
        if len(keyid) != 64 or any(c not in "0123456789abcdef" for c in keyid):
            raise ValueError("invalid launch key id")
        claims = parse_exact_signed_vm_claims(
            envelope,
            read_regular(
                Path(settings["launch_key_directory"]) / (keyid + ".pub"), 16384
            ),
            minimum_key_epoch=settings["minimum_key_epoch"],
        )
        scratch_gb = claims["requested_scratch_gb"]
    mounts = json.loads(
        base64.b64decode(
            read_regular(root / "chutes-byovm-mounts-b64").strip(), validate=True
        )
    )
    if (
        hashlib.sha256(canonical(mounts)).hexdigest()
        != claims["mount_declarations_sha256"]
    ):
        raise ValueError("mount declarations differ from signed claims")
    declaration = owner_declaration(mounts, max_gb=os_volume_max_gb(claims))
    if claims["guest_integration_version"] != INTEGRATION_VERSION:
        raise ValueError("unsupported guest integration")
    if (
        claims["ssh_enabled"] is not False
        or claims["allow_external_egress"] is not True
    ):
        raise ValueError("an owner VM has no platform SSH and public egress")
    if scratch_gb != 1 or claims["allowed_custody_policy_ids"] != []:
        raise ValueError("an owner VM has the 1 GiB scratch and no custody policy")
    if tee_type(claims) != settings["tee_type"]:
        raise ValueError("the claims name another TEE")
    token = read_regular(root / "chutes-launch-reservation", 1024).decode().strip()
    if not token.startswith(placement_id(claims) + "."):
        raise ValueError("reservation token differs from claim")
    endpoints = json.loads(read_regular(root / "chutes-tee-endpoints", 4096))
    if not isinstance(endpoints, dict) or any(
        type(endpoints.get(k)) is not int or not 1 <= endpoints[k] <= 65535
        for k in ("attest_port", "provision_port", "wg_port")
    ):
        raise ValueError("invalid endpoint transport")
    import yaml  # type: ignore[import-untyped]

    document = yaml.safe_load(read_regular(root / "network-config.yaml", 16384))
    iface = document["network"]["ethernets"]["any-ethernet"]
    address_text = iface["addresses"][0]
    gateway_text = iface["routes"][0]["via"]
    if not isinstance(address_text, str) or not isinstance(gateway_text, str):
        raise ValueError("the interface address and its gateway must be IPv4 text")
    interface = _interface_address(address_text)
    gateway = _gateway(gateway_text, interface)
    netplan = network.static_netplan(
        str(interface), str(gateway), settings["dns_server"]
    )
    verified = {
        "claims": claims,
        "envelope": envelope,
        "mounts": mounts,
        "declaration": declaration,
        "launch_reservation": token,
        "endpoints": endpoints,
    }
    if gpu_environment is not None:
        verified["gpu_environment"] = gpu_environment
        verified["launch_age"] = gpu_launch.launch_age(claims)
    return verified, netplan


def run_boot_gate(settings: dict) -> None:
    """``owner-vm-boot-gate.service`` (before networking): mount the host-authored config disk
    read-only (ext4 only, never followed), verify it, keep the verified launch on the secret tmpfs and
    write the boot's netplan (0600) for this boot and the owner's. Any failure ends the unit, whose
    failure action resets the VM."""
    import subprocess  # nosec B404 - fixed argv

    from chutes_owner_vm_stage0 import protocol

    SECRETS.mkdir(mode=0o700, exist_ok=True)
    transport = SECRETS / "config-volume"
    transport.mkdir(mode=0o700, exist_ok=True)
    subprocess.run(  # nosec B603 B607 - fixed argv, stage 0's own PATH
        [
            "mount",
            "-o",
            "ro,nosuid,nodev,noexec,nosymfollow",
            "-t",
            "ext4",
            str(CONFIG_DISK),
            str(transport),
        ],
        check=True,
        capture_output=True,
    )
    try:
        verified, netplan = consume_config(transport, settings)
    finally:
        subprocess.run(  # nosec B603 B607 - fixed argv
            ["umount", str(transport)], check=True, capture_output=True
        )
    fd = os.open(
        VERIFIED,
        os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW | os.O_CLOEXEC,
        0o600,
    )
    try:
        os.fchmod(fd, 0o600)
        os.write(fd, protocol.canonical(verified))
    finally:
        os.close(fd)
    network.write_netplan(netplan)
    subprocess.run(  # nosec B603 B607 - fixed argv
        ["netplan", "generate"], check=True, capture_output=True, timeout=15
    )


class BareMetalBackend:
    """One bare-metal launch: the verified claims and the attested Chutes validator client."""

    name = "bare-metal"

    def __init__(self, settings: dict, verified: dict, *, secrets: Path = SECRETS):
        self.settings = settings
        self.verified = verified
        self.claims = verified["claims"]
        self.declaration = verified["declaration"]
        self.secrets = Path(secrets)
        self.config: Any = None
        self.registration: Optional[dict] = None
        self.started = time.monotonic()
        self.sealed = False

    @property
    def audience(self) -> str:
        return self.claims["server_id"]

    @property
    def vm_id(self) -> str:
        return self.claims["vm_workload_id"]

    @property
    def claim_key_set_sha256(self) -> str:
        return self.declaration["claim_key_set_sha256"]

    @property
    def launch_generation(self) -> int:
        return self.claims["vm_launch_generation"]

    @property
    def tee_type(self) -> str:
        from chutes_vm_guest.gpu import tee_type

        return tee_type(self.claims)

    @property
    def gpu(self) -> bool:
        return "gpu_environment" in self.verified

    @property
    def identity_name(self) -> str:
        return self.claims["server_id"]

    def expected_host_data(self) -> Optional[bytes]:
        if self.tee_type != "sev-snp":
            return None
        return events.snp_host_data(
            self.claim_key_set_sha256, self.vm_id, self.launch_generation
        )

    async def resolve_volume(self, stack):
        from chutes_vm_guest.block_devices import open_volume_devices
        from chutes_guest_common.vm_volumes import vm_volume_serial

        volume_id = self.declaration["volume_id"]
        descriptors = stack.enter_context(
            open_volume_devices({volume_id: vm_volume_serial(volume_id)})
        )
        return descriptors[volume_id]

    def netplan(self) -> None:
        """The boot gate already wrote the boot's netplan (it is the owner's too)."""

    async def register(self, spki: str) -> None:
        from chutes_agent.config import AgentConfig
        from chutes_agent.registration import register_once

        c = self.claims
        if (
            not self.settings["managed_control_url"].startswith("https://")
            or not self.settings["api_ca_path"]
        ):
            raise RuntimeError("VM managed control requires measured pinned TLS")
        configuration: dict[str, Any] = dict(
            CHUTES_API_URL=self.settings["managed_control_url"],
            CHUTES_MANAGED_CONTROL_URL=self.settings["managed_control_url"],
            CHUTES_API_CA=self.settings["api_ca_path"],
            TLS_CERT_PATH=str(self.secrets / "identity.crt"),
            TLS_KEY_PATH=str(self.secrets / "identity.key"),
            CHUTES_LAUNCH_RESERVATION=self.verified["launch_reservation"],
            CHUTES_RESERVATION_SHA256=self.verified["envelope"]["claims_sha256"],
            CHUTES_LAUNCH_NONCE=c["launch_nonce"],
            CHUTES_RELEASE_TARGET_SHA256=c["release_target_sha256"],
            CHUTES_RUNNING_IMAGE_SHA256=c["image_sha256"],
            CHUTES_RUNNING_IMAGE_VERSION=c["image_version"],
            CHUTES_TEE_ENDPOINTS=json.dumps(self.verified["endpoints"]),
            CHUTES_SEND_CLIENT_CERT_HEADER=False,
        )
        if self.gpu:
            # The lease's own settings, then what the boot gate leaves to this process.
            configuration.update(self.verified["gpu_environment"])
            configuration["CHUTES_GPU_RESERVATION_CLAIMS_B64"] = base64.b64encode(
                json.dumps(c, sort_keys=True, separators=(",", ":")).encode("ascii")
            ).decode("ascii")
            configuration["CHUTES_GPU_REGISTRATION_ATTEMPT_STATE"] = str(
                self.secrets / "registration-attempt.json"
            )
        else:
            configuration.update(
                CHUTES_BOOT_GENERATION=c["boot_generation"],
                CHUTES_LAUNCH_PROFILE_ID=c["profile_id"],
                CHUTES_RESERVATION_ID=c["reservation_id"],
            )
        self.config = AgentConfig(**configuration)
        self.registration = await self._register_until_expiry(register_once)

    async def _register_until_expiry(self, register_once) -> dict:
        """One registration. With GPUs a request that got no answer is sent again while the launch is
        valid: the client kept its state, so it goes on with the same attempt. Every other answer is final.
        """
        import httpx

        problem: Exception
        delay = RETRY_SECONDS
        while True:
            try:
                return await register_once(self.config, None, self.claims["server_id"])
            except httpx.HTTPStatusError as exc:
                if not self.gpu or not unanswered(exc.response.status_code):
                    raise
                problem = exc
            except httpx.TransportError as exc:
                if not self.gpu:
                    raise
                problem = exc
            if datetime.now(timezone.utc) >= datetime.fromisoformat(
                self.claims["expires_at"]
            ):
                raise problem
            LOG.warning("registration not answered: %s", type(problem).__name__)
            await asyncio.sleep(delay)
            delay = min(2 * delay, 30)

    async def report_start_failure(self, code: str) -> None:
        """Why this VM ends before it is registered, to the Chutes validator, for its operator and its
        owner. The launch's own token is the credential. Without an answer the VM ends all the same."""
        import httpx

        body = {
            "launch_reservation": self.verified["launch_reservation"],
            "server_id": self.claims["server_id"],
            "code": code,
        }
        try:
            async with asyncio.timeout(REPORT_SECONDS):
                while True:
                    try:
                        status, _content = await self._post(START_FAILURE_PATH, body)
                        if not unanswered(status):
                            return
                    except (httpx.TransportError, OSError):
                        pass
                    await asyncio.sleep(RETRY_SECONDS)
        except TimeoutError:
            LOG.warning("the validator did not hear why this VM ends")

    async def _post(self, path: str, body: dict) -> tuple:
        import httpx

        context = ssl.create_default_context(cafile=self.settings["api_ca_path"])
        context.load_cert_chain(
            str(self.secrets / "identity.crt"), str(self.secrets / "identity.key")
        )
        async with httpx.AsyncClient(
            base_url=self.settings["managed_control_url"],
            verify=context,
            timeout=30,
            follow_redirects=False,
        ) as client:
            response = await client.post(path, json=body)
            return response.status_code, response.content

    async def api(self, path: str, body: dict) -> dict:
        """POST over the attested client certificate. The Chutes validator's final refusal (only
        ready and seal answer it) raises ``protocol.LaunchRefused``; every other failure raises a
        retryable error.
        """
        from chutes_owner_vm_stage0 import protocol

        status, content = await self._post(path, body)
        code = protocol.final_refusal(status, content)
        if code is not None:
            raise protocol.LaunchRefused(code)
        if not 200 <= status < 300:
            raise RuntimeError(f"{path} answered HTTP {status}")
        return json.loads(content)

    async def heartbeat(
        self, refusal: Optional[str], working: bool = False, disk: Optional[str] = None
    ) -> None:
        """Liveness until guest authority ends; the latest refusal of this boot (fixed code), and
        ``working`` while the owner's unlock runs: the validator then lets it take its time. With GPUs
        also ``disk``, by which the validator knows when a first format is done."""
        await self.api(
            f"/vm/guest/{self.vm_id}/heartbeat",
            {
                "launch_generation": self.launch_generation,
                "uptime_s": max(0, int(time.monotonic() - self.started)),
                "mounts_ok": False,
                "app_unit_state": "activating" if working else "inactive",
                "stage0_refusal": refusal,
                **({"disk": disk} if self.gpu and disk else {}),
            },
        )

    async def heartbeat_loop(
        self, refusal_of, working_of=lambda: False, disk_of=lambda: None
    ) -> None:
        while not self.sealed:
            try:
                await self.heartbeat(refusal_of(), working_of(), disk_of())
            except (
                Exception
            ) as exc:  # noqa: BLE001 - liveness only; never stops stage 0
                LOG.warning("heartbeat failed: %s", type(exc).__name__)
            await asyncio.sleep(HEARTBEAT_SECONDS)

    async def ready(self, mount_entry: dict) -> None:
        """After the owner's commit: seal guest authority with the volume's next generation (G+1)."""
        reply = await self.api(
            f"/vm/guest/{self.vm_id}/ready",
            {
                "launch_generation": self.launch_generation,
                "mounts": [mount_entry],
                "guest_integration_version": INTEGRATION_VERSION,
            },
        )
        if reply.get("desired_state") != "running":
            raise RuntimeError("the VM launch was withdrawn")
        self.sealed = True

    async def seal(self) -> None:
        """After the owner's rescue-commit: seal guest authority before the rescue shell (pins
        nothing)."""
        await self.api(
            f"/vm/guest/{self.vm_id}/seal",
            {"launch_generation": self.launch_generation},
        )
        self.sealed = True

    def identity_document(self) -> dict:
        """``/vm/identity`` (claim token in os_mode): the signed launch claims."""
        c = self.claims
        lease = (
            {"compute_type": "gpu", "gpu_workload_lease_id": c["lease_id"]}
            if self.gpu
            else {}
        )
        return {
            "schema": "chutes.vm-owner-intent.v1",
            **lease,
            "vm_id": c["vm_workload_id"],
            "artifact_id": c["vm_artifact_id"],
            "owner_user_id": c["workload_owner_user_id"],
            "launch_generation": c["vm_launch_generation"],
            "mount_declarations_sha256": c["mount_declarations_sha256"],
            "allowed_custody_policy_ids": c["allowed_custody_policy_ids"],
            "mount_declarations": self.verified["mounts"],
            "signed_claims": self.verified["envelope"],
        }

    async def start(self, spki: str, *, quote=None) -> Optional[str]:
        """Before the listeners: on SEV-SNP the report's HOST_DATA must be the value recomputed from
        the verified claims (else every claim is refused ``host_data_mismatch``); then register.
        """
        refusal = None
        expected = self.expected_host_data()
        if expected is not None:
            report = await quote()
            if bytes(report[0xC0:0xE0]) != expected:
                refusal = "host_data_mismatch"
        if not self.gpu:
            await self.register(spki)
            return refusal
        failure = gpu_launch.start_failure(self.secrets)
        if failure is None:
            try:
                await self.register(spki)
                return refusal
            except Exception as exc:  # noqa: BLE001 - told to the validator, then the VM resets
                LOG.error("registration failed: %s", type(exc).__name__)
                failure = gpu_launch.REGISTRATION_FAILED
        await self.report_start_failure(failure)
        raise RuntimeError(f"no start with these GPUs: {failure}")


def load_verified(path: Path = VERIFIED) -> dict:
    from chutes_vm_guest.boot import read_regular

    return json.loads(read_regular(str(path), 262144))
