"""Owner GPU boot, evidence and exact application device admission."""

from __future__ import annotations

import json
import os
import re
import stat
from pathlib import Path

from chutes_agent.gpu_workload_claims import OWNER_WORKLOAD_CLAIMS_SCHEMA


def is_gpu_owner(claims):
    return claims.get("schema") == OWNER_WORKLOAD_CLAIMS_SCHEMA


def placement_id(claims):
    return claims["lease_id"] if is_gpu_owner(claims) else claims["reservation_id"]


def tee_type(claims):
    return "tdx" if is_gpu_owner(claims) else claims["tee_type"]


def placement_binding(claims, spki):
    if not is_gpu_owner(claims):
        return {
            "schema": "chutes.vm-placement.v1",
            "server_id": claims["server_id"],
            "config_id": claims["reservation_id"],
            "vm_id": claims["vm_workload_id"],
            "launch_generation": claims["vm_launch_generation"],
            "reservation_id": claims["reservation_id"],
            "cert_spki_sha256": spki,
        }
    return {
        "schema": "chutes.vm-placement.v2",
        "compute_type": "gpu",
        "server_id": claims["server_id"],
        "vm_id": claims["vm_workload_id"],
        "artifact_id": claims["vm_artifact_id"],
        "launch_generation": claims["vm_launch_generation"],
        "mount_declarations_sha256": claims["mount_declarations_sha256"],
        "lease_id": claims["lease_id"],
        "lease_generation": claims["lease_generation"],
        "host_boot_generation": claims["host_boot_generation"],
        "process_incarnation": claims["process_incarnation"],
        "cert_spki_sha256": spki,
    }


def kernel_lock(measured):
    """The lock words this image's command line must have: all of them in an image built with
    ``chutes_owner_kernel_lockdown`` (the measured ``kernel_lock``), none in any other."""
    from chutes_agent.gpu_boot_gate import KERNEL_LOCK_TOKENS

    locked = measured.get("kernel_lock", False)
    if type(locked) is not bool:
        raise ValueError("the measured kernel_lock must be a boolean")
    return KERNEL_LOCK_TOKENS if locked else ()


def consume_gpu_config(directory, measured):
    from chutes_agent.gpu_boot_gate import verify_boot, write_verified_state
    from chutes_vm_guest.boot import read_regular

    if measured.get("gpu_enabled") is not True:
        raise ValueError("GPU owner claims require the measured GPU integration")
    lock = kernel_lock(measured)
    mode, envelope, environment = verify_boot(
        command_line=read_regular("/proc/cmdline", 8192).decode("ascii"),
        config_dir=Path(directory),
        public_key_path=Path("/etc/chutes-gpu/validator-launch.pub"),
        source_manifest_path=Path("/etc/chutes-gpu/artifact-source.json"),
        kernel_lock=lock,
    )
    claims = envelope["claims"]
    if not is_gpu_owner(claims):
        raise ValueError("owner GPU integration requires exact owner V2 claims")
    minimum_epoch = measured.get("minimum_key_epoch", 1)
    if (
        type(minimum_epoch) is not int
        or minimum_epoch < 1
        or envelope["launch_public_key_epoch"] < minimum_epoch
    ):
        raise ValueError("owner GPU launch key epoch is below measured policy")
    from chutes_agent.gpu_boot_gate import measured_kernel_mode

    # The root hash is read under the same measured rules verify_boot applied (the
    # device TEE's firmware-token rule, the artifact source's console declaration).
    _, roothash = measured_kernel_mode(
        read_regular("/proc/cmdline", 8192).decode("ascii"),
        source_manifest_path=Path("/etc/chutes-gpu/artifact-source.json"),
        device_root=Path("/"),
        kernel_lock=lock,
    )
    if claims["verity_root_hash"] != roothash:
        raise ValueError("owner GPU verity identity differs from signed claims")
    write_verified_state(Path("/run/chutes-gpu"), mode, envelope, environment)
    return claims, envelope, environment


_DEVICE_PATH = re.compile(
    r"/dev/(?:nvidia(?:[0-9]+|ctl|-modeset|-uvm|-uvm-tools)|nvidia-caps/nvidia-cap[0-9]+|dri/(?:card|renderD)[0-9]+)"
)


def device_dropin(document, gpu_uuids, *, stat_node=os.lstat, application_gids=(1000,)):
    """Translate only verified CDI character nodes, never CDI hooks or mounts."""
    from chutes_agent.gpu_devices import assigned_cdi_document

    assigned, _ = assigned_cdi_document(document, gpu_uuids)
    edits = [assigned.get("containerEdits", {})] + [
        d.get("containerEdits", {}) for d in assigned["devices"]
    ]
    paths = set()
    for edit in edits:
        for node in edit.get("deviceNodes", []):
            path = node.get("path")
            if (
                not isinstance(path, str)
                or not _DEVICE_PATH.fullmatch(path)
                or node.get("hostPath", path) != path
            ):
                raise ValueError("owner GPU CDI node is not an exact NVIDIA device")
            metadata = stat_node(path)
            if not stat.S_ISCHR(metadata.st_mode):
                raise ValueError("owner GPU CDI node is not a character device")
            # Use the measured account's groups, never CDI additionalGids: UID 1000 gets only
            # video/render.
            shift = (
                6
                if metadata.st_uid == 1000
                else 3 if metadata.st_gid in application_gids else 0
            )
            if (metadata.st_mode >> shift) & 0o6 != 0o6:
                raise ValueError(
                    f"owner GPU node is not readable and writable by the application user: {path}"
                )
            permissions = node.get("permissions", "rw")
            if (
                node.get("type", "c") != "c"
                or not isinstance(permissions, str)
                or not permissions
                or any(c not in "rwm" for c in permissions)
            ):
                raise ValueError("owner GPU CDI permissions are invalid")
            paths.add(path)
    if not paths or "/dev/nvidiactl" not in paths:
        raise ValueError("owner GPU CDI device closure is incomplete")
    lines = ["[Service]", "PrivateDevices=yes", "DevicePolicy=closed", "DeviceAllow="]
    for path in sorted(paths):
        lines.extend((f"BindPaths={path}", f"DeviceAllow={path} rw"))
    return "\n".join(lines) + "\n"


def prepare_devices(claims):
    from chutes_agent.gpu_devices import DEFAULT_CDI_OUTPUT, main
    from chutes_vm_guest.boot import read_regular, startup_status

    if not is_gpu_owner(claims) or main([], report_stage=startup_status) != 0:
        raise RuntimeError("owner GPU device/evidence gate failed")
    startup_status("gpu.access")
    document = json.loads(read_regular(DEFAULT_CDI_OUTPUT, 1024 * 1024))
    startup_status("gpu.access.nodes")
    dropin = device_dropin(
        document,
        claims["gpu_uuids"],
        application_gids=os.getgrouplist("chutes-vm-app", 1000),
    )
    startup_status("gpu.access.units")
    for unit in ("chutes-vm-app.service", "chutes-vm-ssh.service"):
        path = Path("/run/systemd/system") / (unit + ".d") / "50-gpu-devices.conf"
        path.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
        with os.fdopen(fd, "w") as handle:
            handle.write(dropin)
            handle.flush()
            os.fsync(handle.fileno())
    startup_status("gpu.access.ready")
