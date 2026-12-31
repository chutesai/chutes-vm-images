"""CLI entry point for Intel TDX and AMD SEV-SNP VM launch (the host launcher).

Invoked via: python3 -m chutes.guest [args]

``--launch-role`` is ``chute`` (a CPU guest that runs chutes, or a CPU owner VM), ``storage``,
``metadata`` or ``gpu``. Every role but ``chute`` passes a role-scoped contract: the exact QEMU
binary, firmware and machine type with the QEMU and firmware sha256 digests. A managed SEV-SNP
storage launch (``--snp-profile``) may instead take them from the SEV-SNP launch contract. The
storage sibling is the storage guest beside the GPU guests on a GPU host.
"""

import argparse
import base64
import binascii
import hashlib
import os
import platform
import re
import secrets
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path

from chutes.guest.detection import (
    detect_gpu_numa_nodes,
    detect_host_mem_gb,
    require_qemu_sandbox_support,
    verify_host_qemu_supported,
)
from chutes.guest.gpu.allocation import load_assignment, load_lease_subset_assignment
from chutes.guest.gpu.profiles import (  # noqa: F401 — available for introspection
    GPU_PROFILES,
    platform_host_profile,
)
from chutes.guest.gpu_launch import (
    GpuLaunchIdentity,
    GpuLaunchPaths,
    build_live_gpu_qemu_argv,
    build_live_platform_gpu_qemu_argv,
    platform_smp_topology,
)
from chutes.guest.gpu_tdx_profiles import PLATFORM_HOST_NUMA_NODES
from chutes.guest.isolation import (
    NO_NEW_PRIVILEGES,
    PRIVATE_RUN,
    asks_for_quotes,
    has_ended,
    read_pid,
    require_free_tap,
    require_unused_user,
    tap_is_plain,
    tap_of,
    unconfined_thread,
)
from chutes.guest.limits import (
    cgroup_properties,
    limit_calls,
    limit_locked_memory,
    limits_of,
    missing_limits,
    record_check,
    require_closed_host,
    require_device_policy,
    require_quote_folder,
)
from chutes.guest.machine import SNP_MACHINE_TYPE
from chutes.guest.passthrough import prepare_assigned_group
from chutes.guest.post_launch import apply_post_launch_tuning
from chutes.guest.qemu import (
    PcieRootPinning,
    _block_format,
    add_volumes,
    build_base_cmd,
    build_base_cmd_snp,
    build_network,
    host_numa_nodes,
    require_platform_numa_host,
    safe_vm_mem_gb,
    use_numa_topology,
)
from chutes.guest.tdx_profiles import load_tdx_launch_contract, parse_memory_mib

RUNTIME_DIR = "/run/chutes/tds"
# Single-VM paths (no --instance-id); per-instance guests use the root-only RUNTIME_DIR.
PIDFILE = "/tmp/tdx-td-pid.pid"  # nosec B108
LOGFILE = "/tmp/tdx-guest-td.log"  # nosec B108
PROCESS_NAME = "chutes-td"
# --systemd-scope: each guest's slice, the host agent's unit (the scope stops after it) and the
# data root QEMU must outlive.
TD_SCOPE_SLICE = "chutes-tds.slice"
TD_SCOPE_BEFORE = "chutes-l0-launch.service"
TD_SCOPE_MOUNTS_FOR = "/var/lib/chutes"
SCOPE_FAILURE_TAIL = 4000

DEFAULT_MEM = "100G"
DEFAULT_VCPUS = "32"

# Firmware is not user-configurable: it changes the launch measurement.
_DEFAULT_TDX_FIRMWARE = "OVMF.inteltdx.fd"
_SNP_FIRMWARE = "OVMF.amdsev.fd"

# CPU model of a contract-less SEV-SNP launch, fixed so sev-snp-measure --vcpu-type reproduces
# the VMSA digest. Managed launches take the contract's CPU.
DEFAULT_SNP_CPU_TYPE = "EPYC-v4"
_INSTANCE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_MEMORY_RE = re.compile(r"^([1-9][0-9]*)([GM])$")
SNP_HOST_DATA_BYTES = 32


def _canonical_snp_host_data(value: str) -> bool:
    """``sev-snp-guest,host-data=``: canonical base64 of exactly 32 bytes."""
    try:
        raw = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError):
        return False
    return (
        len(raw) == SNP_HOST_DATA_BYTES
        and base64.b64encode(raw).decode("ascii") == value
    )


def _cpu_qmp_sockets(args) -> tuple[str, ...]:
    """The owner-VM CPU launch's QMP sockets, control first (GPU launches: gpu_launch)."""
    if getattr(args, "pass_gpus", False):
        return ()
    return tuple(
        path
        for path in (
            getattr(args, "qmp_socket", None),
            getattr(args, "qmp_events_socket", None),
        )
        if path
    )


def _tenant_rooted(args) -> bool:
    """True for a launch whose tenant is root in the guest (every ``--owner-vm`` launch).

    Such a guest writes its serial port at will, so the launch discards it (``qemu.serial_sink``).
    """
    return bool(getattr(args, "owner_vm", False))


def _firmware_path(filename: str = _DEFAULT_TDX_FIRMWARE) -> str:
    scripts_dir = os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
    return os.path.join(scripts_dir, "../../firmware", filename)


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as infile:
        for chunk in iter(lambda: infile.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_contract_digest(path: str | None, expected: str, what: str) -> None:
    """Fail closed unless ``path`` hashes to the role-scoped contract's digest (SNP)."""

    try:
        actual = _sha256_file(path) if path else None
    except OSError:
        actual = None
    if actual is None:
        raise ValueError(f"role-scoped SEV-SNP {what} is unavailable: {path}")
    if actual != expected:
        raise ValueError(
            f"role-scoped SEV-SNP {what} does not match the measured launch contract"
        )


def _snp_contract_launch(
    args,
    *,
    mem: str,
    vcpus: str,
    machine_type: str | None,
    firmware_override: str | None,
) -> tuple[str, str, str]:
    """Check a managed CPU/storage SEV-SNP launch against the SEV-SNP launch contract.

    The size must be the ``--snp-profile`` profile and the device sections the role's list. Without
    a role-scoped contract the launch takes the contract's machine type, CPU and firmware. Returns
    ``(firmware, machine_type, cpu)`` for ``build_base_cmd_snp``.
    """

    from chutes.guest import snp_profiles

    profile_id = getattr(args, "snp_profile", None)
    role = getattr(args, "launch_role", "chute")
    if profile_id is None:
        raise ValueError(
            "an SEV-SNP storage launch requires --snp-profile (the SEV-SNP launch "
            "contract)"
        )
    if getattr(args, "owner_vm", False) or getattr(args, "vm_data_volume", None):
        raise ValueError(
            "owner (BYOVM) SEV-SNP launches stay outside the SEV-SNP launch contract"
        )
    contract = snp_profiles.load()
    contract.role(role)
    profile = contract.by_id(profile_id)
    if int(vcpus) != profile.vcpus or parse_memory_mib(mem) != profile.memory_mib:
        raise ValueError(
            f"SEV-SNP profile {profile_id} requires "
            f"{profile.vcpus} vCPU/{profile.memory_arg}, got {vcpus} vCPU/{mem}"
        )
    volumes = {"root": _block_format(args.image)}
    for name, path in (
        ("config", args.config_volume),
        ("scratch", args.storage_volume),
        ("cache", args.cache_volume),
    ):
        if path:
            volumes[name] = _block_format(path)
    contract.require_devices(
        role,
        network_type=args.network_type,
        net_queues=args.net_queues,
        volumes=volumes,
    )
    cpu = getattr(args, "snp_cpu_type", None)
    if machine_type is not None:
        # The storage sibling: its role-scoped machine type and CPU must equal the contract's.
        if machine_type != contract.machine_type:
            raise ValueError(
                f"role-scoped SEV-SNP {role} machine type {machine_type} differs from the "
                f"SEV-SNP launch contract's {contract.machine_type}"
            )
        if (cpu or DEFAULT_SNP_CPU_TYPE) != contract.cpu:
            raise ValueError(
                f"role-scoped SEV-SNP {role} CPU {cpu or DEFAULT_SNP_CPU_TYPE} differs from "
                f"the SEV-SNP launch contract's {contract.cpu}"
            )
        return firmware_override, machine_type, contract.cpu
    if cpu is not None and cpu != contract.cpu:
        raise ValueError(
            f"managed SEV-SNP CPU {cpu} differs from the SEV-SNP launch contract's "
            f"{contract.cpu}"
        )
    return (
        _firmware_path(contract.firmware_filename(role)),
        contract.machine_type,
        contract.cpu,
    )


def _instance_paths(
    instance_id: str | None,
    process_name_override: str | None = None,
) -> tuple[str, str, str]:
    """Return (pidfile, logfile, process_name): per instance with an --instance-id, else the
    single-VM defaults."""
    if instance_id:
        return (
            f"{RUNTIME_DIR}/tdx-td-{instance_id}.pid",
            f"{RUNTIME_DIR}/tdx-guest-td-{instance_id}.log",
            process_name_override or f"{PROCESS_NAME}-{instance_id}",
        )
    return PIDFILE, LOGFILE, PROCESS_NAME


def systemd_scope_prefix(instance_id: str, limits: list[str] = ()) -> list[str]:
    """The ``systemd-run --scope`` prefix that starts a guest's QEMU in its own transient scope.

    ``-daemonize`` leaves QEMU in its starter's cgroup; a scope per guest keeps a host-agent restart
    (e.g. by needrestart) from stopping every guest. ``Before=`` the host agent's unit and
    ``RequiresMountsFor=`` the data root order shutdown; the nonce lets a relaunch of one instance
    id not collide with an uncollected scope. ``limits`` are this guest's (``cgroup_properties``).
    """
    return [
        "systemd-run",
        "--scope",
        "--quiet",
        "--collect",
        # The arguments go on as they are; by default systemd replaces "${...}" in them.
        "--expand-environment=no",
        f"--slice={TD_SCOPE_SLICE}",
        f"--unit=chutes-td-{instance_id}-{secrets.token_hex(4)}",
        f"--description=Chutes TD {instance_id}",
        f"--property=Before={TD_SCOPE_BEFORE}",
        f"--property=RequiresMountsFor={TD_SCOPE_MOUNTS_FOR}",
        *(f"--property={limit}" for limit in limits),
        "--",
    ]


def _ensure_runtime_dir() -> None:
    os.makedirs(RUNTIME_DIR, mode=0o700, exist_ok=True)
    metadata = os.lstat(RUNTIME_DIR)
    if not stat.S_ISDIR(metadata.st_mode) or stat.S_ISLNK(metadata.st_mode):
        raise RuntimeError(
            f"TD runtime path {RUNTIME_DIR} must be a non-symlink directory"
        )
    os.chmod(RUNTIME_DIR, 0o700)


def _derive_mac(instance_id: str | None) -> str:
    """Per-instance QEMU MAC (52:54:00:xx:yy:zz) so guests on a shared bridge do not collide."""
    if not instance_id:
        return "52:54:00:12:34:56"
    digest = hashlib.sha256(instance_id.encode()).hexdigest()
    return "52:54:00:" + ":".join(digest[i : i + 2] for i in (0, 2, 4))  # noqa: E203


def _smp_topology(vcpus: int) -> str:
    return f"{vcpus},sockets=1,cores={vcpus},threads=1"


def print_vm_status(ssh_port: int, show_ssh: bool = False, pidfile: str = PIDFILE):
    try:
        with open(pidfile) as pid_file:
            pid = int(pid_file.read())
            print(f"Confidential VM running with PID: {pid}")
            if show_ssh:
                print("Login:")
                print(f"   ssh -p {ssh_port} root@127.0.0.1")
    except Exception:
        pass


def stop_existing_vm(pidfile: str = PIDFILE) -> bool:
    """Stop the guest owning ``pidfile`` only.

    SIGTERM then SIGKILL, and the pidfile goes only once QEMU has ended: a surviving one holds its
    vsock CID and tap, which blocks a relaunch under a fixed instance id. QEMU can't remove the file
    itself, it runs as the guest's user; and one that has ended can stay in the process list while the
    kernel takes the guest's memory back.
    """
    print(f"Clean VM ({pidfile})")
    try:
        with open(pidfile) as pid_file:
            pid = int(pid_file.read().strip())
    except FileNotFoundError:
        return True
    except (ValueError, OSError):
        return False

    def _alive() -> bool:
        try:
            os.kill(pid, 0)
        except OSError:
            return False
        return not has_ended(pid)

    if _alive():
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as process_file:
                cmdline = (
                    process_file.read()
                    .replace(b"\x00", b" ")
                    .decode("utf-8", "replace")
                )
        except OSError:
            return False
        argv = cmdline.split()
        exact_pidfile = any(
            arg == "-pidfile" and argv[index + 1] == pidfile
            for index, arg in enumerate(argv[:-1])
        )
        # Signal only the QEMU started with this exact -pidfile, never a recycled PID.
        if not exact_pidfile:
            print(
                f"WARNING: pidfile {pidfile} points to unrelated PID {pid}; refusing to signal it"
            )
            return False

    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pid = None  # already gone
    if pid is not None:
        deadline = time.monotonic() + 10
        while _alive() and time.monotonic() < deadline:
            time.sleep(0.2)
        if _alive():
            print(f"VM {pid} did not exit on SIGTERM; escalating to SIGKILL")
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            kill_deadline = time.monotonic() + 5
            while _alive() and time.monotonic() < kill_deadline:
                time.sleep(0.2)
            if _alive():
                # Keep the pidfile so the caller sees the teardown did not complete.
                print(
                    f"WARNING: VM {pid} still alive after SIGKILL; leaving pidfile {pidfile}"
                )
                return False
    try:
        os.remove(pidfile)
    except FileNotFoundError:
        pass
    return True


def _started_wrongly(
    pidfile: str,
    tap: str | None,
    guest_cid: int,
    quotes: bool = False,
    instance_id: str | None = None,
    limits: dict[str, int] | None = None,
) -> str | None:
    """What the kernel says about the guest that just started, when it is not as launched. A guest in
    a unit of its own (``limits``) that passes gets a record of that."""
    if tap is not None and not tap_is_plain(tap):
        return f"TAP {tap} carries a virtio-net header or cannot be read"
    try:
        pid = read_pid(pidfile)
    except (OSError, ValueError) as exc:
        return f"the guest's process is unknown ({exc})"
    if wrong := unconfined_thread(pid, guest_cid, quotes=quotes):
        return f"QEMU is not confined as launched: {wrong}"
    if limits:
        if missing := missing_limits(pid, limits):
            return f"QEMU is not limited as launched: {missing}"
        try:
            record_check(instance_id, pid, limits)
        except (OSError, ValueError, IndexError) as exc:
            return f"the passed check cannot be recorded ({exc})"
    return None


def _host_is_enrolled(
    folders=("/etc/systemd/system", "/usr/lib/systemd/system")
) -> bool:
    """Whether this machine runs the host agent, and with it guests of other people."""
    return any(os.path.lexists(f"{folder}/{TD_SCOPE_BEFORE}") for folder in folders)


def launch_vm(args) -> int:
    enrolled = _host_is_enrolled()
    if enrolled:
        if args.foreground:
            # A development start: QEMU keeps the caller's user, and nothing looks at it afterwards.
            raise ValueError(
                "--foreground is refused on a host that runs the host agent"
            )
        if not getattr(args, "systemd_scope", False):
            raise ValueError(
                "a host that runs the host agent starts guests with --systemd-scope only"
            )
        require_closed_host()
        _ensure_runtime_dir()
        require_device_policy()
    pidfile, logfile, process_name = _instance_paths(
        args.instance_id, getattr(args, "process_name", None)
    )
    is_snp = args.tee_type == "sev-snp"
    tee_label = "SEV-SNP" if is_snp else "TDX"

    print(f"Starting {tee_label} VM...")
    # The role-scoped launch contract: all five flags or none.
    qemu_binary = getattr(args, "qemu_binary", None)
    qemu_sha256 = getattr(args, "qemu_sha256", None)
    machine_type = getattr(args, "machine_type", None)
    firmware_override = getattr(args, "firmware", None)
    firmware_sha256 = getattr(args, "firmware_sha256", None)
    # TDX launches must run the QEMU their measurements were taken with; SNP pins its own QEMU.
    if is_snp:
        # A contract-bearing SNP launch runs the contract's QEMU and firmware only after both
        # digests match.
        contract = (
            qemu_binary,
            qemu_sha256,
            machine_type,
            firmware_override,
            firmware_sha256,
        )
        if any(value is not None for value in contract):
            if not all(value is not None for value in contract):
                raise ValueError(
                    "role-scoped SEV-SNP launch requires qemu binary/hash, "
                    "firmware/hash, and machine type"
                )
            _require_contract_digest(qemu_binary, qemu_sha256, "QEMU binary")
            _require_contract_digest(firmware_override, firmware_sha256, "firmware")
    else:
        verify_host_qemu_supported(
            require_measured_contract=bool(args.tdx_profile and not qemu_sha256),
            qemu_binary=qemu_binary or "qemu-system-x86_64",
            expected_sha256=qemu_sha256,
            expected_machine_type=machine_type,
        )
        if firmware_sha256:
            if _sha256_file(firmware_override) != firmware_sha256:
                raise ValueError(
                    "role-scoped TDVF does not match the measured launch contract"
                )

    mem = DEFAULT_MEM
    vcpus = DEFAULT_VCPUS
    smp_topology = _smp_topology(int(DEFAULT_VCPUS))
    profile = None
    gpus = []
    gpu_assignment = None
    gpu_launch_profile = None
    gpu_platform_profile = None
    gpu_platform_shape = None
    platform_gpu = False

    if args.pass_gpus:
        platform_gpu = bool(args.gpu_shape)
        if platform_gpu:
            gpu_assignment = load_lease_subset_assignment(args.gpu_assignment)
            group = gpu_assignment["group"]
            from chutes.guest.gpu_tdx_profiles import (
                load_gpu_platform_profile_contract_for_tee,
            )

            # The --tee-type's own document; its TEE must equal --tee-type.
            gpu_platform_profile = load_gpu_platform_profile_contract_for_tee(
                args.tee_type
            ).by_id(args.gpu_profile)
            gpu_platform_shape = gpu_platform_profile.shape_for(args.gpu_shape)
            profile = platform_host_profile(group["devices"])
            profile_vcpus = gpu_platform_shape.vcpus
            mem_mib = gpu_platform_shape.memory_mib
            # SEV-SNP shapes are flat with a bare vCPU count.
            profile_smp = (
                str(profile_vcpus) if is_snp else platform_smp_topology(profile_vcpus)
            )
        else:
            gpu_assignment = load_assignment(args.gpu_assignment)
            group = gpu_assignment["group"]
            selected_gpu_profile = args.gpu_profile or group["reported_profile_id"]
            if group["reported_profile_id"] != selected_gpu_profile:
                raise ValueError("GPU assignment profile does not match --gpu-profile")
            from chutes.guest.gpu_tdx_profiles import load_gpu_tdx_launch_contract

            gpu_launch_profile = load_gpu_tdx_launch_contract().by_id(
                selected_gpu_profile
            )
            profile = GPU_PROFILES[gpu_launch_profile.model]
            profile_vcpus = gpu_launch_profile.vcpus
            mem_mib = gpu_launch_profile.memory_mib
            profile_smp = gpu_launch_profile.smp
        gpus = [item["bdf"] for item in group["devices"]]
        total_gpus = len(gpus)
        # Guest RAM is fixed per profile (it shapes the measured ACPI tables); refuse a host that
        # cannot back it instead of resizing.
        mem_gb = (mem_mib + 1023) // 1024
        host_gb = detect_host_mem_gb()
        safe_gb = safe_vm_mem_gb(mem_gb, host_gb) if host_gb is not None else mem_gb
        if safe_gb < mem_gb:
            print(
                f"Error: profile '{profile.name}' needs {mem_gb}G guest RAM, but only "
                f"{safe_gb}G can be safely backed on this {host_gb}G host after reserving "
                f"headroom for the host OS, page tables, VFIO pinning and, on TDX, the PAMT. "
                f"(Guest memory is pinned and unreclaimable, so an over-large guest "
                f"OOM-kills the host instead of paging.) Guest RAM is fixed for measurement "
                f"determinism and is never resized, so this host cannot run '{profile.name}'.",
                file=sys.stderr,
            )
            return 1
        mem = f"{mem_mib}M"
        vcpus = str(profile_vcpus)
        smp_topology = profile_smp
        if args.mem is not None and parse_memory_mib(args.mem) != mem_mib:
            raise ValueError("explicit GPU memory differs from signed profile")
        if args.vcpus is not None and args.vcpus != profile_vcpus:
            raise ValueError("explicit GPU vCPU count differs from signed profile")
        if (
            not platform_gpu
            and args.gpu_profile
            and args.machine_type != gpu_launch_profile.document["qemu"]["machine_type"]
        ):
            raise ValueError("GPU QEMU machine type differs from signed profile")
        print(
            f"  GPU passthrough: {total_gpus}x {profile.name}"
            f" ({profile.vram_gb}GB VRAM each)"
            f" → {vcpus} vCPUs, {mem} RAM"
        )
    elif args.mem or args.vcpus:
        # CPU guest sizes must come from the fixed size-class matrix so they match a pinned
        # measurement.
        if args.mem:
            mem = args.mem
        if args.vcpus:
            vcpus = str(args.vcpus)
            smp_topology = _smp_topology(args.vcpus)

    profile_wants_numa = profile is not None and profile.enable_numa_topology
    # An SEV-SNP guest is flat, so it takes the numactl interleave below.
    numa_active = use_numa_topology(profile_wants_numa) and not is_snp
    numa_host_nodes = host_numa_nodes() if numa_active else []

    print(
        f"Launching {tee_label} VM: {vcpus} vCPUs, {mem} RAM (instance={args.instance_id or 'default'})"
    )
    print(f"Image: {args.image}")

    pci_pinning = PcieRootPinning(numa_active)
    if args.pass_gpus:
        if (
            (gpu_launch_profile is None and gpu_platform_profile is None)
            or gpu_assignment is None
            or args.network_type != "tap"
            or not args.net_iface
            or not args.readonly_root
        ):
            raise ValueError(
                "GPU launch requires a signed GPU profile, TAP networking, an exact "
                "assignment, and a read-only dm-verity root"
            )
        # platform (the guest runs the Chutes agent) or miner (no image this repository builds
        # runs it).
        mode_values = [
            token.split("=", 1)[1]
            for token in (args.append or "").split()
            if token.startswith("management_mode=")
        ]
        if len(mode_values) != 1 or mode_values[0] not in {"platform", "miner"}:
            raise ValueError(
                "GPU launch cmdline must contain exactly one management mode"
            )
        management_mode = mode_values[0]
        if (management_mode == "miner") != bool(args.cache_volume):
            raise ValueError(
                "gpu-infra attachment must match the signed management mode"
            )
        group = gpu_assignment["group"]
        paths = GpuLaunchPaths(
            image=args.image,
            config=args.config_volume,
            scratch=args.storage_volume,
            gpu_infra=args.cache_volume,
            kernel=args.kernel,
            initrd=args.initrd,
            cmdline=args.append,
            owner_vm=getattr(args, "owner_vm", False),
            vm_data_volumes=tuple(getattr(args, "vm_data_volume", ())),
            # The platform document names no firmware; the platform path runs the role-scoped one.
            firmware=(
                firmware_override
                if platform_gpu
                else (
                    firmware_override
                    or _firmware_path(
                        gpu_launch_profile.document["firmware"]["filename"]
                    )
                )
            ),
        )
        identity = GpuLaunchIdentity(
            process_name=process_name,
            pidfile=pidfile,
            logfile=logfile,
            guest_cid=args.guest_cid,
            mac=args.mac or _derive_mac(args.instance_id),
            tap=args.net_iface,
            qmp_socket=getattr(args, "qmp_socket", None),
            qmp_events_socket=getattr(args, "qmp_events_socket", None),
        )
        if platform_gpu:
            if management_mode != "platform" or args.cache_volume:
                raise ValueError(
                    "platform GPU launch is platform-only without gpu-infra"
                )
            if not firmware_override:
                raise ValueError(
                    "platform GPU launch requires the role-scoped firmware contract"
                )
            if is_snp:
                print(
                    "  PCI topology: flat root ports on pcie.0 "
                    f"(shape {gpu_platform_shape.shape_id})"
                )
            else:
                # TDX platform shapes are measured for the dual-node NUMA/PXB topology.
                require_platform_numa_host()
                print(
                    "  PCI topology: NUMA-local PXB-PCIe bridges "
                    f"(shape {gpu_platform_shape.shape_id}, GPU nodes "
                    f"{[item['numa_node'] for item in group['devices']]})"
                )
            qemu_cmds = build_live_platform_gpu_qemu_argv(
                qemu_binary=qemu_binary or "qemu-system-x86_64",
                profile=gpu_platform_profile,
                shape_id=args.gpu_shape,
                gpu_bdfs=[item["bdf"] for item in group["devices"]],
                gpu_numa_nodes=[item["numa_node"] for item in group["devices"]],
                expected_guest_pci_slots=args.gpu_guest_pci_slot,
                machine_type=args.machine_type,
                paths=paths,
                identity=identity,
                foreground=args.foreground,
                # Only a protected-pcie shape's subset carries NVSwitches.
                nvswitch_bdfs=[item["bdf"] for item in group.get("nvswitches") or []],
                expected_guest_nvswitch_slots=getattr(
                    args, "gpu_guest_nvswitch_slot", []
                ),
            )
        else:
            qemu_cmds = build_live_gpu_qemu_argv(
                qemu_binary=qemu_binary or "qemu-system-x86_64",
                profile=gpu_launch_profile,
                management_mode=management_mode,
                gpu_bdfs=[item["bdf"] for item in group["devices"]],
                gpu_numa_nodes=[item["numa_node"] for item in group["devices"]],
                paths=paths,
                identity=identity,
                foreground=args.foreground,
                # The whole-fabric builder refuses SEV-SNP.
                tee_type=args.tee_type,
            )
    elif is_snp:
        # SEV-SNP: fixed CPU model, bare vCPU count and OVMF.amdsev.fd so the launch digest is
        # reproducible. A managed launch (--snp-profile) takes its machine type, CPU and firmware
        # from the contract.
        snp_firmware = firmware_override or _firmware_path(_SNP_FIRMWARE)
        snp_machine_type = machine_type or SNP_MACHINE_TYPE
        snp_cpu = getattr(args, "snp_cpu_type", None) or DEFAULT_SNP_CPU_TYPE
        if (
            getattr(args, "snp_profile", None) is not None
            or getattr(args, "launch_role", "chute") == "storage"
        ):
            snp_firmware, snp_machine_type, snp_cpu = _snp_contract_launch(
                args,
                mem=mem,
                vcpus=vcpus,
                machine_type=machine_type,
                firmware_override=firmware_override,
            )
        qemu_cmds = build_base_cmd_snp(
            mem=mem,
            vcpus=int(vcpus),
            process_name=process_name,
            cpu_args=snp_cpu,
            firmware=snp_firmware,
            img_path=args.image,
            foreground=args.foreground,
            pidfile=pidfile,
            logfile=logfile,
            policy=int(str(args.snp_policy), 0),
            host_data=args.host_data,
            id_block=args.id_block,
            id_auth=args.id_auth,
            kernel=args.kernel,
            initrd=args.initrd,
            append=args.append,
            readonly_root=args.readonly_root,
            pci_pinning=pci_pinning,
            qemu_binary=qemu_binary or "qemu-system-x86_64",
            machine_type=snp_machine_type,
            qmp_sockets=_cpu_qmp_sockets(args),
            discard_serial=_tenant_rooted(args),
            guest_cid=args.guest_cid,
        )
        # The binary this argv execs must accept its -sandbox option.
        require_qemu_sandbox_support(qemu_cmds[0])
    else:
        ubuntu_version = platform.freedesktop_os_release().get("VERSION_ID")
        cpu_args = "host" if ubuntu_version == "24.04" else "host,-avx10"
        tdx_contract = None
        if args.tdx_profile:
            tdx_contract = load_tdx_launch_contract()
            launch_profile = tdx_contract.by_id(args.tdx_profile)
            if args.network_type != "tap":
                raise ValueError(
                    "measured TDX direct-boot profiles require canonical TAP networking"
                )
            if (
                int(vcpus) != launch_profile.vcpus
                or parse_memory_mib(mem) != launch_profile.memory_mib
            ):
                raise ValueError(
                    f"TDX profile {args.tdx_profile} requires "
                    f"{launch_profile.vcpus} vCPU/{launch_profile.memory_arg}, "
                    f"got {vcpus} vCPU/{mem}"
                )
            cpu_args = tdx_contract.cpu
        elif gpu_launch_profile is not None:
            cpu_args = gpu_launch_profile.document["qemu"]["cpu"]
        firmware_filename = (
            profile.firmware_filename if profile else _DEFAULT_TDX_FIRMWARE
        )
        firmware = firmware_override or _firmware_path(firmware_filename)
        if tdx_contract is not None:
            from chutes.guest.tdx_profiles import require_firmware_digest

            require_firmware_digest(tdx_contract, Path(firmware))
        print(f"Firmware: {firmware}")
        qemu_cmds = build_base_cmd(
            mem=mem,
            smp_topology=smp_topology,
            process_name=process_name,
            cpu_args=cpu_args,
            firmware=firmware,
            img_path=args.image,
            foreground=args.foreground,
            pidfile=pidfile,
            logfile=logfile,
            readonly_root=args.readonly_root,
            enable_numa_topology=profile_wants_numa,
            pci_pinning=pci_pinning,
            machine_type=(
                machine_type
                or (tdx_contract.machine_type if tdx_contract is not None else "q35")
            ),
            smbios_type4=(
                tdx_contract.smbios_type4 if tdx_contract is not None else None
            ),
            kernel=args.kernel,
            initrd=args.initrd,
            append=args.append,
            qemu_binary=qemu_binary or "qemu-system-x86_64",
            qmp_sockets=_cpu_qmp_sockets(args),
            discard_serial=_tenant_rooted(args),
            guest_cid=args.guest_cid,
        )
        # The binary this argv execs must accept its -sandbox option.
        require_qemu_sandbox_support(qemu_cmds[0])

    if not args.pass_gpus:
        build_network(
            qemu_cmds,
            network_type=args.network_type,
            net_iface=args.net_iface,
            ssh_port=args.ssh_port,
            net_queues=args.net_queues,
            mac=args.mac or _derive_mac(args.instance_id),
            pci_pinning=pci_pinning,
        )

        add_volumes(
            qemu_cmds,
            config_volume=args.config_volume,
            cache_volume=args.cache_volume,
            storage_volume=args.storage_volume,
            pci_pinning=pci_pinning,
            owner_vm=getattr(args, "owner_vm", False),
            vm_data_volumes=getattr(args, "vm_data_volume", []),
        )

    # Every guest kind, from its finished command: one network form, and QEMU serves all virtual devices.
    tap = tap_of(qemu_cmds)
    if args.pass_gpus:
        # The host agent already prepared a per-workload lease's GPUs (CC mode, reset, vfio bind);
        # preparing again would reset them seconds before QEMU starts. Whole-fabric launches
        # prepare here.
        if not platform_gpu:
            prepare_assigned_group(gpu_assignment)
        expected_argv_sha256 = getattr(args, "expected_argv_sha256", None)
        if expected_argv_sha256 is not None:
            actual_argv_sha256 = hashlib.sha256(
                b"\0".join(item.encode("utf-8") for item in qemu_cmds)
            ).hexdigest()
            if actual_argv_sha256 != expected_argv_sha256:
                raise ValueError(
                    "materialized GPU QEMU argv differs from pre-launch durable contract"
                )

    if tap is not None:
        require_free_tap(tap)
    if not args.foreground:
        require_unused_user(args.guest_cid)
    if enrolled:
        require_quote_folder(qemu_cmds)
    if args.pass_gpus:
        # The CPU builders ask their own binary; a GPU guest's -sandbox needs the same answer.
        require_qemu_sandbox_support(qemu_cmds[0])
        limit_locked_memory(qemu_cmds)

    # A guest NUMA topology binds memory itself; otherwise interleave across the GPUs' nodes.
    if numa_active:
        launch_prefix = []
    else:
        numa_nodes = detect_gpu_numa_nodes(gpus) if args.pass_gpus and gpus else []
        if numa_nodes:
            interleave = ",".join(str(n) for n in numa_nodes)
            print(f"  NUMA: interleaving memory across GPU nodes {interleave}")
        else:
            interleave = "all"
        launch_prefix = ["numactl", f"--interleave={interleave}"]

    launch_argv = [*NO_NEW_PRIVILEGES, *PRIVATE_RUN, *launch_prefix, *qemu_cmds]
    scoped = getattr(args, "systemd_scope", False)
    print("Launching QEMU...")
    if scoped:
        # Capture output so a refused scope reaches stderr (the host agent's launch error).
        result = subprocess.run(
            systemd_scope_prefix(args.instance_id, cgroup_properties(qemu_cmds))
            + launch_argv,
            preexec_fn=limit_calls,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        output = result.stdout or ""
        sys.stdout.write(output)
        if result.returncode != 0:
            print(
                f"Error: systemd-run scope or QEMU failed (exit {result.returncode}):\n"
                f"{output[-SCOPE_FAILURE_TAIL:].strip()}",
                file=sys.stderr,
            )
            return result.returncode
    else:
        result = subprocess.run(
            launch_argv,
            preexec_fn=limit_calls,
            stderr=subprocess.STDOUT,
        )
        if result.returncode != 0:
            print(f"Error: QEMU failed (exit {result.returncode}).", file=sys.stderr)
            return result.returncode

    if not args.foreground:
        refusal = _started_wrongly(
            pidfile,
            tap,
            args.guest_cid,
            asks_for_quotes(qemu_cmds),
            args.instance_id,
            limits_of(qemu_cmds) if scoped else None,
        )
        if refusal:
            stopped = stop_existing_vm(pidfile)
            print(
                f"Error: {refusal}; the guest was {'stopped' if stopped else 'NOT stopped'}.",
                file=sys.stderr,
            )
            return 1
        # Pin vCPU threads only when the guest has one NUMA node per host node.
        pin_threads = (
            (platform_gpu or numa_active)
            and profile is not None
            and profile.enable_post_launch_tuning
            and "-numa" in qemu_cmds
        )
        if pin_threads:
            apply_post_launch_tuning(
                pidfile=pidfile,
                vcpus_total=int(vcpus),
                host_nodes=(
                    list(PLATFORM_HOST_NUMA_NODES) if platform_gpu else numa_host_nodes
                ),
                pin_threads=pin_threads,
                guest_gpus=gpus,
            )

        if _tenant_rooted(args):
            print("Serial output: discarded (owner VM)")
        else:
            print(f"Log file: {logfile}")
    print_vm_status(args.ssh_port, show_ssh=args.ssh, pidfile=pidfile)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Launch an Intel TDX or AMD SEV-SNP confidential VM"
    )

    parser.add_argument("--image", type=str, help="Path to VM image")
    parser.add_argument("--pass-gpus", action="store_true")
    parser.add_argument(
        "--gpu-assignment",
        type=str,
        help="Root-private canonical assignment JSON for one exact GPU group",
    )
    parser.add_argument(
        "--gpu-profile",
        type=str,
        help=(
            "Signed GPU launch profile id (with --gpu-shape, a profile of the --tee-type's "
            "platform contract)"
        ),
    )
    parser.add_argument(
        "--gpu-shape",
        type=str,
        help="Signed gpu_per_workload_td_v1 platform shape id",
    )
    parser.add_argument(
        "--gpu-guest-pci-slot",
        action="append",
        default=[],
        help="Signed expected guest PCI slot; repeat once per assigned GPU",
    )
    parser.add_argument(
        "--gpu-guest-nvswitch-slot",
        action="append",
        default=[],
        help=(
            "Signed expected guest NVSwitch slot of a protected-pcie shape; repeat "
            "once per assigned NVSwitch"
        ),
    )
    parser.add_argument("--foreground", action="store_true")
    parser.add_argument("--clean", action="store_true")
    parser.add_argument(
        "--ssh",
        action="store_true",
        help="Show an SSH login hint after launch",
    )

    parser.add_argument("--config-volume", type=str)
    parser.add_argument("--cache-volume", type=str)
    parser.add_argument("--vm-data-volume", action="append", default=[])
    parser.add_argument(
        "--owner-vm",
        action="store_true",
        help="Use the fixed owner scratch/data SCSI controller instead of scratch virtio-blk",
    )
    parser.add_argument("--qmp-socket", type=str)
    parser.add_argument(
        "--qmp-events-socket",
        type=str,
        help=(
            "Owner-VM CPU launch: the second QMP socket, held by the host agent's exit "
            "monitor (requires --owner-vm and --qmp-socket)"
        ),
    )
    parser.add_argument(
        "--storage-volume",
        type=str,
        help="Writable scratch volume (the guest's encrypted container storage)",
    )
    parser.add_argument("--ssh-port", type=int, default=10022)

    parser.add_argument("--network-type", choices=["tap", "user"], default="user")
    parser.add_argument("--net-iface", type=str)
    parser.add_argument(
        "--net-queues",
        type=int,
        default=4,
        help="Virtio-net multiqueue count for TAP mode (default: 4)",
    )

    # Per-guest knobs: --guest-cid must be unique per concurrent guest.
    parser.add_argument(
        "--instance-id",
        type=str,
        help="Per-guest instance id (lets several guests run concurrently on one host)",
    )
    parser.add_argument(
        "--process-name",
        type=str,
        help="Exact QEMU process name, as the Chutes validator's launch reservation names it",
    )
    parser.add_argument(
        "--systemd-scope",
        action="store_true",
        help=(
            "Start the daemonized QEMU in its own transient systemd scope "
            f"({TD_SCOPE_SLICE}), outside the caller's cgroup (requires --instance-id)"
        ),
    )
    parser.add_argument(
        "--expected-argv-sha256",
        type=str,
        help="Pre-launch hash of the complete expected QEMU argv",
    )
    parser.add_argument(
        "--mem",
        type=str,
        help="Guest memory (e.g. 8G); overrides the default unless --pass-gpus",
    )
    parser.add_argument(
        "--vcpus",
        type=int,
        help="Guest vCPU count; overrides the default unless --pass-gpus",
    )
    parser.add_argument(
        "--guest-cid",
        type=int,
        default=3,
        help="vsock guest CID, unique per concurrent guest (cid 2 is the host)",
    )
    parser.add_argument(
        "--mac",
        type=str,
        help="virtio-net MAC (tap mode); defaults to a per-instance-id-derived MAC",
    )
    parser.add_argument(
        "--readonly-root",
        action="store_true",
        help=(
            "Open the boot disk readonly=on,file.locking=off so concurrent guests share "
            "one dm-verity base image. Required with --pass-gpus and --owner-vm."
        ),
    )
    parser.add_argument(
        "--tdx-profile",
        type=str,
        help="Canonical bare-metal TDX direct-boot profile id (for example 4vcpu-16g)",
    )
    parser.add_argument(
        "--launch-role",
        choices=["chute", "storage", "gpu", "metadata"],
        default="chute",
        help=(
            "Guest role (chute: a CPU guest that is not a storage or metadata guest). Every "
            "other role passes the role-scoped contract (--qemu-binary, --qemu-sha256, "
            "--firmware, --firmware-sha256, --machine-type), except a managed SEV-SNP "
            "storage launch; a managed SEV-SNP launch (--snp-profile) is checked against "
            "the role's entry of the SEV-SNP launch contract"
        ),
    )
    parser.add_argument("--qemu-binary", type=str)
    parser.add_argument("--qemu-sha256", type=str)
    parser.add_argument("--firmware", type=str)
    parser.add_argument("--firmware-sha256", type=str)
    parser.add_argument("--machine-type", type=str)

    parser.add_argument("--tee-type", choices=["tdx", "sev-snp"], default="tdx")
    parser.add_argument(
        "--snp-cpu-type",
        type=str,
        default=None,
        help=(
            "QEMU CPU model for SEV-SNP (fixed for a reproducible measurement; "
            f"contract-less default {DEFAULT_SNP_CPU_TYPE}; a managed launch takes the "
            "SEV-SNP launch contract's)"
        ),
    )
    parser.add_argument(
        "--snp-profile",
        type=str,
        help=(
            "Managed bare-metal SEV-SNP chute/storage launch profile id of the SEV-SNP "
            "launch contract (for example 4vcpu-16g)"
        ),
    )
    parser.add_argument(
        "--snp-policy",
        type=str,
        default="0x30000",
        help="SEV-SNP guest policy (DEBUG must be off)",
    )
    parser.add_argument(
        "--host-data", type=str, help="SEV-SNP host-data (base64, 32 bytes)"
    )
    parser.add_argument(
        "--id-block", type=str, help="SEV-SNP id-block (base64) for launch enforcement"
    )
    parser.add_argument(
        "--id-auth", type=str, help="SEV-SNP id-auth (base64); required with --id-block"
    )
    # Direct-kernel boot: measured by kernel-hashes on SNP, into RTMR1/RTMR2 on TDX.
    parser.add_argument(
        "--kernel",
        type=str,
        help="Direct-kernel-boot kernel image",
    )
    parser.add_argument("--initrd", type=str, help="Direct-kernel-boot initrd")
    parser.add_argument("--append", type=str, help="Direct-kernel-boot kernel cmdline")

    args = parser.parse_args()

    if args.instance_id and not _INSTANCE_RE.fullmatch(args.instance_id):
        parser.error("--instance-id must be 1..64 safe alphanumeric/_/- characters")
    if args.systemd_scope and (not args.instance_id or args.foreground):
        parser.error("--systemd-scope requires --instance-id and a daemonized launch")
    if args.process_name and not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_-]{0,62}", args.process_name
    ):
        parser.error("--process-name must be a bounded safe QEMU name")
    if args.qmp_socket and not re.fullmatch(
        r"/run/chutes/tds/tdx-td-[A-Za-z0-9][A-Za-z0-9_-]{0,63}\.qmp",
        args.qmp_socket,
    ):
        parser.error("--qmp-socket must use the canonical per-instance runtime path")
    if args.qmp_events_socket and not re.fullmatch(
        r"/run/chutes/tds/tdx-td-[A-Za-z0-9][A-Za-z0-9_-]{0,63}\.events\.qmp",
        args.qmp_events_socket,
    ):
        parser.error(
            "--qmp-events-socket must use the canonical per-instance runtime path"
        )
    if args.vcpus is not None and not 1 <= args.vcpus <= 4096:
        parser.error("--vcpus must be in 1..4096")
    if args.mem:
        match = _MEMORY_RE.fullmatch(args.mem.strip().upper())
        if match is None:
            parser.error("--mem must be a positive integer with G or M suffix")
        size = int(match.group(1)) * (1024**3 if match.group(2) == "G" else 1024**2)
        if size > (1 << 63) - 1:
            parser.error("--mem exceeds signed-int64 byte range")
    if not 3 <= args.guest_cid <= (1 << 32) - 1:
        parser.error("--guest-cid must be in 3..4294967295")
    if not 1 <= args.ssh_port <= 65535:
        parser.error("--ssh-port must be in 1..65535")
    scoped_contract = (
        args.qemu_binary,
        args.qemu_sha256,
        args.firmware,
        args.firmware_sha256,
        args.machine_type,
    )
    if any(value is not None for value in scoped_contract) and not all(
        value is not None for value in scoped_contract
    ):
        parser.error(
            "role-scoped launch requires qemu binary/hash, firmware/hash, and machine type"
        )
    if args.qemu_sha256 and not re.fullmatch(r"[0-9a-f]{64}", args.qemu_sha256):
        parser.error("--qemu-sha256 must be 64 lowercase hex characters")
    if args.firmware_sha256 and not re.fullmatch(r"[0-9a-f]{64}", args.firmware_sha256):
        parser.error("--firmware-sha256 must be 64 lowercase hex characters")
    if args.machine_type and not re.fullmatch(
        r"pc-q35-[0-9]+\.[0-9]+", args.machine_type
    ):
        parser.error("--machine-type must be a versioned pc-q35 machine")
    # Every non-chute role needs a role-scoped contract except a managed SEV-SNP storage guest.
    snp_contract_role = (
        args.tee_type == "sev-snp"
        and args.launch_role == "storage"
        and bool(args.snp_profile)
    )
    if (
        args.tee_type == "sev-snp"
        and args.launch_role == "storage"
        and not args.snp_profile
    ):
        parser.error(
            "an SEV-SNP storage launch requires --snp-profile (the SEV-SNP launch contract)"
        )
    if (
        args.launch_role != "chute"
        and not all(scoped_contract)
        and not snp_contract_role
    ):
        parser.error(
            "every launch role but chute requires the role-scoped contract (--qemu-binary, "
            "--qemu-sha256, --firmware, --firmware-sha256, --machine-type)"
        )
    if not 1 <= args.net_queues <= 256:
        parser.error("--net-queues must be in 1..256")
    if bool(args.id_block) != bool(args.id_auth):
        parser.error("--id-block and --id-auth must be provided together")
    if args.vm_data_volume and not args.owner_vm:
        parser.error("--vm-data-volume requires --owner-vm")
    if args.owner_vm and (
        args.cache_volume or args.launch_role not in {"chute", "gpu"}
    ):
        parser.error("--owner-vm requires an owner CPU/GPU shape without a cache disk")
    if args.owner_vm and (
        not args.readonly_root or not args.config_volume or not args.storage_volume
    ):
        parser.error(
            "--owner-vm requires --readonly-root, --config-volume and --storage-volume"
        )
    if (
        args.owner_vm
        and args.launch_role == "gpu"
        and (not args.pass_gpus or not args.gpu_shape)
    ):
        parser.error("owner GPU VMs require an exact per-workload GPU shape")
    if args.pass_gpus and args.tee_type == "sev-snp" and not args.gpu_shape:
        # SEV-SNP GPU launches are per-workload platform shapes only.
        parser.error("--pass-gpus with --tee-type sev-snp requires --gpu-shape")
    if args.pass_gpus and not args.gpu_assignment:
        parser.error("--pass-gpus requires --gpu-assignment")
    if args.pass_gpus and (
        not args.readonly_root
        or not args.config_volume
        or not args.storage_volume
        or args.network_type != "tap"
        or not args.net_iface
    ):
        parser.error(
            "GPU launch requires --readonly-root, --config-volume, --storage-volume, "
            "and canonical TAP networking"
        )
    if (
        args.pass_gpus
        and args.launch_role == "gpu"
        and not re.fullmatch(r"[0-9a-f]{64}", args.expected_argv_sha256 or "")
    ):
        parser.error("--pass-gpus requires --expected-argv-sha256")
    if args.gpu_profile and args.launch_role != "gpu":
        parser.error("--gpu-profile requires --launch-role=gpu")
    if bool(args.gpu_shape) != bool(args.gpu_guest_pci_slot):
        parser.error("--gpu-shape and --gpu-guest-pci-slot require each other")
    if args.gpu_shape and (args.launch_role != "gpu" or not args.gpu_profile):
        parser.error("--gpu-shape requires --launch-role=gpu and --gpu-profile")
    if any(
        not re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", slot)
        for slot in args.gpu_guest_pci_slot
    ):
        parser.error("--gpu-guest-pci-slot must be a canonical PCI BDF")
    if args.gpu_guest_nvswitch_slot and not args.gpu_shape:
        parser.error("--gpu-guest-nvswitch-slot requires --gpu-shape")
    if any(
        not re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", slot)
        for slot in args.gpu_guest_nvswitch_slot
    ):
        parser.error("--gpu-guest-nvswitch-slot must be a canonical PCI BDF")
    if not args.pass_gpus and (
        args.gpu_assignment
        or args.gpu_profile
        or args.gpu_shape
        or args.gpu_guest_pci_slot
        or args.gpu_guest_nvswitch_slot
    ):
        parser.error("GPU assignment/profile/shape arguments require --pass-gpus")
    if args.qmp_socket and not args.pass_gpus and not args.owner_vm:
        parser.error("--qmp-socket requires --pass-gpus or --owner-vm")
    if args.qmp_events_socket and (not args.owner_vm or not args.qmp_socket):
        parser.error(
            "--qmp-events-socket requires an owner VM (--owner-vm, --qmp-socket)"
        )
    if args.owner_vm and (
        args.qmp_events_socket or (args.qmp_socket and not args.pass_gpus)
    ):
        # An owner VM has both sockets of its own instance; without the events socket, a CPU launch has
        # none and a GPU launch the control socket alone.
        if (
            not args.instance_id
            or not args.qmp_events_socket
            or args.qmp_socket != f"{RUNTIME_DIR}/tdx-td-{args.instance_id}.qmp"
            or args.qmp_events_socket
            != f"{RUNTIME_DIR}/tdx-td-{args.instance_id}.events.qmp"
        ):
            parser.error(
                "an owner-VM launch needs both QMP sockets of its own --instance-id"
            )
    if args.host_data is not None and (
        args.tee_type != "sev-snp" or not _canonical_snp_host_data(args.host_data)
    ):
        parser.error(
            "--host-data is an SEV-SNP launch's canonical base64 of exactly 32 bytes"
        )
    if args.tdx_profile and args.tee_type != "tdx":
        parser.error("--tdx-profile is supported only with --tee-type tdx")
    if args.snp_profile and args.tee_type != "sev-snp":
        parser.error("--snp-profile is supported only with --tee-type sev-snp")
    if args.snp_profile and (args.pass_gpus or args.owner_vm):
        parser.error(
            "--snp-profile names a managed CPU/storage SEV-SNP launch "
            "(never --pass-gpus or --owner-vm)"
        )
    direct_artifacts = (args.kernel, args.initrd, args.append)
    if (args.tdx_profile or args.gpu_profile) and not all(direct_artifacts):
        parser.error(
            "--tdx-profile and --gpu-profile require --kernel, --initrd, and --append"
        )
    if args.snp_profile and not all(direct_artifacts):
        parser.error(
            "managed SEV-SNP profiles require --kernel, --initrd, and --append"
        )
    if (
        args.tee_type == "tdx"
        and any(direct_artifacts)
        and not (args.tdx_profile or args.gpu_profile)
    ):
        parser.error("TDX direct boot requires --tdx-profile or --gpu-profile")
    if args.tdx_profile and args.gpu_profile:
        parser.error("CPU/storage and GPU TDX profiles are mutually exclusive")

    if args.instance_id:
        _ensure_runtime_dir()

    pidfile, _logfile, _process_name = _instance_paths(
        args.instance_id, getattr(args, "process_name", None)
    )
    if not stop_existing_vm(pidfile):
        return 1

    if args.clean:
        return 0

    if not args.image:
        print("Error: --image is required")
        return 1

    return launch_vm(args)


if __name__ == "__main__":
    sys.exit(main())
