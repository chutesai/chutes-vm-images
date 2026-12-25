"""Allow-list config ingestion before networking; measured policy stays on verity root."""
import base64
import hashlib
import ipaddress
import json
import os
import stat
import subprocess
from pathlib import Path

from chutes_vm_guest import INTEGRATION_VERSION
from chutes_vm_guest.claims import canonical, parse_exact_signed_vm_claims

_STARTUP_STAGES = frozenset(
    {
        "boot.start",
        "boot.claims",
        "boot.network",
        "boot.ready",
        "service.start",
        "service.policy",
        "service.identity",
        "service.register",
        "service.registered",
        "service.app.start",
        "service.app.ready",
        "service.app.failed",
        "service.ssh.start",
        "service.ssh.ready",
        "service.ssh.failed",
        "gpu.devices",
        "gpu.driver",
        "gpu.bound",
        "gpu.persistence",
        "gpu.links",
        "gpu.inventory",
        "gpu.fabric",
        "gpu.identity",
        "gpu.ecc",
        "gpu.nvswitch",
        "gpu.cc_state",
        "gpu.evidence",
        "gpu.evidence_binding",
        "gpu.cdi",
        "gpu.ready",
        "gpu.access",
        "gpu.access.nodes",
        "gpu.access.units",
        "gpu.access.ready",
        "startup.failed",
    }
)


def startup_status(stage: str) -> None:
    """Expose only fixed startup stages on the host serial log.

    Guest/application logs, exception messages, claim values and owner material
    never enter this path. Missing serial hardware must not change admission or
    prevent the ordinary failure cleanup.
    """
    if not isinstance(stage, str) or stage not in _STARTUP_STAGES:
        return
    payload = f"Chutes VM startup: {stage}\n".encode("ascii")
    descriptor = None
    try:
        descriptor = os.open(
            "/dev/ttyS0",
            os.O_WRONLY | os.O_NOCTTY | os.O_NONBLOCK | os.O_CLOEXEC | os.O_NOFOLLOW,
        )
        if stat.S_ISCHR(os.fstat(descriptor).st_mode):
            os.write(descriptor, payload)
    except OSError:
        pass
    finally:
        if descriptor is not None:
            try:
                os.close(descriptor)
            except OSError:
                pass


def read_regular(path,limit=262144):
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK|os.O_CLOEXEC)
    try:
        info=os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink!=1 or info.st_size>limit:raise ValueError("unsafe guest input file")
        data=os.read(fd,limit+1)
        if len(data)>limit:raise ValueError("guest input exceeds bound")
        return data
    finally:os.close(fd)


def consume_config(directory, measured):
    root=Path(directory)
    gpu_environment = None
    if measured.get("gpu_enabled") is True:
        from chutes_vm_guest.gpu import consume_gpu_config

        claims, envelope, gpu_environment = consume_gpu_config(root, measured)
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
                Path(measured["launch_key_directory"]) / (keyid + ".pub"), 16384
            ),
            minimum_key_epoch=measured["minimum_key_epoch"],
        )
    mounts=json.loads(base64.b64decode(read_regular(root/"chutes-byovm-mounts-b64").strip(),validate=True))
    if not isinstance(mounts,list) or len(mounts)>16 or hashlib.sha256(canonical(mounts)).hexdigest()!=claims["mount_declarations_sha256"]:raise ValueError("mount declarations differ from signed claims")
    if claims["guest_integration_version"]!=INTEGRATION_VERSION:raise ValueError("unsupported guest integration")
    if claims["ssh_enabled"] is not measured["ssh_enabled"]:raise ValueError("SSH capability differs from measured guest")
    # Config transport can select networking; it cannot replace URL, CA or launch trust anchors.
    token=read_regular(root/"chutes-launch-reservation",1024).decode().strip()
    from chutes_vm_guest.gpu import placement_id

    if not token.startswith(placement_id(claims) + "."):
        raise ValueError("reservation token differs from claim")
    endpoints=json.loads(read_regular(root/"chutes-tee-endpoints",4096))
    if not isinstance(endpoints,dict) or any(type(endpoints.get(k)) is not int or not 1<=endpoints[k]<=65535 for k in ("attest_port","provision_port","wg_port")):raise ValueError("invalid endpoint transport")
    import yaml
    from chutes_guest_common.config_volume import _gateway, _interface_address

    network=yaml.safe_load(read_regular(root/"network-config.yaml",16384))
    iface=network["network"]["ethernets"]["any-ethernet"]
    # The managed parser's rule (config_volume): one /24 address outside the owner overlay
    # 10.66.0.0/24 and the reserved ranges, a gateway inside it. Only these two values are kept.
    address_text = iface["addresses"][0]
    gateway_text = iface["routes"][0]["via"]
    if not isinstance(address_text, str) or not isinstance(gateway_text, str):
        # yaml.safe_load types 3232261136 as an int, which ipaddress would take as an address.
        raise ValueError("the interface address and its gateway must be IPv4 text")
    interface = _interface_address(address_text)
    address = str(interface)
    gateway = str(_gateway(gateway_text, interface))
    safe_network={"network":{"version":2,"ethernets":{"any-ethernet":{"match":{"name":"en*"},"addresses":[address],"routes":[{"to":"default","via":gateway}],"nameservers":{"addresses":[str(ipaddress.IPv4Address(measured["dns_server"]))]}}}}}
    return {
        "claims": claims,
        "envelope": envelope,
        "mounts": mounts,
        "launch_reservation": token,
        "endpoints": endpoints,
        **({"gpu_environment": gpu_environment} if gpu_environment is not None else {}),
    }, yaml.safe_dump(safe_network)


def run_boot_gate():
    startup_status("boot.start")
    measured=json.loads(read_regular("/etc/chutes-vm/config.json",65536))
    run=Path("/run/chutes-vm");run.mkdir(mode=0o700,exist_ok=True)
    transport=run/"config-volume";transport.mkdir(mode=0o700,exist_ok=True)
    # The config disk is host-authored: -t ext4 keeps the host from choosing another filesystem
    # parser; every read below also refuses a symbolic link.
    subprocess.run(
        [
            "mount",
            "-o",
            "ro,nosuid,nodev,noexec,nosymfollow",
            "-t",
            "ext4",
            "/dev/disk/by-label/tdx-config",
            str(transport),
        ],
        check=True,
        capture_output=True,
    )
    try:
        startup_status("boot.claims")
        verified,network=consume_config(transport,measured)
    finally:subprocess.run(["umount",str(transport)],check=True,capture_output=True)
    (run/"verified.json").write_bytes(canonical(verified));(run/"verified.json").chmod(0o600)
    Path("/run/netplan").mkdir(mode=0o755,exist_ok=True)
    Path("/run/netplan/60-chutes-vm.yaml").write_text(network)
    startup_status("boot.network")
    subprocess.run(["netplan","generate"],check=True,capture_output=True,timeout=15)
    startup_status("boot.ready")
