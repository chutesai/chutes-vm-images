"""Native-placement pieces for the chute-runner deploy suites.

The runtime policy is the frozen ``launch_jwt_v2.json`` cpu_cord vector's and the container's
resource arguments are the real ``RuntimeResources.container_args``; only the system seams
(placement directories, verification, writable-layer quota, the placement relay, the ingress gate,
private mounts, log shipping and telemetry) are stubbed, and every absolute root a deploy or stop
writes is redirected into ``tmp_path``.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

from chutes_agent import (
    custody_recipient,
    egress,
    ingress_gate,
    mounts,
    runtime_resources,
)

LAUNCH_FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "launch_jwt_v2.json"
# The 64-hex ID ``podman image inspect`` reports for the pulled image (the managed-image ledger).
IMAGE_ID = "e" * 64
ENROLLMENT_GENERATION = 1
PLACEMENT_GENERATION = 1


def _cpu_cord_claims() -> dict:
    return json.loads(LAUNCH_FIXTURE.read_text("ascii"))["vectors"]["cpu_cord"][
        "claims"
    ]


def native_token_claims(**overrides) -> dict:
    """The native-placement claims a launch token carries (``LaunchSigner.token`` extras)."""
    claims = _cpu_cord_claims()
    return {
        "enrollment_generation": ENROLLMENT_GENERATION,
        "placement_generation": PLACEMENT_GENERATION,
        "runtime_policy": claims["runtime_policy"],
        "runtime_policy_sha256": claims["runtime_policy_sha256"],
        "custody_context": None,
        "code_sha256": "c" * 64,
        "mount_declarations": [],
        "egress_policy": claims["egress_policy"],
        **overrides,
    }


def native_body_fields(server_id: str, config_id) -> dict:
    """The native-placement fields of the deploy body that must agree with the token."""
    return {
        "server_id": server_id,
        "operation_id": f"op-{config_id}",
        "enrollment_generation": ENROLLMENT_GENERATION,
        "placement_generation": PLACEMENT_GENERATION,
        "custody": None,
        "mounts": [],
    }


def stop_body(server_id: str, config_id: str) -> dict:
    """The identity a validator ``stop_instance`` carries for a native placement."""
    return {
        "config_id": config_id,
        "server_id": server_id,
        "enrollment_generation": ENROLLMENT_GENERATION,
        "placement_generation": PLACEMENT_GENERATION,
        "operation_id": f"op-{config_id}",
    }


class _NoQuota:
    """``RuntimeResources``' project-quota seam (the scratch here is not an ext4 prjquota mount)."""

    def read(self, _project):
        return {"limit_bytes": 0, "used_bytes": 0, "inodes": 0, "inode_limit": 0}


class Resources(runtime_resources.RuntimeResources):
    """The real ``RuntimeResources`` on the test scratch; ``prepare`` creates the placement
    directories only."""

    def __init__(self, launch, scratch, **_kwargs):
        super().__init__(
            launch,
            scratch,
            quota=_NoQuota(),
            cgroup_root=str(Path(scratch).parent / "cgroup"),
        )

    def prepare(self):
        for name in ("workload", "cache", "logs"):
            (self.root / name).mkdir(parents=True, exist_ok=True)
        self.state_root.mkdir(parents=True, exist_ok=True)

    def bind_writable_layer(self, _inspect):
        return None

    def verify(self):
        return {
            "policy_sha256": self.policy_sha256,
            "policy_verified": True,
            "quotas": {},
        }


class Mounts:
    """``PlacementMounts`` for a launch that declares no private mount."""

    def __init__(self, _runner, launch, _run):
        self.declarations = []
        self.launch = dict(launch)

    async def prepare_roots(self):
        return []

    async def install(self, *_args):
        return None

    async def stop(self):
        return None


class Relay:
    """``PlacementEgress``: records the measured ingress gate the deploy starts."""

    def __init__(self, launch, _config, _run, **kwargs):
        self.launch = dict(launch)
        self.kwargs = dict(kwargs)
        self.mount_bootstrap = None
        self.gate = None
        self.closed = None

    async def start(self):
        return None

    def container_args(self):
        return []

    async def start_gate(self, **kwargs):
        self.gate = dict(kwargs)

    async def observe(self):
        return {"policy_verified": True, "egress_policy_sha256": "f" * 64}

    async def close(self, *, container_absent):
        self.closed = container_absent


class Started:
    """``NativeLogCollector`` / ``NativeTelemetry``."""

    def __init__(self, *_args, **_kwargs):
        pass

    def start(self):
        return None

    async def close(self):
        return None


@contextlib.contextmanager
def native_runtime(tmp_path):
    """Patch the native runtime collaborators and redirect their roots into ``tmp_path``."""
    root = Path(tmp_path)
    mask_root = root / "mask-sys"
    mask_root.mkdir(parents=True, exist_ok=True)
    with (
        patch.object(
            runtime_resources, "NATIVE_RUNTIME_STATE_ROOT", root / "run-native-runtime"
        ),
        patch.object(custody_recipient, "ROOT", root / "run-chutes-agent" / "secrets"),
        patch.object(custody_recipient, "CAPABILITY_ROOT", root / "run-chutes-custody"),
        patch.object(mounts, "SESSION_ROOT", root / "run-chutes-mounts"),
        patch.object(egress, "ROOT", root / "run-chutes-egress"),
        patch.object(
            ingress_gate, "GATE_CREDENTIAL_ROOT", root / "run-chutes-ingress-gate"
        ),
        patch("chutes_agent.runtime_resources.RuntimeResources", Resources),
        patch("chutes_agent.mounts.PlacementMounts", Mounts),
        patch("chutes_agent.egress.PlacementEgress", Relay),
        patch("chutes_agent.native_logs.NativeLogCollector", Started),
        patch("chutes_agent.native_telemetry.NativeTelemetry", Started),
        # The device-path masks read this sysfs root, never the host's.
        patch("chutes_agent.workload_masks.SYS_ROOT", str(mask_root)),
    ):
        yield


class Podman:
    """Answers the guest commands of a native deploy and stop; everything else succeeds empty.

    ``container exists`` follows the created/removed container, ``image inspect`` names the
    pulled image, ``inspect`` returns one (stopped) container, and ``ps -a``, ``network ls`` and
    ``nft -j list tables`` list nothing (an abandoned placement's network has nothing to retire).
    """

    def __init__(self):
        self.containers: set[str] = set()

    def answer(self, cmd):
        verb = list(cmd[1:3])
        if cmd[:4] == ["nft", "-j", "list", "tables"]:
            return 0, json.dumps({"nftables": []}), ""
        if verb == ["network", "ls"]:
            return 0, "[]", ""
        if verb == ["container", "exists"]:
            return (0 if cmd[3] in self.containers else 1), "", ""
        if verb == ["image", "inspect"]:
            return 0, IMAGE_ID + "\n", ""
        if verb == ["ps", "-a"]:
            return 0, "[]", ""
        if cmd[1:2] == ["inspect"]:
            return 0, json.dumps([{"State": {"Running": False}}]), ""
        if cmd[1:2] == ["rm"]:
            self.containers.discard(cmd[-1])
            return 0, "", ""
        if len(cmd) > 2 and cmd[2] == "create":
            self.containers.add(cmd[cmd.index("--name") + 1])
            return 0, "", ""
        return 0, "", ""


def podman_mock() -> AsyncMock:
    """An ``_run`` double answering like ``Podman`` (no subprocess, no pull)."""
    podman = Podman()

    async def run(cmd, *_args, **_kwargs):
        return podman.answer(cmd)

    return AsyncMock(side_effect=run)


def created_containers(calls) -> list[list]:
    """Every workload container command (``podman --cgroup-manager=cgroupfs create ...``)."""
    return [list(call) for call in calls if len(call) > 2 and call[2] == "create"]


def workload_container(calls) -> list:
    """The one workload container command of a deploy."""
    created = created_containers(calls)
    assert len(created) == 1, created
    return created[0]


def container_created(calls) -> bool:
    """Whether a workload container was created or started.

    That is ``create`` after the global ``--cgroup-manager`` option, ``start``, or a
    ``podman run`` with or without that option.
    """
    return any(
        call[1:2] in (["start"], ["run"])
        or (len(call) > 2 and call[2] in ("create", "run"))
        for call in calls
    )


def container_started(calls) -> bool:
    """Whether any image pull ran or a workload container was created or started."""
    calls = [list(call) for call in calls]
    return any(call[1:2] == ["pull"] for call in calls) or container_created(calls)
