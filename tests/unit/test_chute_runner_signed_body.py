"""The unsigned ``deploy_chute`` body never decides what the agent pulls, verifies, publishes or
hands to the chute; the signed launch token does.

The tests drive the real ``ChuteRunner.deploy`` with only the runtime collaborators and the
podman/cosign seams stubbed; every refusal happens before ``podman pull``.
"""

import base64
import contextlib
import json
import stat
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from chutes_agent import ingress_policy
from chutes_agent import runner as runner_mod
from chutes_agent import workload_credentials as wc
from chutes_agent.runner import ChuteRunner

from tests.unit.test_chute_runner_peer_env import DIGEST, SERVER_ID, _cpu_config

LAUNCH_FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "launch_jwt_v2.json"
VALID_SS58 = "5Dt7HZ7Zpw4DppPxFM7Ke3Cm7sDAWhsZXmM5ZAmE7dSVJbcQ"
OTHER_SS58 = "5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty"
IMAGE_ID = "sha256:" + "e" * 64


def _fixture() -> dict:
    return json.loads(LAUNCH_FIXTURE.read_text("ascii"))


def _native_placement() -> tuple[dict, dict]:
    """(token extras, body extras) for the native-placement fields ``_verified_launch_identity``
    requires; the runtime policy is the frozen cpu_cord vector's.
    """
    claims = _fixture()["vectors"]["cpu_cord"]["claims"]
    token_extra = {
        "enrollment_generation": 1,
        "placement_generation": 1,
        "runtime_policy": claims["runtime_policy"],
        "runtime_policy_sha256": claims["runtime_policy_sha256"],
        "custody_context": None,
        "code_sha256": "c" * 64,
        "mount_declarations": [],
        "egress_policy": claims["egress_policy"],
    }
    body_extra = {
        "server_id": SERVER_ID,
        "enrollment_generation": 1,
        "placement_generation": 1,
        "custody": None,
        "mounts": [],
    }
    return token_extra, body_extra


def _token(launch_signer, config_id="config-1", **claims) -> str:
    token_extra, _body_extra = _native_placement()
    return launch_signer.token(
        config_id=config_id, server_id=SERVER_ID, **{**token_extra, **claims}
    )


def _body(launch_signer, config_id="config-1", *, token=None, **overrides) -> dict:
    """A deploy body that agrees with ``LaunchSigner.token``'s dispatch defaults."""
    _token_extra, body_extra = _native_placement()
    body = {
        "config_id": config_id,
        "chute_id": "chute-1",
        "operation_id": f"op-{config_id}",
        "image": "docker.io/org/image:tag",
        "image_digest": DIGEST,
        "registry": "registry.test",
        "registry_insecure": False,
        "token": token or _token(launch_signer, config_id),
        "validator": "validator-hotkey",
        "ref_str": "app:chute",
        "ports": {"primary": 8000, "logging": 8001},
        "job_ports": [],
        "tee": True,
        **body_extra,
    }
    body.update(overrides)
    return body


class _Resources:
    """Stand-in for RuntimeResources (quota/cgroup work is outside this test's subject)."""

    def __init__(self, launch, scratch, **_kwargs):
        self.identity = {
            key: launch[key]
            for key in (
                "server_id",
                "config_id",
                "enrollment_generation",
                "placement_generation",
                "operation_id",
            )
        }
        self.policy_sha256 = launch["runtime_policy_sha256"]
        self.root = Path(scratch) / "native-runtime" / launch["config_id"]
        # The control state root lives on guest-memory tmpfs (patched per test).
        from chutes_agent import runtime_resources

        self.state_root = (
            Path(runtime_resources.NATIVE_RUNTIME_STATE_ROOT) / launch["config_id"]
        )

    def prepare(self):
        # The real prepare() creates the runtime roots; _record_managed_image writes the
        # managed-image ledger into the tmpfs state root.
        self.root.mkdir(parents=True, exist_ok=True)
        self.state_root.mkdir(parents=True, exist_ok=True)

    def container_args(self):
        return []

    def bind_writable_layer(self, _inspect):
        return None

    def verify(self):
        return {"policy_verified": True}


class _Mounts:
    def __init__(self, _runner, launch, _run):
        self.declarations = []
        self.launch = dict(launch)

    async def prepare_roots(self):
        return []

    async def install(self, *_args):
        return None


class _Relay:
    def __init__(self, launch, _config, _run, **_kwargs):
        self.launch = dict(launch)
        self.mount_bootstrap = None
        self.kwargs = dict(_kwargs)
        self.gate = None

    async def start(self):
        return None

    def container_args(self):
        return []

    async def start_gate(self, **kwargs):
        # The measured ingress gate is started with the signed ports.
        self.gate = dict(kwargs)

    async def observe(self):
        return {"policy_verified": True, "egress_policy_sha256": "f" * 64}


class _Started:
    def __init__(self, *_args, **_kwargs):
        pass

    def start(self):
        return None


class IngressPlane:
    """The measured in-guest ingress plane every agent-bearing image carries (the runner has no
    marker-less path): records the deploy's base-table and overlay
    checks, runs the fence's preflight (the provisioned-boot refusal and the owner store) as
    ``wg_peers.fence_placement`` does, and records the installed job ports and the cleanup.
    """

    def __init__(self):
        self.calls: list[tuple] = []

    async def verify_base_policy(self, *_args, **_kwargs):
        self.calls.append(("verify_base_policy",))
        return {}

    async def verify_overlay_address(self, *_args, **kwargs):
        self.calls.append(("verify_overlay_address", kwargs.get("overlay_ip")))

    async def fence_placement(self, _path, _iface, config_id, *, preflight, **_kwargs):
        preflight()
        self.calls.append(("fence_placement", config_id))

    async def apply_workload_rules(self, job_ports, **_kwargs):
        self.calls.append(("apply_workload_rules", tuple(job_ports)))

    async def flush_all(self, *_args, **_kwargs):
        self.calls.append(("flush_all",))

    async def record_volume_custody(self, _path, config_id, generation, volume):
        self.calls.append(("record_volume_custody", config_id, generation, volume))

    async def clear_volume_custody(self, _path, config_id=None):
        self.calls.append(("clear_volume_custody", config_id))
        return False

    async def clear_workload_rules(self, *_args, **_kwargs):
        self.calls.append(("clear_workload_rules",))

    def _targets(self):
        return (
            (runner_mod.ingress_policy, "verify_base_policy"),
            (runner_mod.ingress_policy, "verify_overlay_address"),
            (runner_mod.ingress_policy, "apply_workload_rules"),
            (runner_mod.ingress_policy, "clear_workload_rules"),
            (runner_mod.wg_peers, "fence_placement"),
            (runner_mod.wg_peers, "flush_all"),
            (runner_mod.wg_peers, "record_volume_custody"),
            (runner_mod.wg_peers, "clear_volume_custody"),
        )

    def patches(self):
        return tuple(
            patch.object(module, name, getattr(self, name))
            for module, name in self._targets()
        )

    def install(self, monkeypatch):
        for module, name in self._targets():
            monkeypatch.setattr(module, name, getattr(self, name))


class Harness:
    """Records every ``_run`` argv; answers the podman inspections the deploy path needs."""

    def __init__(self, tmp_path, attested_identity, launch_signer, **config_overrides):
        tmp_path.mkdir(parents=True, exist_ok=True)
        self.tmp_path = tmp_path
        self.calls: list[list] = []
        self.config = _cpu_config(
            tmp_path,
            attested_identity,
            launch_signer,
            CHUTES_OWNER_STORE_ROOT=str(tmp_path / "owner"),
            PROVISION_SENTINEL=str(tmp_path / "provision-sentinel"),
            **config_overrides,
        )
        self.runner = ChuteRunner(
            self.config, None, SERVER_ID, owner_hotkey="miner-hotkey"
        )
        self.resolve_digest = AsyncMock()
        self.cosign = AsyncMock()
        self.ingress = IngressPlane()
        # The placement relay: ``_Relay`` (looked up at deploy) unless a test sets the real
        # ``PlacementEgress`` here.
        self.relay_class = None
        # The device-path mask helper reads this sysfs root, never the host's (an
        # empty tree by default: no PCI root, only the colon-free masks).
        self.mask_sys_root = tmp_path / "mask-sys"
        self.mask_sys_root.mkdir(exist_ok=True)

    async def run(self, cmd, *_args, **_kwargs):
        self.calls.append(list(cmd))
        if cmd[1:4] == ["image", "inspect", "--format"]:
            return 0, IMAGE_ID, ""
        if cmd[1] == "inspect":
            return 0, json.dumps([{}]), ""
        return 0, "", ""

    async def deploy(self, body, *, resolved_digest=None):
        registry = body.get("registry") or "registry.test"
        repository = body["image"].split("@", 1)[0].rsplit(":", 1)[0].lower()
        first = repository.split("/")[0]
        qualified = "/" in repository and ("." in first or ":" in first)
        prefix = "" if qualified else f"{registry}/"
        digest = resolved_digest or body.get("image_digest") or DIGEST
        self.resolve_digest.return_value = f"{prefix}{repository}@{digest}"
        patchers = (
            patch("chutes_agent.runner._run", self.run),
            # This harness's own tmpfs control-state root (the scratch it models is its own).
            patch(
                "chutes_agent.runtime_resources.NATIVE_RUNTIME_STATE_ROOT",
                self.tmp_path / "run-native-runtime",
            ),
            patch("chutes_agent.runtime_resources.RuntimeResources", _Resources),
            patch("chutes_agent.mounts.PlacementMounts", _Mounts),
            patch("chutes_agent.egress.PlacementEgress", self.relay_class or _Relay),
            patch("chutes_agent.native_logs.NativeLogCollector", _Started),
            patch("chutes_agent.native_telemetry.NativeTelemetry", _Started),
            patch("chutes_agent.workload_masks.SYS_ROOT", str(self.mask_sys_root)),
            patch.object(self.runner, "_resolve_digest", self.resolve_digest),
            patch.object(self.runner, "_cosign_verify", self.cosign),
            patch.object(
                self.runner, "_external_host", AsyncMock(return_value="203.0.113.10")
            ),
            *self.ingress.patches(),
        )
        with contextlib.ExitStack() as stack:
            for patcher in patchers:
                stack.enter_context(patcher)
            return await self.runner.deploy(body)

    def pulls(self):
        return [call for call in self.calls if call[1:2] == ["pull"]]

    def podman_run(self):
        """The workload container command (``podman --cgroup-manager=cgroupfs create ...``)."""
        runs = [call for call in self.calls if call[2:3] == ["create"]]
        assert len(runs) == 1, self.calls
        return runs[0]

    def delegation_records(self):
        directory = self.tmp_path / "delegations"
        return sorted(directory.glob("*.json")) if directory.is_dir() else []


@pytest.fixture
def harness_env(monkeypatch, tmp_path):
    monkeypatch.setattr(runner_mod, "_scratch_is_mounted", lambda _path: True)
    monkeypatch.setattr(runner_mod, "_owner_authorized_keys", lambda _user: None)
    monkeypatch.setattr(runner_mod, "JOBSSH_BRIDGE_ROOT", str(tmp_path / "jobssh"))
    # native-runtime control state lives on the agent's tmpfs (/run/chutes-agent);
    # tests route it into tmp_path and never touch the host's /run.
    from chutes_agent import runtime_resources

    monkeypatch.setattr(
        runtime_resources, "NATIVE_RUNTIME_STATE_ROOT", tmp_path / "run-native-runtime"
    )


def _publishes(podman_run):
    return [v for i, v in enumerate(podman_run) if i > 0 and podman_run[i - 1] == "-p"]


def _argv_after(podman_run, flag):
    return podman_run[podman_run.index(flag) + 1]


# --- positive path: the signed values drive pull, cosign, ports, reservations and argv -----------


@pytest.mark.asyncio
async def test_consistent_body_deploys_from_the_signed_values(
    harness_env, tmp_path, attested_identity, launch_signer
):
    """The happy path: pull names the signed repository@digest, cosign runs secure, the ingress
    gate takes the signed chute ports and the argv carries the signed ref_str/validator.
    """
    harness = Harness(tmp_path, attested_identity, launch_signer)
    body = _body(launch_signer)
    result = await harness.deploy(body)
    assert result["status"] == "deployed" and result["container"] == "chute-config-1"
    (pull,) = harness.pulls()
    assert pull[-1] == "docker.io/org/image@" + DIGEST
    assert "--tls-verify=false" not in pull
    harness.cosign.assert_awaited_once()
    assert harness.cosign.await_args.kwargs["insecure"] is False
    podman_run = harness.podman_run()
    # No chute port is published; the measured ingress gate listens on the signed ports with the
    # signed validator ss58 and the miner's ss58 (the runner's owner_hotkey), and serves TLS with
    # the placement's measured leaf G while the chute holds the container leaf W.
    assert _publishes(podman_run) == []
    relay = harness.runner._egress["config-1"]
    assert relay.gate == {
        "ports": {"primary": 8000, "logging": 8001},
        "validator_ss58": "validator-hotkey",
        "miner_ss58": "miner-hotkey",
    }
    assert relay.kwargs["container_leaf_cert"] != relay.kwargs["cert_pem"]
    assert _argv_after(podman_run, "run") == "app:chute"
    assert _argv_after(podman_run, "--validator-ss58") == "validator-hotkey"
    assert _argv_after(podman_run, "--miner-ss58") == "miner-hotkey"
    # The launch dict handed to every consumer carries the signed values.
    launch = harness.runner._statement_launches["config-1"]
    verified = harness.runner._verified_launch_identity(body)
    assert {claim: launch[claim] for claim in wc.DISPATCH_CLAIM_NAMES} == {
        claim: verified[claim] for claim in wc.DISPATCH_CLAIM_NAMES
    }


@pytest.mark.asyncio
async def test_validator_ss58_comes_from_the_signed_token(
    harness_env, tmp_path, attested_identity, launch_signer
):
    """Token validator_ss58=5VALID..., body validator=5EVIL... -> refused (matching
    ``validator_ss58``) before any podman call; matching body -> argv --validator-ss58 5VALID...
    """
    harness = Harness(tmp_path, attested_identity, launch_signer)
    token = _token(launch_signer, validator_ss58=VALID_SS58)
    with pytest.raises(
        RuntimeError, match="differs from the signed launch: .*validator_ss58"
    ):
        await harness.deploy(_body(launch_signer, token=token, validator=OTHER_SS58))
    assert harness.calls == []

    await harness.deploy(_body(launch_signer, token=token, validator=VALID_SS58))
    assert _argv_after(harness.podman_run(), "--validator-ss58") == VALID_SS58


@pytest.mark.asyncio
async def test_baked_validator_identity_must_match_the_signed_value(
    harness_env, tmp_path, attested_identity, launch_signer
):
    """An image that bakes CHUTES_VALIDATOR_SS58 / CHUTES_VALIDATOR_REGISTRY refuses a
    launch whose signed values differ from the measured identity even when body and token agree.
    """
    harness = Harness(
        tmp_path,
        attested_identity,
        launch_signer,
        CHUTES_VALIDATOR_SS58=VALID_SS58,
        CHUTES_VALIDATOR_REGISTRY="registry.test",
    )
    token = _token(launch_signer, validator_ss58=OTHER_SS58)
    with pytest.raises(
        RuntimeError, match="differs from the measured validator identity"
    ):
        await harness.deploy(_body(launch_signer, token=token, validator=OTHER_SS58))
    token = _token(launch_signer, validator_ss58=VALID_SS58, registry="other.test")
    with pytest.raises(
        RuntimeError, match="differs from the measured validator registry"
    ):
        await harness.deploy(
            _body(
                launch_signer, token=token, validator=VALID_SS58, registry="other.test"
            )
        )
    assert harness.calls == []
    token = _token(launch_signer, validator_ss58=VALID_SS58)
    await harness.deploy(_body(launch_signer, token=token, validator=VALID_SS58))
    assert harness.pulls()


# --- The signed digest is the only pin, compared before cosign and before the leaf ----


@pytest.mark.asyncio
async def test_cpu_deploy_refuses_body_image_that_differs_from_signed_digest(
    harness_env, tmp_path, attested_identity, launch_signer
):
    """Genuine token (digest aaa...), a body naming another cosign-signed image_digest bbb... with
    registry_insecure and tee flipped -> refused before podman pull."""
    harness = Harness(tmp_path, attested_identity, launch_signer)
    body = _body(
        launch_signer,
        image_digest="sha256:" + "b" * 64,
        registry_insecure=True,
        tee=False,
    )
    with pytest.raises(
        RuntimeError,
        match="differs from the signed launch: registry_insecure, container_manifest_digest, tee",
    ):
        await harness.deploy(body)
    assert harness.calls == [] and harness.pulls() == []


@pytest.mark.asyncio
async def test_cpu_deploy_compares_pulled_digest_with_signed_value_before_cosign_and_leaf(
    harness_env, tmp_path, attested_identity, launch_signer
):
    """Body consistent, the registry serves ccc... for the pull -> RuntimeError naming the signed
    digest, cosign never awaited, no delegation record written."""
    harness = Harness(tmp_path, attested_identity, launch_signer)
    with pytest.raises(RuntimeError, match="does not match validator-pinned " + DIGEST):
        await harness.deploy(_body(launch_signer), resolved_digest="sha256:" + "c" * 64)
    harness.cosign.assert_not_awaited()
    assert harness.delegation_records() == []
    assert not [call for call in harness.calls if call[1:2] in (["create"], ["run"])]


@pytest.mark.asyncio
async def test_insecure_registry_still_pulls_exact_signed_digest(
    harness_env, tmp_path, attested_identity, launch_signer
):
    """Signed registry_insecure=True on a registry-relative repository: the direct pull names the
    signed registry and the signed digest (a tag is never the pin), cosign runs insecure, and the
    exact-digest gate still applies."""
    harness = Harness(tmp_path, attested_identity, launch_signer)
    token = _token(
        launch_signer,
        registry="dev-registry.test:5000",
        registry_insecure=True,
        container_repository="org/image",
    )
    body = _body(
        launch_signer,
        token=token,
        image="org/image:tag",
        registry="dev-registry.test:5000",
        registry_insecure=True,
    )
    await harness.deploy(body)
    (pull,) = harness.pulls()
    assert pull[-1] == "dev-registry.test:5000/org/image@" + DIGEST
    assert "--tls-verify=false" in pull
    assert harness.cosign.await_args.kwargs["insecure"] is True

    harness = Harness(tmp_path / "second", attested_identity, launch_signer)
    with pytest.raises(RuntimeError, match="does not match validator-pinned " + DIGEST):
        await harness.deploy(body, resolved_digest="sha256:" + "c" * 64)
    harness.cosign.assert_not_awaited()
    assert harness.delegation_records() == []


# --- Every other body field is compared with the token ------------------------


@pytest.mark.parametrize(
    "field, value, claim",
    [
        ("registry", "evil.example", "registry"),
        ("registry_insecure", True, "registry_insecure"),
        ("registry_insecure", 0, "registry_insecure"),
        ("image", "docker.io/evil/image:tag", "container_repository"),
        ("image", "org/image:tag", "container_repository"),
        ("image", "host.test:5000/org/image", "container_repository"),
        ("image_digest", "sha256:" + "b" * 64, "container_manifest_digest"),
        ("ref_str", "evil:chute", "ref_str"),
        ("ports", {"primary": 8000, "logging": 8001, "attestation": 8002}, "ports"),
        ("ports", {"primary": 9000, "logging": 8001}, "ports"),
        ("job_ports", [{"port": 8888, "proto": "tcp"}], "job_ports"),
        ("validator", OTHER_SS58, "validator_ss58"),
        ("tee", False, "tee"),
        ("tee", "true", "tee"),
        ("registry", None, "registry"),
        ("registry_insecure", None, "registry_insecure"),
        ("image_digest", None, "container_manifest_digest"),
        ("validator", None, "validator_ss58"),
        ("ports", None, "ports"),
        ("job_ports", None, "job_ports"),
        ("tee", None, "tee"),
    ],
)
@pytest.mark.asyncio
async def test_every_body_field_that_differs_from_the_token_is_refused_before_any_pull(
    harness_env, tmp_path, attested_identity, launch_signer, field, value, claim
):
    harness = Harness(tmp_path, attested_identity, launch_signer)
    body = _body(launch_signer)
    if value is None:
        del body[field]  # a missing body key is a mismatch, never a default
    else:
        body[field] = value
    with pytest.raises(
        RuntimeError, match=f"differs from the signed launch: .*{claim}"
    ):
        await harness.deploy(body)
    assert harness.calls == []


@pytest.mark.parametrize(
    "image, repository",
    [
        ("docker.io/org/image:tag", "docker.io/org/image"),
        ("Docker.io/Org/Image:Tag", "docker.io/org/image"),
        ("org/image", "org/image"),
        ("org/image@" + DIGEST, "org/image"),
        ("host.test:5000/org/image", "host.test:5000/org/image"),
        ("host.test:5000/org/image:tag", "host.test:5000/org/image"),
        ("host.test:5000/org/image@" + DIGEST, "host.test:5000/org/image"),
        ("host.test:5000/org/image:tag@" + DIGEST, "host.test:5000/org/image"),
    ],
)
def test_image_repository_strips_a_tag_only_when_the_last_colon_starts_a_tag(
    image, repository
):
    """``rsplit(":", 1)`` would turn an untagged port-qualified reference into
    its host; the text after the last ``:`` is a tag only when it carries no ``/``."""
    assert runner_mod._image_repository(image) == repository


@pytest.mark.asyncio
async def test_port_qualified_untagged_body_image_matches_the_signed_repository(
    harness_env, tmp_path, attested_identity, launch_signer
):
    """A signed registry-qualified repository with a port and a body image that carries no tag
    (or a tag) is not a mismatch; the pull still names the signed repository @ digest.
    """
    repository = "host.test:5000/org/image"
    token = _token(launch_signer, container_repository=repository)
    for image in (repository, repository + ":tag"):
        harness = Harness(
            tmp_path / image.replace(":", "_"), attested_identity, launch_signer
        )
        await harness.deploy(_body(launch_signer, token=token, image=image))
        (pull,) = harness.pulls()
        assert pull[-1] == repository + "@" + DIGEST


@pytest.mark.asyncio
async def test_signed_ports_and_job_ports_drive_publication_and_reservations(
    harness_env, tmp_path, attested_identity, launch_signer
):
    """The ingress gate takes the signed chute ports (none is published); a signed job port
    colliding with a signed chute port is refused (reserved_ports over the signed dict); a signed
    job port is published from the signed list.
    """
    harness = Harness(tmp_path, attested_identity, launch_signer)
    ports = {"primary": 8000, "logging": 8001, "attestation": 8002}
    token = _token(launch_signer, ports=ports)
    await harness.deploy(_body(launch_signer, token=token, ports=ports))
    # The gate takes the signed ports; nothing is published.
    assert _publishes(harness.podman_run()) == []
    assert harness.runner._egress["config-1"].gate["ports"] == ports

    collision = [{"port": 8002, "proto": "tcp"}]
    harness = Harness(tmp_path / "collision", attested_identity, launch_signer)
    token = _token(launch_signer, "config-2", ports=ports, job_ports=collision)
    with pytest.raises(RuntimeError, match="collides with a reserved chute port"):
        await harness.deploy(
            _body(
                launch_signer, "config-2", token=token, ports=ports, job_ports=collision
            )
        )
    assert harness.pulls() == []

    job_ports = [{"port": 8888, "proto": "http"}]
    harness = Harness(tmp_path / "job", attested_identity, launch_signer)
    token = _token(launch_signer, "config-3", job_ports=job_ports)
    await harness.deploy(
        _body(launch_signer, "config-3", token=token, job_ports=job_ports)
    )
    podman_run = harness.podman_run()
    # On the owner overlay address only (no loopback path).
    assert _publishes(podman_run) == ["10.66.0.1:8888:8888/tcp"]
    assert ("apply_workload_rules", ((8888, "http"),)) in harness.ingress.calls
    assert "CHUTES_PORT_HTTP_8888=8888" in podman_run
    # reserved_ports reads the verified launch dict (its ports are the signed ones).
    assert ingress_policy.reserved_ports({"ports": ports}) == frozenset(
        {8000, 8001, 8002}
    )


@pytest.mark.asyncio
async def test_the_signed_owner_key_is_seeded_and_mounted_read_only(
    harness_env, tmp_path, attested_identity, launch_signer
):
    """The signed owner key (never the body's) is seeded into the placement's owner store by the
    fence's preflight, and the container gets the managed flag, that store as a read-only mount
    and its job port on the owner overlay address only.
    """
    harness = Harness(tmp_path, attested_identity, launch_signer)
    key = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAISignedOwnerKeyFixture owner@fixture"
    job_ports = [{"port": 8888, "proto": "http"}]
    token = _token(
        launch_signer,
        "config-4",
        job_ports=job_ports,
        ssh_enabled=True,
        owner_ssh_public_key=key,
    )
    await harness.deploy(
        _body(
            launch_signer,
            "config-4",
            token=token,
            job_ports=job_ports,
            ssh_enabled=False,
            owner_ssh_public_key="ssh-ed25519 AAAAbodyKeyNeverUsed body@fixture",
        )
    )
    store = tmp_path / "owner" / "config-4" / "authorized_keys"
    assert store.read_text() == key + "\n"
    assert stat.S_IMODE(store.stat().st_mode) == 0o644
    assert (store.parent / ".provisioned").is_file()
    calls = harness.ingress.calls
    # The store is seeded inside the fence, before the rules and the container.
    assert calls.index(("fence_placement", "config-4")) < calls.index(
        ("apply_workload_rules", ((8888, "http"),))
    )
    podman_run = harness.podman_run()
    assert "CHUTES_SSH_AUTHORIZED_KEYS_MANAGED=1" in podman_run
    assert f"{store}:/run/chutes-jobssh/authorized_keys:ro" in podman_run
    assert _publishes(podman_run) == ["10.66.0.1:8888:8888/tcp"]


# --- Malformed or untyped tokens never reach the body comparison ----------------------


@pytest.mark.parametrize(
    "claim, value",
    [
        ("validator_ss58", ""),
        ("validator_ss58", None),
        ("registry", ""),
        ("registry_insecure", "false"),
        ("container_repository", "Docker.io/Org/Image"),
        ("container_repository", ""),
        ("container_manifest_digest", "sha256:short"),
        ("container_manifest_digest", "b" * 64),
        ("ref_str", "Bad Ref"),
        ("ref_str", "app"),
        ("ports", {"primary": 8000}),
        ("ports", {"primary": 8000, "logging": "8001"}),
        ("ports", {"primary": 8000, "logging": 8001, "extra": 1}),
        ("ports", [8000, 8001]),
        ("job_ports", [{"port": 8888}]),
        ("job_ports", [{"port": "8888", "proto": "tcp"}]),
        ("job_ports", {"port": 8888, "proto": "tcp"}),
    ],
)
@pytest.mark.asyncio
async def test_malformed_signed_dispatch_claims_are_refused(
    harness_env, tmp_path, attested_identity, launch_signer, claim, value
):
    harness = Harness(tmp_path, attested_identity, launch_signer)
    token = _token(launch_signer, **{claim: value})
    body = _body(launch_signer, token=token)
    with pytest.raises(RuntimeError, match=f"missing or malformed: .*{claim}"):
        await harness.deploy(body)
    assert harness.calls == []


@pytest.mark.asyncio
async def test_untyped_or_foreign_purpose_token_is_refused_before_any_pull(
    harness_env, tmp_path, attested_identity, launch_signer
):
    harness = Harness(tmp_path, attested_identity, launch_signer)
    untyped = _token(launch_signer)
    header_b64, payload_b64, _sig = untyped.split(".")
    assert (
        json.loads(base64.urlsafe_b64decode(header_b64 + "=="))["typ"]
        == wc.LAUNCH_JWT_TYP
    )
    token_extra, _ = _native_placement()
    plain_jwt = launch_signer.token(
        config_id="config-1",
        server_id=SERVER_ID,
        header={"alg": "ES256", "typ": "JWT"},
        **token_extra,
    )
    with pytest.raises(RuntimeError, match="type is not chutes-launch"):
        await harness.deploy(_body(launch_signer, token=plain_jwt))
    provision = _token(launch_signer, purpose="provision")
    with pytest.raises(RuntimeError, match="purpose is not launch"):
        await harness.deploy(_body(launch_signer, token=provision))
    foreign = _token(launch_signer, aud="chutes-provision")
    with pytest.raises(RuntimeError, match="audience is not chutes-launch"):
        await harness.deploy(_body(launch_signer, token=foreign))
    assert harness.calls == []


# --- The frozen vectors' bodies and tokens agree under the runner's comparison ------


def test_frozen_fixture_bodies_agree_with_their_tokens():
    """The fixture's deploy bodies (rendered by the Chutes validator from the same dispatch object)
    pass the runner's body-vs-token comparison and yield exactly the fixture's dispatch claims.
    """
    fixture = _fixture()
    runner = ChuteRunner.__new__(ChuteRunner)
    runner.config = SimpleNamespace(validator_ss58=None, validator_registry=None)
    for name, vector in fixture["vectors"].items():
        assert (
            runner._signed_dispatch(vector["claims"], vector["deploy_body"])
            == vector["dispatch"]
        ), name
    # A baked identity equal to the fixture's is accepted; a different one is refused.
    runner.config = SimpleNamespace(
        validator_ss58=fixture["inputs"]["validator_ss58"],
        validator_registry="registry.chutes.ai",
    )
    vector = fixture["vectors"]["cpu_job"]
    assert runner._signed_dispatch(vector["claims"], vector["deploy_body"])[
        "job_ports"
    ] == [
        {"port": 8888, "proto": "tcp"},
        {"port": 9999, "proto": "udp"},
    ]
    runner.config = SimpleNamespace(validator_ss58=OTHER_SS58, validator_registry=None)
    with pytest.raises(RuntimeError, match="measured validator identity"):
        runner._signed_dispatch(vector["claims"], vector["deploy_body"])


def test_signed_dispatch_never_reads_the_body_for_its_values():
    """Source check: after verification the runner's consumers read ``launch[...]``; the body's
    signed-claim fields are read only inside ``_signed_dispatch`` and ``_validate_gpu_deploy``."""
    import inspect
    import re as _re

    source = inspect.getsource(runner_mod)
    guarded = (
        "validator",
        "ref_str",
        "image_digest",
        "registry",
        "registry_insecure",
        "ports",
        "job_ports",
    )
    allowed = {
        name: inspect.getsource(getattr(ChuteRunner, name))
        for name in ("_signed_dispatch", "_validate_gpu_deploy")
    }
    for key in guarded:
        pattern = _re.compile(rf'data(?:\.get\(|\[)"{key}"')
        total = len(pattern.findall(source))
        inside = sum(len(pattern.findall(body)) for body in allowed.values())
        assert total == inside, f"body {key!r} is read outside the comparison"
    for name in ("_deploy_fenced", "_run_workload_container"):
        body = inspect.getsource(getattr(ChuteRunner, name))
        assert 'data["image"]' not in body and 'data.get("image' not in body
        assert 'data["validator"]' not in body and 'data["ref_str"]' not in body
    fenced = inspect.getsource(ChuteRunner._deploy_fenced)
    assert 'launch["container_manifest_digest"]' in fenced
    assert (
        "if not pinned" not in fenced
    )  # no unpinned-TEE branch: every launch is pinned
    assert fenced.index("!= pinned") < fenced.index("_cosign_verify(")
    assert fenced.index("_cosign_verify(") < fenced.index("_issue_workload_credential(")


@pytest.mark.asyncio
async def test_deploy_one_reserves_and_normalises_the_signed_job_ports(
    monkeypatch, tmp_path
):
    """``_deploy_one`` hands the signed job_ports / ports to the ingress helpers (not the body's)."""
    runner = ChuteRunner.__new__(ChuteRunner)
    runner.config = SimpleNamespace(
        chute_scratch_mount_path=str(tmp_path),
        owner_store_root=str(tmp_path / "owners"),
        wg_iface="wg0",
        wg_peer_state_path=str(tmp_path / "wg" / "peers.json"),
        ingress_overlay_ip="10.66.0.1",
        ingress_workload_state_path=str(tmp_path / "ingress" / "workload.nft"),
    )
    runner._runtime, runner._containers = {}, {}
    runner._chute_cache_dir = lambda config_id: str(tmp_path / "cache")
    runner._garbage_collect_managed_images = AsyncMock()
    runner._refuse_provisioned_boot = lambda: None
    launch = {
        "config_id": "a",
        "server_id": "s",
        "enrollment_generation": 1,
        "placement_generation": 1,
        "operation_id": "op-a",
        "runtime_policy_sha256": "0" * 64,
        "ports": {"primary": 8000, "logging": 8001, "attestation": 8002},
        "job_ports": [{"port": 9000, "proto": "UDP"}],
    }
    runner._verified_launch_identity = lambda data: launch
    monkeypatch.setattr(runner_mod, "JOBSSH_BRIDGE_ROOT", str(tmp_path / "bridge"))
    plane = IngressPlane()
    plane.install(monkeypatch)
    # The fake resource's tmpfs control-state root, inside tmp_path.
    from chutes_agent import runtime_resources

    monkeypatch.setattr(
        runtime_resources, "NATIVE_RUNTIME_STATE_ROOT", tmp_path / "run-native-runtime"
    )
    seen = {}

    async def deploy_fenced(data, job_ports, launch_seen):
        seen["job_ports"] = job_ports
        seen["launch"] = launch_seen
        return {"status": "deployed"}

    runner._deploy_fenced = deploy_fenced
    with patch("chutes_agent.runtime_resources.RuntimeResources", _Resources):
        body = {
            "config_id": "a",
            "token": "t",
            # the body's (unsigned) copies would collide / differ; they are never consulted here
            "job_ports": [{"port": 8002, "proto": "tcp"}],
            "ports": {"primary": 1, "logging": 2},
        }
        assert await runner._deploy_one(body) == {"status": "deployed"}
    assert seen["job_ports"] == ((9000, "udp"),)
    assert seen["launch"] is launch
    # The signed ports reach the policy too, inside the fence (the only path).
    assert plane.calls == [
        ("verify_base_policy",),
        ("verify_overlay_address", "10.66.0.1"),
        ("fence_placement", "a"),
        ("apply_workload_rules", ((9000, "udp"),)),
    ]

    launch["job_ports"] = [{"port": 8002, "proto": "tcp"}]
    with patch("chutes_agent.runtime_resources.RuntimeResources", _Resources):
        with pytest.raises(
            RuntimeError, match="job port 8002 collides with a reserved chute port"
        ):
            await runner._deploy_one({"config_id": "a", "token": "t"})


def test_launch_dict_carries_the_signed_values_for_every_consumer(
    tmp_path, attested_identity, launch_signer
):
    """``_verified_launch_identity`` returns the eight signed dispatch claims
    (``DISPATCH_CLAIM_NAMES``) in the launch dict every consumer reads.
    """
    config = _cpu_config(tmp_path, attested_identity, launch_signer)
    runner = ChuteRunner(config, None, SERVER_ID, owner_hotkey="miner-hotkey")
    body = _body(launch_signer)
    launch = runner._verified_launch_identity(body)
    assert {claim: launch[claim] for claim in wc.DISPATCH_CLAIM_NAMES} == {
        "validator_ss58": "validator-hotkey",
        "registry": "registry.test",
        "registry_insecure": False,
        "container_repository": "docker.io/org/image",
        "container_manifest_digest": DIGEST,
        "ref_str": "app:chute",
        "ports": {"primary": 8000, "logging": 8001},
        "job_ports": [],
    }
    assert (
        launch["container_manifest_digest"]
        == launch["container_manifest_digest"].lower()
    )
    # A fresh dict each time: mutating the returned ports never reaches the token's copy.
    launch["ports"]["primary"] = 1
    assert runner._verified_launch_identity(body)["ports"]["primary"] == 8000
