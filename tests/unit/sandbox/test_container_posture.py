"""The container posture argv equals the published fixture, and the read-back."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from chutes_sandbox import container
from chutes_sandbox.errors import ReadbackMismatch, SessionFailed
from chutes_sandbox.payload import RUNTIME_SCRATCH, RUNTIME_TMPFS
from chutes_sandboxd.podman import Podman

from .fakes import MIRROR, START, FakeTD, payload

FIXTURE = json.loads(
    (
        Path(__file__).resolve().parents[3]
        / "tests/fixtures/sandbox_podman_create_v1.json"
    ).read_text()
)
RUNTIMES = {"tmpfs": RUNTIME_TMPFS, "scratch": RUNTIME_SCRATCH}
MASKS = ["--security-opt=mask=/proc/bus/pci:/sys/bus/pci"]


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda case: case["name"])
def test_the_create_argv_equals_the_fixture(case, tmp_path):
    sandbox_id = FIXTURE["sandbox_id"]
    image = FIXTURE["image"]
    reference = f"{image['mirror']}/{image['repository']}@{image['manifest_digest']}"
    podman = Podman(
        sandbox_id,
        case["storage_mode"],
        run_root=Path("/run/chutes-sandbox"),
        scratch_root=Path("/var/lib/containers/sbx"),
    )
    argv = podman.argv(
        *container.create_arguments(
            sandbox_id,
            reference,
            case["process"],
            RUNTIMES[case["storage_mode"]],
            MASKS,
        )
    )
    placeholder = FIXTURE["workload_masks_placeholder"]
    expected = []
    for item in case["argv"]:
        expected.extend(MASKS if item == placeholder else [item])
    assert argv == expected
    for flag in FIXTURE["forbidden_flags"]:
        assert not any(arg == flag or arg.startswith(flag + "=") for arg in argv), flag


def test_the_masks_come_from_the_agent_module_never_a_copy(tmp_path):
    from chutes_agent.workload_masks import workload_mask_args

    sys_root = tmp_path / "sys"
    (sys_root / "bus/pci/devices").mkdir(parents=True)
    assert container.workload_masks(sys_root) == workload_mask_args(
        "cpu", sys_root=str(sys_root)
    )
    source = Path(container.__file__).read_text()
    assert "from chutes_agent.workload_masks import workload_mask_args" in source
    assert "/proc/partitions" not in source


@pytest.mark.parametrize(
    "bad",
    [
        "--privileged",
        "--pid=host",
        "--network=host",
        "--userns=host",
        "--env-file=/x",
        "--volume=/run/chutes-agent:/x",
        "--mount=type=bind,source=/run/chutes-agent,destination=/x,ro=true",
        "--mount=type=bind,source=/etc/attestation-service/certs,destination=/x",
        "--mount=type=bind,source=/var/run/podman/podman.sock,destination=/x",
    ],
)
def test_forbidden_flags_and_bind_sources_are_refused(bad):
    arguments = container.create_arguments(
        "3f1d2c4b-5a6e-4f70-8a9b-0c1d2e3f4a5b",
        "r@sha256:" + "0" * 64,
        {"user": None, "workdir": None, "env": {}},
        RUNTIME_TMPFS,
        [],
    )
    with pytest.raises(SessionFailed):
        container.check_arguments([*arguments, bad])


@pytest.mark.parametrize("missing", ["--image-volume=ignore", "--no-healthcheck"])
def test_a_missing_required_flag_is_refused(missing):
    arguments = container.create_arguments(
        "3f1d2c4b-5a6e-4f70-8a9b-0c1d2e3f4a5b",
        "r@sha256:" + "0" * 64,
        {"user": None, "workdir": None, "env": {}},
        RUNTIME_TMPFS,
        [],
    )
    with pytest.raises(SessionFailed):
        container.check_arguments([item for item in arguments if item != missing])


def test_the_name_follows_the_grammar():
    assert container.container_name("3f1d2c4b-5a6e-4f70-8a9b-0c1d2e3f4a5b") == (
        "sbx-3f1d2c4b-5a6e-4f70-8a9b-0c1d2e3f4a5b"
    )


async def _create_and_read_back(td: FakeTD, process, mode="tmpfs", image_config=None):
    sandbox_id = payload()["sandbox_id"]
    for child in ("pull", "helpers"):
        (td.paths.cgroup_root / "chutes-sandboxes" / sandbox_id / child).mkdir(
            parents=True, exist_ok=True
        )
    podman = td.host.podman(sandbox_id, mode)
    reference = (
        f"{MIRROR}/sandbox/library/python@{payload()['image']['manifest_digest']}"
    )
    await container.create_container(
        podman, sandbox_id, reference, process, RUNTIMES[mode], []
    )
    from .fakes import IMAGE_CONFIG

    return await container.readback_container(
        podman,
        sandbox_id,
        reference=reference,
        image_config=(
            image_config if image_config is not None else {"config": IMAGE_CONFIG}
        ),
        process=process,
        runtime=RUNTIMES[mode],
        seccomp_path=td.paths.seccomp,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["tmpfs", "scratch"])
@pytest.mark.parametrize(
    "process",
    [
        {"user": None, "workdir": None, "env": {}},
        {"user": "root", "workdir": None, "env": {}},
        {
            "user": None,
            "workdir": "/work",
            "env": {"LANG": "en_US.UTF-8", "EXTRA": "1"},
        },
    ],
)
async def test_readback_equals_the_effective_process(tmp_path, mode, process):
    from chutes_sandbox_common import sandbox_session as ss

    from .fakes import IMAGE_CONFIG

    td = FakeTD(tmp_path)
    result = await _create_and_read_back(td, process, mode)
    assert result["effective"] == ss.effective_summary(
        {"config": IMAGE_CONFIG}, process
    )
    assert result["posture"]["uid_map"] == "0:200000:65536"
    assert result["posture"]["capabilities"] == sorted(
        f"CAP_{cap}" for cap in container.CAPABILITIES
    )
    assert result["posture"]["healthcheck"] == "disabled"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("Config.Env", ["PATH=/usr/bin", "LANG=C.UTF-8", "INJECTED=1"]),
        ("Config.User", "root"),
        ("Config.WorkingDir", "/"),
        ("Config.Healthcheck", {"Test": ["CMD", "true"]}),
        ("HostConfig.Privileged", True),
        ("HostConfig.NetworkMode", "host"),
        ("HostConfig.IDMappings", {"UidMap": [], "GidMap": []}),
        ("HostConfig.SecurityOpt", ["seccomp=unconfined"]),
        ("EffectiveCaps", ["CAP_SYS_ADMIN"]),
        ("Mounts", [{"Source": "/run/chutes-agent", "Destination": "/x", "RW": False}]),
        ("HostConfig.Memory", 0),
    ],
)
async def test_readback_refuses_any_difference(tmp_path, path, value):
    """Every listed difference fails the read-back (podman's own ``--no-healthcheck`` form,
    ``{"Test": ["NONE"]}``, is the default fake output and passes)."""
    td = FakeTD(tmp_path)
    td.inspect_overrides[path] = value
    with pytest.raises(ReadbackMismatch):
        await _create_and_read_back(td, {"user": None, "workdir": None, "env": {}})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "vector", START["process_vectors"], ids=lambda vector: vector["name"]
)
async def test_shared_process_vectors_in_both_modes(tmp_path, vector):
    """The read-back against the shared merge vectors, each in both storage modes."""
    for mode in vector["storage_modes"]:
        td = FakeTD(tmp_path / mode)
        td.image_config = dict(vector["image_config"].get("config") or {})
        result = await _create_and_read_back(
            td, vector["process"], mode, image_config=vector["image_config"]
        )
        assert result["effective"] == vector["effective_summary"]


def test_no_healthcheck_reads_back_disabled_in_podmans_form():
    """podman 5.7 reports ``--no-healthcheck`` as ``{"Test": ["NONE"]}``."""
    from chutes_sandbox.container import healthcheck_state

    assert healthcheck_state(None) == "disabled"
    assert healthcheck_state({}) == "disabled"
    assert healthcheck_state({"Test": ["NONE"]}) == "disabled"
    assert healthcheck_state({"Test": ["CMD", "true"]}) == "configured"
    assert healthcheck_state({"Test": ["NONE", "x"]}) == "configured"


# The runner posture (runner-posture-v1) ---------------------------------------------

RUNNER_SESSION = json.loads(
    (
        Path(__file__).resolve().parents[3]
        / "tests/fixtures/sandbox_session_v2_runner.json"
    ).read_text()
)["sessions"][0]["session"]
RUNNER_REFERENCE = f"{MIRROR}/sandbox/runner/harbor@sha256:" + "ab" * 32
SOCKET_DIR = "/run/chutes-sandbox/6a1b2c3d-4e5f-4a6b-8c7d-8e9f0a1b2c3d/runner"


def test_the_runner_create_argv():
    sandbox_id = "6a1b2c3d-4e5f-4a6b-8c7d-8e9f0a1b2c3d"
    argv = container.runner_create_arguments(
        sandbox_id, RUNNER_REFERENCE, RUNTIME_TMPFS, MASKS, socket_dir=SOCKET_DIR
    )
    assert argv[:9] == [
        "create",
        f"--name=sbx-{sandbox_id}",
        "--hostname=sandbox",
        f"--cgroup-parent=/chutes-sandboxes/{sandbox_id}",
        "--cgroupns=private",
        "--restart=no",
        "--pull=never",
        "--uidmap=0:300000:65536",
        "--gidmap=0:300000:65536",
    ]
    assert "--cap-drop=ALL" in argv
    assert not any(a.startswith("--cap-add") for a in argv)
    assert "--security-opt=no-new-privileges" in argv
    assert f"--security-opt=seccomp={container.SECCOMP_PROFILE}" in argv
    assert "--read-only" in argv
    assert "--tmpfs=/work:rw,mode=1777,nosuid,nodev" in argv
    binds = [a for a in argv if a.startswith("--mount=")]
    assert binds == [
        "--mount=type=bind,source=/etc/chutes-sandbox/resolv.conf,destination=/etc/resolv.conf,ro=true",
        "--mount=type=bind,source=/etc/chutes-sandbox/hosts,destination=/etc/hosts,ro=true",
        f"--mount=type=bind,source={SOCKET_DIR},destination=/run/chutes-runner,ro=true",
    ]
    assert argv[-6:] == [
        "--env=HF_DATASETS_OFFLINE=1",
        "--env=HF_HUB_OFFLINE=1",
        "--env=HOME=/work",
        "--env=LITELLM_LOCAL_MODEL_COST_MAP=True",
        "--entrypoint=/usr/local/bin/chutes-runner-td",
        RUNNER_REFERENCE,
    ]
    assert argv.index("--unsetenv-all") < argv.index(
        f"--env=PATH={container.RUNNER_PATH}"
    )
    assert "--user=runner" in argv and "--workdir=/work" in argv
    assert MASKS[0] in argv and "--no-healthcheck" in argv


def test_the_v1_create_argv_never_carries_the_runner_bind():
    with pytest.raises(SessionFailed):
        container.check_arguments(
            [
                "--image-volume=ignore",
                "--no-healthcheck",
                "--cap-drop=ALL",
                f"--mount=type=bind,source={SOCKET_DIR},destination=/run/chutes-runner,ro=true",
            ]
        )


@pytest.mark.parametrize(
    "extra",
    [
        f"--mount=type=bind,source={SOCKET_DIR},destination=/run/chutes-runner,ro=true",
        "--mount=type=bind,source=/run/chutes-agent,destination=/run/chutes-runner,ro=true",
        f"--mount=type=bind,source={SOCKET_DIR},destination=/run/other,ro=true",
    ],
)
def test_a_runner_argv_has_exactly_one_runner_socket_bind(extra):
    argv = container.runner_create_arguments(
        "6a1b2c3d-4e5f-4a6b-8c7d-8e9f0a1b2c3d",
        RUNNER_REFERENCE,
        RUNTIME_TMPFS,
        [],
        socket_dir=SOCKET_DIR,
    )
    with pytest.raises(SessionFailed):
        container.check_arguments(
            argv + [extra], runner_bind=(SOCKET_DIR, "/run/chutes-runner")
        )
    without = [a for a in argv if "/run/chutes-runner" not in a]
    with pytest.raises(SessionFailed):
        container.check_arguments(
            without, runner_bind=(SOCKET_DIR, "/run/chutes-runner")
        )


async def _runner_create_and_read_back(td: FakeTD):
    sandbox_id = payload()["sandbox_id"]
    for child in ("pull", "helpers"):
        (td.paths.cgroup_root / "chutes-sandboxes" / sandbox_id / child).mkdir(
            parents=True, exist_ok=True
        )
    podman = td.host.podman(sandbox_id, "tmpfs")
    socket_dir = container.runner_socket_dir(td.paths.run_root, sandbox_id)
    await container.create_container(
        podman,
        sandbox_id,
        RUNNER_REFERENCE,
        {},
        RUNTIME_TMPFS,
        [],
        runner_socket=socket_dir,
    )
    return await container.readback_runner_container(
        podman,
        sandbox_id,
        reference=RUNNER_REFERENCE,
        runtime=RUNTIME_TMPFS,
        seccomp_path=td.paths.seccomp,
        socket_dir=socket_dir,
    )


@pytest.mark.asyncio
async def test_the_runner_readback_is_the_v2_posture_and_argv(tmp_path):
    import hashlib

    from chutes_sandbox_common import sandbox_session as ss

    td = FakeTD(tmp_path)
    result = await _runner_create_and_read_back(td)
    seccomp = hashlib.sha256(td.paths.seccomp.read_bytes()).hexdigest()
    assert result["posture"] == dict(RUNNER_SESSION["posture"], seccomp_sha256=seccomp)
    assert result["effective"] == RUNNER_SESSION["process"]["effective"]
    assert result["effective"] == ss.runner_process_effective()
    assert result["argv"] == RUNNER_SESSION["process"]["argv"] == list(ss.RUNNER_ARGV)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("HostConfig.ReadonlyRootfs", False),
        ("EffectiveCaps", ["CAP_CHOWN"]),
        (
            "HostConfig.IDMappings",
            {"UidMap": ["0:200000:65536"], "GidMap": ["0:200000:65536"]},
        ),
        ("HostConfig.SecurityOpt", ["seccomp=/etc/chutes-agent/workload-seccomp.json"]),
        ("HostConfig.SecurityOpt", ["no-new-privileges"]),
        ("Config.Healthcheck", {"Test": ["CMD", "true"]}),
        ("Config.Entrypoint", ["sleep"]),
        ("Config.Cmd", ["--debug"]),
        ("Config.User", "root"),
        ("Config.WorkingDir", "/"),
        (
            "Config.Env",
            [
                "PATH=/usr/bin",
                "HF_DATASETS_OFFLINE=1",
                "HF_HUB_OFFLINE=1",
                "HOME=/work",
                "LITELLM_LOCAL_MODEL_COST_MAP=True",
            ],
        ),
        (
            "Config.Env",
            [
                "PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
                "HF_HUB_OFFLINE=1",
                "HOME=/work",
                "LITELLM_LOCAL_MODEL_COST_MAP=True",
            ],
        ),
        (
            "Config.Env",
            [
                "PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
                "HF_DATASETS_OFFLINE=1",
                "HF_HUB_OFFLINE=1",
                "HOME=/work",
                "LITELLM_LOCAL_MODEL_COST_MAP=True",
                "OPENAI_API_KEY=x",
            ],
        ),
        (
            "Mounts",
            [
                {
                    "Type": "bind",
                    "Source": "/etc/chutes-sandbox/resolv.conf",
                    "Destination": "/etc/resolv.conf",
                    "RW": False,
                },
                {
                    "Type": "bind",
                    "Source": "/etc/chutes-sandbox/hosts",
                    "Destination": "/etc/hosts",
                    "RW": False,
                },
            ],
        ),
        (
            "Mounts",
            [
                {
                    "Type": "bind",
                    "Source": "/etc/chutes-sandbox/resolv.conf",
                    "Destination": "/etc/resolv.conf",
                    "RW": False,
                },
                {
                    "Type": "bind",
                    "Source": "/etc/chutes-sandbox/hosts",
                    "Destination": "/etc/hosts",
                    "RW": False,
                },
                {
                    "Type": "bind",
                    "Source": "/x/runner",
                    "Destination": "/run/chutes-runner",
                    "RW": True,
                },
            ],
        ),
        ("HostConfig.Privileged", True),
        ("HostConfig.NetworkMode", "host"),
        ("HostConfig.Memory", 0),
    ],
)
async def test_the_runner_readback_refuses_any_difference(tmp_path, path, value):
    td = FakeTD(tmp_path)
    td.inspect_overrides[path] = value
    with pytest.raises(ReadbackMismatch):
        await _runner_create_and_read_back(td)


@pytest.mark.asyncio
async def test_the_runner_readback_refuses_a_volume_outside_work(tmp_path):
    td = FakeTD(tmp_path)
    original = td._inspect

    def inspect():
        document = original()
        document["Mounts"].append(
            {"Type": "volume", "Source": "v", "Destination": "/opt", "RW": True}
        )
        return document

    td._inspect = inspect
    with pytest.raises(ReadbackMismatch):
        await _runner_create_and_read_back(td)


# The device policy is the workload's barrier to the TEE devices (spec 4.1, 4.4) ------

TEE_DEVICES = ("/dev/sev-guest", "/dev/tdx_guest", "/dev/tpm0", "/dev/tpmrm0")


def _device(path: str) -> dict:
    return {"PathOnHost": path, "PathInContainer": path, "CgroupPermissions": "rwm"}


@pytest.mark.parametrize(
    "bad",
    [
        "--device",
        *(f"--device={path}" for path in TEE_DEVICES),
        "--device=/dev/tpm0:/dev/tpm0:rwm",
        # Device grants the Devices read-back may not see (podman reports a cgroup rule
        # under HostConfig.DeviceCgroupRules), so the flag check refuses them.
        "--device-cgroup-rule",
        "--device-cgroup-rule=c 10:* rwm",
        "--gpus",
        "--gpus=all",
        "--privileged",
        "--privileged=true",
    ],
)
def test_both_postures_refuse_a_device_or_privileged_flag(bad):
    sandbox_id = "6a1b2c3d-4e5f-4a6b-8c7d-8e9f0a1b2c3d"
    arguments = container.create_arguments(
        sandbox_id,
        "r@sha256:" + "0" * 64,
        {"user": None, "workdir": None, "env": {}},
        RUNTIME_TMPFS,
        [],
    )
    with pytest.raises(SessionFailed, match="forbidden podman create flag"):
        container.check_arguments([*arguments, bad])
    runner = container.runner_create_arguments(
        sandbox_id, RUNNER_REFERENCE, RUNTIME_TMPFS, MASKS, socket_dir=SOCKET_DIR
    )
    with pytest.raises(SessionFailed, match="forbidden podman create flag"):
        container.check_arguments(
            [*runner, bad], runner_bind=(SOCKET_DIR, container.RUNNER_SOCKET_DIR)
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "devices",
    [
        [_device("/dev/tpm0")],
        [_device(path) for path in TEE_DEVICES],
        [_device("/dev/fuse")],
        [{}],
        {"/dev/sev-guest": "rwm"},
        "/dev/tdx_guest",
    ],
    ids=["tpm0", "all-four", "other-device", "empty-entry", "mapping", "string"],
)
async def test_the_readback_refuses_any_device(tmp_path, devices):
    """``HostConfig.Devices`` must read back empty or null in both postures: any device the
    container was given, a TEE node or not, is ``readback_mismatch``."""
    td = FakeTD(tmp_path / "sandbox")
    td.inspect_overrides["HostConfig.Devices"] = devices
    with pytest.raises(ReadbackMismatch, match="devices="):
        await _create_and_read_back(td, {"user": None, "workdir": None, "env": {}})
    td = FakeTD(tmp_path / "runner")
    td.inspect_overrides["HostConfig.Devices"] = devices
    with pytest.raises(ReadbackMismatch, match="devices="):
        await _runner_create_and_read_back(td)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "devices", [[], None, "missing"], ids=["empty", "null", "missing"]
)
async def test_an_empty_or_null_device_list_reads_back(tmp_path, devices):
    def without_devices(td):
        original = td._inspect

        def inspect():
            document = original()
            if devices == "missing":
                del document["HostConfig"]["Devices"]
            else:
                document["HostConfig"]["Devices"] = devices
            return document

        td._inspect = inspect
        return td

    td = without_devices(FakeTD(tmp_path / "sandbox"))
    result = await _create_and_read_back(td, {"user": None, "workdir": None, "env": {}})
    assert result["posture"]["version"] == "sandbox-posture-v1"
    td = without_devices(FakeTD(tmp_path / "runner"))
    result = await _runner_create_and_read_back(td)
    assert result["posture"]["version"] == "runner-posture-v1"


# a per-slot copy refused at the quota ----------------------------------------------------------

# podman's message for a per-slot copy refused at the slot's quota (libpod setupStorage over
# c/storage's UpdateLayerIDMap -> ChownPathByMaps), around the failing file's absolute path.
EDQUOT_PREFIX = "Error: creating container storage: error during chown: storage-chown-by-maps: lchown "
EDQUOT_SUFFIX = ": disk quota exceeded: exit status 1"
LAYER = "/var/lib/containers/sbx/slots/2/storage/overlay/" + "4" * 64 + "/diff/"
WARNINGS = [
    'time="2026-11-03T18:00:00Z" level=warning msg="The cgroupv2 manager is set to systemd '
    'but there is no systemd user session available"'
] * 2


@pytest.mark.parametrize(
    "path,warnings",
    [
        ("usr/lib/python3.11/site-packages/numpy/core/__init__.py", []),
        ("usr/lib/node_modules/" + "x" * 169, []),
        (
            "app/node_modules/.pnpm/@typescript-eslint+typescript-estree@6.21.0_typescript@"
            "5.4.5/node_modules/@typescript-eslint/typescript-estree/dist/create-program/"
            "getWatchProgramsForProjects.d.ts.map",
            [],
        ),
        ("usr/lib/node_modules/" + "y" * 219, []),
        ("usr/lib/node_modules/" + "z" * 900, []),
        ("usr/bin/x", WARNINGS),
        ("usr/lib/node_modules/" + "y" * 219, WARNINGS),
    ],
    ids=["short", "190", "pnpm", "240", "921", "warnings", "240-and-warnings"],
)
def test_a_create_refused_at_its_quota_is_known_from_podmans_whole_stderr(
    path, warnings
):
    """``member.copy_refusal`` named ``image_too_many_files`` only when "disk quota exceeded"
    was in the message, which keeps podman's first 300 characters: a path past 194 characters
    (the layer's absolute path included) or warning lines before ``Error:`` hid it and the start
    answered ``session_failed``. The fact is read from the whole stderr, and the message keeps
    podman's ``Error:`` line."""
    stderr = "\n".join(
        [*warnings, EDQUOT_PREFIX + LAYER + path + EDQUOT_SUFFIX]
    ).encode()
    failure = container.create_failure(125, stderr)
    assert isinstance(failure, SessionFailed)
    assert failure.quota_exceeded
    assert str(failure).startswith(
        "podman create failed (rc=125): Error: creating container"
    )
    assert len(str(failure)) <= len("podman create failed (rc=125): ") + 300


@pytest.mark.parametrize(
    "stderr",
    [
        "Error: image not known",
        "Error: creating container storage: write /x: no space left on device",
        "\n".join([*WARNINGS, "Error: name is in use"]),
        "",
    ],
)
def test_a_create_failure_without_edquot_is_not_a_quota_refusal(stderr):
    failure = container.create_failure(125, stderr.encode())
    assert not failure.quota_exceeded
    lines = [line for line in stderr.splitlines() if line.startswith("Error:")]
    assert (
        str(failure) == f"podman create failed (rc=125): {(lines[-1] if lines else '')}"
    )


@pytest.mark.asyncio
async def test_create_container_raises_the_whole_stderrs_quota_fact(tmp_path):
    class Refusing:
        async def run(self, *argv, timeout=None):
            from types import SimpleNamespace

            line = (
                EDQUOT_PREFIX
                + LAYER
                + "usr/lib/node_modules/"
                + "y" * 219
                + EDQUOT_SUFFIX
            )
            return SimpleNamespace(rc=125, stdout=b"", stderr=line.encode())

    with pytest.raises(SessionFailed) as raised:
        await container.create_container(
            Refusing(),
            payload()["sandbox_id"],
            "ref",
            {"args": []},
            RUNTIMES["tmpfs"],
            [],
        )
    assert raised.value.quota_exceeded
    assert raised.value.code == "session_failed"


# A slot's container log is not left to conmon, outside the slot's quota -------------------------


@pytest.mark.parametrize("shared", [False, True], ids=["isolated", "shared-slot"])
def test_the_create_argv_turns_the_container_log_off(shared):
    """conmon (host root with ``CAP_SYS_RESOURCE``) appends PID 1's output to ``ctr.log`` in the
    store with no size cap, and a slot's project quota does not hold that writer: the workload
    container is created with no log driver, and with no option that would name a log path.
    """
    from chutes_sandbox.resources import Slot

    slot = Slot(3, "small", "4") if shared else None
    runtime = slot.runtime if shared else RUNTIME_SCRATCH
    arguments = container.create_arguments(
        "3f1d2c4b-5a6e-4f70-8a9b-0c1d2e3f4a5b",
        "r@sha256:" + "0" * 64,
        {"user": None, "workdir": None, "env": {}},
        runtime,
        [],
        slot=slot,
    )
    logging = [item for item in arguments if item.startswith("--log-")]
    assert logging == ["--log-driver=none"]
    # A runc workload's entrypoint is the init's shell
    assert arguments.index("--log-driver=none") < arguments.index(
        f"--entrypoint={container.RUNC_INIT_DESTINATION}"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "log_config",
    [
        {"Type": "k8s-file", "Path": "/var/lib/containers/sbx/x/ctr.log", "Size": "0B"},
        {"Type": "journald", "Path": "", "Size": "0B"},
        {"Type": "", "Path": "", "Size": "0B"},
        {},
        None,
    ],
    ids=["k8s-file", "journald", "empty-type", "no-type", "absent"],
)
async def test_readback_refuses_a_container_with_a_log(tmp_path, log_config):
    """The read-back covers the setting: any log driver but ``none`` (the image-wide
    ``containers.conf`` default is ``k8s-file``), or none read back at all, is a mismatch.
    """
    td = FakeTD(tmp_path)
    td.inspect_overrides["HostConfig.LogConfig"] = log_config
    with pytest.raises(ReadbackMismatch, match="log_driver="):
        await _create_and_read_back(td, {"user": None, "workdir": None, "env": {}})


@pytest.mark.asyncio
async def test_readback_refuses_a_container_created_without_the_log_flag(
    tmp_path, monkeypatch
):
    """A create whose argv lost ``--log-driver=none`` reads back podman's default driver, and
    the read-back refuses it."""
    original = container.create_arguments

    def without_the_flag(*args, **kwargs):
        return [item for item in original(*args, **kwargs) if "log-driver" not in item]

    monkeypatch.setattr(container, "create_arguments", without_the_flag)
    td = FakeTD(tmp_path)
    with pytest.raises(ReadbackMismatch, match="log_driver='k8s-file'"):
        await _create_and_read_back(td, {"user": None, "workdir": None, "env": {}})
    assert not any(item.startswith("--log-driver") for item in td.created)


# RLIMIT_CORE soft 0, hard unlimited; the dump itself still goes nowhere ----

REPO = Path(__file__).resolve().parents[3]
CORE_FLAG = "--ulimit=core=0:-1"


def _workload_arguments(**kwargs):
    return container.create_arguments(
        "3f1d2c4b-5a6e-4f70-8a9b-0c1d2e3f4a5b",
        "r@sha256:" + "0" * 64,
        {"user": None, "workdir": None, "env": {}},
        RUNTIME_SCRATCH,
        [],
        **kwargs,
    )


def test_the_workload_argv_raises_only_the_core_hard_limit():
    from chutes_sandbox.resources import Slot

    for arguments in (
        _workload_arguments(),
        _workload_arguments(slot=Slot(3, "small", "2"), key="tok"),
    ):
        ulimits = [a for a in arguments if a.startswith("--ulimit")]
        assert ulimits == [CORE_FLAG]
        # before the image reference: a flag of the create, not an argument of the entrypoint
        assert arguments.index(CORE_FLAG) < arguments.index(
            f"--entrypoint={container.RUNC_INIT_DESTINATION}"
        )
    assert all(CORE_FLAG in case["argv"] for case in FIXTURE["cases"])


def test_the_runner_argv_sets_no_ulimit_and_refuses_one():
    argv = container.runner_create_arguments(
        "6a1b2c3d-4e5f-4a6b-8c7d-8e9f0a1b2c3d",
        RUNNER_REFERENCE,
        RUNTIME_TMPFS,
        [],
        socket_dir=SOCKET_DIR,
    )
    assert not any(a.startswith("--ulimit") for a in argv)
    with pytest.raises(SessionFailed):
        container.check_arguments(
            [*argv, CORE_FLAG], runner_bind=(SOCKET_DIR, "/run/chutes-runner")
        )


@pytest.mark.parametrize(
    "bad",
    [
        "--ulimit=core=0:0",
        "--ulimit=core=-1:-1",
        "--ulimit=core=0:1048576",
        "--ulimit=nofile=1024:1024",
        "--ulimit=host",
        "--ulimit",
    ],
)
def test_any_other_ulimit_flag_is_refused(bad):
    arguments = _workload_arguments()
    with pytest.raises(SessionFailed):
        container.check_arguments([*arguments, bad])
    with pytest.raises(SessionFailed):
        container.check_arguments([bad if a == CORE_FLAG else a for a in arguments])


def test_the_workload_argv_carries_the_core_flag_exactly_once():
    arguments = _workload_arguments()
    container.check_arguments(arguments)
    with pytest.raises(SessionFailed):
        container.check_arguments([a for a in arguments if a != CORE_FLAG])
    with pytest.raises(SessionFailed):
        container.check_arguments([*arguments, CORE_FLAG])


@pytest.mark.asyncio
async def test_the_readback_reads_the_core_limit_as_podman_writes_it(tmp_path):
    """podman 5.7.0 (the image's package) reads ``--ulimit=core=0:-1`` back as
    ``[{"Name": "RLIMIT_CORE", "Soft": 0, "Hard": -1}]`` (measured).
    """
    td = FakeTD(tmp_path)
    await _create_and_read_back(td, {"user": None, "workdir": None, "env": {}})
    assert td._inspect()["HostConfig"]["Ulimits"] == [
        {"Name": "RLIMIT_CORE", "Soft": 0, "Hard": -1}
    ]
    assert container.CORE_ULIMIT_READBACK == {
        "Name": "RLIMIT_CORE",
        "Soft": 0,
        "Hard": -1,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ulimits",
    [
        None,
        [],
        {"Name": "RLIMIT_CORE", "Soft": 0, "Hard": -1},
        [{"Name": "RLIMIT_CORE", "Soft": 0, "Hard": 0}],
        [{"Name": "RLIMIT_CORE", "Soft": -1, "Hard": -1}],
        [{"Name": "RLIMIT_CORE", "Hard": -1}],
        [{"Name": "RLIMIT_CORE", "Soft": 0, "Hard": 18446744073709551615}],
        [{"Name": "RLIMIT_CORE", "Soft": False, "Hard": -1}],
        [{"Name": "RLIMIT_CORE", "Soft": 0, "Hard": "-1"}],
        [{"Name": "core", "Soft": 0, "Hard": -1}],
        [
            {"Name": "RLIMIT_CORE", "Soft": 0, "Hard": -1},
            {"Name": "RLIMIT_CORE", "Soft": 0, "Hard": -1},
        ],
        [
            {"Name": "RLIMIT_CORE", "Soft": 0, "Hard": -1},
            {"Name": "RLIMIT_NOFILE", "Soft": 1048576, "Hard": 1048576},
        ],
    ],
)
async def test_the_readback_refuses_any_other_core_limit(tmp_path, ulimits):
    td = FakeTD(tmp_path)
    td.inspect_overrides["HostConfig.Ulimits"] = ulimits
    with pytest.raises(ReadbackMismatch):
        await _create_and_read_back(td, {"user": None, "workdir": None, "env": {}})


def test_a_raised_core_limit_writes_no_core_file_in_the_td():
    """What makes the raised limit write nothing: the TD's core pattern is a pipe to
    /bin/false (a pipe pattern ignores RLIMIT_CORE, and /bin/false reads none of the dump),
    setuid dumps are off, systemd-coredump stores nothing, and every CPU image, the sandbox
    class's included, runs the security role. sandboxd's own LimitCORE=0 is test_units'.
    """
    import yaml

    tasks = yaml.safe_load(
        (REPO / "ansible/guest/roles/security/tasks/no-egress.yml").read_text()
    )
    contents = {
        task["ansible.builtin.copy"]["dest"]: task["ansible.builtin.copy"]["content"]
        for task in tasks
        if "ansible.builtin.copy" in task and "content" in task["ansible.builtin.copy"]
    }
    sysctl = [
        line.strip()
        for line in contents["/etc/sysctl.d/99-chutes-no-coredump.conf"].splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert sysctl == ["kernel.core_pattern=|/bin/false", "fs.suid_dumpable=0"]
    coredump = contents["/etc/systemd/coredump.conf.d/99-chutes.conf"]
    assert "Storage=none" in coredump.splitlines()
    play = yaml.safe_load((REPO / "ansible/guest/playbooks/cpu-tee-vm.yml").read_text())
    security = [p for p in play if p.get("name") == "Security Hardening"]
    assert len(security) == 1 and "when" not in security[0]
    (include,) = security[0]["tasks"]
    assert include["ansible.builtin.include_role"] == {"name": "security"}
    assert "when" not in include


# The Docker-like OOM victim: the container at oom_score_adj 0 ---------------------------

OOM_FLAG = "--oom-score-adj=0"


def test_every_container_is_created_at_oom_score_adj_0_exactly_once():
    """sandboxd's podman helpers and conmon run at -1000 (``chutes_sandboxd.podman``); the
    container is created at 0, so the slot's OOM killer takes a workload process, never the
    API's helper; without the flag it would inherit the helpers' -1000."""
    arguments = _workload_arguments()
    assert arguments.count(OOM_FLAG) == 1 and container.OOM_SCORE_ADJ_FLAG == OOM_FLAG
    runner = container.runner_create_arguments(
        "6a1b2c3d-4e5f-4a6b-8c7d-8e9f0a1b2c3d",
        RUNNER_REFERENCE,
        RUNTIME_TMPFS,
        MASKS,
        socket_dir=SOCKET_DIR,
    )
    assert runner.count(OOM_FLAG) == 1
    container.check_arguments(arguments)
    for bad in (
        [a for a in arguments if a != OOM_FLAG],
        [*arguments, OOM_FLAG],
        [a if a != OOM_FLAG else "--oom-score-adj=-1000" for a in arguments],
        [a if a != OOM_FLAG else "--oom-score-adj=500" for a in arguments],
        [*[a for a in arguments if a != OOM_FLAG], "--oom-score-adj", "0"],
    ):
        with pytest.raises(SessionFailed):
            container.check_arguments(bad)


@pytest.mark.asyncio
async def test_the_readback_reads_oom_score_adj_0(tmp_path):
    td = FakeTD(tmp_path)
    await _create_and_read_back(td, {"user": None, "workdir": None, "env": {}})
    assert td._inspect()["HostConfig"]["OomScoreAdj"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [-1000, 500, None])
async def test_the_readback_refuses_any_other_oom_score_adj(tmp_path, value):
    td = FakeTD(tmp_path)
    td.inspect_overrides["HostConfig.OomScoreAdj"] = value
    with pytest.raises(ReadbackMismatch):
        await _create_and_read_back(td, {"user": None, "workdir": None, "env": {}})


# A runc workload's PID 1 is Harbor's form: the image's measured static busybox as sh,
# running the sleep


def test_a_runc_workload_runs_harbors_shell_form_with_the_measured_busybox():
    """A runc workload container binds the measured static busybox (the gVisor files helper's path)
    read-only at /.chutes-init/sh and runs it as ``sh -c 'sleep infinity; exit $?'``: the shell stays
    PID 1 with the sleep its child (``exit $?`` keeps busybox from exec'ing a last ``sleep``).
    """
    from chutes_sandbox.resources import Slot
    from chutes_sandbox_common import sandbox_session as ss

    assert (
        container.RUNC_INIT_PATH
        == ss.GVISOR_FILES_HELPER_PATH
        == "/etc/chutes-sandbox/bin/busybox"
    )
    assert container.RUNC_INIT_DESTINATION == "/.chutes-init/sh"
    assert container.RUNC_INIT_BIND == (
        "--mount=type=bind,source=/etc/chutes-sandbox/bin/busybox,destination=/.chutes-init/sh,ro=true"
    )
    assert container.RUNC_INIT_COMMAND == ("-c", "sleep infinity; exit $?")
    for arguments in (
        _workload_arguments(),
        _workload_arguments(slot=Slot(3, "small", "2"), key="tok"),
    ):
        entry = arguments.index("--entrypoint=/.chutes-init/sh")
        assert arguments[entry + 2 :] == ["-c", "sleep infinity; exit $?"]
        assert arguments.count(container.RUNC_INIT_BIND) == 1
        assert arguments.index(container.RUNC_INIT_BIND) < arguments.index(
            "--image-volume=ignore"
        )
        assert not any(a.startswith("--init") for a in arguments)
        assert "--entrypoint=sleep" not in arguments and "infinity" not in arguments


def test_a_runner_has_no_init_and_refuses_one():
    runner = container.runner_create_arguments(
        "6a1b2c3d-4e5f-4a6b-8c7d-8e9f0a1b2c3d",
        RUNNER_REFERENCE,
        RUNTIME_TMPFS,
        MASKS,
        socket_dir=SOCKET_DIR,
    )
    assert container.RUNC_INIT_BIND not in runner
    assert not any(container.INIT_DIR in a for a in runner)
    entry = next(i for i, a in enumerate(runner) if a.startswith("--entrypoint="))
    with pytest.raises(SessionFailed, match="init mounts"):
        container.check_arguments(
            [*runner[:entry], container.RUNC_INIT_BIND, *runner[entry:]],
            runner_bind=(SOCKET_DIR, container.RUNNER_SOCKET_DIR),
        )


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (["--init"], "init flags"),  # podman's own init (catatonit, not in the image)
        (
            ["--init", "--init-path=/usr/bin/docker-init"],
            "init flags",
        ),  # the forwarding docker-init
        (["--init-path=/usr/bin/docker-init"], "init flags"),
        (["--init=true"], "init flags"),
        (["--init-ctr=always"], "init flags"),
        ([container.RUNC_INIT_BIND], "init mounts"),  # twice
        (
            [
                "--mount=type=bind,source=/etc/chutes-sandbox/hosts,destination=/.chutes-init/sh,ro=true"
            ],
            "init mounts",
        ),
        (["--mount=type=tmpfs,destination=/.chutes-init"], "init mounts"),
        (
            [
                "--mount=type=bind,src=/etc/chutes-sandbox/hosts,dst=/.chutes-init/x,ro=true"
            ],
            "init mounts",
        ),
        (["--tmpfs=/.chutes-init:rw"], "init mounts"),
        # A destination that reaches the init directory through ".."
        (
            [
                "--mount=type=bind,source=/etc/chutes-sandbox/hosts,"
                "destination=/x/../.chutes-init/y,ro=true"
            ],
            "init mounts",
        ),
        (["--tmpfs=/tmp/../.chutes-init:rw"], "init mounts"),
    ],
)
def test_any_other_init_flag_or_mount_is_refused(change, match):
    arguments = _workload_arguments()
    container.check_arguments(arguments)
    entry = arguments.index("--entrypoint=/.chutes-init/sh")
    with pytest.raises(SessionFailed, match=match):
        container.check_arguments([*arguments[:entry], *change, *arguments[entry:]])


def test_a_create_without_the_init_is_still_the_graders_form():
    """The OpenShell grader's create (no init, ``--entrypoint=sleep``) passes the argument check."""
    arguments = [a for a in _workload_arguments() if a != container.RUNC_INIT_BIND]
    entry = arguments.index("--entrypoint=/.chutes-init/sh")
    arguments[entry:] = ["--entrypoint=sleep", arguments[entry + 1], "infinity"]
    container.check_arguments(arguments)


def test_the_init_bind_is_admitted_once_with_its_own_source_only():
    arguments = _workload_arguments()
    rw = [
        a.replace(",ro=true", "") if a == container.RUNC_INIT_BIND else a
        for a in arguments
    ]
    with pytest.raises(SessionFailed, match="init mounts"):
        container.check_arguments(rw)


@pytest.mark.asyncio
async def test_the_readback_reads_the_shell_init_as_podman_writes_it(tmp_path):
    td = FakeTD(tmp_path)
    await _create_and_read_back(td, {"user": None, "workdir": None, "env": {}})
    document = td._inspect()
    assert "Init" not in document["HostConfig"]
    assert document["Path"] == "/.chutes-init/sh" == container.RUNC_INIT_DESTINATION
    assert document["Args"] == ["-c", "sleep infinity; exit $?"]
    assert document["Config"]["Entrypoint"] == ["/.chutes-init/sh"]
    assert document["Config"]["Cmd"] == ["-c", "sleep infinity; exit $?"]
    assert {
        "Type": "bind",
        "Source": "/etc/chutes-sandbox/bin/busybox",
        "Destination": "/.chutes-init/sh",
        "RW": False,
    } in document["Mounts"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("HostConfig.Init", True),  # podman's init (it forwards signals)
        ("Path", "sleep"),
        ("Path", "/run/podman-init"),
        ("Args", ["infinity"]),
        ("Args", ["-c", "sleep infinity"]),  # busybox would exec the sleep: no reaping
        ("Args", None),
        ("Config.Entrypoint", ["sleep"]),
        ("Config.Cmd", ["infinity"]),
        (
            "Mounts",
            [
                {
                    "Type": "bind",
                    "Source": source,
                    "Destination": destination,
                    "RW": False,
                }
                for source, destination in container.CONSTANT_BINDS
            ],
        ),
        (
            "Mounts",
            [
                {
                    "Type": "bind",
                    "Source": source,
                    "Destination": destination,
                    "RW": False,
                }
                for source, destination in container.CONSTANT_BINDS
            ]
            + [
                {
                    "Type": "bind",
                    "Source": "/etc/chutes-sandbox/bin/busybox",
                    "Destination": "/.chutes-init/sh",
                    "RW": True,
                }
            ],
        ),
    ],
)
async def test_the_readback_refuses_a_container_without_the_shell_init(
    tmp_path, path, value
):
    td = FakeTD(tmp_path)
    td.inspect_overrides[path] = value
    with pytest.raises(ReadbackMismatch):
        await _create_and_read_back(td, {"user": None, "workdir": None, "env": {}})


@pytest.mark.parametrize(
    "change",
    [
        ["--mount", "type=bind,source=/,destination=/host"],
        [
            "--mount",
            "type=bind,source=/etc/chutes-sandbox/hosts,destination=/.chutes-init/sh,ro=true",
        ],
        ["--tmpfs", "/.chutes-init"],
        ["--tmpfs", "/work"],
        ["--rootfs"],
        ["--rootfs=/"],
    ],
)
def test_the_two_token_mount_forms_and_rootfs_are_refused(change):
    """``--mount <spec>`` and ``--tmpfs <dir>`` (whose destination the check does
    not read) and ``--rootfs`` in any form are refused, in a workload's and in a runner's create.
    """
    workload = _workload_arguments()
    entry = workload.index(f"--entrypoint={container.RUNC_INIT_DESTINATION}")
    with pytest.raises(SessionFailed, match="does not read"):
        container.check_arguments([*workload[:entry], *change, *workload[entry:]])
    runner = container.runner_create_arguments(
        "6a1b2c3d-4e5f-4a6b-8c7d-8e9f0a1b2c3d",
        RUNNER_REFERENCE,
        RUNTIME_TMPFS,
        MASKS,
        socket_dir=SOCKET_DIR,
    )
    entry = next(i for i, a in enumerate(runner) if a.startswith("--entrypoint="))
    with pytest.raises(SessionFailed, match="does not read"):
        container.check_arguments(
            [*runner[:entry], *change, *runner[entry:]],
            runner_bind=(SOCKET_DIR, container.RUNNER_SOCKET_DIR),
        )
