"""Root inside a customer's container on a GPU placement (``chutes_agent.workload_identity``).

The same user namespace, nine capabilities, seccomp profile and masks as on a CPU placement, with the
two differences a GPU needs: no device masks, and no limit on locked memory. The host-written compute
type has to agree with the measured image, and an official chute never runs as root.
"""

from types import SimpleNamespace

import pytest
from chutes_agent import prod_compat, workload_identity, workload_masks
from chutes_agent.runner import ChuteRunner
from chutes_agent.workload_identity import ROOT_MASKS, WorkloadIdentity

BASE = 3 << 20
CAPABILITIES = [
    "--cap-add=CHOWN",
    "--cap-add=DAC_OVERRIDE",
    "--cap-add=FOWNER",
    "--cap-add=FSETID",
    "--cap-add=SETUID",
    "--cap-add=SETGID",
    "--cap-add=KILL",
    "--cap-add=SYS_CHROOT",
    "--cap-add=NET_BIND_SERVICE",
]
ROOT_ARGS = [
    "--user=0:0",
    f"--uidmap=0:{BASE}:65536",
    f"--gidmap=0:{BASE}:65536",
    "--cap-drop=ALL",
    *CAPABILITIES,
    "--security-opt=no-new-privileges",
    "--security-opt=seccomp=/etc/chutes-agent/workload-seccomp-root.json",
]
ROOT_MASK = "--security-opt=mask=" + ":".join(sorted(f"/sys/{path}" for path in ROOT_MASKS))


@pytest.fixture
def image(monkeypatch, tmp_path):
    """Sets what the measured root filesystem says: a GPU image or not; an empty sysfs."""
    marker = tmp_path / "artifact-source.json"
    monkeypatch.setattr(workload_identity, "GPU_IMAGE_MARKER", marker)
    (tmp_path / "sys").mkdir()
    monkeypatch.setattr(workload_masks, "SYS_ROOT", str(tmp_path / "sys"))

    def set_gpu(gpu):
        marker.write_text("{}") if gpu else marker.unlink(missing_ok=True)

    return set_gpu


def root():
    return WorkloadIdentity(container_root=True, id_base=BASE)


def test_gpu_root_is_cpu_root_without_device_masks_and_with_unlimited_locked_memory(image):
    image(True)
    assert root().podman_args("gpu") == [*ROOT_ARGS, ROOT_MASK, "--ulimit=memlock=-1:-1"]
    image(False)
    cpu = root().podman_args("cpu")
    assert cpu[: len(ROOT_ARGS)] == ROOT_ARGS
    assert not [arg for arg in cpu if "ulimit" in arg]
    # A GPU container's root reads no kernel interface that the CPU container's root doesn't.
    masked = {path for arg in cpu if "mask=" in arg for path in arg.split("mask=")[1].split(":")}
    assert set(ROOT_MASK.split("mask=")[1].split(":")) < masked


def test_a_locked_down_gpu_container_is_unchanged(image):
    image(True)
    assert WorkloadIdentity().podman_args("gpu") == [
        "--user=1000:1000",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--security-opt=seccomp=/etc/chutes-agent/workload-seccomp.json",
        "--cap-add=IPC_LOCK",
    ]
    assert WorkloadIdentity().podman_args("gpu", official=True) == WorkloadIdentity().podman_args("gpu")


@pytest.mark.parametrize(
    "compute_type, gpu_image",
    [("gpu", False), ("cpu", True), ("GPU", True), ("", False), (None, False), (None, True)],
)
def test_root_needs_the_compute_type_and_the_measured_image_to_agree(image, compute_type, gpu_image):
    image(gpu_image)
    with pytest.raises(RuntimeError, match="not this image's"):
        root().podman_args(compute_type)


def test_an_official_chute_never_runs_as_root(image):
    image(True)
    with pytest.raises(RuntimeError, match="official chute"):
        root().podman_args("gpu", official=True)


def _runner(compute_type="gpu", grant=None):
    runner = ChuteRunner.__new__(ChuteRunner)
    runner.config = SimpleNamespace(compute_type=compute_type)
    runner._prod_compat = grant
    return runner


JOB = {"container_root": True, "job_id": "job"}


def test_the_signed_claim_is_accepted_for_a_customers_job_only(image):
    image(True)
    assert _runner()._signed_container_root(JOB, {}) is True
    assert _runner()._signed_container_root({"job_id": "job"}, {}) is False
    with pytest.raises(RuntimeError, match="requires a signed job"):
        _runner()._signed_container_root({"container_root": True}, {})
    with pytest.raises(RuntimeError, match="deploy body differs"):
        _runner()._signed_container_root({"job_id": "job"}, {"container_root": True})
    with pytest.raises(RuntimeError, match="must be a boolean"):
        _runner()._signed_container_root({**JOB, "container_root": 1}, {})


def test_an_official_launch_or_guest_refuses_the_claim(image):
    image(True)
    with pytest.raises(RuntimeError, match="official chute"):
        _runner(grant=object())._signed_container_root(JOB, {})
    for value in (True, "yes", 1):
        with pytest.raises(RuntimeError, match="official chute"):
            _runner()._signed_container_root({**JOB, prod_compat.PROD_COMPAT_CLAIM: value}, {})
    # Without the root claim an official launch passes this check.
    assert _runner(grant=object())._signed_container_root({"job_id": None}, {}) is False


@pytest.mark.parametrize("compute_type, gpu_image", [("gpu", False), ("cpu", True)])
def test_the_claim_needs_the_measured_image_too(image, compute_type, gpu_image):
    image(gpu_image)
    with pytest.raises(RuntimeError, match="not this image's"):
        _runner(compute_type)._signed_container_root(JOB, {})


def test_a_cpu_job_keeps_its_root(image):
    image(False)
    assert _runner("cpu")._signed_container_root(JOB, {}) is True
