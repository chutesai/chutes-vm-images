"""Podman's own process 1 (``--init``, catatonit) in a customer's container.

A service script waits for a process that has ended, so process 1 has to collect it.
The real behaviour is in ``tests/host/test_container_root_cdi_hooks_real.py``.
"""

import inspect
from pathlib import Path

import pytest
import yaml
from chutes_agent.runner import ChuteRunner

from tests.unit.test_chute_runner_signed_body import harness_env  # noqa: F401
from tests.unit.test_chute_runner_signed_body import Harness, _body

ROLE = Path(__file__).resolve().parents[2] / "ansible/guest/roles/chutes-agent"


@pytest.mark.asyncio
async def test_a_container_gets_podmans_process_1_and_keeps_its_command(
    harness_env, tmp_path, attested_identity, launch_signer  # noqa: F811
):
    harness = Harness(tmp_path, attested_identity, launch_signer)
    assert (await harness.deploy(_body(launch_signer)))["status"] == "deployed"
    create = harness.podman_run()
    command = create.index("chutes")
    assert create.count("--init") == 1 and create.index("--init") < command - 1
    assert "@sha256:" in create[command - 1]
    assert create[command : command + 2] == ["chutes", "run"]


def test_an_official_chute_keeps_its_process_tree():
    source = inspect.getsource(ChuteRunner._deploy_fenced)
    assert source.count('"--init"') == 1
    assert 'if not compat:\n' in source[: source.index('cmd += ["--init"]')][-420:]


def test_the_image_brings_the_program():
    """Podman only recommends the package, and the images install no recommended ones."""
    tasks = yaml.safe_load((ROLE / "tasks/container-runtime.yml").read_text())
    names = [task["name"] for task in tasks]
    install = names.index("Install the process 1 that Podman puts into a container")
    assert names.index("Install the exact chute container runtime") < install
    assert tasks[install]["ansible.builtin.apt"] == {
        "name": "catatonit={{ catatonit_package_version }}",
        "state": "present",
        "install_recommends": False,
    }
    assert tasks[install + 1]["ansible.builtin.command"] == (
        "/usr/libexec/podman/catatonit --version"
    )
    defaults = yaml.safe_load((ROLE / "defaults/main.yml").read_text())
    assert defaults["catatonit_package_version"] == "0.2.1-2build1"
