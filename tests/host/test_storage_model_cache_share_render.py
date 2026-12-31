"""The model cache's share of the volume (chutefs_model_cache_max_percent) reaches the measured
storage env only when set, and only as an integer."""

import copy
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
ROLE = ROOT / "ansible/guest/roles/storage-node"
NAME = "CHUTEFS_MODEL_CACHE_MAX_PERCENT"


def _render(tmp_path: Path, value) -> dict:
    defaults = yaml.safe_load((ROLE / "defaults/main.yml").read_text())
    assert defaults["chutefs_model_cache_max_percent"] == ""
    tasks = [
        copy.deepcopy(task)
        for task in yaml.safe_load((ROLE / "tasks/main.yml").read_text())
        if "chutefs_model_cache_max_percent" in str(task.get("when", ""))
    ]
    assert [sorted(set(task) - {"name", "when"}) for task in tasks] == [
        ["ansible.builtin.assert"],
        ["ansible.builtin.lineinfile"],
    ]
    target = tmp_path / "storage.env"
    target.write_text((ROLE / "files/storage.env").read_text())
    module = tasks[1]["ansible.builtin.lineinfile"]
    assert module["regexp"] == f"^{NAME}="
    assert module["path"] == "/etc/chutes-storage/storage.env" and module["create"] is False
    module["path"] = str(target)
    ansible = os.environ.get("ANSIBLE_PLAYBOOK") or shutil.which("ansible-playbook")
    if not ansible:
        if os.environ.get("CHUTES_REQUIRE_TOOLING"):
            pytest.fail("Ansible is required for measured env rendering")
        pytest.skip("Ansible is unavailable")
    executable = Path(ansible).resolve().parent / "python"
    playbook = tmp_path / "render.yml"
    (tmp_path / "ansible.cfg").write_text("[defaults]\n")
    playbook.write_text(
        yaml.safe_dump(
            [
                {
                    "hosts": "localhost",
                    "connection": "local",
                    "gather_facts": False,
                    "vars": {
                        **defaults,
                        "chutefs_model_cache_max_percent": value,
                        "ansible_python_interpreter": str(executable),
                    },
                    "tasks": tasks,
                }
            ]
        )
    )
    result = subprocess.run(
        [ansible, "-i", "localhost,", str(playbook)],
        cwd=tmp_path,
        env={**os.environ, "ANSIBLE_CONFIG": str(tmp_path / "ansible.cfg")},
        text=True,
        capture_output=True,
        timeout=60,
    )
    if result.returncode != 0:
        assert NAME not in target.read_text().replace(f"({NAME})", "")
        raise ValueError(result.stdout + result.stderr)
    return dict(
        line.split("=", 1)
        for line in target.read_text().splitlines()
        if line and not line.startswith("#")
    )


def test_unset_share_is_not_rendered(tmp_path):
    values = _render(tmp_path, "")
    assert NAME not in values
    assert values["CHUTEFS_MODEL_CACHE_MAX_BYTES"] == "107374182400"
    assert values["CHUTEFS_MODEL_READ_GRANTS"] == "false"


def test_a_set_share_is_rendered_as_an_integer(tmp_path):
    assert _render(tmp_path, "80")[NAME] == "80"
    (tmp_path / "again").mkdir()
    assert _render(tmp_path / "again", 80)[NAME] == "80"


@pytest.mark.parametrize("value", ["0", "101", "75.5", "75%", "all", " 75"])
def test_a_share_outside_1_to_100_stops_the_build(tmp_path, value):
    with pytest.raises(ValueError, match="must be an integer from 1 to 100"):
        _render(tmp_path, value)


def test_the_sites_storage_image_for_gpu_hosts_keeps_a_model_for_eight_gpus(tmp_path):
    inventory = yaml.safe_load((ROOT / "ansible/guest/inventory.storage-vms.yml").read_text())
    share = inventory["all"]["vars"]["chutefs_model_cache_max_percent"]
    assert _render(tmp_path, share)[NAME] == "75"
    # A model of 756 GB, in a volume of 1,000 GiB.
    assert 1000 * 1024**3 * share // 100 > 756 * 10**9
