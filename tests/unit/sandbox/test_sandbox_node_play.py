"""The guarded sandbox-node play and the class's packaging boundary."""

from __future__ import annotations

from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
GUEST = REPO / "ansible" / "guest"
PLAYBOOK = GUEST / "playbooks" / "cpu-tee-vm.yml"
ROLE = GUEST / "roles" / "sandbox-node"


def _plays():
    return yaml.safe_load(PLAYBOOK.read_text("utf-8"))


def test_one_guarded_play_after_the_installers_and_before_measurement():
    plays = _plays()
    names = [play["name"] for play in plays]
    index = names.index("Install the sandbox class before measurement")
    assert (
        names[index - 1] == "Install immutable CPU BYOVM integration before measurement"
    )
    # The last play before RTMR3.
    assert names[index + 1] == "Extend RTMR3 with guest software stack"
    roles = {
        task["ansible.builtin.include_role"]["name"]: position
        for position, item in enumerate(plays)
        for task in item.get("tasks", [])
        if "ansible.builtin.include_role" in task
    }
    for installer in (
        "chutes-agent",
        "attestation-service",
        "security",
        "chutes-vm-guest",
    ):
        assert roles[installer] < index
    assert roles["rtmr3-measure"] > index
    play = plays[index]
    assert play["hosts"] == "vm" and play["become"] is True
    (task,) = play["tasks"]
    assert task["ansible.builtin.include_role"] == {"name": "sandbox-node"}
    assert task["when"] == "sandbox_node | default(false) | bool"
    # Fact-free (every play sets gather_facts, and only the fact readers gather).
    assert play["gather_facts"] is False
    assert set(play) == {
        "name",
        "hosts",
        "gather_facts",
        "vars_files",
        "become",
        "tags",
        "tasks",
    }


def test_the_playbook_gains_no_owner_connect_bool_and_no_role_assertion():
    source = PLAYBOOK.read_text("utf-8")
    # The provisioning install and the pinned-runtime play's WireGuard install (sshd's removal reads
    # guest_login). The sandbox class adds none.
    assert source.count("owner_connect | bool") == 2
    assert source.count("sandbox-node") == 2  # the include and the tag
    # The owner-connect predicate, the guard, the GCP prepare task's SEV-SNP platform-policy inputs
    # (a sandbox SEV-SNP build's prepared provenance signs the policy) and its topology selection
    # (the sandbox class's one provenance holds every shape's row, so --gcp-topology all) and its
    # lower-layer record (the mode the class's role measured from the image's own podman); none of
    # them is a role assertion. The in-run signing task re-runs the prepare task's arguments
    # expression for expression (three more uses), and the gVisor runtime record
    # (--sandbox-oci-runtimes) is in both expressions (two more uses), neither a role assertion.
    # The first play's lock check takes the sandbox_release lock for a sandbox build (one more use).
    # The block-device purge of the managed chute and storage images skips the class (one more use).
    assert source.count("sandbox_node | default(false) | bool") == 12
    prepare = next(
        task
        for play in _plays()
        for task in play.get("tasks", [])
        if task.get("name")
        == "Prepare unsigned canonical GCP provenance from the build-time prediction"
    )
    assert (
        "sandbox_node | default(false) | bool"
        in prepare["vars"]["reproduction_snp_platform_policy_args"]
    )
    assert (
        "(['--gcp-topology', 'all'] if (sandbox_node | default(false) | bool) else [])"
        in prepare["vars"]["reproduction_measurement_args"]
    )
    assert (
        "(['--sandbox-lower-layers', reproduction_base ~ '.sandbox-lower-layers.json']"
        in prepare["vars"]["reproduction_measurement_args"]
    )
    assert (
        "(['--sandbox-oci-runtimes', reproduction_base ~ '.sandbox-oci-runtimes.json']"
        in prepare["vars"]["reproduction_measurement_args"]
    )


def test_the_role_asserts_the_class_in_its_own_tasks():
    tasks = yaml.safe_load((ROLE / "tasks" / "main.yml").read_text("utf-8"))
    first = tasks[0]["ansible.builtin.assert"]["that"]
    assert "not (owner_connect | bool)" in first
    assert "sandbox_node | default(false) | bool" in first
    # The class is built for TDX and for SEV-SNP (test_snp_image.py), nothing else.
    assert "(tee_type | default('')) in ['tdx', 'sev-snp']" in first
    assert "(provider | default('')) == 'gcp'" in first
    stat = next(task for task in tasks if "ansible.builtin.stat" in task)
    assert (
        stat["ansible.builtin.stat"]["path"]
        == "/etc/nginx/conf.d/chutes-cpu-attestation.conf"
    )
    names = [task["name"] for task in tasks]
    install = names.index(
        "Install the sandbox packages (root-owned, directories 0755, files 0644)"
    )
    scrub = names.index(
        "Remove that bytecode (the manifest and the measured tree carry sources "
        "only)"
    )
    assert scrub > install
    for check in (
        "Import check, sandboxd's unit environment",
        "Import check, the egress service's unit environment",
        "Import check, the agent's environment with the sandbox drop-in",
    ):
        task = tasks[names.index(check)]["ansible.builtin.command"]
        assert task["argv"][:2] == ["env", "-i"] and "-B" in task["argv"]
        assert task["chdir"] == "/"
    assert not any(
        "ansible.builtin.systemd" in task for task in tasks
    ), "nothing is enabled"


def test_the_role_refuses_an_image_without_nsenter():
    """Every namespace command runs through nsenter (``network.in_namespace``), so the build checks
    the image has it, as it checks the 8443 front."""
    from chutes_sandbox import network

    tasks = yaml.safe_load((ROLE / "tasks" / "main.yml").read_text("utf-8"))
    names = [task["name"] for task in tasks]
    stat = tasks[names.index("Require nsenter in the image")]
    assert stat["ansible.builtin.stat"]["path"] == "/usr/bin/nsenter"
    assert stat["register"] == "sandbox_nsenter"
    refuse = tasks[names.index("Refuse an image without nsenter")]
    assert refuse["ansible.builtin.assert"]["that"] == [
        "sandbox_nsenter.stat.exists",
        "sandbox_nsenter.stat.executable",
    ]
    assert names.index("Refuse an image without nsenter") < names.index(
        "Install the sandbox packages (root-owned, directories 0755, files 0644)"
    )
    assert network.in_namespace("sbx-x", "true")[0] == "nsenter"


def test_no_sandbox_path_in_any_ordinary_role():
    markers = (
        "chutes-sandbox",
        "chutes_sandbox",
        "sandbox_node",
        "/opt/chutes-sandbox",
        "sandboxd",
    )
    for path in sorted((GUEST / "roles").rglob("*")):
        if not path.is_file() or ROLE in path.parents:
            continue
        try:
            text = path.read_text("utf-8")
        except UnicodeDecodeError:
            continue
        for marker in markers:
            assert marker not in text, (path.relative_to(REPO), marker)


def test_no_sandbox_module_under_chutes_guest_common():
    common = REPO / "src" / "chutes-guest-common" / "chutes_guest_common"
    assert not list(common.rglob("sandbox*"))


def test_the_runner_and_channel_are_untouched_by_the_class():
    for name in ("runner.py", "channel.py"):
        source = (REPO / "src/chutes-agent/chutes_agent" / name).read_text("utf-8")
        assert "chutes_sandbox" not in source and "sandbox_node" not in source
