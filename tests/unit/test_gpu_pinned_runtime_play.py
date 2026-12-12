"""gpu-tee-vm.yml's pinned-runtime play, and the cleanup play's re-run of the DKMS signing check.

The pinned-runtime play is one fact-free play right after the gpu play: it installs the pinned runtime
(``install-guest-pinned-runtime.yml``, ``install-nvevidence-pinned-runtime.yml``, cosign, WireGuard,
nftables, Podman) and sets ``cpu_pinned_runtime_installed``, on which every in-place copy skips. The
cleanup play re-runs ``verify-dkms-unsigned.py`` in every build, so a build that skips the gpu role (a
checkpoint hit) still fails on a DKMS signing key or a signed module.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
GUEST = ROOT / "ansible/guest"
PLAYBOOK = GUEST / "playbooks/gpu-tee-vm.yml"
CPU_PLAYBOOK = GUEST / "playbooks/cpu-tee-vm.yml"
ROLES = GUEST / "roles"
GUEST_SERVICES = ROLES / "guest-services/tasks"
PINNED_SKIP = "not (cpu_pinned_runtime_installed | default(false) | bool)"
PINNED_PLAY = (
    "Install the pinned runtime after the NVIDIA closure"
)
SETTER = "Record that the pinned runtime is installed"
COSIGN_PLAY = "Install the measured cosign verifier for the platform agent"
CLEANUP_PLAY = "Remove transient build state and SSH"
GD_TASK = (
    "Re-verify that DKMS made no signing key and signed no module"
)
LDCONFIG_TASK = (
    "Rebuild the dynamic linker cache after the build guest's last package change"
)
# install-nvevidence-cli.yml's runtime tasks the pinned-runtime play runs, in order.
NVEVIDENCE_RUNTIME_TASKS = [
    "Resolve the NVIDIA evidence CPython archive's expected digest",
    "Require the NVIDIA evidence runtime's pinned CPython 3.12 archive",
    "Install the pinned NVIDIA evidence Python runtime",
    "Create the isolated NVIDIA evidence virtualenv",
    "Render hash-locked NVIDIA evidence dependencies",
    "Install exact locked NVIDIA evidence dependencies without an editable install",
]
RENDER = "Render hash-locked NVIDIA evidence dependencies"
GPU_PLAYS = [
    "Validate immutable GPU artifact build contract",
    "Launch plain build VM",
    "Install common guest base",
    "Install pinned NVIDIA driver, fabric, evidence, and CDI inputs",
    PINNED_PLAY,
    # The checkpoint cut (development only, every task under the mode)
    "Cut the keyed build checkpoint and resume over it (build_checkpoint dev)",
    "Install the locked guest services and NVIDIA evidence source",
    "Install shared attestation service",
    COSIGN_PLAY,
    "Install the measured GPU owner ingress policy before listeners",
    "Install workload-only GPU owner access",
    "Install platform Podman agent",
    "Install reservation config disk bootstrap",
    "Strip build-time attestation state before sealing",
    "Install immutable mode, device, CDI, and service gates",
    "Apply guest security hardening",
    "Lock accounts and console",
    "Install immutable GPU owner integration after account lockdown",
    "Install deterministic platform-only runtime RTMR3",
    CLEANUP_PLAY,
    "Finalize the shared artifact image",
    "Seal read-only root and export direct-boot sidecars",
    "Predict, evidence-gate, and sign the exact GPU matrix",
    # A checkpoint hit's dev build record (development only)
    "Record a checkpoint-resumed development build (build_checkpoint dev)",
]
# A checkpoint hit skips each pinned include (the checkpoint holds its result).
NOT_HIT = "not (hostvars[groups['host'] | first]['build_checkpoint_hit'] | default(false) | bool)"


def _plays(playbook: Path = PLAYBOOK) -> list[dict]:
    return yaml.safe_load(playbook.read_text())


def _play(name: str, playbook: Path = PLAYBOOK) -> dict:
    (play,) = [play for play in _plays(playbook) if play["name"] == name]
    return play


def _tasks(path: Path) -> list[dict]:
    return yaml.safe_load(path.read_text())


def _named(tasks: list[dict], name: str) -> dict:
    (task,) = [task for task in tasks if task.get("name") == name]
    return task


def _include(name: str, role: str, tasks_from: str) -> dict:
    return {
        "name": name,
        "when": NOT_HIT,
        "ansible.builtin.include_role": {"name": role, "tasks_from": tasks_from},
    }


def test_the_gpu_play_list_has_the_pinned_runtime_play_right_after_the_gpu_play():
    assert [play["name"] for play in _plays()] == GPU_PLAYS
    # gpu-byovm.yml (owner GPU images) imports the same plays, so it takes the play too.
    owner = _plays(GUEST / "playbooks/gpu-byovm.yml")
    assert [item["ansible.builtin.import_playbook"] for item in owner] == [
        "gpu-tee-vm.yml"
    ]


def test_the_pinned_runtime_play_holds_exactly_the_source_plays_includes_in_their_order():
    play = _play(PINNED_PLAY)
    assert {k: v for k, v in play.items() if k != "tasks"} == {
        "name": PINNED_PLAY,
        "hosts": "vm",
        "gather_facts": False,  # fact-free
        "become": True,
        "tags": ["pinned-runtime"],
        "handlers": [
            {
                "name": "Global handlers",
                "ansible.builtin.import_tasks": "{{ playbook_dir }}/../handlers/main.yml",
            }
        ],
    }
    # No condition on any include but a checkpoint hit's skip (the checkpoint holds them): every
    # gpu-tee-vm.yml build runs the source plays (guest-services, cosign, provision, chutes-agent)
    # and their included task files whole; the order is theirs. The fact is set in every build.
    assert play["tasks"] == [
        _include(
            "Install the guest Python runtime and its locked dependencies",
            "guest-services",            "install-guest-pinned-runtime.yml",
        ),
        _include(
            "Install the NVIDIA evidence Python runtime and its locked dependencies",
            "guest-services",            "install-nvevidence-pinned-runtime.yml",
        ),
        _include(
            "Install the pinned chute image signature verifier",
            "cosign",
            "install-cosign.yml",
        ),
        _include(
            "Install WireGuard userspace and tools for the owner connect tunnel",
            "chutes-provision",
            "wireguard.yml",
        ),
        _include(
            "Install the chutes-agent firewall dependency",
            "chutes-agent",
            "firewall-dependency.yml",
        ),
        _include(
            "Install the exact chute container runtime and retire Docker",
            "chutes-agent",
            "container-runtime.yml",
        ),
        {
            "name": SETTER,
            "ansible.builtin.set_fact": {"cpu_pinned_runtime_installed": True},
        },
    ]
    # The source plays are unconditional, so the pinned-runtime play's includes are too.
    names = [p["name"] for p in _plays()]
    for source in (
        "Install the locked guest services and NVIDIA evidence source",
        COSIGN_PLAY,
        "Install workload-only GPU owner access",
        "Install platform Podman agent",
    ):
        assert names.index(PINNED_PLAY) < names.index(source), source
        assert all(
            "when" not in task or task["when"] == PINNED_SKIP
            for task in _play(source)["tasks"]
        ), source
    # The CPU playbook's pinned-runtime play has the same includes without the NVIDIA evidence runtime.
    cpu = _play(
        "Install the pinned runtime before the checkpoint cut",
        CPU_PLAYBOOK,
    )
    cpu_includes = [
        (
            t["ansible.builtin.include_role"]["name"],
            t["ansible.builtin.include_role"]["tasks_from"],
        )
        for t in cpu["tasks"]
        if "ansible.builtin.include_role" in t
    ]
    gpu_includes = [
        (
            t["ansible.builtin.include_role"]["name"],
            t["ansible.builtin.include_role"]["tasks_from"],
        )
        for t in play["tasks"]
        if "ansible.builtin.include_role" in t
    ]
    assert sorted(gpu_includes) == sorted(
        cpu_includes + [("guest-services", "install-nvevidence-pinned-runtime.yml")]
    )


def test_the_cosign_play_and_the_role_files_skip_their_in_place_copies_only_on_the_fact():
    cosign = _play(COSIGN_PLAY)
    assert cosign["tasks"] == [
        {
            "ansible.builtin.include_role": {
                "name": "cosign",
                "tasks_from": "install-cosign",
            },
            "when": PINNED_SKIP,
        }
    ]
    # The role files' in-place includes.
    for path, include in (
        (
            GUEST_SERVICES / "install-guest-services.yml",
            "Install system dependencies for Python and Git (unless pinned)",
        ),
        (
            GUEST_SERVICES / "install-guest-services.yml",
            "Install the locked Python runtime and dependencies (unless pinned)",
        ),
        (
            ROLES / "chutes-agent/tasks/main.yml",
            "Install the native activation firewall dependency (unless pinned)",
        ),
        (
            ROLES / "chutes-agent/tasks/main.yml",
            "Install the exact container runtime and retire Docker (unless pinned)",
        ),
        (
            ROLES / "chutes-provision/tasks/main.yml",
            "Install and check WireGuard userspace and tools (unless pinned)",
        ),
    ):
        assert _named(_tasks(path), include)["when"] == PINNED_SKIP, include
    # install-nvevidence-cli.yml: exactly the runtime tasks skip, on the fact alone; its directory, source and
    # lock copies, launchers and import check run in every build.
    tasks = _tasks(GUEST_SERVICES / "install-nvevidence-cli.yml")
    conditioned = [task["name"] for task in tasks if "when" in task]
    assert conditioned == NVEVIDENCE_RUNTIME_TASKS
    for name in NVEVIDENCE_RUNTIME_TASKS:
        assert _named(tasks, name)["when"] == PINNED_SKIP, name
    assert [task["name"] for task in tasks if "when" not in task] == [
        "Create measured NVIDIA evidence source directory",
        "Copy NVIDIA evidence source",
        "Copy NVIDIA evidence dependency lock",
        "Install fixed-source NVIDIA evidence launcher",
        "Install fixed-source NVSwitch state reader launcher",
        "Validate NVIDIA evidence imports from locked dependencies",
    ]


def test_the_nvevidence_pinned_runtime_creates_the_directory_as_the_in_place_file_does():
    entry = _tasks(GUEST_SERVICES / "install-nvevidence-pinned-runtime.yml")
    in_place = _tasks(GUEST_SERVICES / "install-nvevidence-cli.yml")
    assert [task["name"] for task in entry] == [
        "Create the measured NVIDIA evidence directory for the pinned runtime",
        "Create a staging directory for the NVIDIA evidence runtime's inputs",
        "Stage the NVIDIA evidence dependency lock for the lock render",
        "Stage the locked-requirements renderer for the NVIDIA evidence lock render",
        *NVEVIDENCE_RUNTIME_TASKS,
        "Remove the NVIDIA evidence runtime's staging directory",
    ]
    # First: /opt/chutes-nvevidence with the in-place file's attributes (its first task), which then finds it
    # as it would have made it.
    assert in_place[0]["name"] == "Create measured NVIDIA evidence source directory"
    assert (
        entry[0]["ansible.builtin.file"]
        == in_place[0]["ansible.builtin.file"]
        == {
            "path": "/opt/chutes-nvevidence",
            "state": "directory",
            "owner": "root",
            "group": "root",
            "mode": "0755",
        }
    )
    assert entry[1] == {
        "name": "Create a staging directory for the NVIDIA evidence runtime's inputs",
        "ansible.builtin.tempfile": {
            "state": "directory",
            "suffix": "nvevidence-runtime",
        },
        "register": "nvevidence_pinned_runtime_dir",
    }
    # The render's two inputs, staged from the checkout: the same files the in-place copies install
    # (install-nvevidence-cli.yml's lock copy; install-guest-services.yml's renderer, from the same checkout file).
    assert entry[2]["ansible.builtin.copy"] == {
        "src": "{{ playbook_dir }}/../../../nvevidence/poetry.lock",
        "dest": "{{ nvevidence_pinned_runtime_dir.path }}/poetry.lock",
        "mode": "0644",
    }
    assert (
        _named(in_place, "Copy NVIDIA evidence dependency lock")[
            "ansible.builtin.copy"
        ]["src"]
        == entry[2]["ansible.builtin.copy"]["src"]
    )
    assert entry[3]["ansible.builtin.copy"] == {
        "src": "{{ playbook_dir }}/../../../guest-tools/scripts/poetry-lock-requirements.py",
        "dest": "{{ nvevidence_pinned_runtime_dir.path }}/poetry-lock-requirements.py",
        "mode": "0644",
    }
    pack = _named(
        _tasks(GUEST_SERVICES / "install-guest-services.yml"),
        "Pack the root build artifacts and guest source packages on the controller",
    )["ansible.builtin.command"]["argv"]
    assert pack[-3:] == [
        "-C",
        "{{ playbook_dir }}/../../../guest-tools/scripts",
        "poetry-lock-requirements.py",
    ]
    assert entry[-1] == {
        "name": "Remove the NVIDIA evidence runtime's staging directory",
        "ansible.builtin.file": {
            "path": "{{ nvevidence_pinned_runtime_dir.path }}",
            "state": "absent",
        },
    }


def test_each_pinned_nvevidence_task_is_verbatim_but_the_renders_two_input_paths():
    entry = _tasks(GUEST_SERVICES / "install-nvevidence-pinned-runtime.yml")
    in_place = _tasks(GUEST_SERVICES / "install-nvevidence-cli.yml")
    for name in NVEVIDENCE_RUNTIME_TASKS:
        pinned = _named(entry, name)
        original = {k: v for k, v in _named(in_place, name).items() if k != "when"}
        if name != RENDER:
            assert pinned == original, name
    render = _named(entry, RENDER)["ansible.builtin.command"]["argv"]
    original = _named(in_place, RENDER)["ansible.builtin.command"]["argv"]
    assert original == [
        "/usr/bin/python3",
        "/opt/chutes-guest/poetry-lock-requirements.py",
        "/opt/chutes-nvevidence/poetry.lock",
        "/opt/chutes-nvevidence/requirements.lock",
    ]
    assert render == [
        "/usr/bin/python3",
        "{{ nvevidence_pinned_runtime_dir.path }}/poetry-lock-requirements.py",
        "{{ nvevidence_pinned_runtime_dir.path }}/poetry.lock",
        "/opt/chutes-nvevidence/requirements.lock",  # the same output path
    ]
    assert {
        k: v for k, v in _named(entry, RENDER).items() if k != "ansible.builtin.command"
    } == {
        k: v
        for k, v in _named(in_place, RENDER).items()
        if k not in ("ansible.builtin.command", "when")
    }
    # Byte level: the pinned file's text is the in-place text without its six condition lines and with the
    # two render input lines replaced.
    in_place_text = (GUEST_SERVICES / "install-nvevidence-cli.yml").read_text()
    start = in_place_text.index("- name: " + NVEVIDENCE_RUNTIME_TASKS[0] + "\n")
    end = in_place_text.index("- name: Install fixed-source NVIDIA evidence launcher\n")
    block = (
        in_place_text[start:end]
        .replace("  when: " + PINNED_SKIP + "\n", "")
        .rstrip("\n")
        + "\n"
    )
    assert in_place_text[start:end].count("  when: " + PINNED_SKIP + "\n") == 6
    block = block.replace(
        "      - /opt/chutes-guest/poetry-lock-requirements.py\n      - /opt/chutes-nvevidence/poetry.lock\n",
        '      - "{{ nvevidence_pinned_runtime_dir.path }}/poetry-lock-requirements.py"\n'
        '      - "{{ nvevidence_pinned_runtime_dir.path }}/poetry.lock"\n',
    )
    assert block in (GUEST_SERVICES / "install-nvevidence-pinned-runtime.yml").read_text()


def test_only_the_two_pinned_runtime_plays_set_the_fact():
    setters = []
    for path in sorted(GUEST.rglob("*.yml")):
        document = yaml.safe_load(path.read_text())
        if not isinstance(document, list):
            continue
        stack = list(document)
        while stack:
            item = stack.pop()
            if not isinstance(item, dict):
                continue
            for key in (
                "tasks",
                "block",
                "rescue",
                "always",
                "pre_tasks",
                "post_tasks",
                "handlers",
            ):
                stack.extend(item.get(key) or [])
            if "cpu_pinned_runtime_installed" in json.dumps(
                item.get("ansible.builtin.set_fact", {})
            ) or ("cpu_pinned_runtime_installed" in json.dumps(item.get("vars", {}))):
                setters.append((path.relative_to(GUEST).as_posix(), item.get("name")))
    assert sorted(setters) == [
        ("playbooks/cpu-tee-vm.yml", SETTER),
        ("playbooks/gpu-tee-vm.yml", SETTER),
    ]
    for path in sorted(GUEST.glob("inventory*.yml")) + sorted(
        (GUEST / "overlays").glob("*.yml")
    ):
        assert "cpu_pinned_runtime_installed" not in path.read_text(), path


def test_the_cleanup_play_reruns_the_gpu_roles_dkms_check_for_the_guest_kernel_before_the_cleanup_role():
    cleanup = _play(CLEANUP_PLAY)
    names = [task["name"] for task in cleanup["tasks"]]
    assert names.index(GD_TASK) < names.index("Clean transient build state")
    assert _named(cleanup["tasks"], GD_TASK) == {
        "name": GD_TASK,
        "when": [
            "manage_nvidia_drivers | default(true) | bool",
            "not skip_cuda | bool",
        ],
        "ansible.builtin.script": {
            "cmd": "{{ playbook_dir }}/../../../guest-tools/scripts/verify-dkms-unsigned.py"
            " --kernel {{ guest_native_kernel_release }}"
        },
        "changed_when": False,
    }

    # The gpu role's own check: the same script, inside the block whose two conditions the re-run takes.
    def blocks(tasks):
        for task in tasks:
            if "block" in task:
                yield task
                yield from blocks(task["block"])

    own_name = "Verify the build's DKMS made no signing key and signed no module"
    (block,) = [
        task
        for task in blocks(_tasks(ROLES / "gpu/tasks/device-setup.yml"))
        if any(t.get("name") == own_name for t in task["block"])
    ]
    assert block["when"] == _named(cleanup["tasks"], GD_TASK)["when"]
    own = _named(block["block"], own_name)
    assert (
        own["ansible.builtin.script"]["cmd"].replace(
            "{{ ansible_kernel }}", "{{ guest_native_kernel_release }}"
        )
        == _named(cleanup["tasks"], GD_TASK)["ansible.builtin.script"]["cmd"]
    )
    # guest_native_kernel_release is the exact release every class installs (no fact: the play is fact-free).
    variables = yaml.safe_load((GUEST / "playbooks/group_vars/all.yml").read_text())
    assert variables["guest_native_kernel_release"] == "7.0.0-30-generic"
    assert variables["skip_cuda"] is False
    assert cleanup["gather_facts"] is False
    script = ROOT / "guest-tools/scripts/verify-dkms-unsigned.py"
    assert script.is_file() and script.read_text().startswith(
        "#!/usr/bin/env python3\n"
    )


def test_the_linker_cache_is_rebuilt_once_after_the_build_guests_last_package_change():
    """ld.so.cache is written by whichever dpkg trigger ran ldconfig last, and the pinned-runtime play's
    Podman and WireGuard installs precede the attestation service's dpkg -i debs, so the cleanup play
    rebuilds it after the last package change of the build guest: after the cleanup role and remove-ssh
    (their purges), followed only by the needrestart drop-in's removal.
    """
    cleanup = _play(CLEANUP_PLAY)
    names = [task["name"] for task in cleanup["tasks"]]
    assert _named(cleanup["tasks"], LDCONFIG_TASK) == {
        "name": LDCONFIG_TASK,
        "ansible.builtin.command": {"argv": ["/usr/sbin/ldconfig"]},
        "changed_when": True,
    }
    position = names.index(LDCONFIG_TASK)
    for earlier in (
        "Clean transient build state",
        "Remove transient SSH access",
        "Strip builder SSH authorization while retaining measured owner SSH",
    ):
        assert names.index(earlier) < position, earlier
    assert names[position + 1 :] == [
        "Remove the build's needrestart kernel-hint drop-in"
    ]
    # The cleanup play is the last guest-side play, and the seal scrub deletes ldconfig's aux-cache.
    plays = _plays()
    vm = [i for i, play in enumerate(plays) if play["hosts"] == "vm"]
    assert vm[-1] == [play["name"] for play in plays].index(CLEANUP_PLAY)
    scrub = (ROLES / "dm-verity/tasks/main.yml").read_text()
    assert '"$root/var/cache/ldconfig/aux-cache"' in scrub
    # No other task of the GPU playbook runs ldconfig.
    runners = [
        (play["name"], task.get("name"))
        for play in plays
        for task in play.get("tasks") or []
        if "ldconfig" in json.dumps(task)
    ]
    assert runners == [(CLEANUP_PLAY, LDCONFIG_TASK)]
