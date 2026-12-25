"""owner-vm-stage0.yml's first play under ansible-playbook: the fixed class values, the committed
CPython digest, the checkpoint's derived names and the CPython check's derived names, each refused
from an extra-var and an inputs file; clean inputs pass on all four backend inventories (bare-metal
TDX and SEV-SNP, GCP TDX and SEV-SNP).

Runs the real first play (loaded from the playbook, with the confirmation skipped) in a scratch git
checkout holding copies of this checkout's vars, group_vars, VERSION, build-input locks and identity
tool, followed by a marker play.
Needs ``ansible-playbook`` (``ANSIBLE_PLAYBOOK`` or on PATH); skipped otherwise.
"""

import json
import os
import shutil
import subprocess

import pytest
import yaml

from .conftest import REPO_ROOT

GUEST = REPO_ROOT / "ansible/guest"
PLAYBOOK = GUEST / "playbooks/owner-vm-stage0.yml"
ANSIBLE = os.environ.get("ANSIBLE_PLAYBOOK") or shutil.which("ansible-playbook")
INVENTORIES = (
    "inventory.cpu.yml",
    "inventory.snp.yml",
    "inventory.snp-gcp.yml",
    "inventory.tdx-gcp.yml",
)
GCP_INVENTORIES = ("inventory.snp-gcp.yml", "inventory.tdx-gcp.yml")
OTHER_DIGEST = "ab" * 32
CLASS_REFUSAL = "owner-vm-stage0.yml builds the fixed stage-0 class"
CHECKPOINT_REFUSAL = "the keyed build checkpoint derives these itself"
CPYTHON_REFUSAL = "the CPython archive digest checks derive these themselves"
TEMPLATE_REFUSAL = "Jinja template, which Ansible resolves anew"
GATES_REFUSAL = "derived by the build; no extra-var"
STAGE0_GATES_REFUSAL = "the stage-0 roles' gates derive these themselves"

pytestmark = pytest.mark.skipif(
    ANSIBLE is None, reason="ansible-playbook is not installed"
)


def _ansible():
    """``ansible-playbook`` started by its own Python interpreter with ``-B`` when its launcher names
    one: the lookup plugins load from the scratch tree, and bytecode beside them would dirty the
    tree whatever a host's launcher does with ``PYTHONDONTWRITEBYTECODE``."""
    with open(ANSIBLE, "rb") as launcher:
        first = launcher.readline()
    if first.startswith(b"#!"):
        interpreter = first[2:].decode("utf-8", errors="replace").split()
        if interpreter and os.path.basename(interpreter[0]).startswith("python"):
            return [interpreter[0], "-B", ANSIBLE]
    return [ANSIBLE]


def _git(root, *arguments):
    """git under the identity tool's own rules: no system or global configuration, no per-user
    excludes or attributes (a HOME and XDG_CONFIG_HOME of the test's own) and no inherited ``GIT_*``
    variable, so a host's settings never change what the scratch commit records against what the
    tool then judges."""
    environment = {
        name: value for name, value in os.environ.items() if not name.startswith("GIT_")
    }
    home = root.parent / "git-home"
    environment.update(
        {
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            "HOME": str(home),
            "XDG_CONFIG_HOME": str(home / ".config"),
        }
    )
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=s0",
            "-c",
            "user.email=s0@example.test",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.hooksPath=/dev/null",
            "-C",
            str(root),
            *arguments,
        ],
        check=True,
        capture_output=True,
        env=environment,
    )


def _tree_findings(guest):
    """The identity tool's reasons the scratch tree is not clean and the untracked paths it saw,
    each with its type, size and age against the scratch commit (for a failure message)."""
    import importlib.util

    root = guest.parent.parent
    spec = importlib.util.spec_from_file_location(
        "scratch_cpu_build_identity",
        REPO_ROOT / "guest-tools/scripts/cpu-build-identity.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    listing = module._git(
        root,
        "ls-files",
        "--others",
        module._COMMITTED_EXCLUDES,
        "-z",
        "--",
        ".",
        *module._output_exclusion(root, root / "out/image"),
    )
    committed = (root / ".git/index").stat().st_mtime
    untracked = []
    for entry in filter(None, listing.split(b"\0")):
        path = root / entry.decode("utf-8", errors="replace")
        info = path.lstat()
        head = path.read_bytes()[:24] if path.is_file() else b""
        untracked.append(
            f"{entry!r} mode {oct(info.st_mode)} size {info.st_size} "
            f"{info.st_mtime - committed:+.2f} s {head!r}"
        )
    findings = [*module.tree_findings(root, root / "out/image"), *untracked]
    version = subprocess.run(
        [*_ansible(), "--version"], capture_output=True, text=True, timeout=120
    )
    print("ansible-playbook", ANSIBLE, os.path.realpath(ANSIBLE), _ansible())
    print(version.stdout, version.stderr)
    print(*findings, sep="\n")
    return findings


def _key(path, seed):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    path.write_bytes(
        ec.derive_private_key(seed, ec.SECP256R1())
        .public_key()
        .public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )
    return str(path)


def _tree(tmp_path):
    """A git checkout shaped like this one (copies, committed: the build identity judges its commit, its
    clean flag and its committed lock) holding play 1 and a marker play."""
    root = tmp_path / "tree"
    guest = root / "ansible/guest"
    for relative in (
        "ansible/guest/vars",
        "ansible/guest/playbooks/group_vars",
        "ansible/guest/playbooks/lookup_plugins",
        "guest-tools/build-inputs",
    ):
        shutil.copytree(
            REPO_ROOT / relative,
            root / relative,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    shutil.copy(GUEST / "VERSION", guest / "VERSION")
    (root / "guest-tools/scripts").mkdir()
    shutil.copy(
        REPO_ROOT / "guest-tools/scripts/cpu-build-identity.py",
        root / "guest-tools/scripts",
    )
    for inventory in INVENTORIES:
        shutil.copy(GUEST / inventory, guest / inventory)
    first = yaml.safe_load(PLAYBOOK.read_text())[0]
    marker = {
        "name": "marker",
        "hosts": "host",
        "gather_facts": False,
        "tasks": [
            {
                "name": "marker",
                "ansible.builtin.debug": {"msg": "SECOND PLAY RAN"},
            }
        ],
    }
    (guest / "playbooks/owner-vm-stage0.yml").write_text(
        yaml.safe_dump([first, marker], sort_keys=False)
    )
    _git(root, "init", "-q", "--template=", "-b", "main")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "tree")
    return guest


def _inputs(tmp_path, inventory):
    """The backend's anchor inputs (bare metal: the launch key, which is also the claim-token key, the
    Chutes validator's CA and the managed origin; GCP: a claim-token key and the firmware index)."""
    trust = tmp_path / "trust"
    trust.mkdir(exist_ok=True)
    if inventory in GCP_INVENTORIES:
        return [
            "-e",
            json.dumps(
                {"owner_vm_claim_token_key_srcs": [_key(trust / "claim.pub", 0x60)]}
            ),
            "-e",
            f"gce_firmware_index_path={trust / 'index.json'}",
        ]
    (trust / "api-ca.pem").write_bytes(b"api CA\n")
    return [
        "-e",
        f"chutes_validator_pubkey_src={_key(trust / 'launch.pub', 0x61)}",
        "-e",
        f"chutes_vm_api_ca_src={trust / 'api-ca.pem'}",
        "-e",
        "chutes_managed_control_url=https://cvm.chutes.test",
    ]


def _run(tmp_path, inventory, *extra, inputs=True):
    guest = _tree(tmp_path)
    environment = {
        "HOME": str(tmp_path),
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "NO_CACHE": "true",
        "ANSIBLE_LOCAL_TEMP": str(tmp_path / "ansible-tmp"),
        "ANSIBLE_NOCOLOR": "1",
        "ANSIBLE_RETRY_FILES_ENABLED": "0",
        # The lookup plugins load from the tree; no bytecode may dirty it (the identity records tree_clean).
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    result = subprocess.run(
        [
            *_ansible(),
            "-i",
            inventory,
            "playbooks/owner-vm-stage0.yml",
            "-e",
            "owner_vm_stage0_release=s0-2604.1",
            "-e",
            "auto_approve=true",
            *(_inputs(tmp_path, inventory) if inputs else []),
            *extra,
        ],
        cwd=guest,
        env=environment,
        capture_output=True,
        text=True,
        timeout=300,
    )
    result.guest = guest
    return result


@pytest.mark.parametrize("inventory", INVENTORIES)
def test_clean_inputs_pass_play_1_on_each_backend(tmp_path, inventory):
    result = _run(tmp_path, inventory)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-2000:]
    expected = {
        "inventory.cpu.yml": "owner-vm-stage0-tdx",
        "inventory.snp.yml": "owner-vm-stage0-snp",
        "inventory.snp-gcp.yml": "owner-vm-stage0-gcp-snp",
        "inventory.tdx-gcp.yml": "owner-vm-stage0-gcp-tdx",
    }[inventory]
    assert "SECOND PLAY RAN" in result.stdout
    # Play 1 reports the final image path: its own directory, not the managed class's.
    assert f"/out/image/{expected}/" in result.stdout
    # ... and records this build's identity there.
    (sidecar,) = (result.guest.parent.parent / "out/image" / expected).glob(
        "*.build-identity.json"
    )
    document = json.loads(sidecar.read_text())
    assert document["schema"] == "chutes.owner-vm-stage0-build-identity"
    assert document["source"]["tree_clean"] is True, _tree_findings(result.guest)
    assert document["dev_identity"] is True
    assert document["stage0"]["backend"] == (
        "gcp" if inventory in GCP_INVENTORIES else "bare-metal"
    )
    assert document["stage0"]["tee_type"] == (
        "sev-snp"
        if inventory in ("inventory.snp.yml", "inventory.snp-gcp.yml")
        else "tdx"
    )
    assert len(document["trust_anchors"]["claim_token_keys"]) == 1


def test_the_gpu_class_is_bare_metal_tdx_with_an_image_directory_of_its_own(tmp_path):
    result = _run(tmp_path, "inventory.cpu.yml", "-e", "owner_vm_stage0_gpu=true")
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-2000:]
    assert "/out/image/owner-vm-stage0-gpu-tdx/" in result.stdout
    for index, inventory in enumerate(INVENTORIES[1:]):
        work = tmp_path / str(index)
        work.mkdir()
        result = _run(work, inventory, "-e", "owner_vm_stage0_gpu=true")
        assert result.returncode != 0, inventory
        assert "bare metal TDX only" in result.stdout, result.stdout[-2000:]
        assert "SECOND PLAY RAN" not in result.stdout, inventory


@pytest.mark.parametrize(
    "label, extra, refusal",
    [
        (
            "forged hit, mode unset",
            ["-e", "build_checkpoint_hit=true"],
            CHECKPOINT_REFUSAL,
        ),
        (
            "forged hit and key, mode unset",
            [
                "-e",
                json.dumps({"build_checkpoint_hit": True, "build_checkpoint_key": "k"}),
            ],
            CHECKPOINT_REFUSAL,
        ),
        (
            "forged admission",
            ["-e", "build_checkpoint_admitted=true"],
            CHECKPOINT_REFUSAL,
        ),
        (
            "lockdown dropped",
            ["-e", "chutes_owner_kernel_lockdown=false"],
            CLASS_REFUSAL,
        ),
        ("not the stage-0 class", ["-e", "owner_vm_stage0=false"], CLASS_REFUSAL),
        ("owner connect", ["-e", "owner_connect=true"], CLASS_REFUSAL),
        ("debug build", ["-e", "debug_build=true"], CLASS_REFUSAL),
        (
            "other GPU driver packages",
            ["-e", json.dumps({"owner_vm_stage0_gpu_packages": []})],
            STAGE0_GATES_REFUSAL,
        ),
        ("a managed class's directory", ["-e", "build_env=snp-gcp"], CLASS_REFUSAL),
        (
            "another CPython digest",
            ["-e", f"guest_python_archive_sha256={OTHER_DIGEST}"],
            CLASS_REFUSAL,
        ),
        (
            "a forged archive stat",
            [
                "-e",
                json.dumps(
                    {"guest_python_archive": {"stat": {"checksum": OTHER_DIGEST}}}
                ),
            ],
            CPYTHON_REFUSAL,
        ),
        (
            "a forged expected digest",
            ["-e", f"guest_python_expected_sha256={OTHER_DIGEST}"],
            CPYTHON_REFUSAL,
        ),
        # A value true in play 1's checks and false where a later play reads it.
        (
            "a templated lockdown",
            [
                "-e",
                "chutes_owner_kernel_lockdown={{ ansible_play_name.startswith('Confirm') }}",
            ],
            TEMPLATE_REFUSAL,
        ),
        (
            "a templated key in a file-like JSON overlay",
            [
                "-e",
                json.dumps({"chutes_vm_api_ca_src": "{% if true %}/tmp/ca{% endif %}"}),
            ],
            TEMPLATE_REFUSAL,
        ),
        # The shared gates' derived names (the dm-verity facts, the vTPM quoter's Go lock entry).
        (
            "a forged dm-verity fact",
            ["-e", "dmv_kernel_release=7.0.0-31-generic"],
            GATES_REFUSAL,
        ),
        (
            "a forged Go lock entry",
            ["-e", json.dumps({"vtpm_go_lock_entry": {"sha256": OTHER_DIGEST}})],
            GATES_REFUSAL,
        ),
        # The stage-0 roles' own gates.
        (
            "a forged kernel module package version",
            [
                "-e",
                json.dumps(
                    {"owner_vm_stage0_modules_package": {"stdout": "7.0.0-30.30"}}
                ),
            ],
            STAGE0_GATES_REFUSAL,
        ),
        (
            "an emptied seed builder purge list",
            ["-e", json.dumps({"owner_vm_seed_builder_packages": []})],
            STAGE0_GATES_REFUSAL,
        ),
        (
            "a forged sudoers find",
            [
                "-e",
                json.dumps({"owner_vm_stage0_sudoers": {"matched": 0, "files": []}}),
            ],
            STAGE0_GATES_REFUSAL,
        ),
        (
            "a forged D-Bus read-back",
            ["-e", json.dumps({"owner_vm_stage0_dbus_left": {"results": []}})],
            STAGE0_GATES_REFUSAL,
        ),
    ],
)
def test_play_1_refuses_an_override_of_a_fixed_or_derived_value(
    tmp_path, label, extra, refusal
):
    result = _run(tmp_path, "inventory.snp-gcp.yml", *extra)
    assert result.returncode != 0, label
    assert refusal in result.stdout, (label, result.stdout[-3000:])
    assert "SECOND PLAY RAN" not in result.stdout, label


def test_an_inputs_file_cannot_drop_the_lockdown_or_forge_a_hit(tmp_path):
    for index, overlay in enumerate(
        (
            "chutes_owner_kernel_lockdown: false\n",
            "build_checkpoint_hit: true\nbuild_checkpoint_key: x\n",
        )
    ):
        work = tmp_path / str(index)
        work.mkdir()
        inputs = work / "inputs.yml"
        inputs.write_text(overlay)
        result = _run(work, "inventory.cpu.yml", "-e", f"@{inputs}")
        assert result.returncode != 0, overlay
        assert "SECOND PLAY RAN" not in result.stdout, overlay


def test_a_gcp_stage0_without_its_firmware_index_or_claim_token_key_is_refused(
    tmp_path,
):
    result = _run(tmp_path, "inventory.snp-gcp.yml", inputs=False)
    assert result.returncode != 0
    assert "SECOND PLAY RAN" not in result.stdout
    assert "gce_firmware_index_path" in result.stdout


def test_a_forged_identity_fact_is_refused(tmp_path):
    result = _run(
        tmp_path,
        "inventory.cpu.yml",
        "-e",
        json.dumps({"owner_vm_stage0_identity": {"dev_identity": False}}),
    )
    assert result.returncode != 0
    assert "this play records the stage-0 build identity itself" in result.stdout


def _bake_check(tmp_path, identity, variables):
    """The stage-0 role's bake-time comparison, verbatim, against a recorded identity kept as play 1 keeps it."""
    tasks = yaml.safe_load((GUEST / "roles/owner-vm-stage0/tasks/main.yml").read_text())
    (check,) = [
        t
        for t in tasks
        if t["name"]
        == "Require the baked stage-0 anchors to equal the recorded build identity"
    ]
    record = tmp_path / "identity.json"
    record.write_text(json.dumps(identity))
    playbook = [
        {
            "hosts": "host",
            "gather_facts": False,
            "tasks": [
                {
                    "ansible.builtin.set_fact": {
                        "owner_vm_stage0_identity": "{{ lookup('ansible.builtin.file', '%s') | from_json }}"
                        % record
                    }
                }
            ],
        },
        {"hosts": "host", "gather_facts": False, "tasks": [check]},
    ]
    (tmp_path / "bake.yml").write_text(yaml.safe_dump(playbook, sort_keys=False))
    (tmp_path / "inventory").write_text("[host]\nlocalhost ansible_connection=local\n")
    return subprocess.run(
        [
            *_ansible(),
            "-i",
            str(tmp_path / "inventory"),
            str(tmp_path / "bake.yml"),
            "-e",
            json.dumps(variables),
        ],
        env={
            "HOME": str(tmp_path),
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "ANSIBLE_LOCAL_TEMP": str(tmp_path / "t"),
            "ANSIBLE_NOCOLOR": "1",
        },
        capture_output=True,
        text=True,
        timeout=300,
    )


def _identity_anchors(tmp_path, backend):
    """A recorded identity and the matching baked inputs (the role's variables) for ``backend``."""
    import hashlib

    key = _key(tmp_path / "claim.pub", 0x62)
    digest = hashlib.sha256((tmp_path / "claim.pub").read_bytes()).hexdigest()
    anchors = {
        "claim_token_keys": [{"key_id": "x" * 64, "sha256": digest}],
        "launch_public_key_id": None,
        "launch_public_key_sha256": None,
        "api_ca_sha256": None,
        "managed_control_url": None,
    }
    baked = {
        "owner_vm_stage0_release": "s0-2604.1",
        "owner_vm_stage0_backend": backend,
        "tee_type": "tdx" if backend == "bare-metal" else "sev-snp",
        "owner_vm_claim_token_key_srcs": [key],
        "owner_vm_stage0_channel": "development",
    }
    if backend == "bare-metal":
        launch = _key(tmp_path / "launch.pub", 0x64)
        (tmp_path / "api-ca.pem").write_bytes(b"api CA\n")
        anchors.update(
            launch_public_key_id="7" * 64,
            launch_public_key_sha256=hashlib.sha256(
                (tmp_path / "launch.pub").read_bytes()
            ).hexdigest(),
            api_ca_sha256=hashlib.sha256(b"api CA\n").hexdigest(),
            managed_control_url="https://cvm.chutes.test",
        )
        baked.update(
            chutes_validator_pubkey_src=launch,
            chutes_vm_launch_key_id="7" * 64,
            chutes_vm_api_ca_src=str(tmp_path / "api-ca.pem"),
            chutes_managed_control_url="https://cvm.chutes.test",
        )
    identity = {
        "schema": "chutes.owner-vm-stage0-build-identity",
        "stage0": {
            "release": "s0-2604.1",
            "backend": backend,
            "tee_type": baked["tee_type"],
            "channel": "development",
        },
        "trust_anchors": anchors,
        "dev_identity": True,
    }
    return identity, baked


@pytest.mark.parametrize("backend", ["bare-metal", "gcp"])
def test_the_role_bakes_only_what_play_1_recorded(tmp_path, backend):
    """Every recorded anchor (on bare metal also the launch key's bytes and id and the Chutes
    validator's CA bytes; on GCP all of them null) and the development channel."""
    identity, baked = _identity_anchors(tmp_path, backend)
    other = _key(tmp_path / "other.pub", 0x63)
    (tmp_path / "other-ca.pem").write_bytes(b"another API CA\n")
    passed = _bake_check(tmp_path, identity, baked)
    assert passed.returncode == 0, passed.stdout[-3000:]
    # A production identity (dev_identity false) bakes under the production channel.
    production = json.loads(json.dumps(identity))
    production["stage0"]["channel"], production["dev_identity"] = "production", False
    (tmp_path / "production").mkdir()
    passed = _bake_check(
        tmp_path / "production",
        production,
        {**baked, "owner_vm_stage0_channel": "production"},
    )
    assert passed.returncode == 0, passed.stdout[-3000:]
    changes = [
        {"owner_vm_claim_token_key_srcs": [other]},
        {
            "owner_vm_claim_token_key_srcs": baked["owner_vm_claim_token_key_srcs"]
            + [other]
        },
        {"owner_vm_stage0_release": "s0-2604.2"},
        {"tee_type": "sev-snp" if backend == "bare-metal" else "tdx"},
    ]
    recorded = []
    if backend == "bare-metal":
        changes += [
            {"chutes_managed_control_url": "https://other.chutes.test"},
            {"chutes_validator_pubkey_src": other},
            {"chutes_vm_launch_key_id": "8" * 64},
            {"chutes_vm_api_ca_src": str(tmp_path / "other-ca.pem")},
        ]
    else:
        # A GCP identity naming any bare-metal anchor is refused.
        for name, value in (
            ("launch_public_key_id", "7" * 64),
            ("launch_public_key_sha256", "7" * 64),
            ("api_ca_sha256", "7" * 64),
            ("managed_control_url", "https://cvm.chutes.test"),
        ):
            changed = json.loads(json.dumps(identity))
            changed["trust_anchors"][name] = value
            recorded.append(changed)
    # The recorded channel is this play's (development here), and dev_identity agrees with it.
    for name, value in (("channel", "production"),):
        changed = json.loads(json.dumps(identity))
        changed["stage0"][name] = value
        recorded.append(changed)
    changed = json.loads(json.dumps(identity))
    changed["dev_identity"] = False
    recorded.append(changed)
    changes.append({"owner_vm_stage0_channel": "production"})
    cases = [(identity, {**baked, **change}) for change in changes] + [
        (doc, baked) for doc in recorded
    ]
    for index, (document, variables) in enumerate(cases):
        work = tmp_path / str(index)
        work.mkdir()
        refused = _bake_check(work, document, variables)
        assert refused.returncode != 0, (index, variables, document)
        assert "differ from the build identity" in refused.stdout, index
