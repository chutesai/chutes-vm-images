"""The managed GCP SEV-SNP image's once-per-boot vTPM dictionary-attack lockout reset.

A privileged oneshot runs the quoter's ``--reset-lockout`` mode before every unit that runs the
quoter; no unit requires it, so a failed reset blocks no boot, and no Python source or public route
runs the reset mode.
"""

import configparser
import json
from pathlib import Path

import yaml
from tree_files import rglob_following_links

from tests.unit.test_vtpm_quote_unavailable import (
    NONCE,
    QUOTE,
    _platform,
    _public_client,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
GUEST = REPO_ROOT / "ansible/guest"
ROLES = GUEST / "roles"
UNIT = ROLES / "vtpm-quoter/files/chutes-vtpm-lockout-reset.service"
UNIT_NAME = UNIT.name
TASKS = ROLES / "vtpm-quoter/tasks/lockout-reset.yml"
SHARED_TASKS = ROLES / "vtpm-quoter/tasks/main.yml"
PLAYBOOK = GUEST / "playbooks/cpu-tee-vm.yml"
VTPM_PLAY = "Install GCE vTPM quoter (GCP SEV-SNP image identity)"
GCP_SNP = [
    "(tee_type | default('tdx')) in ['sev-snp', 'snp', 'amd-snp']",
    "(provider | default('')) == 'gcp'",
]
# Every Python source that runs the quoter (directly, or through chutes_agent.registration's
# helpers) and the unit whose process imports it.
QUOTER_RUNNERS = {
    "src/chutes-guest-services/chutes_guest_services/services/attestation.py": "attestation-service.service",
    "src/chutes-agent/chutes_agent/": "chutes-agent.service",
    "src/chutes-vm-guest/chutes_vm_guest/": "chutes-vm-guest.service",
}
QUOTER_USES = (
    "_VTPM_QUOTE_BIN",
    "_maybe_vtpm_quote",
    "_maybe_ak_cert_sha256",
    "_vtpm_quote_attempt",
    "_gen_vtpm_quote",
    "chutes-vtpm-quote",
)
# The owner-VM stage 0 is its own image: no managed image installs its package or runs its role,
# and it resets the lockout itself, once, at its service start, before either listener exists.
# These are the only stage-0 paths allowed to name the reset mode.
STAGE0_PACKAGE = "src/chutes-owner-vm-stage0/chutes_owner_vm_stage0/"
STAGE0_RESET_SOURCES = {STAGE0_PACKAGE + "backend_gcp.py"}
STAGE0_RESET_ROLE_FILES = {"owner-vm-stage0/tasks/vtpm-quoter.yml"}


def _unit(path: Path, *, strict: bool = True) -> configparser.ConfigParser:
    """A unit file's sections; ``strict=False`` for units that repeat a key (``Environment=``)."""
    parser = configparser.ConfigParser(interpolation=None, strict=strict)
    parser.optionxform = str  # unit keys are case-sensitive
    parser.read_string(path.read_text(encoding="utf-8"))
    return parser


def _role_unit(name: str) -> Path:
    (path,) = [p for p in ROLES.glob(f"*/files/{name}")]
    return path


def test_the_unit_resets_once_per_boot_before_every_quoter_runner_and_blocks_nothing():
    unit = _unit(UNIT)
    service = unit["Service"]
    assert service["Type"] == "oneshot"
    assert service["ExecStart"] == "/usr/local/bin/chutes-vtpm-quote --reset-lockout"
    assert "Restart" not in service and "RemainAfterExit" not in service
    assert service["StandardError"] == "journal"
    assert 0 < int(service["TimeoutStartSec"]) <= 60
    assert unit["Unit"]["ConditionPathExists"] == "/dev/tpmrm0"
    for key in ("FailureAction", "OnFailure", "SuccessAction", "StartLimitAction"):
        assert key not in unit["Unit"], key
    before = set(unit["Unit"]["Before"].split())
    assert set(QUOTER_RUNNERS.values()) <= before
    # Wanted by the target that wants the quoter's runners, so it is in their boot transaction.
    assert unit["Install"]["WantedBy"] == "multi-user.target"
    for name in sorted(set(QUOTER_RUNNERS.values())):
        assert (
            _unit(_role_unit(name), strict=False)["Install"]["WantedBy"]
            == "multi-user.target"
        )
    # Ordering only: no other unit names it, so none requires it and its failure blocks nothing.
    for path in sorted(ROLES.rglob("*.service")):
        if path != UNIT:
            assert UNIT_NAME not in path.read_text(encoding="utf-8"), path


def test_every_python_runner_of_the_quoter_starts_after_the_reset():
    """A new runner of the quoter outside these packages fails here until its unit is ordered after
    the reset."""
    runners = sorted(
        path.relative_to(REPO_ROOT).as_posix()
        for path in rglob_following_links(REPO_ROOT / "src", "*.py")
        if any(use in path.read_text(encoding="utf-8") for use in QUOTER_USES)
        and not path.relative_to(REPO_ROOT).as_posix().startswith(STAGE0_PACKAGE)
    )
    assert runners, "no runner of the quoter found"
    for runner in runners:
        prefixes = [prefix for prefix in QUOTER_RUNNERS if runner.startswith(prefix)]
        assert len(prefixes) == 1, runner


def test_no_python_source_runs_the_reset_mode():
    """In the managed images only the boot unit runs ``--reset-lockout``; no service, route
    or agent path does. Stage 0's one start-up reset is the only other source allowed to name it.
    """
    users = sorted(
        path.relative_to(REPO_ROOT).as_posix()
        for path in rglob_following_links(REPO_ROOT / "src", "*.py")
        if "--reset-lockout" in path.read_text(encoding="utf-8")
    )
    assert set(users) <= STAGE0_RESET_SOURCES, users
    in_roles = sorted(
        path.relative_to(ROLES).as_posix()
        for path in ROLES.rglob("*")
        if path.is_file()
        and path.suffix != ".go"
        and "--reset-lockout" in path.read_text(encoding="utf-8", errors="replace")
    )
    managed = [path for path in in_roles if path not in STAGE0_RESET_ROLE_FILES]
    assert managed == [
        "vtpm-quoter/files/chutes-vtpm-lockout-reset.service",
        "vtpm-quoter/tasks/lockout-reset.yml",
    ]


def test_the_stage0_exception_is_only_the_stage0_package():
    """The allowance above names stage 0's own package and role only, so a managed-image
    source or role that starts running the reset mode still fails the guard."""
    assert all(path.startswith(STAGE0_PACKAGE) for path in STAGE0_RESET_SOURCES)
    assert all(path.startswith("owner-vm-stage0/") for path in STAGE0_RESET_ROLE_FILES)
    for prefix in QUOTER_RUNNERS:
        assert not prefix.startswith(STAGE0_PACKAGE)
        assert not STAGE0_PACKAGE.startswith(prefix)


def test_the_gcp_snp_play_installs_and_enables_the_unit_after_the_quoter():
    plays = yaml.safe_load(PLAYBOOK.read_text(encoding="utf-8"))
    (play,) = [play for play in plays if play.get("name") == VTPM_PLAY]
    includes = [
        task["ansible.builtin.include_role"]
        for task in play["tasks"]
        if "ansible.builtin.include_role" in task
    ]
    assert includes == [
        {"name": "vtpm-quoter"},
        {"name": "vtpm-quoter", "tasks_from": "lockout-reset.yml"},
    ]
    for task in play["tasks"]:
        if "ansible.builtin.include_role" in task:
            assert task["when"] == GCP_SNP, task["name"]
    copy_task, enable = yaml.safe_load(TASKS.read_text(encoding="utf-8"))
    assert copy_task["ansible.builtin.copy"] == {
        "src": UNIT_NAME,
        "dest": f"/etc/systemd/system/{UNIT_NAME}",
        "owner": "root",
        "group": "root",
        "mode": "0644",
    }
    assert enable["ansible.builtin.systemd"] == {
        "name": UNIT_NAME,
        "enabled": True,
        "daemon_reload": True,
    }
    # Stage 0 builds its quoter from the shared tasks/main.yml and installs no unit for it.
    assert UNIT_NAME not in SHARED_TASKS.read_text(encoding="utf-8")


def test_a_public_vtpm_quote_never_resets_the_lockout(monkeypatch, tmp_path):
    """The unauthenticated route (behind the public nginx front) runs the real generator,
    which spawns the quoter in its quote mode only (``--nonce``), never ``--reset-lockout``, however
    often it is asked."""
    calls = tmp_path / "argv.log"
    _platform(
        monkeypatch,
        tmp_path,
        quoter_body=f"echo \"$@\" >> '{calls}'; echo '{json.dumps(QUOTE)}'",
    )
    client = _public_client()
    for _ in range(3):
        response = client.get("/vtpm/quote", params={"nonce": NONCE})
        assert response.status_code == 200, response.text
    lines = calls.read_text().splitlines()
    assert len(lines) == 3
    for line in lines:
        flag, qualifying = line.split(" ")
        assert flag == "--nonce" and len(qualifying) == 64
    assert "--reset-lockout" not in calls.read_text()
