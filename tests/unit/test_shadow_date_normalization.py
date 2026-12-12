"""normalize-shadow-dates.py and its place in the guest seal.

Field 3 (last password change) of etc/shadow records the UTC day each entry was created, so the
seal sets every positive field 3 to the seal epoch's day (19675) and refuses (writing nothing) a
non-empty field 5 below 99999 or a field 8 other than systemd-sysusers' locked-account marker. The
test with root uses the build-tool gate (``CHUTES_REQUIRE_BUILD_TESTS``).
"""

from __future__ import annotations

import errno
import importlib.util
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

UNIT_DIR = Path(__file__).resolve().parent
if str(UNIT_DIR) not in sys.path:
    sys.path.insert(0, str(UNIT_DIR))
import build_gate_testkit as gate  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "guest-tools/scripts/normalize-shadow-dates.py"
DM_VERITY_TASKS = ROOT / "ansible/guest/roles/dm-verity/tasks/main.yml"
spec = importlib.util.spec_from_file_location("normalize_shadow_dates", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

SEAL_EPOCH = 1700000000
SEAL_DAY = "19675"
SCRUB = "Scrub nondeterministic build residue before sealing the root"
NORMALIZE = "Normalize the password-change dates in the sealed root's shadow files"
REBAKE = "Re-bake the RTMR3 canonical baseline against the final rootfs"
SYSUSERS_LOCKED = {
    "systemd-network",
    "dhcpcd",
    "systemd-resolve",
    "tcpdump",
    "systemd-timesync",
}

# etc/shadow of a GCP TDX guest disk, whose password fields are lock markers only: 20688 is the
# cloud image's day, 20741 the build's.
FROZEN_SHADOW = """\
root:!*:20688:0:99999:7:::
daemon:*:20688:0:99999:7:::
bin:*:20688:0:99999:7:::
sys:*:20688:0:99999:7:::
sync:*:20688:0:99999:7:::
games:*:20688:0:99999:7:::
man:*:20688:0:99999:7:::
lp:*:20688:0:99999:7:::
mail:*:20688:0:99999:7:::
news:*:20688:0:99999:7:::
uucp:*:20688:0:99999:7:::
proxy:*:20688:0:99999:7:::
www-data:*:20688:0:99999:7:::
backup:*:20688:0:99999:7:::
list:*:20688:0:99999:7:::
irc:*:20688:0:99999:7:::
_apt:*:20688:0:99999:7:::
nobody:*:20688:0:99999:7:::
systemd-network:!*:20688:::::1:
dhcpcd:!*:20688:::::1:
messagebus:!*:20688::::::
syslog:!:20688::::::
systemd-resolve:!*:20688:::::1:
_chrony:!*:20688::::::
tss:!*:20688::::::
uuidd:!:20688::::::
sshd:!*:20688::::::
tcpdump:!*:20688:::::1:
landscape:!:20688::::::
fwupd-refresh:!*:20688::::::
polkitd:!*:20688::::::
usbmux:!:20741::::::
dnsmasq:!:20741::::::
systemd-timesync:!*:20741:::::1:
redis:!:20741::::::
tdx-attest:!:20741::::::
chutes:!:20741:0:99999:7:::
"""
# etc/shadow- of the same disk: the file before the build added the owner user.
FROZEN_SHADOW_BACKUP = FROZEN_SHADOW.replace("chutes:!:20741:0:99999:7:::\n", "")
# A password hash that must never appear in the tool's output.
HASH = "$6$sbsaltsalt$c2VjcmV0LWxvb2tpbmctaGFzaC1mb3ItdGhlLXRlc3Q"


def _root(tmp_path: Path, shadow: str, backup: str | None = None) -> Path:
    root = tmp_path / "root"
    (root / "etc").mkdir(parents=True)
    (root / "etc/shadow").write_text(shadow)
    if backup is not None:
        (root / "etc/shadow-").write_text(backup)
    for name in ("shadow", "shadow-"):
        if (root / "etc" / name).exists():
            os.chmod(root / "etc" / name, 0o640)
    return root


def _run(root: Path, epoch: int = SEAL_EPOCH) -> int:
    return module.main(["--root", str(root), "--epoch", str(epoch)])


def _lines(path: Path) -> list[list[str]]:
    return [line.split(":") for line in path.read_text().splitlines()]


def _shift_days(text: str, days: int) -> str:
    """The same entries created ``days`` days later (every positive field 3 moved)."""
    out = []
    for line in text.splitlines(keepends=True):
        fields = line.split(":")
        if fields[2].isdigit() and int(fields[2]) > 0:
            fields[2] = str(int(fields[2]) + days)
        out.append(":".join(fields))
    return "".join(out)


def _identity(path: Path) -> tuple[int, int, bytes]:
    st = path.stat()
    return st.st_ino, st.st_mtime_ns, path.read_bytes()


def test_the_seal_epoch_sets_every_positive_change_date_to_day_19675(tmp_path, capsys):
    root = _root(tmp_path, FROZEN_SHADOW, FROZEN_SHADOW_BACKUP)
    assert _run(root) == 0
    for name, before in (("shadow", FROZEN_SHADOW), ("shadow-", FROZEN_SHADOW_BACKUP)):
        old = [line.split(":") for line in before.splitlines()]
        new = _lines(root / "etc" / name)
        assert len(new) == len(old)
        for old_fields, new_fields in zip(old, new):
            assert new_fields[2] == SEAL_DAY
            # Only field 3 moves; field 8 (the sysusers lock marker) and every other field stay.
            assert new_fields[:2] + new_fields[3:] == old_fields[:2] + old_fields[3:]
        locked = {fields[0] for fields in new if fields[7] == "1"}
        assert locked == SYSUSERS_LOCKED
    out = capsys.readouterr().out
    assert (
        "etc/shadow: 37 entries, 37 change dates at day 19675 (2023-11-14), "
        "0 empty or 0 kept; rewritten"
    ) in out
    assert "etc/shadow-: 36 entries, 36 change dates at day 19675" in out


def test_a_shadow_written_on_another_day_normalizes_to_the_same_bytes(tmp_path):
    first = _root(tmp_path / "a", FROZEN_SHADOW, FROZEN_SHADOW_BACKUP)
    later = _root(
        tmp_path / "b",
        _shift_days(FROZEN_SHADOW, 1),
        _shift_days(FROZEN_SHADOW_BACKUP, 1),
    )
    assert (first / "etc/shadow").read_bytes() != (later / "etc/shadow").read_bytes()
    assert _run(first) == 0
    assert _run(later) == 0
    for name in ("shadow", "shadow-"):
        assert (first / "etc" / name).read_bytes() == (
            later / "etc" / name
        ).read_bytes()


def test_empty_and_zero_change_dates_are_kept(tmp_path, capsys):
    shadow = "a:!:::::::\nb:!:0::::::\nc:!:20741::::::\nd:!:007::::::\n"
    root = _root(tmp_path, shadow)
    assert _run(root) == 0
    assert (root / "etc/shadow").read_text() == (
        "a:!:::::::\nb:!:0::::::\nc:!:19675::::::\nd:!:19675::::::\n"
    )
    assert "4 entries, 2 change dates at day 19675 (2023-11-14), 2 empty or 0 kept" in (
        capsys.readouterr().out
    )


# A zero field 3 however written (all digits, value 0: libc reads 00 and 000 as 0, "change at
# next login") keeps its original bytes in etc/shadow and etc/shadow-; only positive values are
# rewritten.
ZEROS = ["0", "00", "000", "0000", "00000"]


@pytest.mark.parametrize("zero", ZEROS)
def test_zero_padded_zero_change_dates_keep_their_bytes_in_both_files(
    tmp_path, capsys, zero
):
    shadow = f"a:!:{zero}::::::\nb:!:20741:0:99999:7:::\nc:!:::::::\n"
    backup = f"a:!:{zero}::::::\nb:!:20688:0:99999:7:::\n"
    root = _root(tmp_path, shadow, backup)
    assert _run(root) == 0
    assert (root / "etc/shadow").read_text() == (
        f"a:!:{zero}::::::\nb:!:19675:0:99999:7:::\nc:!:::::::\n"
    )
    assert (root / "etc/shadow-").read_text() == (
        f"a:!:{zero}::::::\nb:!:19675:0:99999:7:::\n"
    )
    out = capsys.readouterr().out
    assert (
        "etc/shadow: 3 entries, 1 change dates at day 19675 (2023-11-14), 2 empty"
        in out
    )
    assert (
        "etc/shadow-: 2 entries, 1 change dates at day 19675 (2023-11-14), 1 empty"
        in out
    )


def test_a_shadow_whose_dates_are_only_zeros_or_empty_is_not_rewritten(
    tmp_path, capsys
):
    shadow = "".join(f"u{i}:!:{zero}::::::\n" for i, zero in enumerate(ZEROS)) + (
        "e:!:::::::\n"
    )
    root = _root(tmp_path, shadow, shadow)
    before = {name: _identity(root / "etc" / name) for name in ("shadow", "shadow-")}
    assert _run(root) == 0
    assert {
        name: _identity(root / "etc" / name) for name in ("shadow", "shadow-")
    } == before
    out = capsys.readouterr().out
    assert (
        out.count("6 entries, 0 change dates at day 19675 (2023-11-14), 6 empty") == 2
    )
    assert out.count("; unchanged") == 2


@pytest.mark.parametrize("positive", ["1", "01", "007", "000020741", "19675", "99999"])
def test_a_positive_change_date_is_rewritten_whatever_its_zero_padding(
    tmp_path, positive
):
    root = _root(tmp_path, f"a:!:{positive}::::::\n", f"a:!:{positive}::::::\n")
    assert _run(root) == 0
    for name in ("shadow", "shadow-"):
        assert (root / "etc" / name).read_text() == "a:!:19675::::::\n"


def test_zero_padded_zero_dates_are_idempotent(tmp_path, capsys):
    shadow = "a:!:00::::::\nb:!:20741::::::\nc:!:000:0:99999:7:::\n"
    root = _root(tmp_path, shadow, shadow)
    assert _run(root) == 0
    first = {name: _identity(root / "etc" / name) for name in ("shadow", "shadow-")}
    for name in ("shadow", "shadow-"):
        assert (root / "etc" / name).read_text() == (
            "a:!:00::::::\nb:!:19675::::::\nc:!:000:0:99999:7:::\n"
        )
    capsys.readouterr()
    assert _run(root) == 0
    assert {
        name: _identity(root / "etc" / name) for name in ("shadow", "shadow-")
    } == first
    assert capsys.readouterr().out.count("; unchanged") == 2


def test_the_normalization_is_idempotent_and_leaves_a_normalized_file_alone(
    tmp_path, capsys
):
    root = _root(tmp_path, FROZEN_SHADOW, FROZEN_SHADOW_BACKUP)
    assert _run(root) == 0
    first = {name: _identity(root / "etc" / name) for name in ("shadow", "shadow-")}
    capsys.readouterr()
    assert _run(root) == 0
    assert {
        name: _identity(root / "etc" / name) for name in ("shadow", "shadow-")
    } == first
    out = capsys.readouterr().out
    assert out.count("; unchanged") == 2
    assert "rewritten" not in out


def test_a_file_without_a_trailing_newline_keeps_that(tmp_path):
    root = _root(tmp_path, "a:!:20741::::::\nb:!:20741::::::")
    assert _run(root) == 0
    assert (root / "etc/shadow").read_text() == "a:!:19675::::::\nb:!:19675::::::"


@pytest.mark.parametrize("expiry", ["", "1"])
def test_field_8_passes_when_empty_or_the_locked_account_marker_1(tmp_path, expiry):
    root = _root(tmp_path, f"svc:!*:20741:::::{expiry}:\n")
    assert _run(root) == 0
    assert (root / "etc/shadow").read_text() == f"svc:!*:19675:::::{expiry}:\n"


@pytest.mark.parametrize("expiry", ["0", "2", "20741", "19675", "01", "x"])
def test_any_other_field_8_is_refused_and_nothing_is_written(tmp_path, capsys, expiry):
    root = _root(
        tmp_path,
        f"root:!*:20741:0:99999:7:::\nsvc:!*:20741:::::{expiry}:\n",
        FROZEN_SHADOW_BACKUP,
    )
    before = {name: _identity(root / "etc" / name) for name in ("shadow", "shadow-")}
    assert _run(root) == 3
    assert {
        name: _identity(root / "etc" / name) for name in ("shadow", "shadow-")
    } == before
    err = capsys.readouterr().err
    assert "REFUSED: etc/shadow: account svc: field 8 (account expiry)" in err
    assert "neither empty nor 1" in err


@pytest.mark.parametrize("maximum", ["", "99999", "100000"])
def test_field_5_passes_when_empty_or_at_least_99999(tmp_path, maximum):
    root = _root(tmp_path, f"chutes:!:20741:0:{maximum}:7:::\n")
    assert _run(root) == 0
    assert (root / "etc/shadow").read_text() == f"chutes:!:19675:0:{maximum}:7:::\n"


@pytest.mark.parametrize("maximum", ["0", "90", "99998"])
def test_field_5_below_99999_is_refused(tmp_path, capsys, maximum):
    root = _root(tmp_path, f"chutes:!:20741:0:{maximum}:7:::\n")
    before = _identity(root / "etc/shadow")
    assert _run(root) == 3
    assert _identity(root / "etc/shadow") == before
    assert (
        f"account chutes: field 5 (maximum age) {int(maximum)} is below 99999"
        in capsys.readouterr().err
    )


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("svc:!:x::::::", "field 3 (last change) is not a day number"),
        ("svc:!:-1::::::", "field 3 (last change) is not a day number"),
        ("svc:!:20741:0:9x:7:::", "field 5 (maximum age) is not a number"),
        ("svc:!:20741:0:99999:7::", "8 colon-separated fields, not 9"),
        ("svc:!:20741:0:99999:7::::", "10 colon-separated fields, not 9"),
        ("", "1 colon-separated fields, not 9"),
    ],
)
def test_malformed_entries_are_refused(tmp_path, capsys, line, message):
    root = _root(tmp_path, f"root:!*:20741:0:99999:7:::\n{line}\n")
    before = _identity(root / "etc/shadow")
    assert _run(root) == 3
    assert _identity(root / "etc/shadow") == before
    assert message in capsys.readouterr().err


def test_an_empty_shadow_is_refused(tmp_path, capsys):
    root = _root(tmp_path, "")
    assert _run(root) == 3
    assert "etc/shadow: no entries" in capsys.readouterr().err


def test_a_refusal_in_shadow_minus_leaves_shadow_unwritten_too(tmp_path, capsys):
    root = _root(tmp_path, FROZEN_SHADOW, "svc:!*:20741:::::0:\n")
    before = {name: _identity(root / "etc" / name) for name in ("shadow", "shadow-")}
    assert _run(root) == 3
    assert {
        name: _identity(root / "etc" / name) for name in ("shadow", "shadow-")
    } == before
    assert "REFUSED: etc/shadow-: account svc: field 8" in capsys.readouterr().err


def test_etc_shadow_is_required_and_an_absent_shadow_minus_is_reported(
    tmp_path, capsys
):
    root = tmp_path / "root"
    (root / "etc").mkdir(parents=True)
    assert _run(root) == 3
    assert "etc/shadow is missing" in capsys.readouterr().err
    (root / "etc/shadow").write_text("a:!:20741::::::\n")
    assert _run(root) == 0
    assert (root / "etc/shadow").read_text() == "a:!:19675::::::\n"
    assert "etc/shadow-: absent" in capsys.readouterr().out


@pytest.mark.parametrize("epoch", [0, 86399, -86400])
def test_an_epoch_before_day_1_is_refused(tmp_path, capsys, epoch):
    root = _root(tmp_path, "a:!:20741::::::\n")
    assert _run(root, epoch) == 3
    assert (root / "etc/shadow").read_text() == "a:!:20741::::::\n"
    assert "0 would force a password change" in capsys.readouterr().err


def test_password_fields_are_never_printed(tmp_path, capsys):
    root = _root(tmp_path, f"chutes:{HASH}:20741:0:99999:7:::\n")
    assert _run(root) == 0
    assert (root / "etc/shadow").read_text() == f"chutes:{HASH}:19675:0:99999:7:::\n"
    (root / "etc/shadow").write_text(f"chutes:{HASH}:20741:0:90:7:::\n")
    assert _run(root) == 3
    (root / "etc/shadow").write_text(f"chutes:{HASH}:20741:0:99999:7::20800:\n")
    assert _run(root) == 3
    (root / "etc/shadow").write_text(f"chutes:{HASH}:20741:0:99999:7::\n")
    assert _run(root) == 3
    captured = capsys.readouterr()
    assert HASH not in captured.out + captured.err
    assert "sbsaltsalt" not in captured.out + captured.err


def test_owner_mode_and_extended_attributes_are_kept(tmp_path):
    root = _root(tmp_path, FROZEN_SHADOW)
    shadow = root / "etc/shadow"
    try:
        os.setxattr(shadow, "user.sb-r2", b"kept")
    except OSError as error:
        if error.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP):
            raise
        gate.unavailable(f"user extended attributes unsupported under {tmp_path}")
    before = shadow.stat()
    assert _run(root) == 0
    after = shadow.stat()
    assert after.st_ino != before.st_ino  # replaced through a temporary file
    assert (after.st_uid, after.st_gid) == (before.st_uid, before.st_gid)
    assert stat.S_IMODE(after.st_mode) == 0o640
    assert {name: os.getxattr(shadow, name) for name in os.listxattr(shadow)} == {
        "user.sb-r2": b"kept"
    }
    assert sorted(os.listdir(root / "etc")) == ["shadow"]  # no temporary file left


def test_with_root_the_shadow_group_and_trusted_attributes_are_kept(tmp_path):
    gate.require_root()
    root = _root(tmp_path, FROZEN_SHADOW, FROZEN_SHADOW_BACKUP)
    for name in ("shadow", "shadow-"):
        path = root / "etc" / name
        os.chown(path, 0, 42)  # root:shadow on Ubuntu
        os.chmod(path, 0o640)
        try:
            os.setxattr(path, "trusted.sb-r2", name.encode())
        except OSError as error:
            if error.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP):
                raise
            gate.unavailable(
                f"trusted extended attributes unsupported under {tmp_path}"
            )
    assert _run(root) == 0
    for name in ("shadow", "shadow-"):
        path = root / "etc" / name
        st = path.stat()
        assert (st.st_uid, st.st_gid, stat.S_IMODE(st.st_mode)) == (0, 42, 0o640)
        assert os.getxattr(path, "trusted.sb-r2") == name.encode()
        assert {fields[2] for fields in _lines(path)} == {SEAL_DAY}


def test_a_link_at_etc_shadow_is_refused_and_never_followed(tmp_path, capsys):
    root = tmp_path / "root"
    (root / "etc").mkdir(parents=True)
    outside = tmp_path / "host-shadow"
    outside.write_text("host:!:20741::::::\n")
    (root / "etc/shadow").symlink_to(outside)
    assert _run(root) == 3
    assert outside.read_text() == "host:!:20741::::::\n"
    assert "etc/shadow is not a regular file" in capsys.readouterr().err


def test_a_link_at_etc_is_refused_and_never_followed(tmp_path, capsys):
    host_etc = tmp_path / "host-etc"
    host_etc.mkdir()
    (host_etc / "shadow").write_text("host:!:20741::::::\n")
    root = tmp_path / "root"
    root.mkdir()
    (root / "etc").symlink_to(host_etc)
    assert _run(root) == 3
    assert (host_etc / "shadow").read_text() == "host:!:20741::::::\n"
    assert "etc is not a directory below" in capsys.readouterr().err


def test_a_hard_linked_shadow_is_refused(tmp_path, capsys):
    root = _root(tmp_path, "a:!:20741::::::\n")
    os.link(root / "etc/shadow", tmp_path / "second-name")
    assert _run(root) == 3
    assert (root / "etc/shadow").read_text() == "a:!:20741::::::\n"
    assert "etc/shadow has 2 hard links" in capsys.readouterr().err


def test_the_script_runs_from_the_command_line(tmp_path):
    root = _root(tmp_path, FROZEN_SHADOW, FROZEN_SHADOW_BACKUP)
    ok = subprocess.run(
        [sys.executable, str(SCRIPT), "--root", str(root), "--epoch", str(SEAL_EPOCH)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok.returncode == 0, ok.stderr
    assert ok.stdout.count("normalize-shadow-dates: etc/shadow") == 2
    (root / "etc/shadow").write_text("svc:!*:19675:::::2:\n")
    refused = subprocess.run(
        [sys.executable, str(SCRIPT), "--root", str(root), "--epoch", str(SEAL_EPOCH)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert refused.returncode == 3
    assert refused.stderr.startswith("normalize-shadow-dates: REFUSED: etc/shadow")


def _walk(tasks, parent=None):
    for task in tasks:
        yield task, parent
        for key in ("block", "rescue", "always"):
            yield from _walk(task.get(key, []), id(task.get(key)))


def test_the_seal_normalizes_shadow_after_the_scrub_and_before_the_rtmr3_rebake():
    tasks = list(_walk(yaml.safe_load(DM_VERITY_TASKS.read_text())))
    names = [task.get("name") for task, _ in tasks]
    scrub, normalize, rebake = (names.index(n) for n in (SCRUB, NORMALIZE, REBAKE))
    assert names.count(NORMALIZE) == 1
    assert scrub < normalize < rebake
    # One block holds all three, so the order is the order they run in.
    assert tasks[scrub][1] == tasks[normalize][1] == tasks[rebake][1]
    task = tasks[normalize][0]
    assert task["ansible.builtin.command"]["argv"] == [
        "python3",
        "{{ repo_root }}/guest-tools/scripts/normalize-shadow-dates.py",
        "--root",
        "{{ verity_root_mount }}",
        "--epoch",
        "{{ verity_source_date_epoch | string }}",
    ]
    # Every class runs it, SNP included (only the RTMR3 re-bake is TDX-only).
    assert "when" not in task
    assert tasks[rebake][0]["when"] == "not dmv_is_snp"
    assert "ignore_errors" not in task and "failed_when" not in task


def test_no_task_between_the_normalization_and_the_rebake_writes_the_shadow_files():
    tasks = [task for task, _ in _walk(yaml.safe_load(DM_VERITY_TASKS.read_text()))]
    names = [task.get("name") for task in tasks]
    between = tasks[names.index(NORMALIZE) + 1 : names.index(REBAKE)]
    assert between
    assert all("shadow" not in yaml.safe_dump(task) for task in between)
