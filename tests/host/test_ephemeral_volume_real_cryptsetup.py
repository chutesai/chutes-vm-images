"""The per-boot scratch volume against the real cryptsetup binary (2.8 refuses a luksFormat into
an empty detached header).

``CHUTES_TEST_CRYPTSETUP_BIN=<cryptsetup >= 2.8 binary>`` runs the unprivileged detached-header
format; ``CHUTES_TEST_CRYPTSETUP_PRIVILEGED=1`` adds ``prepare_ephemeral_volume`` end to end on a
loop device (root, dm-crypt and dm-integrity). Each tier is skipped unless asked for and fails on a
missing prerequisite once asked for.

Recipe for the privileged tier (a disposable privileged Ubuntu 26.04 container; the kernel is
the host's, so the host must provide dm-integrity):

    SCR=<scratch directory>; git -C <this tree> archive HEAD | tar -x -C "$SCR/src"
    docker run --rm --privileged -v "$SCR/src:/src:ro" ubuntu:26.04 sh -ec '
      apt-get update
      apt-get install -y cryptsetup-bin dmsetup util-linux e2fsprogs python3 python3-pytest \
        python3-loguru
      cryptsetup --version; dpkg-query -W cryptsetup-bin libcryptsetup12
      cd /src
      CHUTES_TEST_CRYPTSETUP_BIN=/usr/sbin/cryptsetup CHUTES_TEST_CRYPTSETUP_PRIVILEGED=1 \
        PYTHONPATH=src/chutes-guest-common PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -p no:cacheprovider \
        --noconftest -o cache_dir=/tmp -v tests/host/test_ephemeral_volume_real_cryptsetup.py'
"""

from __future__ import annotations

import asyncio
import dataclasses
import errno
import json
import mmap
import os
import re
import shutil
import subprocess

import pytest
from chutes_guest_common import ephemeral_volume, luks_policy

POLICY = luks_policy.EPHEMERAL_INTEGRITY_POLICY
BIN_VARIABLE = "CHUTES_TEST_CRYPTSETUP_BIN"
PRIVILEGED_VARIABLE = "CHUTES_TEST_CRYPTSETUP_PRIVILEGED"
INTEGRITY_FORMAT_FLAGS = ("--integrity", "--integrity-no-wipe")


@pytest.fixture
def cryptsetup_bin():
    path = os.environ.get(BIN_VARIABLE)
    if not path:
        pytest.skip(
            f"set {BIN_VARIABLE}=<cryptsetup >= 2.8 binary> for real cryptsetup checks"
        )
    if not (os.path.isfile(path) and os.access(path, os.X_OK)):
        pytest.fail(f"{BIN_VARIABLE}={path} is not an executable file")
    version = subprocess.run(
        [path, "--version"], capture_output=True, text=True, check=False
    ).stdout
    found = re.match(r"cryptsetup (\d+)\.(\d+)\.", version)
    if not found or (int(found.group(1)), int(found.group(2))) < (2, 8):
        pytest.fail(f"{BIN_VARIABLE}={path} reports {version.strip()!r}, not >= 2.8")
    return path


@pytest.fixture
def privileged(cryptsetup_bin):
    if os.environ.get(PRIVILEGED_VARIABLE) != "1":
        pytest.skip(
            f"set {PRIVILEGED_VARIABLE}=1 (root, loop devices, dm-crypt and dm-integrity) "
            "for the end-to-end real cryptsetup run"
        )
    problems = [] if os.geteuid() == 0 else ["not running as root"]
    problems += [
        f"{tool} is not on PATH"
        for tool in ("losetup", "dmsetup", "blockdev", "mkfs.ext4")
        if shutil.which(tool) is None
    ]
    if problems:
        pytest.fail(f"{PRIVILEGED_VARIABLE}=1 but " + "; ".join(problems))
    return cryptsetup_bin


def _detached_format_argv(binary, data, header):
    """``format_argv`` for the ephemeral policy without the two integrity format flags."""
    argv = luks_policy.format_argv(data, POLICY, header_path=header)
    integrity = argv.index("--integrity")
    assert argv[integrity + 1] == "hmac-sha256"
    del argv[integrity : integrity + 2]
    argv.remove("--integrity-no-wipe")
    assert not any(flag in argv for flag in INTEGRITY_FORMAT_FLAGS)
    return [binary, *argv[1:]]


def _data_file(tmp_path, size=256 * 2**20):
    path = tmp_path / "data.img"
    with open(path, "wb") as handle:
        handle.truncate(size)
    return str(path)


def test_real_luksformat_fills_the_sized_detached_header_with_the_policy_geometry(
    cryptsetup_bin, tmp_path
):
    data = _data_file(tmp_path)
    fd = luks_policy.open_detached_header_file(POLICY)
    try:
        header = f"/proc/self/fd/{fd}"
        result = subprocess.run(
            _detached_format_argv(cryptsetup_bin, data, header),
            input=os.urandom(ephemeral_volume.KEY_BYTES),
            pass_fds=(fd,),
            capture_output=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr.decode(errors="replace")
        # cryptsetup wrote the pinned layout into the file as sized; it neither grew nor shrank.
        assert (
            os.fstat(fd).st_size
            == luks_policy.detached_header_bytes(POLICY)
            == 16777216
        )
        region = ephemeral_volume._read_region(fd, POLICY)
    finally:
        os.close(fd)
    # The integrity segment is the part this unprivileged run cannot format; every other rule of
    # the ephemeral policy is checked on the real dump.
    geometry = dataclasses.replace(
        POLICY, allow_integrity=False, integrity=None, integrity_key_bytes=0
    )
    with luks_policy.HeaderCopy.from_region(region, geometry) as copy:
        dump = subprocess.run(
            [cryptsetup_bin, *luks_policy.dump_argv(copy)[1:]],
            pass_fds=(copy.memfd,),
            capture_output=True,
            check=True,
        )
        document = json.loads(dump.stdout)
        facts = copy.validate(document)
        assert copy.binary.label == "chutes-ephemeral"
    assert document["config"] == {"json_size": "12288", "keyslots_size": "16744448"}
    segment = document["segments"]["0"]
    assert (segment["offset"], segment["sector_size"]) == ("0", 4096)
    assert facts.sector_size == 4096 and facts.header_bytes == 16777216
    with luks_policy.HeaderCopy.from_region(region, POLICY) as copy:
        with pytest.raises(luks_policy.LuksPolicyError) as raised:
            copy.validate(document)
    assert raised.value.code == "segment_integrity"


def test_real_luksformat_refuses_the_empty_detached_header_the_guest_handed_it(
    cryptsetup_bin, tmp_path
):
    data = _data_file(tmp_path)
    fd = luks_policy._open_private_file("luks-ephemeral")
    try:
        header = f"/proc/self/fd/{fd}"
        result = subprocess.run(
            _detached_format_argv(cryptsetup_bin, data, header),
            input=os.urandom(ephemeral_volume.KEY_BYTES),
            pass_fds=(fd,),
            capture_output=True,
            check=False,
        )
        assert result.returncode != 0
        assert f"Device {header} is too small." in result.stderr.decode(
            errors="replace"
        )
        assert os.fstat(fd).st_size == 0
    finally:
        os.close(fd)


def _run(argv, **kwargs):
    return subprocess.run(
        argv, capture_output=True, text=True, check=True, **kwargs
    ).stdout


@pytest.mark.parametrize("logical_block", [512, 4096])
def test_real_ephemeral_volume_formats_opens_and_asserts_on_a_loop_device(
    privileged, tmp_path, monkeypatch, logical_block
):
    monkeypatch.setenv("PATH", f"{os.path.dirname(privileged)}:{os.environ['PATH']}")
    backing = _data_file(tmp_path, 512 * 2**20)
    loop = _run(
        ["losetup", "--find", "--show", "--sector-size", str(logical_block), backing]
    ).strip()
    mapper = f"scratch-real-{logical_block}-{os.getpid()}"
    try:
        assert int(_run(["blockdev", "--getss", loop])) == logical_block
        assert ephemeral_volume._logical_block_size(loop) == logical_block
        copy = asyncio.run(
            ephemeral_volume.prepare_ephemeral_volume(
                loop, mapper, command=ephemeral_volume._subprocess_command
            )
        )
        try:
            assert copy.facts.sector_size == 4096
            assert copy.facts.integrity == "hmac(sha256)"
            status = _run(luks_policy.status_argv(mapper, copy), pass_fds=(copy.memfd,))
            # The crypt target's own table, its device field the real _dif node's number.
            crypt_table = _run(luks_policy.crypt_table_argv(mapper))
            luks_policy.assert_status(
                status, POLICY, loop, copy.facts, crypt_table=crypt_table
            )
            luks_policy.assert_integrity_status(
                _run(luks_policy.integrity_table_argv(mapper)), POLICY, loop, copy.facts
            )
            device = f"/dev/mapper/{mapper}"
            assert int(_run(["blockdev", "--getss", device])) == 4096
            buffer = mmap.mmap(-1, 4096)
            try:
                payload = os.urandom(4096)
                buffer.write(payload)
                fd = os.open(device, os.O_RDWR | os.O_DIRECT | os.O_CLOEXEC)
                try:
                    assert os.pwritev(fd, [buffer], 8 * 4096) == 4096
                    os.fsync(fd)
                    buffer.seek(0)
                    buffer.write(bytes(4096))
                    assert os.preadv(fd, [buffer], 8 * 4096) == 4096
                    assert bytes(buffer) == payload
                    # Never written since the format: no valid tag, so the read fails.
                    with pytest.raises(OSError) as unreadable:
                        os.preadv(fd, [buffer], 9 * 4096)
                    assert unreadable.value.errno in (errno.EIO, errno.EILSEQ)
                finally:
                    os.close(fd)
            finally:
                buffer.close()
            _run(
                [
                    "mkfs.ext4",
                    "-q",
                    "-F",
                    "-O",
                    "project,quota",
                    "-E",
                    "quotatype=prjquota,lazy_itable_init=0",
                    device,
                ]
            )
        finally:
            copy.close()
            subprocess.run(["cryptsetup", "close", mapper], check=False)
        assert not os.path.exists(f"/dev/mapper/{mapper}")
        assert not os.path.exists(f"/dev/mapper/{mapper}_dif")
    finally:
        subprocess.run(["losetup", "-d", loop], check=False)
