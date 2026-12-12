"""The install tool, the build step (the gVisor profile's derivation, the seccomp probe, the runtime
file and its provenance record), the provenance tool's ``--sandbox-oci-runtimes``, the pin set's
``oci_runtimes``, memberd's ``member_open`` of a member v2, and the member gate of a gVisor member.
Function-based tests.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import io
import json
import shutil
import sqlite3
import struct
import sys
import tarfile
from pathlib import Path

import build_oci_runtimes as build  # noqa: E402  (tools/, on the sandbox conftest's path)
import gvisor_install as install  # noqa: E402
import pytest
import yaml
from chutes_sandbox import overhead, resources
from chutes_sandbox_common import sandbox_session as ss
from chutes_sandboxd import podman

REPO = Path(__file__).resolve().parents[3]
FIXTURES = REPO / "tests" / "fixtures"
if str(FIXTURES) not in sys.path:
    sys.path.append(str(FIXTURES))  # after the stdlib
QUALIFIED_PROFILE_SHA256 = "55437469c56a2d3962ad7bff4f7e7211c3533d3b646edfecbaad3f895399addd"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# gvisor_install.py ------------------------------------------------------------------------


def _tarball(path: Path, members: dict, *, extra: list | None = None) -> None:
    with tarfile.open(path, "w:bz2") as archive:
        directory = tarfile.TarInfo("gvisor-bin")
        directory.type = tarfile.DIRTYPE
        directory.mode = 0o755
        archive.addfile(directory)
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o755
            archive.addfile(info, io.BytesIO(data))
        for info in extra or []:
            archive.addfile(info)


def _release(tmp_path):
    members = {name: f"bytes of {name}".encode() for name in ss.GVISOR_BINARIES}
    members["gvisor-bin/runsc-fd-parking"] = b"the full-root helper"
    members["containerd-shim-runsc-v1"] = b"the containerd shim"
    pins = {
        name: _sha(data) for name, data in members.items() if name in ss.GVISOR_BINARIES
    }
    tarball = tmp_path / "gvisor.tar.bz2"
    _tarball(tarball, members)
    return tarball, pins, members


def test_the_install_tool_installs_exactly_the_pinned_files(tmp_path):
    tarball, pins, members = _release(tmp_path)
    bin_dir = tmp_path / "bin"
    assert install.install(tarball, pins, bin_dir, owner=None) == sorted(pins)
    for name in ss.GVISOR_BINARIES:
        assert (bin_dir / name).read_bytes() == members[name]
        assert (bin_dir / name).stat().st_mode & 0o777 == 0o755
    assert not (bin_dir / "gvisor-bin/runsc-fd-parking").exists()
    assert not (bin_dir / "containerd-shim-runsc-v1").exists()


def test_the_install_tool_checks_the_tarball_and_the_table(tmp_path):
    tarball, pins, _members = _release(tmp_path)
    sha256, sha512 = install.file_digests(tarball)
    install.check_tarball(tarball, sha256, sha512)
    with pytest.raises(install.InstallError, match="sha512"):
        install.check_tarball(tarball, sha256, "0" * 128)
    with pytest.raises(install.InstallError, match="sha256"):
        install.check_tarball(tarball, "0" * 64, sha512)
    table = [{"name": name, "sha256": digest} for name, digest in pins.items()]
    assert install.check_pins(table) == pins
    for bad in (
        table + [{"name": "gvisor-bin/runsc-fd-parking", "sha256": "1" * 64}],
        table + [{"name": "gvisor-bin/FD-Parking.bak", "sha256": "1" * 64}],
        table + [table[0]],
        [{"name": "../runsc", "sha256": "1" * 64}],
        [{"name": "runsc", "sha256": "XYZ"}],
        [],
    ):
        with pytest.raises(install.InstallError):
            install.check_pins(bad)


def test_the_install_tool_refuses_a_file_that_is_not_its_pin(tmp_path):
    tarball, pins, _members = _release(tmp_path)
    pins = {**pins, "runsc": "0" * 64}
    with pytest.raises(install.InstallError, match="runsc is not its pin"):
        install.install(tarball, pins, tmp_path / "bin", owner=None)
    assert not (tmp_path / "bin/runsc").exists()


@pytest.mark.parametrize("shape", ["unpinned", "link", "outside", "missing"])
def test_the_install_tool_refuses_a_tarball_out_of_form(tmp_path, shape):
    members = {name: f"bytes of {name}".encode() for name in ss.GVISOR_BINARIES}
    pins = {name: _sha(data) for name, data in members.items()}
    extra = []
    if shape == "unpinned":
        members["gvisor-bin/something-new"] = b"new"
    elif shape == "link":
        link = tarfile.TarInfo("gvisor-bin/link")
        link.type = tarfile.SYMTYPE
        link.linkname = "/etc/shadow"
        extra.append(link)
    elif shape == "outside":
        members["../escape"] = b"x"
    else:
        del members["gvisor-bin/gvisor_sentry"]
    tarball = tmp_path / "gvisor.tar.bz2"
    _tarball(tarball, members, extra=extra)
    with pytest.raises(install.InstallError):
        install.install(tarball, pins, tmp_path / "bin", owner=None)


def test_the_installed_tree_holds_nothing_unpinned(tmp_path):
    tarball, pins, _members = _release(tmp_path)
    bin_dir = tmp_path / "bin"
    install.install(tarball, pins, bin_dir, owner=None)
    (bin_dir / "gvisor-bin/runsc-fd-parking").write_bytes(b"planted")
    with pytest.raises(install.InstallError, match="not pinned"):
        install.check_installed(bin_dir, pins)


def test_the_install_tools_main_refuses_a_bad_tarball(tmp_path, capsys):
    tarball, pins, _members = _release(tmp_path)
    table = tmp_path / "pins.json"
    table.write_text(json.dumps([{"name": k, "sha256": v} for k, v in pins.items()]))
    sha256, sha512 = install.file_digests(tarball)
    argv = ["--tarball", str(tarball), "--sha256", sha256, "--pins", str(table)]
    argv += ["--bin-dir", str(tmp_path / "bin")]
    assert install.main([*argv, "--sha512", "0" * 128]) == 1
    assert "sha512" in capsys.readouterr().err


# build_oci_runtimes.py: derive -------------------------------------------------------------


def _current_runc_profile() -> dict:
    """The current line's measured runc profile, as the chutes-agent role builds it."""
    path = REPO / "ansible/guest/roles/chutes-agent/files/prepare-workload-seccomp.py"
    spec = importlib.util.spec_from_file_location("_gvisor_prepare_seccomp", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = json.loads(
        (FIXTURES / "containers_common_seccomp" / "seccomp.json").read_bytes()
    )
    return module.derive(source)


def test_the_derivation_reproduces_p0s_gvisor_profile_from_the_1_21_0_profile():
    raw = (FIXTURES / "gvisor" / "workload-seccomp-1.21.0.json").read_bytes()
    assert (
        _sha(raw) == "28997a74d921f0e23938a3000b2404d4eda6bb9b45708ee20f8e17a0a665ca7a"
    )
    derived = build.derive_profile(json.loads(raw))
    assert _sha(build.profile_bytes(derived)) == QUALIFIED_PROFILE_SHA256


def _rules(profile: dict, name: str) -> list:
    return [rule for rule in profile["syscalls"] if name in rule["names"]]


def test_the_derivation_of_the_current_profile_refuses_user_namespaces_itself():
    runc = _current_runc_profile()
    derived = build.derive_profile(runc)
    # never wider: every runc rule but the added one is kept, byte for byte
    assert derived["syscalls"][: len(runc["syscalls"])] == runc["syscalls"]
    (added,) = derived["syscalls"][len(runc["syscalls"]) :]
    assert added == {
        "names": ["clone"],
        "action": "SCMP_ACT_ERRNO",
        "errnoRet": build.EPERM,
        "args": [
            {
                "index": 0,
                "value": build.CLONE_NEWUSER,
                "valueTwo": build.CLONE_NEWUSER,
                "op": "SCMP_CMP_MASKED_EQ",
            }
        ],
    }
    assert any(
        rule["action"] == "SCMP_ACT_ERRNO" and rule.get("errnoRet") == build.EPERM
        for rule in _rules(derived, "unshare")
    )
    assert [rule.get("errnoRet") for rule in _rules(derived, "clone3")] == [
        build.ENOSYS
    ]


@pytest.mark.parametrize(
    "rule",
    [
        {
            "names": ["clone"],
            "action": "SCMP_ACT_ALLOW",
            "args": [{"index": 1, "op": "SCMP_CMP_EQ", "value": 0}],
        },
        {
            "names": ["unshare"],
            "action": "SCMP_ACT_ALLOW",
            "includes": {"caps": ["CAP_SYS_ADMIN"]},
        },
        {"names": ["clone3"], "action": "SCMP_ACT_ERRNO", "errnoRet": 1},
        {"names": ["clone"], "action": "SCMP_ACT_LOG"},
        {
            "names": ["clone"],
            "action": "SCMP_ACT_ALLOW",
            "args": [
                {
                    "index": 0,
                    "op": "SCMP_CMP_MASKED_EQ",
                    "value": 0x20000,
                    "valueTwo": 0,
                }
            ],
        },
    ],
)
def test_the_derivation_refuses_a_rule_it_cannot_read(rule):
    profile = {
        "defaultAction": "SCMP_ACT_ERRNO",
        "defaultErrnoRet": 38,
        "syscalls": [rule],
    }
    with pytest.raises(build.BuildFailed):
        build.derive_profile(profile)


def test_a_clone_allow_with_a_condition_that_frees_newuser_is_refused():
    """Conditions on one argument are OR-ed (runc, libseccomp, runsc's OCI conversion), so an allow
    whose second condition matches ``clone(CLONE_VM|CLONE_NEWUSER)`` would admit a new user
    namespace before the EPERM rule: every condition must keep ``CLONE_NEWUSER`` clear, or the build
    fails."""
    profile = {
        "defaultAction": "SCMP_ACT_ERRNO",
        "defaultErrnoRet": 38,
        "syscalls": [
            {
                "names": ["clone"],
                "action": "SCMP_ACT_ALLOW",
                "args": [
                    {
                        "index": 0,
                        "value": build.CLONE_NEWUSER,
                        "valueTwo": 0,
                        "op": "SCMP_CMP_MASKED_EQ",
                    },
                    {
                        "index": 0,
                        "value": 0x00000100,
                        "valueTwo": 0x00000100,
                        "op": "SCMP_CMP_MASKED_EQ",
                    },
                ],
            },
            {"names": ["unshare"], "action": "SCMP_ACT_ERRNO", "errnoRet": 1},
            {"names": ["clone3"], "action": "SCMP_ACT_ERRNO", "errnoRet": 38},
        ],
    }
    with pytest.raises(build.BuildFailed, match="conditional rule"):
        build.derive_profile(profile)
    # the same allow with both conditions keeping the bit clear stays, with the EPERM rule
    profile["syscalls"][0]["args"][1] = {
        "index": 0,
        "value": build.CLONE_NEWUSER | 0x00000100,
        "valueTwo": 0x00000100,
        "op": "SCMP_CMP_MASKED_EQ",
    }
    derived = build.derive_profile(profile)
    assert any(rule.get("errnoRet") == build.EPERM for rule in _rules(derived, "clone"))


@pytest.mark.parametrize(
    "default", ["SCMP_ACT_ALLOW", "SCMP_ACT_LOG", "SCMP_ACT_TRACE", None]
)
def test_a_profile_whose_default_admits_calls_is_refused(default):
    """With an allowing default and no rule naming clone or unshare, a derivation would leave
    CLONE_NEWUSER admitted; only an errno or kill default derives.
    """
    profile = {
        "syscalls": [
            {"names": ["read"], "action": "SCMP_ACT_ALLOW"},
            {"names": ["clone3"], "action": "SCMP_ACT_ERRNO", "errnoRet": 38},
        ]
    }
    if default is not None:
        profile["defaultAction"] = default
    with pytest.raises(build.BuildFailed, match="default action"):
        build.derive_profile(profile)
    profile["defaultAction"] = "SCMP_ACT_KILL_PROCESS"
    build.derive_profile(profile)


def test_the_derivation_requires_clone3_to_end_enosys():
    profile = {"defaultAction": "SCMP_ACT_ERRNO", "defaultErrnoRet": 1, "syscalls": []}
    with pytest.raises(build.BuildFailed, match="clone3"):
        build.derive_profile(profile)


# build_oci_runtimes.py: probe and write ----------------------------------------------------


PROBE_ID = "c" * 64
PROBE_SECCOMP = {"defaultAction": "SCMP_ACT_ERRNO", "syscalls": [{"names": ["read"]}]}


def _state_db(work: Path, rows: list) -> None:
    """podman 5.7.0's state database as a create leaves it: ``<root>/db.sql``, table
    ``ContainerConfig (ID, Name, PodID, JSON)``, the record's ``runtime`` and ``spec``.
    """
    (work / "root").mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(work / "root" / podman.STATE_DB)
    with connection:
        connection.execute(
            "CREATE TABLE ContainerConfig (ID TEXT PRIMARY KEY NOT NULL, "
            "Name TEXT UNIQUE NOT NULL, PodID TEXT, JSON TEXT NOT NULL)"
        )
        connection.executemany(
            "INSERT INTO ContainerConfig VALUES (?, ?, NULL, ?)",
            [(cid, name, json.dumps(record)) for cid, name, record in rows],
        )
    connection.close()


def _probe_record(**changes) -> dict:
    record = {
        "id": PROBE_ID,
        "name": build.PROBE_NAME,
        "runtime": "runsc",
        "spec": {"linux": {"seccomp": PROBE_SECCOMP}},
    }
    record.update(changes)
    return record


def test_the_probe_measures_the_oci_seccomp_of_a_create_only_container(tmp_path):
    # podman 5.7.0 writes a container's config.json only at init: a created container's
    # OCIConfigPath is empty, so the probe reads the spec podman recorded at create in the
    # store's state database (the spec init writes into config.json).
    profile = tmp_path / "profile.json"
    profile.write_text("{}\n")
    work = tmp_path / "work"
    calls = []

    def run(argv, env, timeout):
        calls.append(list(argv))
        if argv[0] == "umount":  # the work tmpfs goes, with everything in it
            for child in Path(argv[1]).iterdir():
                shutil.rmtree(child)
        if "create" in argv:
            _state_db(work, [(PROBE_ID, build.PROBE_NAME, _probe_record())])
        if argv[-1] == build.PROBE_NAME and "inspect" in argv:
            return build.Result(0, f"{PROBE_ID}\n".encode(), b"")
        return build.Result(0, b"", b"")

    record = build.probe(run, profile, work)
    assert record == {
        "seccomp_oci_sha256": ss.canonical_sha256(PROBE_SECCOMP),
        "seccomp_profile_sha256": _sha(b"{}\n"),
    }
    inspect = next(call for call in calls if "inspect" in call)
    assert inspect[-3:] == ["--format", "{{.Id}}", build.PROBE_NAME]
    create = next(call for call in calls if "create" in call)
    assert "--runtime=runsc" in create
    assert [f"--runtime-flag={flag[2:]}" for flag in ss.GVISOR_FLAGS] == [
        a for a in create if a.startswith("--runtime-flag=")
    ]
    assert "--cap-drop=ALL" in create and "--security-opt=no-new-privileges" in create
    assert f"--security-opt=seccomp={profile}" in create
    assert calls[0][:3] == ["mount", "-t", "tmpfs"] and calls[-1][0] == "umount"
    assert not work.exists()


def test_the_probes_create_passes_the_rootfs_path_after_the_boolean_rootfs_flag(
    tmp_path,
):
    # podman's --rootfs is a boolean flag: "--rootfs=<path>" fails its flag parsing (exit 125,
    # strconv.ParseBool), so the path is the positional argument right after it, then the command.
    work = tmp_path / "work"
    argv = build.probe_argv(work, tmp_path / "profile.json")
    assert not [a for a in argv if a.startswith("--rootfs=")]
    assert argv.count("--rootfs") == 1
    at = argv.index("--rootfs")
    assert at > argv.index("create")
    assert argv[at + 1 :] == [str(work / "rootfs"), "true"]


@pytest.mark.parametrize(
    "rows, match",
    [
        (None, "no state database"),
        ([], "holds 0 containers"),
        (
            [
                (PROBE_ID, build.PROBE_NAME, _probe_record()),
                ("d" * 64, "other", _probe_record(name="other")),
            ],
            "holds 2 containers",
        ),
        ([("d" * 64, build.PROBE_NAME, _probe_record())], "not its own"),
        ([(PROBE_ID, "other", _probe_record())], "not its own"),
        ([(PROBE_ID, build.PROBE_NAME, _probe_record(runtime="runc"))], "runsc"),
        ([(PROBE_ID, build.PROBE_NAME, _probe_record(spec=None))], "no OCI spec"),
        (
            [(PROBE_ID, build.PROBE_NAME, _probe_record(spec={"linux": {}}))],
            "no seccomp",
        ),
    ],
)
def test_the_probe_refuses_a_state_record_that_is_not_its_containers(
    tmp_path, rows, match
):
    profile = tmp_path / "profile.json"
    profile.write_text("{}\n")
    work = tmp_path / "work"

    def run(argv, env, timeout):
        if argv[0] == "umount":
            for child in Path(argv[1]).iterdir():
                shutil.rmtree(child)
        if "create" in argv and rows is not None:
            _state_db(work, rows)
        if "inspect" in argv:
            return build.Result(0, f"{PROBE_ID}\n".encode(), b"")
        return build.Result(0, b"", b"")

    with pytest.raises(build.BuildFailed, match=match):
        build.probe(run, profile, work)
    assert not work.exists()


def _static_elf() -> bytes:
    header = bytearray(64)
    header[:6] = b"\x7fELF\x02\x01"
    struct.pack_into("<Q", header, 32, 64)  # e_phoff
    struct.pack_into("<HH", header, 54, 56, 1)  # e_phentsize, e_phnum
    program = bytearray(56)
    struct.pack_into("<I", program, 0, 1)  # PT_LOAD
    return bytes(header + program)


def _image(tmp_path) -> Path:
    root = tmp_path / "image"
    for name in ss.GVISOR_BINARIES:
        path = root / "usr/local/bin" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"bytes of {name}".encode())
    for path, data in (
        (ss.GVISOR_EXEC_WRAPPER_PATH, b"#!/bin/bash\n"),
        (ss.GVISOR_SECCOMP_PROFILE_PATH, b"{}\n"),
        (ss.GVISOR_FILES_HELPER_PATH, _static_elf()),
    ):
        target = root / path.lstrip("/")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return root


def test_the_write_step_makes_the_measured_runtime_file_and_its_provenance_record(
    tmp_path,
):
    root = _image(tmp_path)
    tarball = {"sha256": "a" * 64, "sha512": "b" * 128}
    probed = {"seccomp_oci_sha256": "c" * 64, "seccomp_profile_sha256": _sha(b"{}\n")}
    raw, record = build.write_runtime(
        release="release-20261116.0", tarball=tarball, probed=probed, root=root
    )
    document = ss.check_oci_runtime_file(raw)
    assert document["binaries"]["runsc"] == _sha(b"bytes of runsc")
    assert document["exec_wrapper"]["sha256"] == _sha(b"#!/bin/bash\n")
    assert document["seccomp_oci_sha256"] == "c" * 64
    assert document["files_helper"]["sha256"] == _sha(_static_elf())
    assert record.endswith(b"\n")
    block = json.loads(record)
    assert block == {"gvisor": ss.gvisor_provenance_entry(raw)}
    assert ss.check_sandbox_oci_runtimes(block, runtime_files={"gvisor": raw}) == block


@pytest.mark.parametrize("shape", ["fd-parking", "dynamic helper", "another profile"])
def test_the_write_step_refuses_an_image_out_of_form(tmp_path, shape):
    root = _image(tmp_path)
    probed = {"seccomp_oci_sha256": "c" * 64, "seccomp_profile_sha256": _sha(b"{}\n")}
    if shape == "fd-parking":
        (root / "usr/local/bin/gvisor-bin/runsc-fd-parking").write_bytes(b"x")
    elif shape == "dynamic helper":
        helper = bytearray(_static_elf())
        struct.pack_into("<I", helper, 64, build.PT_INTERP)
        (root / ss.GVISOR_FILES_HELPER_PATH.lstrip("/")).write_bytes(bytes(helper))
    else:
        probed["seccomp_profile_sha256"] = "d" * 64
    with pytest.raises(build.BuildFailed):
        build.write_runtime(
            release="release-20261116.0",
            tarball={"sha256": "a" * 64, "sha512": "b" * 128},
            probed=probed,
            root=root,
        )


# the provenance tool -----------------------------------------------------------------------


def _provenance_tool():
    path = REPO / "guest-tools" / "scripts" / "guest-image-provenance.py"
    spec = importlib.util.spec_from_file_location("_gvisor_provenance", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _entry() -> dict:
    import sandbox_gvisor_vectors as w3

    return ss.gvisor_provenance_entry(w3.RUNTIME_FILE)


def test_the_provenance_tools_constants_are_the_shared_modules():
    tool = _provenance_tool()
    assert tool.SANDBOX_GVISOR_BINARIES == ss.GVISOR_BINARIES
    assert set(tool.SANDBOX_OCI_RUNTIME_ENTRY_KEYS) == set(
        ss.OCI_RUNTIME_PROVENANCE_KEYS
    )
    assert tool.SANDBOX_OCI_RUNTIMES_KEY == "sandbox_oci_runtimes"


def test_the_provenance_tool_signs_the_builds_oci_runtime_record(tmp_path):
    tool = _provenance_tool()
    block = {"gvisor": _entry()}
    record = tmp_path / "x.sandbox-oci-runtimes.json"
    record.write_bytes(tool.canonical_bytes(block))
    loaded = tool.load_sandbox_oci_runtimes(record)
    assert loaded == block
    assert ss.check_sandbox_oci_runtimes(loaded) == block
    record.write_bytes(json.dumps(block, indent=1).encode())
    with pytest.raises(ValueError, match="canonical"):
        tool.load_sandbox_oci_runtimes(record)


@pytest.mark.parametrize(
    "change",
    [
        lambda b: b.update(runc={}),
        lambda b: b["gvisor"].update(extra="x"),
        lambda b: b["gvisor"].update(release="20261116.0"),
        lambda b: b["gvisor"]["binaries"].update(
            {"gvisor-bin/runsc-fd-parking": "1" * 64}
        ),
        lambda b: b["gvisor"]["binaries"].pop("runsc"),
        lambda b: b["gvisor"].update(config_sha256="Z" * 64),
        lambda b: b.clear(),
    ],
)
def test_the_provenance_tool_refuses_a_block_out_of_form(change):
    tool = _provenance_tool()
    block = {"gvisor": copy.deepcopy(_entry())}
    change(block)
    with pytest.raises(ValueError):
        tool.validate_sandbox_oci_runtimes(block)


# the pin set -------------------------------------------------------------------------------


@pytest.mark.parametrize("tee", ["tdx", "sev-snp"])
def test_a_shared_pin_names_its_runtimes_only_when_its_release_signs_them(tee):
    """The member v2 marker comes from the signed provenance. A release without the gVisor block
    renders no ``oci_runtimes`` (member v1); with it the shared pin names ``["gvisor", "runc"]``; an
    isolated pin never names it."""
    from render_pin_set import PinSetError

    from .test_pin_set import _render, _shared_inputs

    pins, releases = _shared_inputs()
    document = _render(pins, releases)
    for release in document["releases"]:
        assert all("oci_runtimes" not in pin for pin in release["pins"])
    pins, releases = _shared_inputs()
    releases[tee]["provenance"]["sandbox_oci_runtimes"] = {"gvisor": _entry()}
    document = _render(pins, releases)
    (release,) = [item for item in document["releases"] if item["tee_type"] == tee]
    assert [pin.get("oci_runtimes") for pin in release["pins"]] == [
        None,
        ["gvisor", "runc"],
    ]
    shared = release["pins"][1]
    block = releases[tee]["provenance"]["sandbox_oci_runtimes"]
    assert ss.check_pin_oci_runtimes(shared["oci_runtimes"], block, shared=True) == [
        "gvisor",
        "runc",
    ]
    for bad in ({"gvisor": {"release": "x"}}, {"runc": {}}, ["gvisor"]):
        pins, releases = _shared_inputs()
        releases[tee]["provenance"]["sandbox_oci_runtimes"] = bad
        with pytest.raises(PinSetError, match="sandbox_oci_runtimes|gVisor entry"):
            _render(pins, releases)


@pytest.mark.parametrize("tee", ["tdx", "sev-snp"])
def test_a_release_asking_for_member_v2_without_the_signed_block_is_refused(tee):
    from render_pin_set import PinSetError

    from .test_pin_set import _render, _shared_inputs

    pins, releases = _shared_inputs()
    releases[tee]["member_version"] = 2
    with pytest.raises(
        PinSetError, match="asks for member v2, but its provenance signs no"
    ):
        _render(pins, releases)


@pytest.mark.parametrize("tee", ["tdx", "sev-snp"])
def test_the_signed_block_on_a_release_rendered_as_member_v1_is_refused(tee):
    from render_pin_set import PinSetError

    from .test_pin_set import _render, _shared_inputs

    pins, releases = _shared_inputs()
    releases[tee]["provenance"]["sandbox_oci_runtimes"] = {"gvisor": _entry()}
    releases[tee]["member_version"] = 1
    with pytest.raises(PinSetError, match="cannot be rendered as member v1"):
        _render(pins, releases)


@pytest.mark.parametrize("tee", ["tdx", "sev-snp"])
def test_a_member_version_that_agrees_with_the_signed_provenance_renders_the_same(tee):
    from .test_pin_set import _render, _shared_inputs

    pins, releases = _shared_inputs()
    plain = _render(pins, releases)
    pins, releases = _shared_inputs()
    releases[tee]["member_version"] = 1
    assert _render(pins, releases) == plain
    pins, releases = _shared_inputs()
    releases[tee]["provenance"]["sandbox_oci_runtimes"] = {"gvisor": _entry()}
    plain = _render(pins, releases)
    pins, releases = _shared_inputs()
    releases[tee]["provenance"]["sandbox_oci_runtimes"] = {"gvisor": _entry()}
    releases[tee]["member_version"] = 2
    assert _render(pins, releases) == plain


@pytest.mark.parametrize("value", [0, 3, True, "2", None, 2.0])
def test_a_member_version_other_than_1_or_2_is_refused(value):
    from render_pin_set import PinSetError

    from .test_pin_set import _render, _shared_inputs

    pins, releases = _shared_inputs()
    releases["tdx"]["member_version"] = value
    with pytest.raises(PinSetError, match="member_version is 1 or 2"):
        _render(pins, releases)


def test_a_member_version_on_a_release_without_a_shared_pin_is_refused():
    from render_pin_set import PinSetError

    from .test_pin_set import _releases, _render

    releases = _releases()
    releases["tdx"]["member_version"] = 1
    with pytest.raises(PinSetError, match="renders no shared pin"):
        _render(releases=releases)


def test_the_cli_passes_the_member_version_and_refuses_a_disagreeing_one(
    tmp_path, capsys
):
    import render_pin_set

    from .test_pin_set import _shared_inputs

    pins, releases = _shared_inputs(("tdx",))
    pins_path = tmp_path / "pins.yaml"
    pins_path.write_text(yaml.safe_dump(pins))
    provenance_path = tmp_path / "provenance.tdx.json"
    provenance_path.write_text(json.dumps(releases["tdx"]["provenance"]))
    argv = [
        "--pins",
        str(pins_path),
        "--channel",
        "vms-sbx",
        "--trust-set-fingerprint",
        "a" * 64,
        "--tdx-provenance",
        str(provenance_path),
        "--tdx-release-id",
        releases["tdx"]["release_id"],
        "--out",
        str(tmp_path / "pin-set.json"),
    ]
    assert render_pin_set.main([*argv, "--tdx-member-version", "2"]) == 2
    assert "asks for member v2" in capsys.readouterr().err
    assert not (tmp_path / "pin-set.json").exists()
    assert render_pin_set.main([*argv, "--tdx-member-version", "1"]) == 0
    document = json.loads((tmp_path / "pin-set.json").read_text())
    assert all("oci_runtimes" not in pin for pin in document["releases"][0]["pins"])


def test_the_pin_tools_runtimes_are_the_shared_modules():
    import render_pin_set

    assert render_pin_set.OCI_RUNTIMES == ss.OCI_RUNTIMES
    assert render_pin_set.OCI_RUNTIME_ENTRY_KEYS == tuple(
        sorted(ss.OCI_RUNTIME_PROVENANCE_KEYS)
    )


# memberd's member_open --------------------------------------------------------------


def test_member_open_names_a_member_v2s_runtime_and_a_member_v1_none():
    from chutes_sandbox_member.config import open_data

    base = {
        "shape": {"slots_max": 19},
        "trust_domain": {"id": "1" * 64, "kind": "direct"},
    }
    isolation = {"boot_key": "hidden"}
    v1 = open_data(
        {**base, "schema": ss.MEMBER_SESSION_SCHEMA_V1},
        isolation,
        ksm="off",
        siblings=["0"],
        lower_layers="idmapped_shared",
    )
    assert "oci_runtime" not in v1
    v2 = open_data(
        {
            **base,
            "schema": ss.MEMBER_SESSION_SCHEMA_V2,
            "oci_runtime": {
                "config_sha256": "2" * 64,
                "name": "gvisor",
                "release": "r",
            },
        },
        isolation,
        ksm="off",
        siblings=["0"],
        lower_layers="idmapped_shared",
    )
    assert v2["oci_runtime"] == {"config_sha256": "2" * 64, "name": "gvisor"}


# the member gate -----------------------------------------------------------------------


def _gvisor_measurement(**changes) -> dict:
    tee, machine = "tdx", "c3-standard-8"
    count = 17  # member v2's slots_max
    slots = [
        {
            "sandbox_id": f"s{n}",
            "slot_class": "small",
            "sandboxd_anon_bytes": 50 * 1024**2,
            "sandboxd_oom_kills": 0,
            "egress_peak_bytes": 190 * 1024**2,
            "sentry_rss_bytes": 70 * 1024**2,
            # The slot's own memory.high and OOM kills
            "slot_memory_high": "max",
            "slot_oom_kills": 0,
        }
        for n in range(count)
    ]
    environment = {
        "mem_total_bytes": 33479016448,
        "scratch_total_bytes": 98402902016,
        "host_tasks_max": 1527,
        "pid_max": 4194304,
        "threads_max": 248121,
        # The member's dirty limits as the claim sets them
        **dict(resources.DIRTY_SYSCTLS),
    }
    runsc = [
        {"pid": 10 + n, "charged_to": "slot", "sandbox_id": f"s{n}", "cgroup": "x"}
        for n in range(count)
    ]
    arguments = dict(
        tee_type=tee,
        machine_type=machine,
        slots=slots,
        control_cpu_use=[0.15] * 80,
        conmon=[],
        environment=environment,
        member_version=2,
        oci_runtime="gvisor",
        runsc=runsc,
        control_slice_oom_kills=0,
    )
    arguments.update(changes)
    return overhead.measurement(**arguments)


def test_the_member_gate_passes_a_gvisor_member_at_member_v2s_count():
    record = _gvisor_measurement()
    assert record["inconclusive"] is None, record["inconclusive"]
    decision = record["decision"]
    assert decision["passed"] is True
    assert decision["slot_count"]["admitted"] == 17
    assert decision["slot_egress_bytes"]["planned"] == ss.SLOT_EGRESS_BYTES_V2
    assert decision["slot_control_bytes"]["planned"] == ss.SLOT_CONTROL_BYTES_V2
    assert decision["runsc_outside"] == []
    assert decision["host_tasks"]["slot_limits"] == 17 * ss.gvisor_host_pids(1024)
    assert decision["sentry_rss_bytes_max"] == 70 * 1024**2


def test_the_member_gate_fails_a_runsc_process_outside_its_slot():
    runsc = [{"pid": 1, "charged_to": "elsewhere", "sandbox_id": None, "cgroup": "/"}]
    decision = _gvisor_measurement(runsc=runsc)["decision"]
    assert decision["passed"] is False and decision["runsc_outside"] == runsc
    assert (
        overhead.classify_runsc(
            "/chutes-control.slice/chutes-sandboxd@s1.service", ["s1"]
        )["charged_to"]
        == "elsewhere"
    )
    assert (
        overhead.classify_runsc("/chutes-sandboxes/s1/libpod-x", ["s1"])["charged_to"]
        == "slot"
    )


def test_the_member_gate_fails_when_the_slots_host_limits_pass_the_task_space():
    record = _gvisor_measurement()
    environment = {**record["environment"], "threads_max": 50000}
    decision = _gvisor_measurement(environment=environment)["decision"]
    assert decision["host_tasks"]["fits"] is False and decision["passed"] is False


@pytest.mark.parametrize("missing", ["runsc", "sentry", "tasks"])
def test_a_gvisor_record_without_its_measures_is_inconclusive(missing):
    if missing == "runsc":
        record = _gvisor_measurement(runsc=[])
    elif missing == "sentry":
        record = _gvisor_measurement()
        slots = [
            {k: v for k, v in s.items() if k != "sentry_rss_bytes"}
            for s in record["slots"]
        ]
        record = _gvisor_measurement(slots=slots)
    else:
        environment = dict(_gvisor_measurement()["environment"])
        del environment["pid_max"]
        record = _gvisor_measurement(environment=environment)
    assert record["decision"] is None and record["inconclusive"]


def test_the_member_gate_holds_a_member_v2s_egress_to_its_cap():
    record = _gvisor_measurement(oci_runtime="runc", runsc=None)
    assert record["decision"]["passed"] is True
    slots = [
        {**s, "egress_peak_bytes": ss.SLOT_EGRESS_BYTES_V2 + 1} for s in record["slots"]
    ]
    decision = _gvisor_measurement(oci_runtime="runc", runsc=None, slots=slots)[
        "decision"
    ]
    assert decision["slot_egress_bytes"]["fits"] is False
