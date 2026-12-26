import copy
import errno
import functools
import hashlib
import itertools
import json
import os
import random
import runpy
import struct
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
PROFILE_SOURCE = (
    REPO / "ansible/guest/roles/chutes-agent/files/prepare-workload-seccomp.py"
)
# The pinned runtime's default refusal, ENOSYS. derive() refuses an EPERM default,
# so the synthetic profiles carry this one.
ENOSYS = 38


def test_native_profile_preserves_default_deny_and_removes_capability_conditional_allows():
    module = runpy.run_path(str(PROFILE_SOURCE))
    baseline = {
        "defaultAction": "SCMP_ACT_ERRNO",
        "defaultErrnoRet": ENOSYS,
        "architectures": ["SCMP_ARCH_X86_64"],
        "syscalls": [
            {"names": ["read", "write", "ptrace"], "action": "SCMP_ACT_ALLOW"},
            {
                "names": ["mount", "bpf"],
                "action": "SCMP_ACT_ALLOW",
                "includes": {"caps": ["CAP_SYS_ADMIN"]},
            },
            {
                "names": ["mlock"],
                "action": "SCMP_ACT_ALLOW",
                "includes": {"caps": ["CAP_IPC_LOCK"]},
            },
        ],
    }
    original = copy.deepcopy(baseline)
    result = module["derive"](baseline)
    assert baseline == original
    assert result["defaultAction"] == "SCMP_ACT_ERRNO"
    allows = {
        name
        for entry in result["syscalls"]
        if entry["action"] == "SCMP_ACT_ALLOW"
        for name in entry["names"]
    }
    assert allows == {"read", "write", "mlock"}
    assert not allows & module["DENIED"]
    # The DENIED entry comes first, ahead of every kept entry.
    denied = result["syscalls"][0]
    assert (
        denied["action"] == "SCMP_ACT_ERRNO"
        and set(denied["names"]) == module["DENIED"]
    )
    with pytest.raises(ValueError):
        module["derive"]({**baseline, "defaultAction": "SCMP_ACT_ALLOW"})


# --- The derived profile never allows AF_VSOCK ---------------------------------------------------

FAMILY_ALLOWS = [
    {
        "names": ["socket"],
        "action": "SCMP_ACT_ALLOW",
        "args": [
            {
                "index": 0,
                "value": 4294967295,
                "valueTwo": family,
                "op": "SCMP_CMP_MASKED_EQ",
            }
        ],
    }
    for family in (1, 2, 10, 16)
]
EXCLUSION = {"index": 0, "value": 40, "op": "SCMP_CMP_NE"}

# --- The pinned runtime profile, a byte copy; PROVENANCE.json beside it records its source ---

RUNTIME_FIXTURE = REPO / "tests/fixtures/containers_common_seccomp"
RUNTIME_PROFILE_SHA256 = (
    "886ae167646b7e5db381ecf7c31e6de720a8e8da15cf3202fe1f67f424af2b75"
)
# The measured /etc/chutes-agent/workload-seccomp.json the build writes from it.
DERIVED_PROFILE_SHA256 = (
    "3739659cf53e58801d35fba5fb96ba7b4ba2ae308e6be5d7fbafc6c7bd764175"
)
# The measured /etc/chutes-agent/workload-seccomp-root.json, the container-root variant.
ROOT_DERIVED_PROFILE_SHA256 = (
    "7ce027d57733f1e2988a551a59828546bfe74e984a0a6fee987e9178bf769091"
)
# The measured /etc/chutes-agent/workload-seccomp-traceme.json, the PTRACE_TRACEME variant.
TRACEME_DERIVED_PROFILE_SHA256 = (
    "2770b86f0c33bee6a5af73bfab6c9196294afe09f4c9a4ce2ee27c47927ec80f"
)
AUDIT_WRITE = {"caps": ["CAP_AUDIT_WRITE"]}
NOT_NETLINK_AUDIT = {"index": 2, "value": 9, "valueTwo": 0, "op": "SCMP_CMP_NE"}
# Two NE conditions on one argument, which runc adds as two rules.
REPEATED_PROTOCOL = [
    NOT_NETLINK_AUDIT,
    {"index": 2, "value": 6, "valueTwo": 0, "op": "SCMP_CMP_NE"},
]
# derive(pinned) socket allows, in order: entries 32 and 34 (``args[2] != 9``, one copy), entry 33
# (``args[0] != 16``: no NETLINK allow, the masked equality would admit 16 itself), entry 35.
PINNED_SOCKET_ALLOWS = (
    [
        {**allow, "args": [*allow["args"], NOT_NETLINK_AUDIT], "excludes": AUDIT_WRITE}
        for allow in FAMILY_ALLOWS
    ]
    + [{**allow, "excludes": AUDIT_WRITE} for allow in FAMILY_ALLOWS[:3]]
    + [{**allow, "includes": AUDIT_WRITE} for allow in FAMILY_ALLOWS]
)
# The workload's capabilities (``--cap-drop=ALL``; ``--cap-add=IPC_LOCK`` on GPU placements,
# src/chutes-agent/chutes_agent/runner.py) and a set holding the runtime's CAP_AUDIT_WRITE branch.
CAPABILITY_SETS = (
    frozenset(),
    frozenset({"CAP_IPC_LOCK"}),
    frozenset({"CAP_AUDIT_WRITE"}),
)
# The grid: each family and AF_VSOCK in canonical and high-bit forms, 0, 0xFFFFFFFF and a value
# above 2^32 whose low 32 bits are AF_NETLINK; protocols around NETLINK_AUDIT (9). Extended:
# the protocols also take the family values, and args[1] and args[3] non-zero values, so a program
# that compares a family with another argument still loaded (libseccomp 2.6.0's 32-bit code for a
# refusal combining args[0] != v with a condition on another argument) is seen.
SOCKET_FAMILIES = (1, 2, 10, 16)
GRID_FAMILIES = (
    *(
        value
        for family in (*SOCKET_FAMILIES, 40)
        for value in (family, (1 << 32) | family, 0xFFFFFFFF00000000 | family)
    ),
    0,
    0xFFFFFFFF,
    (0x12345678 << 32) | 16,
)
GRID_PROTOCOLS = (0, 9, (1 << 32) | 9, 6, 17, *SOCKET_FAMILIES)
GRID_TYPES = (0, 2, 16)
GRID_ARGS3 = (0, 1, 16)
LOW_32_BITS = 0xFFFFFFFF
AUDIT_ARCH_X86_64 = 0xC000003E
AUDIT_ARCH_I386 = 0x40000003
# The pinned archMap's x86_64 entry, as podman hands it to runc, and socket's
# number on each: x86_64 41, x86's direct socket 359 (its socketcall is 102), x32 41 | 0x40000000.
RUNC_ARCHITECTURES = ("SCMP_ARCH_X86_64", "SCMP_ARCH_X86", "SCMP_ARCH_X32")
X86_SOCKETCALL = 102
SOCKET_CALLS = (
    ("x86_64", AUDIT_ARCH_X86_64, 41),
    ("x86", AUDIT_ARCH_I386, 359),
    ("x32", AUDIT_ARCH_X86_64, 0x40000000 | 41),
)
VSOCK_FORMS = (40, (1 << 32) | 40, 0xFFFFFFFF00000028, 0x7FFFFFFF00000028)
# An EPERM default refusal, the DENIED entry's errno: absent, null or 1.
EPERM_DEFAULTS = ({}, {"defaultErrnoRet": None}, {"defaultErrnoRet": 1})


def _with_default(profile, **default):
    """``profile`` with its ``defaultErrnoRet`` replaced by ``default`` (none when empty)."""
    kept = {key: value for key, value in profile.items() if key != "defaultErrnoRet"}
    return {**kept, **default}


def _grid():
    """The extended grid: (args[0], args[1], args[2], args[3])."""
    return itertools.product(GRID_FAMILIES, GRID_TYPES, GRID_PROTOCOLS, GRID_ARGS3)


def _pinned_runtime_profile():
    return json.loads((RUNTIME_FIXTURE / "seccomp.json").read_bytes())


def _socket_entries(profile):
    return [entry for entry in profile["syscalls"] if "socket" in entry["names"]]


def _allowing(profile, name):
    return [
        entry
        for entry in profile["syscalls"]
        if name in entry["names"]
        and entry["action"] in {"SCMP_ACT_ALLOW", "SCMP_ACT_LOG"}
    ]


def _podman_filter(profile, capabilities):
    """The entries podman hands the OCI runtime for a container holding ``capabilities``.

    containers/common ``pkg/seccomp/seccomp_linux.go`` ``setupSeccomp`` (moby's rule, which podman
    applies to a ``--security-opt seccomp=`` profile before the OCI runtime sees it): an entry is
    skipped when the container's (bounding) capabilities include any of its ``excludes.caps``, or
    lack any of its ``includes.caps``. Only capabilities are modelled: an entry naming ``socket``
    or ``socketcall`` with another ``includes``/``excludes`` key fails the test.
    """
    kept = []
    for entry in profile["syscalls"]:
        includes = entry.get("includes") or {}
        excludes = entry.get("excludes") or {}
        if {"socket", "socketcall"} & set(entry["names"]):
            assert set(includes) <= {"caps"} and set(excludes) <= {"caps"}, entry
        if any(cap in capabilities for cap in excludes.get("caps") or []):
            continue
        if not all(cap in capabilities for cap in includes.get("caps") or []):
            continue
        kept.append(entry)
    return {**profile, "syscalls": kept}


# libseccomp through ctypes: export only, never seccomp_load.
_ACTIONS = {
    "SCMP_ACT_ALLOW": 0x7FFF0000,
    "SCMP_ACT_LOG": 0x7FFC0000,
    "SCMP_ACT_KILL_PROCESS": 0x80000000,
}
_OPS = {
    "SCMP_CMP_NE": 1,
    "SCMP_CMP_LT": 2,
    "SCMP_CMP_LE": 3,
    "SCMP_CMP_EQ": 4,
    "SCMP_CMP_GE": 5,
    "SCMP_CMP_GT": 6,
    "SCMP_CMP_MASKED_EQ": 7,
}


def _action(name, errno_ret):
    if name == "SCMP_ACT_ERRNO":
        return 0x00050000 | ((1 if errno_ret is None else errno_ret) & 0xFFFF)
    return _ACTIONS[name]


def _allows(action):
    return (action & 0xFFFF0000) in (
        _ACTIONS["SCMP_ACT_ALLOW"],
        _ACTIONS["SCMP_ACT_LOG"],
    )


def _libseccomp():
    """The system libseccomp through ctypes, with the ``struct scmp_arg_cmp`` type."""
    import ctypes

    class ArgCmp(ctypes.Structure):
        _fields_ = [
            ("arg", ctypes.c_uint),
            ("op", ctypes.c_int),
            ("datum_a", ctypes.c_uint64),
            ("datum_b", ctypes.c_uint64),
        ]

    library = ctypes.CDLL(
        "libseccomp.so.2", use_errno=True
    )  # a missing library fails the test
    library.seccomp_init.restype = ctypes.c_void_p
    library.seccomp_init.argtypes = [ctypes.c_uint32]
    library.seccomp_rule_add_array.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_uint,
        ctypes.POINTER(ArgCmp),
    ]
    library.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    library.seccomp_syscall_resolve_name_arch.argtypes = [
        ctypes.c_uint32,
        ctypes.c_char_p,
    ]
    library.seccomp_arch_resolve_name.restype = ctypes.c_uint32
    library.seccomp_arch_resolve_name.argtypes = [ctypes.c_char_p]
    library.seccomp_arch_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    library.seccomp_arch_remove.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    library.seccomp_export_bpf.argtypes = [ctypes.c_void_p, ctypes.c_int]
    library.seccomp_release.argtypes = [ctypes.c_void_p]
    return library, ArgCmp


def _runc_rules(entry):
    """runc's libcontainer/seccomp ``matchCall``: the rules it adds for one entry and name.

    When an entry compares one argument twice, runc adds each condition as a rule of its own (an
    OR); otherwise the entry is one rule.
    """
    args = entry.get("args") or []
    indexes = [condition["index"] for condition in args]
    return [[c] for c in args] if len(set(indexes)) < len(indexes) else [args]


def _add_rule(library, arg_cmp, context, action, number, rule):
    """One ``seccomp_rule_add_array`` call; returns its result."""
    array = (arg_cmp * max(1, len(rule)))()
    for index, condition in enumerate(rule):
        array[index] = arg_cmp(
            condition["index"],
            _OPS[condition["op"]],
            condition["value"],
            condition.get("valueTwo", 0),
        )
    return library.seccomp_rule_add_array(context, action, number, len(rule), array)


def _export(library, context):
    read, write = os.pipe()
    try:
        assert library.seccomp_export_bpf(context, write) == 0
        os.close(write)
        write = -1
        program = b""
        while chunk := os.read(read, 65536):
            program += chunk
    finally:
        os.close(read)
        if write >= 0:
            os.close(write)
    return program


def _compile(profile, name="socket", arch="x86_64"):
    """Compile every entry naming ``name`` as an OCI runtime adds it; return the BPF program.

    ``arch="x86"`` compiles for the x86 sub-architecture alone (the runtime adds it through the
    profile's ``archMap``): the multiplexed ``socketcall`` exists there, not on x86_64. An entry
    that compares one argument twice is split as runc splits it; every rule add must return 0.
    ``_compile_as_runc`` compiles the whole profile for every ``archMap`` architecture at once.
    """
    library, arg_cmp = _libseccomp()
    default = _action(profile["defaultAction"], profile.get("defaultErrnoRet"))
    context = library.seccomp_init(default)
    assert context
    try:
        if arch == "x86":
            x86 = library.seccomp_arch_resolve_name(b"x86")
            assert x86 == AUDIT_ARCH_I386
            assert library.seccomp_arch_add(context, x86) == 0
            assert library.seccomp_arch_remove(context, AUDIT_ARCH_X86_64) == 0
            assert library.seccomp_syscall_resolve_name_arch(x86, name.encode()) >= 0
        else:
            assert arch == "x86_64"
        # The x86_64 number, or libseccomp's pseudo-number that it maps onto each architecture.
        number = library.seccomp_syscall_resolve_name(name.encode())
        if name == "socket":
            assert number == 41
        for entry in profile["syscalls"]:
            if name not in entry["names"]:
                continue
            action = _action(entry["action"], entry.get("errnoRet"))
            if action == default:
                continue  # the runtimes skip a rule equal to the default action (libseccomp: -EACCES)
            for rule in _runc_rules(entry):
                assert (
                    _add_rule(library, arg_cmp, context, action, number, rule) == 0
                ), entry
        program = _export(library, context)
    finally:
        library.seccomp_release(context)
    return program


def _runc_architectures(profile):
    """The architectures podman hands the OCI runtime on an x86_64 host, in that order.

    containers/common ``pkg/seccomp/seccomp_linux.go`` ``setupSeccomp``: the ``archMap`` entry
    whose ``architecture`` is the host's, then its ``subArchitectures``.
    """
    (native,) = [
        entry
        for entry in profile["archMap"]
        if entry["architecture"] == "SCMP_ARCH_X86_64"
    ]
    return (native["architecture"], *native["subArchitectures"])


def _compile_as_runc(profile, architectures=RUNC_ARCHITECTURES):
    """Compile the whole profile as runc adds it; return (the failing rule adds, the BPF program).

    As runc's libcontainer/seccomp ``InitSeccomp``: each archMap architecture in order, then
    ``matchCall`` for every entry and name, which skips a rule whose action is the default and a
    name libseccomp resolves to -1 (a pseudo-number such as ``socketcall``'s on x86_64 is added). A
    failing rule add stops the container, so callers assert the failures are empty.
    """
    library, arg_cmp = _libseccomp()
    default = _action(profile["defaultAction"], profile.get("defaultErrnoRet"))
    context = library.seccomp_init(default)
    assert context
    failures = []
    try:
        for architecture in architectures:
            token = library.seccomp_arch_resolve_name(
                architecture.removeprefix("SCMP_ARCH_").lower().encode()
            )
            assert token, architecture
            assert library.seccomp_arch_add(context, token) in (0, -errno.EEXIST)
        for position, entry in enumerate(profile["syscalls"]):
            action = _action(entry["action"], entry.get("errnoRet"))
            if action == default:
                continue
            for name in entry["names"]:
                number = library.seccomp_syscall_resolve_name(name.encode())
                if number == -1:  # __NR_SCMP_ERROR: unknown to this libseccomp, skipped
                    continue
                for rule in _runc_rules(entry):
                    result = _add_rule(library, arg_cmp, context, action, number, rule)
                    if result != 0:
                        failures.append((position, name, result))
        program = _export(library, context)
    finally:
        library.seccomp_release(context)
    return failures, program


def _assert_runc_loads(profile, capability_sets=CAPABILITY_SETS):
    """runc compiles ``profile`` for the pinned ``archMap``: every rule add returns 0, and x86's
    multiplexed ``socketcall`` is ERRNO(1) at every call number from SYS_SOCKET (1) to
    SYS_SENDMMSG (20), the ``DENIED`` entry's refusal."""
    for capabilities in capability_sets:
        failures, program = _compile_as_runc(_podman_filter(profile, capabilities))
        assert failures == [], (sorted(capabilities), failures)
        for call in range(1, 21):
            verdict = _evaluate(program, X86_SOCKETCALL, call, 0, AUDIT_ARCH_I386)
            assert verdict == 0x00050000 | 1, (sorted(capabilities), call, hex(verdict))


@functools.lru_cache(maxsize=64)
def _instructions(program: bytes):
    return tuple(
        struct.unpack_from("<HBBI", program, offset)
        for offset in range(0, len(program), 8)
    )


def _evaluate(
    program: bytes,
    nr: int,
    args0: int,
    args2: int = 0,
    arch: int = AUDIT_ARCH_X86_64,
    *,
    args1: int = 0,
    args3: int = 0,
) -> int:
    """A small classic-BPF interpreter over a struct seccomp_data (an unknown opcode fails).

    ``args[0]`` to ``args[3]`` are set (``socket``'s family, type and protocol, and a fourth
    argument); ``args[4]`` and ``args[5]`` are 0.
    """
    data = struct.pack("<iIQ6Q", nr, arch, 0, args0, args1, args2, args3, 0, 0)
    instructions = _instructions(program)
    a = x = 0
    memory = [0] * 16
    pc = 0
    while True:
        code, jt, jf, k = instructions[pc]
        pc += 1
        if code == 0x20:  # ld [k]
            a = struct.unpack_from("<I", data, k)[0]
        elif code == 0x60:  # ld M[k]
            a = memory[k]
        elif code == 0x61:  # ldx M[k]
            x = memory[k]
        elif code == 0x02:  # st M[k]
            memory[k] = a
        elif code == 0x03:  # stx M[k]
            memory[k] = x
        elif code == 0x54:  # and #k
            a &= k
        elif code == 0x44:  # or #k
            a |= k
        elif code == 0x07:  # tax
            x = a
        elif code == 0x87:  # txa
            a = x
        elif code == 0x05:  # ja
            pc += k
        elif code in (0x15, 0x25, 0x35, 0x45):  # jeq, jgt, jge, jset #k
            taken = {0x15: a == k, 0x25: a > k, 0x35: a >= k, 0x45: bool(a & k)}[code]
            pc += jt if taken else jf
        elif code == 0x06:  # ret #k
            return k
        elif code == 0x16:  # ret a
            return a
        else:
            raise AssertionError(f"unknown BPF opcode {code:#x}")


def _assert_vsock_refused(profile, protocols=(0,)):
    program = _compile(profile)
    for family in VSOCK_FORMS:
        for protocol in protocols:
            assert not _allows(_evaluate(program, 41, family, protocol)), (
                hex(family),
                hex(protocol),
            )
    for family in (1, 2, 10, 16, (1 << 32) | 2, (1 << 32) | 10):
        assert _evaluate(program, 41, family) & 0xFFFF0000 == 0x7FFF0000, hex(family)


def _verdict(program, arch, nr, args0, args1, args2, args3):
    return _evaluate(program, nr, args0, args2, arch, args1=args1, args3=args3)


def _assert_never_widens(runtime, derived, capabilities):
    """Under ``capabilities``, a call the derived program allows is allowed by the runtime's."""
    runtime_program = _compile(_podman_filter(runtime, capabilities))
    derived_program = _compile(_podman_filter(derived, capabilities))
    for call in _grid():
        if _allows(_verdict(derived_program, AUDIT_ARCH_X86_64, 41, *call)):
            assert _allows(_verdict(runtime_program, AUDIT_ARCH_X86_64, 41, *call)), (
                sorted(capabilities),
                *map(hex, call),
            )


def _assert_socketcall_refused(profile):
    assert _allowing(profile, "socketcall") == []
    program = _compile(profile, "socketcall", arch="x86")
    assert not _allows(_evaluate(program, 102, 1, arch=AUDIT_ARCH_I386))


def _abi_call(label, *args):
    """x86's arguments are 32 bits wide (the kernel zero-extends them); x86_64 and x32 keep 64."""
    return tuple(value & LOW_32_BITS for value in args) if label == "x86" else args


_COMPARISONS = {
    "SCMP_CMP_NE": lambda value, datum, _: value != datum,
    "SCMP_CMP_LT": lambda value, datum, _: value < datum,
    "SCMP_CMP_LE": lambda value, datum, _: value <= datum,
    "SCMP_CMP_EQ": lambda value, datum, _: value == datum,
    "SCMP_CMP_GE": lambda value, datum, _: value >= datum,
    "SCMP_CMP_GT": lambda value, datum, _: value > datum,
    "SCMP_CMP_MASKED_EQ": lambda value, mask, two: value & mask == two,
}


def _matches(rule, label, call):
    """libseccomp's reading of one rule's conditions for ``call`` (``args[0]`` to ``args[3]``).

    x86_64 compares 64 bits; x86 and x32 compare the low 32 bits of the argument and the datum.
    """
    width = (1 << 64) - 1 if label == "x86_64" else LOW_32_BITS
    arguments = (*call, 0, 0)
    return all(
        _COMPARISONS[condition["op"]](
            arguments[condition["index"]] & width,
            condition["value"] & width,
            condition.get("valueTwo", 0) & width,
        )
        for condition in rule
    )


def _rules_allow(profile, label, call):
    """Whether ``profile``'s ``socket`` rules, as runc adds them, allow ``call`` on ``label``.

    True when every matching rule allows or logs; False when none matches or every matching rule
    refuses; None when an allow and a refusal both match. libseccomp then decides by its node
    layout, not by entry position, and only a compiled program can say. A rule
    reading only, never a substitute for the compiled reference.
    """
    default = _action(profile["defaultAction"], profile.get("defaultErrnoRet"))
    verdicts = set()
    for entry in profile["syscalls"]:
        action = _action(entry["action"], entry.get("errnoRet"))
        if "socket" not in entry["names"] or action == default:
            continue
        if any(_matches(rule, label, call) for rule in _runc_rules(entry)):
            verdicts.add(_allows(action))
    return None if len(verdicts) == 2 else verdicts == {True}


def _runtime_reference(runtime, capabilities):
    """The runtime's compiled program for the whole archMap under ``capabilities``.

    runc compiles the whole profile for the archMap. A runtime profile it refuses (``-EEXIST``)
    starts no workload and is no reference: the test fails, and no arch-reduced program or rule
    reading stands in for it.
    """
    failures, program = _compile_as_runc(_podman_filter(runtime, capabilities))
    assert failures == [], (
        "unloadable runtime reference",
        sorted(capabilities),
        failures,
    )
    return program


def _assert_abis(program, reference, families=(), where=()):
    """A loaded derived ``program`` against the runtime's ``reference`` program.

    On x86_64, x86's direct ``socket`` and x32, over the extended grid, a call the derived program
    allows names one of the four families in the low 32 bits of ``args[0]`` (so AF_VSOCK in no
    form, and no other family) and is allowed by the runtime's compiled program: the strict
    oracle, with no escape through the runtime's rules. ``families`` are allowed in canonical
    form, and x86's ``socketcall`` is ERRNO(1) at every call number (DENIED).
    """
    for label, arch, nr in SOCKET_CALLS:
        for point in _grid():
            call = _abi_call(label, *point)
            if not _allows(_verdict(program, arch, nr, *call)):
                continue
            assert call[0] & LOW_32_BITS in SOCKET_FAMILIES, (
                *where,
                label,
                *map(hex, call),
            )
            assert _allows(_verdict(reference, arch, nr, *call)), (
                "wider than the runtime's program",
                *where,
                label,
                *map(hex, call),
            )
        for family in families:
            verdict = _verdict(program, arch, nr, *_abi_call(label, family, 0, 0, 0))
            assert verdict & 0xFFFF0000 == 0x7FFF0000, (*where, label, hex(family))
    for call in range(1, 21):
        verdict = _evaluate(program, X86_SOCKETCALL, call, 0, AUDIT_ARCH_I386)
        assert verdict == 0x00050000 | 1, (*where, call, hex(verdict))


def _assert_rules_subset(runtime, derived, where=()):
    """Separate evidence, on the rules alone: on each ABI, over the extended grid, the
    (podman-filtered) derived rules are never ambiguous (no call matches a refusal and an allow),
    and a call they allow is allowed by the runtime's rules, unambiguously."""
    for label, _, _ in SOCKET_CALLS:
        for point in _grid():
            call = _abi_call(label, *point)
            verdict = _rules_allow(derived, label, call)
            assert verdict is not None, ("ambiguous derived rules", *where, label, call)
            if verdict:
                assert _rules_allow(runtime, label, call) is True, (*where, label, call)


def _assert_every_abi(runtime, derived, capabilities, families=SOCKET_FAMILIES):
    """Under ``capabilities``: runc loads both profiles for the pinned archMap, the
    strict ``_assert_abis`` holds on x86_64, x86 and x32, and so does ``_assert_rules_subset``.
    """
    failures, program = _compile_as_runc(_podman_filter(derived, capabilities))
    assert failures == [], (sorted(capabilities), failures)
    reference = _runtime_reference(runtime, capabilities)
    where = (sorted(capabilities),)
    _assert_abis(program, reference, families, where)
    _assert_rules_subset(
        _podman_filter(runtime, capabilities),
        _podman_filter(derived, capabilities),
        where,
    )


def _loadable_twin(source):
    """``source`` behind a leading unconditional ``socketcall`` allow, as the pinned profile has.

    runc refuses a runtime profile whose socket refusal and allow collide in x86's ``socketcall``
    rewrites (``-EEXIST``): no workload starts under it, and it is no reference. The leading
    rule absorbs the rewrites; derive() drops it (``socketcall`` is ``DENIED``), so the twin
    derives to the same profile, which callers assert.
    """
    leading = {"names": ["socketcall"], "action": "SCMP_ACT_ALLOW"}
    return {**source, "syscalls": [leading, *source["syscalls"]]}


def test_pinned_runtime_profile_fixture_is_the_pinned_runtime_bytes():
    """The fixture is the pinned podman's runtime profile, byte for byte, with its provenance."""
    data = (RUNTIME_FIXTURE / "seccomp.json").read_bytes()
    provenance = json.loads((RUNTIME_FIXTURE / "PROVENANCE.json").read_text())
    assert hashlib.sha256(data).hexdigest() == RUNTIME_PROFILE_SHA256
    assert provenance["file"] == "seccomp.json"
    assert provenance["file_sha256"] == RUNTIME_PROFILE_SHA256
    assert provenance["file_size"] == len(data)
    assert provenance["path_in_deb"] == "./usr/share/containers/seccomp.json"
    package, version = provenance["package"], provenance["version"]
    assert (package, version) == ("golang-github-containers-common", "0.66.0+ds2-3")
    snapshot = provenance["snapshot"]
    assert provenance["deb_url"] == (
        f"{snapshot}/pool/universe/g/{package}/{package}_{version}_all.deb"
    )
    chain = {step["step"]: step for step in provenance["chain"]}
    assert list(chain) == ["InRelease", "Packages", "deb", "file"]
    assert chain["InRelease"]["url"] == f"{snapshot}/dists/resolute/InRelease"
    assert chain["Packages"]["url"] == (
        f"{snapshot}/dists/resolute/universe/binary-amd64/Packages.xz"
    )
    assert chain["deb"]["url"] == provenance["deb_url"]
    assert chain["deb"]["sha256"] == provenance["deb_sha256"]
    assert chain["file"]["sha256"] == RUNTIME_PROFILE_SHA256
    # The fixture follows the podman pin: a re-pinned podman needs a re-pinned fixture.
    release = yaml.safe_load((REPO / "ansible/guest/vars/cpu-release.yml").read_text())
    required = provenance["required_by"]
    assert required["package"] == "podman"
    assert required["version"] == release["podman_package_version"]
    assert required["sha256"] == release["podman_amd64_deb_sha256"]
    assert release["podman_package_base_url"] == f"{snapshot}/pool/universe/p/podman"


def test_native_profile_narrows_the_pinned_runtime_profile():
    """derive() accepts the pinned runtime profile and narrows its NETLINK_AUDIT socket rules."""
    module = runpy.run_path(str(PROFILE_SOURCE))
    runtime = _pinned_runtime_profile()
    original = copy.deepcopy(runtime)
    derived = module["derive"](runtime)
    assert runtime == original
    errno_entry = runtime["syscalls"][31]
    assert errno_entry["action"] == "SCMP_ACT_ERRNO" and errno_entry["errnoRet"] == 22
    assert _socket_entries(derived) == [errno_entry, *PINNED_SOCKET_ALLOWS]
    # Only socket and the DENIED, withheld and narrowed names change: every other entry is the
    # runtime's, in order, after DENIED, clone3's ENOSYS entry and the three ioctl refusals; the
    # narrowed clone and ioctl allows follow the kept entries (their verdicts: the namespace and
    # quota tests below).
    removed = module["DENIED"] | set(module["WITHHELD"]) | set(module["NARROWED"])
    kept = [
        {**entry, "names": [n for n in entry["names"] if n not in removed]}
        for entry in runtime["syscalls"]
        if "socket" not in entry["names"]
    ]
    kept = [entry for entry in kept if entry["names"]]
    assert [e for e in derived["syscalls"] if "socket" not in e["names"]] == [
        {"names": sorted(module["DENIED"]), "action": "SCMP_ACT_ERRNO", "errnoRet": 1},
        CLONE3_ENOSYS,
        *QUOTA_IOCTL_REFUSALS,
        *kept,
        CLONE_ALLOW,
        *_ioctl_allows(module),
    ]
    assert _allowing(runtime, "socketcall") and not _allowing(derived, "socketcall")
    for capabilities in CAPABILITY_SETS:
        filtered = _podman_filter(derived, capabilities)
        _assert_vsock_refused(filtered, protocols=GRID_PROTOCOLS)
        program = _compile(filtered)
        audit = _evaluate(program, 41, 16, 9)
        if "CAP_AUDIT_WRITE" in capabilities:
            assert audit & 0xFFFF0000 == 0x7FFF0000
        else:
            # SCMP_ACT_ERRNO(EINVAL): the runtime's own NETLINK_AUDIT refusal, kept verbatim.
            assert audit == 0x00050000 | 22
        _assert_socketcall_refused(filtered)
    # The runtime's own program allows the multiplexed socketcall the derived one refuses.
    runtime_x86 = _compile(_podman_filter(runtime, frozenset()), "socketcall", "x86")
    assert _allows(_evaluate(runtime_x86, 102, 1, arch=AUDIT_ARCH_I386))


def test_native_profile_never_widens_the_pinned_runtime_profile():
    """Over the grid, under each capability set, the derived program allows nothing new."""
    module = runpy.run_path(str(PROFILE_SOURCE))
    runtime = _pinned_runtime_profile()
    derived = module["derive"](runtime)
    for capabilities in CAPABILITY_SETS:
        _assert_never_widens(runtime, derived, capabilities)


def test_native_profile_loads_as_runc_compiles_it_for_the_archmap():
    """runc compiles both profiles for the archMap, and the derived program allows nothing the
    runtime's program refuses on x86_64, x86 and x32 (the runtime profile is the positive control).
    """
    module = runpy.run_path(str(PROFILE_SOURCE))
    runtime = _pinned_runtime_profile()
    derived = module["derive"](runtime)
    assert _runc_architectures(runtime) == RUNC_ARCHITECTURES
    assert _runc_architectures(derived) == RUNC_ARCHITECTURES
    for capabilities in CAPABILITY_SETS:
        runtime_failures, runtime_program = _compile_as_runc(
            _podman_filter(runtime, capabilities)
        )
        failures, program = _compile_as_runc(_podman_filter(derived, capabilities))
        assert runtime_failures == [], (sorted(capabilities), runtime_failures)
        assert failures == [], (sorted(capabilities), failures)
        # Over families and protocols, unconditionally: a derived ALLOW is a runtime-program ALLOW.
        for label, arch, nr in SOCKET_CALLS:
            for family, protocol in itertools.product(GRID_FAMILIES, GRID_PROTOCOLS):
                if _allows(_evaluate(program, nr, family, protocol, arch)):
                    assert _allows(
                        _evaluate(runtime_program, nr, family, protocol, arch)
                    ), (sorted(capabilities), label, hex(family), hex(protocol))
        _assert_abis(
            program,
            runtime_program,
            (*SOCKET_FAMILIES, (1 << 32) | 2, (1 << 32) | 10),
            (sorted(capabilities),),
        )
        # Each program also equals its own rules here.
        filtered_runtime = _podman_filter(runtime, capabilities)
        filtered = _podman_filter(derived, capabilities)
        for label, arch, nr in SOCKET_CALLS:
            for point in _grid():
                call = _abi_call(label, *point)
                where = (sorted(capabilities), label, *map(hex, call))
                assert _allows(_verdict(program, arch, nr, *call)) is _rules_allow(
                    filtered, label, call
                ), where
                assert _allows(
                    _verdict(runtime_program, arch, nr, *call)
                ) is _rules_allow(filtered_runtime, label, call), where
        _assert_rules_subset(filtered_runtime, filtered, (sorted(capabilities),))
        for label, arch, nr in SOCKET_CALLS:
            where = (sorted(capabilities), label)
            for family in VSOCK_FORMS:
                assert _allows(_evaluate(runtime_program, nr, family, 0, arch)), where
                for protocol in GRID_PROTOCOLS:
                    verdict = _evaluate(program, nr, family, protocol, arch)
                    assert not _allows(verdict), (*where, hex(family), hex(protocol))
            for family in (1, 2, 10, 16, (1 << 32) | 2, (1 << 32) | 10):
                allowed = _evaluate(program, nr, family, 0, arch)
                assert allowed & 0xFFFF0000 == 0x7FFF0000, (*where, hex(family))
            audit = _evaluate(program, nr, 16, 9, arch)
            if "CAP_AUDIT_WRITE" in capabilities:
                assert audit & 0xFFFF0000 == 0x7FFF0000, where
            else:
                assert audit == 0x00050000 | 22, where
        # x86's multiplexed socketcall, every call number: the runtime admits it, DENIED refuses it.
        for call in range(1, 21):
            assert _allows(
                _evaluate(runtime_program, X86_SOCKETCALL, call, 0, AUDIT_ARCH_I386)
            )
            assert (
                _evaluate(program, X86_SOCKETCALL, call, 0, AUDIT_ARCH_I386)
                == 0x00050000 | 1
            ), (sorted(capabilities), call)
    # DENIED comes first: placed last, the kept errno entry 31 and the family allows narrowed from
    # entry 33 collide in x86's socketcall rewrite, which libseccomp 2.6.0 refuses (-EEXIST).
    assert derived["defaultErrnoRet"] == runtime["defaultErrnoRet"] == ENOSYS
    last = {**derived, "syscalls": [*derived["syscalls"][1:], derived["syscalls"][0]]}
    for capabilities in (frozenset(), frozenset({"CAP_IPC_LOCK"})):
        failures, _ = _compile_as_runc(_podman_filter(last, capabilities))
        assert failures and {result for *_, result in failures} == {-errno.EEXIST}
        x86_64_only, _ = _compile_as_runc(
            _podman_filter(last, capabilities), ("SCMP_ARCH_X86_64",)
        )
        assert x86_64_only == []


def test_native_profile_refuses_an_eperm_default_refusal():
    """derive() refuses a runtime profile whose default refusal is EPERM, the DENIED entry's: runc
    would skip the DENIED entry, and x86's ``socketcall(SYS_SOCKET)`` would admit every family.
    """
    module = runpy.run_path(str(PROFILE_SOURCE))
    derive = module["derive"]
    runtime = _pinned_runtime_profile()
    # An unconditional socket allow (case (a) of test_native_profile_refuses_vsock_sockets).
    unconditional = {
        "defaultAction": "SCMP_ACT_ERRNO",
        "architectures": ["SCMP_ARCH_X86_64"],
        "syscalls": [
            {"names": ["read", "socket", "socketcall"], "action": "SCMP_ACT_ALLOW"}
        ],
    }
    # A runtime that refuses socketcall with an errno of its own.
    refusing = {
        "defaultAction": "SCMP_ACT_ERRNO",
        "architectures": ["SCMP_ARCH_X86_64"],
        "syscalls": [
            {"names": ["socketcall"], "action": "SCMP_ACT_ERRNO", "errnoRet": 13},
            {"names": ["socket", "read"], "action": "SCMP_ACT_ALLOW"},
        ],
    }
    # Absent, null and 1 are EPERM. Stricter: a value that is not an errno libseccomp keeps whole
    # (its low 16 bits are kept, so 65537 would act as EPERM) or not an integer.
    malformed = [{"defaultErrnoRet": value} for value in (True, -1, 65537, "38", 38.0)]
    for source in (runtime, unconditional, refusing):
        for default in (*EPERM_DEFAULTS, *malformed):
            with pytest.raises(ValueError, match="default refusal other than EPERM"):
                derive(_with_default(source, **default))
        # Under the pinned ENOSYS default the same source loads and DENIED refuses socketcall.
        _assert_runc_loads(derive(_with_default(source, defaultErrnoRet=ENOSYS)))
    # Why, on what derive() would write under such a default (it copies the default unchanged).
    unconditional_derived, refusing_derived = (
        derive(_with_default(source, defaultErrnoRet=ENOSYS))
        for source in (unconditional, refusing)
    )
    for default in EPERM_DEFAULTS:
        pinned = _with_default(derive(runtime), **default)
        # Where a kept refusing socket entry collides (the NETLINK_AUDIT errno, kept without
        # CAP_AUDIT_WRITE), the container start fails; the runtime itself still loads.
        for capabilities in (frozenset(), frozenset({"CAP_IPC_LOCK"})):
            failures, _ = _compile_as_runc(_podman_filter(pinned, capabilities))
            assert failures and {result for *_, result in failures} == {-errno.EEXIST}
            eperm_runtime, _ = _compile_as_runc(
                _podman_filter(_with_default(runtime, **default), capabilities)
            )
            assert eperm_runtime == []
        # Where none collides, the profile loads and x86's socketcall(SYS_SOCKET) admits every
        # family, AF_VSOCK included, while the direct socket call still refuses AF_VSOCK.
        failures, program = _compile_as_runc(
            _podman_filter(pinned, frozenset({"CAP_AUDIT_WRITE"}))
        )
        assert failures == []
        assert _allows(_evaluate(program, X86_SOCKETCALL, 1, 0, AUDIT_ARCH_I386))
        for label, arch, nr in SOCKET_CALLS:
            assert not _allows(_evaluate(program, nr, 40, 0, arch)), label
        failures, program = _compile_as_runc(
            _with_default(unconditional_derived, **default)
        )
        assert failures == []
        assert _allows(_evaluate(program, X86_SOCKETCALL, 1, 0, AUDIT_ARCH_I386))
        # Wider than the runtime: its socketcall refusal (ERRNO(13)) leaves with the DENIED names.
        runtime_failures, runtime_program = _compile_as_runc(
            _with_default(refusing, **default)
        )
        failures, program = _compile_as_runc(_with_default(refusing_derived, **default))
        assert runtime_failures == failures == []
        socketcall = _evaluate(runtime_program, X86_SOCKETCALL, 1, 0, AUDIT_ARCH_I386)
        assert socketcall == 0x00050000 | 13
        assert _allows(_evaluate(program, X86_SOCKETCALL, 1, 0, AUDIT_ARCH_I386))


def test_native_profile_refuses_vsock_sockets():
    module = runpy.run_path(str(PROFILE_SOURCE))
    derive = module["derive"]
    base = {
        "defaultAction": "SCMP_ACT_ERRNO",
        "defaultErrnoRet": ENOSYS,
        "architectures": ["SCMP_ARCH_X86_64"],
    }
    # (a) an unconditional socket allow inside a multi-name entry.
    a_source = {
        **base,
        "syscalls": [
            {"names": ["read", "socket", "socketcall"], "action": "SCMP_ACT_ALLOW"}
        ],
    }
    a = derive(a_source)
    assert _socket_entries(a) == FAMILY_ALLOWS
    # The DENIED entry first, then the kept entries, then the family allows.
    assert a["syscalls"][1] == {"names": ["read"], "action": "SCMP_ACT_ALLOW"}
    assert (
        a["syscalls"][0]["action"] == "SCMP_ACT_ERRNO"
        and "socketcall" in a["syscalls"][0]["names"]
    )
    # (b) the exclusion entry (args[0] NE 40) loses socket; the four entries are appended once.
    b_source = {
        **base,
        "syscalls": [
            {"names": ["read"], "action": "SCMP_ACT_ALLOW"},
            {
                "names": ["socket"],
                "action": "SCMP_ACT_ALLOW",
                "args": [dict(EXCLUSION)],
            },
        ],
    }
    b = derive(b_source)
    assert _socket_entries(b) == FAMILY_ALLOWS
    assert b["syscalls"][1:2] == [{"names": ["read"], "action": "SCMP_ACT_ALLOW"}]
    # (c) a profile that never allowed socket gains none.
    c = derive({**base, "syscalls": [{"names": ["read"], "action": "SCMP_ACT_ALLOW"}]})
    assert _socket_entries(c) == []
    # (d) narrowing would widen: another operator on any argument, an NE with a non-zero valueTwo,
    # an includes/excludes key other than caps, a malformed condition, or an unsupported action.
    for entry in (
        {
            "names": ["socket"],
            "action": "SCMP_ACT_ALLOW",
            "args": [{"index": 1, "value": 1, "op": "SCMP_CMP_EQ"}],
        },
        {
            "names": ["socket"],
            "action": "SCMP_ACT_ALLOW",
            "excludes": {"arches": ["s390x"]},
        },
        {
            "names": ["socket"],
            "action": "SCMP_ACT_ALLOW",
            "args": [dict(EXCLUSION), {"index": 1, "value": 3, "op": "SCMP_CMP_EQ"}],
        },
        *(
            {"names": ["socket"], "action": "SCMP_ACT_ALLOW", "args": [condition]}
            for index in (0, 2)
            for condition in (
                {"index": index, "value": 2, "valueTwo": 0, "op": "SCMP_CMP_EQ"},
                {"index": index, "value": 40, "valueTwo": 0, "op": "SCMP_CMP_LT"},
                {
                    "index": index,
                    "value": 0xFFFFFFFF,
                    "valueTwo": 2,
                    "op": "SCMP_CMP_MASKED_EQ",
                },
                {"index": index, "value": 40, "valueTwo": 1, "op": "SCMP_CMP_NE"},
            )
        ),
        {
            "names": ["socket"],
            "action": "SCMP_ACT_ALLOW",
            "excludes": {"caps": ["CAP_AUDIT_WRITE"], "arches": ["s390x"]},
        },
        {
            "names": ["socket"],
            "action": "SCMP_ACT_ALLOW",
            "includes": {"minKernel": "4.8"},
        },
        {
            "names": ["socket"],
            "action": "SCMP_ACT_ALLOW",
            "includes": {"caps": ["CAP_NET_ADMIN"], "minKernel": "4.8"},
        },
        {
            "names": ["socket"],
            "action": "SCMP_ACT_ALLOW",
            "includes": {"caps": "CAP_NET_ADMIN"},
        },
        {
            "names": ["socket"],
            "action": "SCMP_ACT_ALLOW",
            "args": [{"index": 6, "value": 1, "op": "SCMP_CMP_NE"}],
        },
        # Two conditions on one argument other than args[0] (runc would split the derived allow).
        *(
            {"names": ["socket"], "action": "SCMP_ACT_ALLOW", "args": args, **caps}
            for args, caps in (
                (REPEATED_PROTOCOL, {}),
                (REPEATED_PROTOCOL, {"excludes": AUDIT_WRITE}),
                ([dict(EXCLUSION), *REPEATED_PROTOCOL], {}),
                (
                    [
                        {"index": 1, "value": 3, "op": "SCMP_CMP_NE"},
                        {"index": 1, "value": 5, "op": "SCMP_CMP_NE"},
                    ],
                    {"excludes": AUDIT_WRITE},
                ),
            )
        ),
        # Conditions on two arguments, args[0] included: libseccomp 2.6.0 miscompiles such NE rules
        # (test_native_profile_narrows_only_allows_comparing_one_argument shows both ways).
        *(
            {"names": ["socket"], "action": action, "args": args, **caps}
            for action in ("SCMP_ACT_ALLOW", "SCMP_ACT_LOG")
            for args, caps in (
                (
                    [{"index": 0, "value": 16, "op": "SCMP_CMP_NE"}, NOT_NETLINK_AUDIT],
                    {},
                ),
                (
                    [
                        {"index": 0, "value": 16, "op": "SCMP_CMP_NE"},
                        dict(EXCLUSION),
                        NOT_NETLINK_AUDIT,
                    ],
                    {},
                ),
                (
                    [{"index": 1, "value": 3, "op": "SCMP_CMP_NE"}, NOT_NETLINK_AUDIT],
                    {"excludes": AUDIT_WRITE},
                ),
                (
                    [
                        {"index": 3, "value": 40, "op": "SCMP_CMP_NE"},
                        {"index": 1, "value": 2, "op": "SCMP_CMP_NE"},
                    ],
                    {"includes": AUDIT_WRITE},
                ),
            )
        ),
    ):
        with pytest.raises(ValueError, match="cannot narrow"):
            derive({**base, "syscalls": [entry]})
    # Why: carried as-is, each family allow compares args[2] twice, and runc's split rules allow
    # AF_VSOCK, AF_PACKET and every other family.
    carried = _compile(
        {
            **base,
            "syscalls": [
                {**allow, "args": [*allow["args"], *REPEATED_PROTOCOL]}
                for allow in FAMILY_ALLOWS
            ],
        }
    )
    for family in (40, (1 << 32) | 40, 17):
        assert _allows(_evaluate(carried, 41, family)), hex(family)
    for action in (
        "SCMP_ACT_TRAP",
        "SCMP_ACT_TRACE",
        "SCMP_ACT_NOTIFY",
        "SCMP_ACT_SOMETHING",
    ):
        with pytest.raises(ValueError, match="unsupported action"):
            derive({**base, "syscalls": [{"names": ["socket"], "action": action}]})
    # (d) A capability-conditional allow is narrowed under the same condition.
    admin_source = {
        **base,
        "syscalls": [
            {
                "names": ["socket"],
                "action": "SCMP_ACT_ALLOW",
                "includes": {"caps": ["CAP_NET_ADMIN"]},
            }
        ],
    }
    admin = derive(admin_source)
    assert _socket_entries(admin) == [
        {**allow, "includes": {"caps": ["CAP_NET_ADMIN"]}} for allow in FAMILY_ALLOWS
    ]
    _assert_vsock_refused(_podman_filter(admin, frozenset({"CAP_NET_ADMIN"})))
    without = _compile(_podman_filter(admin, frozenset()))
    for family, protocol in itertools.product(GRID_FAMILIES, GRID_PROTOCOLS):
        assert not _allows(_evaluate(without, 41, family, protocol))
    for capabilities in (frozenset(), frozenset({"CAP_NET_ADMIN"})):
        _assert_never_widens(admin_source, admin, capabilities)
    # (d) args[0] NE v drops the family that v's low 32 bits name.
    high_inet_source = {
        **base,
        "syscalls": [
            {
                "names": ["socket"],
                "action": "SCMP_ACT_ALLOW",
                "args": [{"index": 0, "value": (1 << 32) | 2, "op": "SCMP_CMP_NE"}],
            }
        ],
    }
    high_inet = derive(high_inet_source)
    assert _socket_entries(high_inet) == [FAMILY_ALLOWS[0], *FAMILY_ALLOWS[2:]]
    _assert_never_widens(high_inet_source, high_inet, frozenset())
    # (d) Several args[0] NE conditions stay narrowable (each resolved per
    # family and dropped). Beside a condition on another argument they compare two arguments,
    # which fails the build (the one-argument limit above).
    two_families_source = {
        **base,
        "syscalls": [
            {
                "names": ["socket"],
                "action": "SCMP_ACT_ALLOW",
                "args": [
                    {"index": 0, "value": 16, "op": "SCMP_CMP_NE"},
                    dict(EXCLUSION),
                ],
            }
        ],
    }
    two_families = derive(two_families_source)
    assert _socket_entries(two_families) == FAMILY_ALLOWS[:3]
    program = _compile(two_families)
    for family, protocol in itertools.product(GRID_FAMILIES, GRID_PROTOCOLS):
        expected = family & 0xFFFFFFFF in (1, 2, 10)
        assert _allows(_evaluate(program, 41, family, protocol)) == expected, (
            hex(family),
            hex(protocol),
        )
    _assert_never_widens(two_families_source, two_families, frozenset())
    logged_source = {
        **base,
        "syscalls": [{"names": ["socket", "bind"], "action": "SCMP_ACT_LOG"}],
    }
    logged = derive(logged_source)
    assert logged["syscalls"][1] == {"names": ["bind"], "action": "SCMP_ACT_LOG"}
    assert _socket_entries(logged) == FAMILY_ALLOWS
    # (e) socketcall is allowed nowhere and refused by the errno entry, which comes first.
    for profile in (a, b, logged):
        assert _allowing(profile, "socketcall") == []
        assert "socketcall" in profile["syscalls"][0]["names"]
    # (f) the containers shape of the exclusion beside an unconditional multi-name allow.
    containers_exclusion = {
        "names": ["socket"],
        "action": "SCMP_ACT_ALLOW",
        "args": [{"index": 0, "value": 40, "valueTwo": 0, "op": "SCMP_CMP_NE"}],
        "includes": {},
        "excludes": {},
    }
    multi = {"names": ["accept", "socket"], "action": "SCMP_ACT_ALLOW"}
    f_source = {**base, "syscalls": [multi, containers_exclusion]}
    f = derive(f_source)
    assert f["syscalls"][1] == {"names": ["accept"], "action": "SCMP_ACT_ALLOW"}
    assert _socket_entries(f) == FAMILY_ALLOWS
    # (g) the containers-like errno entry for args[0] EQ 40 is left byte for byte.
    errno_entry = {
        "names": ["socket"],
        "action": "SCMP_ACT_ERRNO",
        "errnoRet": 22,
        "args": [{"index": 0, "value": 40, "valueTwo": 0, "op": "SCMP_CMP_EQ"}],
    }
    g_source = {
        "defaultAction": "SCMP_ACT_ERRNO",
        "defaultErrnoRet": ENOSYS,
        "architectures": ["SCMP_ARCH_X86_64"],
        "syscalls": [
            {"names": ["read"], "action": "SCMP_ACT_ALLOW"},
            errno_entry,
            containers_exclusion,
        ],
    }
    g = derive(g_source)
    assert g["syscalls"][2] == errno_entry
    assert _socket_entries(g) == [errno_entry, *FAMILY_ALLOWS]
    # (h) compiled with the system libseccomp (export only) in both insertion orders.
    for profile in (a, b, f, g):
        _assert_vsock_refused(profile)
        _assert_vsock_refused(
            {**profile, "syscalls": list(reversed(profile["syscalls"]))}
        )
    # The base form of the exclusion is a bypass: compiled, (1 << 32) | 40 is allowed.
    exclusion = {
        "names": ["socket"],
        "action": "SCMP_ACT_ALLOW",
        "args": [dict(EXCLUSION)],
    }
    bypass = _compile({**base, "syscalls": [exclusion]})
    assert _evaluate(bypass, 41, (1 << 32) | 40) & 0xFFFF0000 == 0x7FFF0000
    assert _evaluate(bypass, 41, 40) & 0xFFFF0000 != 0x7FFF0000
    # (i) Never widen, for the synthetic profiles too, under each capability set.
    for source, derived in ((a_source, a), (b_source, b), (f_source, f), (g_source, g)):
        for capabilities in CAPABILITY_SETS:
            _assert_never_widens(source, derived, capabilities)
    # (j) Every derived profile loads as runc compiles it for the pinned archMap (x86_64, x86,
    # x32), and x86's socketcall is refused at every call number.
    for derived in (a, b, c, f, g, high_inet, two_families, logged):
        _assert_runc_loads(derived)
    _assert_runc_loads(admin, (frozenset(), frozenset({"CAP_NET_ADMIN"})))
    # (k) The strict checks of _assert_every_abi. runc does not load (g)'s runtime, so its
    # loadable twin (_loadable_twin) is the reference.
    g_twin = _loadable_twin(g_source)
    assert derive(g_twin) == g
    with pytest.raises(AssertionError, match="unloadable runtime reference"):
        _runtime_reference(g_source, frozenset())
    for source, derived, families in (
        (a_source, a, SOCKET_FAMILIES),
        (b_source, b, SOCKET_FAMILIES),
        (f_source, f, SOCKET_FAMILIES),
        (g_twin, g, SOCKET_FAMILIES),
        (high_inet_source, high_inet, (1, 10, 16)),
        (two_families_source, two_families, (1, 2, 10)),
        (logged_source, logged, SOCKET_FAMILIES),
    ):
        for capabilities in CAPABILITY_SETS:
            _assert_every_abi(source, derived, capabilities, families)
    for capabilities, families in (
        (frozenset(), ()),
        (frozenset({"CAP_NET_ADMIN"}), SOCKET_FAMILIES),
    ):
        _assert_every_abi(admin_source, admin, capabilities, families)


def test_native_profile_appends_the_derived_socket_allows_after_every_kept_entry():
    """The derived allows come once, after every kept runtime entry; DENIED comes first."""
    module = runpy.run_path(str(PROFILE_SOURCE))
    errno_entry = {
        "names": ["socket"],
        "action": "SCMP_ACT_ERRNO",
        "errnoRet": 13,
        "args": [{"index": 0, "value": 2, "valueTwo": 0, "op": "SCMP_CMP_EQ"}],
    }
    not_inet = {"index": 0, "value": 2, "op": "SCMP_CMP_NE"}
    source = {
        "defaultAction": "SCMP_ACT_ERRNO",
        "defaultErrnoRet": ENOSYS,  # the pinned runtime's, so runc adds the DENIED entry
        "architectures": ["SCMP_ARCH_X86_64"],
        "syscalls": [
            {
                "names": ["socket", "connect"],
                "action": "SCMP_ACT_ALLOW",
                "args": [not_inet],
            },
            errno_entry,
            {"names": ["read"], "action": "SCMP_ACT_ALLOW"},
        ],
    }
    derived = module["derive"](source)
    assert derived["syscalls"] == [
        {"names": sorted(module["DENIED"]), "action": "SCMP_ACT_ERRNO", "errnoRet": 1},
        {"names": ["connect"], "action": "SCMP_ACT_ALLOW", "args": [not_inet]},
        errno_entry,
        {"names": ["read"], "action": "SCMP_ACT_ALLOW"},
        FAMILY_ALLOWS[0],
        *FAMILY_ALLOWS[2:],
    ]
    # The kept errno and the allow are disjoint (args[0] == 2 against args[0] != 2), so the
    # order decides nothing: both programs refuse socket(AF_INET) with the kept errno.
    assert _evaluate(_compile(derived), 41, 2) == 0x00050000 | 13
    assert _evaluate(_compile(source), 41, 2) == 0x00050000 | 13
    # An unconditional allow beside that errno overlaps it: the derived program (allow last) would
    # refuse socket(AF_INET) and the runtime's (allow first) admits it, so such a profile fails
    # the build.
    overlapping = copy.deepcopy(source)
    del overlapping["syscalls"][0]["args"]
    with pytest.raises(ValueError, match="not provably disjoint"):
        module["derive"](overlapping)
    # runc does not load this runtime; its loadable twin (_loadable_twin) is the reference.
    twin = _loadable_twin(source)
    assert module["derive"](twin) == derived
    with pytest.raises(AssertionError, match="unloadable runtime reference"):
        _runtime_reference(source, frozenset())
    for capabilities in CAPABILITY_SETS:
        _assert_never_widens(source, derived, capabilities)
        _assert_every_abi(twin, derived, capabilities, (1, 10, 16))
    _assert_runc_loads(derived)


# Kept socket refusals and ambiguous keys ----------------------------------

ARCH_MAP = [
    {
        "architecture": "SCMP_ARCH_X86_64",
        "subArchitectures": ["SCMP_ARCH_X86", "SCMP_ARCH_X32"],
    }
]
SOCKET_ALLOW = {"names": ["socket"], "action": "SCMP_ACT_ALLOW"}
NOT_NETLINK_AUDIT_ALLOW = {**SOCKET_ALLOW, "args": [NOT_NETLINK_AUDIT]}


def _condition(index, op, value, value_two=None):
    condition = {"index": index, "value": value, "op": op}
    if value_two is not None:
        condition["valueTwo"] = value_two
    return condition


def _socket_refusal(*args, action="SCMP_ACT_ERRNO", errno_ret=22):
    entry = {"names": ["socket"], "action": action, "args": list(args)}
    if action == "SCMP_ACT_ERRNO":
        entry["errnoRet"] = errno_ret
    return entry


def _archmap_runtime(*entries, default=ENOSYS):
    """A runtime profile with the pinned archMap whose first entry allows read and socketcall."""
    return {
        "defaultAction": "SCMP_ACT_ERRNO",
        "defaultErrnoRet": default,
        "archMap": copy.deepcopy(ARCH_MAP),
        "syscalls": [
            {"names": ["read", "socketcall"], "action": "SCMP_ACT_ALLOW"},
            *entries,
        ],
    }


def test_native_profile_keeps_only_equality_socket_refusals():
    """A kept refusing ``socket`` entry has only SCMP_CMP_EQ conditions, one per argument:
    libseccomp 2.6.0 miscompiles a refusal combining ``args[0] != v`` with another argument on x86
    and x32, which then admit AF_VSOCK.
    """
    derive = runpy.run_path(str(PROFILE_SOURCE))["derive"]
    not_six_no_protocol = _socket_refusal(
        _condition(0, "SCMP_CMP_NE", 6), _condition(2, "SCMP_CMP_EQ", 0)
    )
    # Five counterexamples; the runtime profiles load.
    counterexamples = [
        _archmap_runtime(NOT_NETLINK_AUDIT_ALLOW, not_six_no_protocol),
        _archmap_runtime(
            NOT_NETLINK_AUDIT_ALLOW,
            _socket_refusal(
                _condition(0, "SCMP_CMP_NE", 6), _condition(2, "SCMP_CMP_GT", 5)
            ),
        ),
        _archmap_runtime(SOCKET_ALLOW, not_six_no_protocol),
        _archmap_runtime(
            _socket_refusal(
                _condition(0, "SCMP_CMP_EQ", 9),
                _condition(3, "SCMP_CMP_EQ", (1 << 32) | 16),
            ),
            SOCKET_ALLOW,
            _socket_refusal(
                _condition(2, "SCMP_CMP_MASKED_EQ", 15, 0),
                _condition(0, "SCMP_CMP_NE", 6),
                errno_ret=13,
            ),
        ),
        _archmap_runtime(
            NOT_NETLINK_AUDIT_ALLOW,
            _socket_refusal(
                _condition(0, "SCMP_CMP_NE", 40),
                _condition(2, "SCMP_CMP_LT", 2),
                action="SCMP_ACT_KILL_PROCESS",
            ),
        ),
    ]
    for runtime in counterexamples:
        assert _compile_as_runc(runtime)[0] == []
        with pytest.raises(ValueError, match="cannot keep"):
            derive(runtime)
    # Every other condition shape of a refusing socket entry, under errno and kill.
    refused_conditions = [
        [_condition(0, "SCMP_CMP_NE", 40)],
        [_condition(2, "SCMP_CMP_NE", 9)],
        *(
            [_condition(index, op, 2)]
            for index in (0, 2)
            for op in ("SCMP_CMP_LT", "SCMP_CMP_LE", "SCMP_CMP_GT", "SCMP_CMP_GE")
        ),
        [_condition(0, "SCMP_CMP_MASKED_EQ", 0xFFFFFFFF, 40)],
        [_condition(0, "SCMP_CMP_EQ", 40, 1)],
        [_condition(0, "SCMP_CMP_EQ", 40), _condition(0, "SCMP_CMP_EQ", 17)],
        [_condition(0, "SCMP_CMP_EQ", 16), *[_condition(2, "SCMP_CMP_EQ", 9)] * 2],
        [{"index": 6, "value": 1, "op": "SCMP_CMP_EQ"}],
        [{"index": 0, "value": 40}],
        [{"index": 0, "value": -1, "op": "SCMP_CMP_EQ"}],
        [{"index": 0, "value": 40, "op": "SCMP_CMP_EQ", "comment": ""}],
    ]
    for args in refused_conditions:
        for action in ("SCMP_ACT_ERRNO", "SCMP_ACT_KILL_PROCESS", "SCMP_ACT_KILL"):
            refusal = _socket_refusal(*args, action=action)
            with pytest.raises(ValueError, match="cannot keep"):
                derive(_archmap_runtime(SOCKET_ALLOW, refusal))
    with pytest.raises(ValueError, match="cannot keep"):
        derive(_archmap_runtime({**_socket_refusal(), "args": "args[0] != 40"}))
    # A multi-name refusing entry naming socket is held to the same form.
    multi = {
        "names": ["socket", "bind"],
        "action": "SCMP_ACT_ERRNO",
        "errnoRet": 13,
        "args": [_condition(0, "SCMP_CMP_NE", 40)],
    }
    with pytest.raises(ValueError, match="cannot keep"):
        derive(_archmap_runtime(SOCKET_ALLOW, multi))
    # The kept form: EQ conditions (valueTwo 0 or absent), one per argument, or none, kept as it is
    # beside an allow it is provably disjoint from; beside an overlapping allow it fails the build.
    audit_allow = {**SOCKET_ALLOW, "includes": AUDIT_WRITE}
    for args, allow, extra in (
        (
            [_condition(0, "SCMP_CMP_EQ", 16, 0), _condition(2, "SCMP_CMP_EQ", 9, 0)],
            NOT_NETLINK_AUDIT_ALLOW,
            {},
        ),
        (
            [_condition(0, "SCMP_CMP_EQ", 40)],
            {**SOCKET_ALLOW, "args": [_condition(0, "SCMP_CMP_NE", 40)]},
            {},
        ),
        (
            [_condition(2, "SCMP_CMP_EQ", 9), _condition(3, "SCMP_CMP_EQ", 16)],
            NOT_NETLINK_AUDIT_ALLOW,
            {},
        ),
        (
            [_condition(1, "SCMP_CMP_EQ", 2), _condition(0, "SCMP_CMP_EQ", 2)],
            {**SOCKET_ALLOW, "args": [_condition(1, "SCMP_CMP_NE", 2)]},
            {},
        ),
        ([], audit_allow, {"excludes": AUDIT_WRITE}),
        (None, audit_allow, {"excludes": AUDIT_WRITE}),
    ):
        for action in ("SCMP_ACT_ERRNO", "SCMP_ACT_KILL_PROCESS"):
            refusal = {**_socket_refusal(action=action), "args": args, **extra}
            runtime = _archmap_runtime(allow, refusal)
            derived = derive(runtime)
            assert refusal in derived["syscalls"]
            for capabilities in CAPABILITY_SETS:
                _assert_every_abi(runtime, derived, capabilities, ())
            with pytest.raises(ValueError, match="not provably disjoint"):
                derive(_archmap_runtime(SOCKET_ALLOW, refusal))
    # Why: carried verbatim beside the family allows (the first counterexample), the refusal's
    # false branch compares the families with args[2] on x86 and x32. The rules refuse
    # socket(AF_VSOCK, *, 2) and socket(AF_PACKET, *, 2); the program loads and allows both there.
    carried = derive(_archmap_runtime(NOT_NETLINK_AUDIT_ALLOW))
    carried["syscalls"].insert(2, not_six_no_protocol)
    assert carried["syscalls"][3:] == [
        {**allow, "args": [*allow["args"], NOT_NETLINK_AUDIT]}
        for allow in FAMILY_ALLOWS
    ]
    failures, program = _compile_as_runc(carried)
    assert failures == []
    for family in (40, 17):
        assert not _allows(_verdict(program, AUDIT_ARCH_X86_64, 41, family, 0, 2, 0))
        for label, arch, nr in SOCKET_CALLS[1:]:
            assert _allows(_verdict(program, arch, nr, family, 0, 2, 0)), (
                label,
                family,
            )
    # The extended grid's family-valued protocols see it.
    with pytest.raises(AssertionError, match="'x86', '0x28', '0x0', '0x2'"):
        _assert_every_abi(counterexamples[0], carried, frozenset(), ())


def test_native_profile_refuses_keys_podman_reads_differently():
    """podman decodes the profile with Go's encoding/json (keys matched ignoring case, with simple
    folding), derive() with exact keys: a profile whose keys the two could read differently is
    refused.
    """
    module = runpy.run_path(str(PROFILE_SOURCE))
    derive = module["derive"]
    pinned = _pinned_runtime_profile()
    vsock_refusal = _socket_refusal(
        _condition(0, "SCMP_CMP_NE", 6), _condition(2, "SCMP_CMP_EQ", 0)
    )
    refused = [
        # The top level: Go reads the EPERM default and the default-allow action.
        {**pinned, "defaulterrnoret": 1},
        {**pinned, "DefaultErrnoRet": 1},
        {**pinned, "defaultaction": "SCMP_ACT_ALLOW"},
        {**pinned, "\u017fyscalls": []},
        _with_default(pinned, DefaultErrnoRet=ENOSYS),
        # An entry: Go reads socket, the condition, the capability or the refusal's conditions.
        _archmap_runtime(
            {"names": ["read"], "Names": ["socket"], "action": "SCMP_ACT_ALLOW"}
        ),
        _archmap_runtime({**SOCKET_ALLOW, "Args": [_condition(2, "SCMP_CMP_EQ", 9)]}),
        _archmap_runtime({**SOCKET_ALLOW, "Includes": {"caps": ["CAP_SYS_ADMIN"]}}),
        _archmap_runtime({**SOCKET_ALLOW, "ACTION": "SCMP_ACT_ERRNO"}),
        _archmap_runtime(
            NOT_NETLINK_AUDIT_ALLOW,
            {
                "names": ["socket"],
                "action": "SCMP_ACT_ERRNO",
                "Args": vsock_refusal["args"],
            },
        ),
        # A condition and a capability filter.
        _archmap_runtime(
            {**SOCKET_ALLOW, "args": [{**NOT_NETLINK_AUDIT, "Op": "SCMP_CMP_EQ"}]}
        ),
        _archmap_runtime({**SOCKET_ALLOW, "args": [{**NOT_NETLINK_AUDIT, "VALUE": 6}]}),
        _archmap_runtime({**SOCKET_ALLOW, "excludes": {"caps": [], "Caps": ["CAP_X"]}}),
        _archmap_runtime({**SOCKET_ALLOW, "excludes": {"cap\u017f": ["CAP_X"]}}),
        # moby's single-name field: a decoder that reads it refuses socket here, while derive()
        # would drop the entry.
        _archmap_runtime(
            NOT_NETLINK_AUDIT_ALLOW,
            {"name": "socket", "names": [], "action": "SCMP_ACT_ERRNO", "errnoRet": 13},
        ),
        _archmap_runtime(
            {"Name": "socket", "names": ["read"], "action": "SCMP_ACT_ALLOW"}
        ),
    ]
    for runtime in refused:
        with pytest.raises(ValueError, match=r"ignoring case|through 'name'"):
            derive(runtime)
    # The CLI parses with the same rule, so a repeated key never collapses to its last value:
    # Go would keep CAP_SYS_ADMIN from the first includes, json.loads only the second, empty one.
    repeated = (
        '{"defaultAction": "SCMP_ACT_ERRNO", "defaultErrnoRet": 38, "syscalls": ['
        '{"names": ["socket"], "action": "SCMP_ACT_ALLOW",'
        ' "includes": {"caps": ["CAP_SYS_ADMIN"]}, "includes": {}}]}'
    )
    assert _socket_entries(derive(json.loads(repeated))) == FAMILY_ALLOWS
    with pytest.raises(ValueError, match="ignoring case"):
        json.loads(repeated, object_pairs_hook=module["_distinct_keys"])
    fixture = (RUNTIME_FIXTURE / "seccomp.json").read_text()
    parsed = json.loads(fixture, object_pairs_hook=module["_distinct_keys"])
    assert parsed == json.loads(fixture)


def test_native_profile_cli_writes_nothing_for_a_refused_profile(tmp_path):
    """The build task's CLI: a refused runtime profile exits non-zero and writes no profile."""
    source = tmp_path / "seccomp.json"
    destination = tmp_path / "workload-seccomp.json"
    fixture = (RUNTIME_FIXTURE / "seccomp.json").read_text()
    for text in (
        fixture.rstrip().removesuffix("}") + ', "defaultErrnoRet": 38}',
        fixture.rstrip().removesuffix("}") + ', "defaulterrnoret": 1}',
    ):
        source.write_text(text)
        result = subprocess.run(
            [sys.executable, str(PROFILE_SOURCE), str(source), str(destination)],
            capture_output=True,
            text=True,
        )
        assert result.returncode != 0 and "ignoring case" in result.stderr
        assert not destination.exists()
    source.write_text(fixture)
    result = subprocess.run(
        [sys.executable, str(PROFILE_SOURCE), str(source), str(destination)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert (
        hashlib.sha256(destination.read_bytes()).hexdigest() == DERIVED_PROFILE_SHA256
    )


# --- Provable disjointness, one compared argument, a strict compiled oracle -----

# A runtime profile whose ``socket`` kill entry overlaps an allow on the 32-bit ABIs.
OVERLAPPING_RUNTIME = _archmap_runtime(
    _socket_refusal(
        _condition(0, "SCMP_CMP_EQ", (1 << 32) | 9), action="SCMP_ACT_KILL_PROCESS"
    ),
    {
        **SOCKET_ALLOW,
        "args": [
            _condition(0, "SCMP_CMP_NE", 17),
            _condition(2, "SCMP_CMP_NE", (1 << 32) | 9),
            _condition(3, "SCMP_CMP_NE", 40),
        ],
    },
    {**SOCKET_ALLOW, "args": [_condition(0, "SCMP_CMP_NE", 6)]},
    default=22,
)
SOCKET_LOG = {"names": ["socket"], "action": "SCMP_ACT_LOG"}


def _family_allows_with(carried):
    """Each family allow with ``carried`` appended: what derive() would write, without the
    one-argument limit, for a source allow whose conditions name no family."""
    return [{**allow, "args": [*allow["args"], *carried]} for allow in FAMILY_ALLOWS]


def _derived_without_disjointness(module, runtime, allows):
    """What derive() would write for ``runtime`` without the disjointness and one-argument rules:
    DENIED, the kept entries, the allows."""
    kept = [
        entry
        for entry in runtime["syscalls"]
        if entry["action"] not in {"SCMP_ACT_ALLOW", "SCMP_ACT_LOG"}
        or "socket" not in entry["names"]
    ]
    head = {
        "names": sorted(module["DENIED"]),
        "action": "SCMP_ACT_ERRNO",
        "errnoRet": 1,
    }
    entries = [
        {**entry, "names": [n for n in entry["names"] if n not in module["DENIED"]]}
        for entry in kept
    ]
    return {**runtime, "syscalls": [head, *(e for e in entries if e["names"]), *allows]}


def test_native_profile_refuses_a_refusal_not_provably_disjoint_from_an_allow():
    """A kept refusing ``socket`` entry must be provably disjoint from every allowing one: (a) by a
    capability one excludes and the other includes, or (b) by an argument's SCMP_CMP_EQ value v
    against the allow's SCMP_CMP_NE value v.
    """
    module = runpy.run_path(str(PROFILE_SOURCE))
    derive = module["derive"]
    # ``OVERLAPPING_RUNTIME`` is refused.
    with pytest.raises(ValueError, match="not provably disjoint"):
        derive(copy.deepcopy(OVERLAPPING_RUNTIME))
    # Why: the output without the rule loads, and on x86 and x32 allows socket(1, 0, 9, 0), which
    # the runtime's program kills. The kill entry (args[0] == 9 on the 32-bit ABIs) overlaps the allow
    # args[0] != 6; the strict oracle sees it.
    wide = OVERLAPPING_RUNTIME["syscalls"][2]
    old = _derived_without_disjointness(
        module,
        OVERLAPPING_RUNTIME,
        [*_family_allows_with(wide["args"][1:]), *FAMILY_ALLOWS],
    )
    failures, old_program = _compile_as_runc(old)
    assert failures == []
    runtime_program = _runtime_reference(OVERLAPPING_RUNTIME, frozenset())
    for label, arch, nr in SOCKET_CALLS[1:]:
        call = _abi_call(label, 1, 0, 9, 0)
        assert _verdict(runtime_program, arch, nr, *call) == 0x80000000, label
        assert _allows(_verdict(old_program, arch, nr, *call)), label
    with pytest.raises(AssertionError, match="wider than the runtime's program"):
        _assert_abis(old_program, runtime_program)
    # The rule-level evidence is a check of its own: it sees derived rules wider than the
    # runtime's and derived rules where a refusal and an allow overlap.
    unconditional = derive(_archmap_runtime(SOCKET_ALLOW))
    with pytest.raises(AssertionError):
        _assert_rules_subset(_archmap_runtime(NOT_NETLINK_AUDIT_ALLOW), unconditional)
    overlap = _socket_refusal(_condition(0, "SCMP_CMP_EQ", 2))
    with pytest.raises(AssertionError, match="ambiguous derived rules"):
        _assert_rules_subset(
            _archmap_runtime(SOCKET_ALLOW),
            {**unconditional, "syscalls": [*unconditional["syscalls"], overlap]},
        )
    # The pinned errno entry 31 is disjoint from the allows 32 and 34 (b, args[2]), 33 (b,
    # args[0]) and 35 (a, CAP_AUDIT_WRITE).
    pinned = _pinned_runtime_profile()["syscalls"]
    assert all(
        module["_provably_disjoint"](pinned[31], pinned[i]) for i in range(32, 36)
    )
    # The boundary of (a) and (b), under errno and kill.
    netlink_audit = [_condition(0, "SCMP_CMP_EQ", 16), _condition(2, "SCMP_CMP_EQ", 9)]
    disjoint = [
        (NOT_NETLINK_AUDIT_ALLOW, {}),
        ({**SOCKET_ALLOW, "args": [_condition(0, "SCMP_CMP_NE", 16)]}, {}),
        ({**SOCKET_LOG, "includes": AUDIT_WRITE}, {"excludes": AUDIT_WRITE}),
        ({**SOCKET_ALLOW, "excludes": AUDIT_WRITE}, {"includes": AUDIT_WRITE}),
    ]
    overlapping = [
        (SOCKET_ALLOW, {}),
        # v on another argument; another value; the same low 32 bits but another value (x86_64's
        # socket(16, *, 9) matches both); two refusing or two allowing capability conditions.
        ({**SOCKET_ALLOW, "args": [_condition(1, "SCMP_CMP_NE", 9)]}, {}),
        ({**SOCKET_ALLOW, "args": [_condition(2, "SCMP_CMP_NE", 6)]}, {}),
        ({**SOCKET_ALLOW, "args": [_condition(0, "SCMP_CMP_NE", (1 << 32) | 16)]}, {}),
        ({**SOCKET_ALLOW, "excludes": AUDIT_WRITE}, {"excludes": AUDIT_WRITE}),
        ({**SOCKET_ALLOW, "includes": AUDIT_WRITE}, {"includes": AUDIT_WRITE}),
        (
            {**SOCKET_ALLOW, "includes": {"caps": ["CAP_NET_ADMIN"]}},
            {"excludes": AUDIT_WRITE},
        ),
    ]
    for action in ("SCMP_ACT_ERRNO", "SCMP_ACT_KILL_PROCESS"):
        for allow, extra in disjoint:
            refusal = {**_socket_refusal(*netlink_audit, action=action), **extra}
            for runtime in (
                _archmap_runtime(allow, refusal),
                _archmap_runtime(refusal, allow),
            ):
                derived = derive(runtime)
                assert refusal in derived["syscalls"]
                for capabilities in CAPABILITY_SETS:
                    _assert_every_abi(runtime, derived, capabilities, ())
        for allow, extra in overlapping:
            refusal = {**_socket_refusal(*netlink_audit, action=action), **extra}
            for runtime in (
                _archmap_runtime(allow, refusal),
                _archmap_runtime(refusal, allow),
                # Disjoint from one allow is not enough.
                _archmap_runtime(NOT_NETLINK_AUDIT_ALLOW, refusal, allow),
            ):
                with pytest.raises(ValueError, match="not provably disjoint"):
                    derive(runtime)
    # A multi-name refusing entry naming socket is held to the same rule.
    multi = {
        **_socket_refusal(*netlink_audit, errno_ret=13),
        "names": ["socket", "bind"],
    }
    with pytest.raises(ValueError, match="not provably disjoint"):
        derive(_archmap_runtime(SOCKET_ALLOW, multi))
    assert multi in derive(_archmap_runtime(NOT_NETLINK_AUDIT_ALLOW, multi))["syscalls"]


def test_native_profile_narrows_only_allows_comparing_one_argument():
    """Compiled evidence: a narrowable allow compares one argument at most, because libseccomp
    2.6.0 compiles SCMP_CMP_NE rules on two arguments into programs that disagree with their rules.
    """
    module = runpy.run_path(str(PROFILE_SOURCE))
    derive = module["derive"]
    ne = "SCMP_CMP_NE"
    # (i) A derived program wider than its rules and the runtime's program.
    wide = _archmap_runtime(
        {
            **SOCKET_ALLOW,
            "args": [
                _condition(0, ne, LOW_32_BITS),
                _condition(2, ne, 1),
                _condition(1, ne, 16),
            ],
        },
        {**SOCKET_ALLOW, "args": [_condition(3, ne, 40), _condition(1, ne, 2)]},
    )
    first, second = wide["syscalls"][1:]
    old = _derived_without_disjointness(
        module,
        wide,
        [*_family_allows_with(first["args"][1:]), *_family_allows_with(second["args"])],
    )
    # (ii) A runtime program narrower than its rules on the 32-bit ABIs.
    narrow = _archmap_runtime(
        {**SOCKET_LOG, "args": [_condition(0, ne, 6), _condition(3, ne, 0)]},
        {**SOCKET_LOG, "args": [_condition(3, ne, LOW_32_BITS), _condition(0, ne, 0)]},
    )
    first, second = narrow["syscalls"][1:]
    old_narrow = _derived_without_disjointness(
        module,
        narrow,
        [
            *_family_allows_with(first["args"][1:]),
            *_family_allows_with(second["args"][:1]),
        ],
    )
    for runtime, derived, point, abis in (
        (wide, old, (1, 2, 1, 0), SOCKET_CALLS),
        (narrow, old_narrow, (16, 0, 0, 0), SOCKET_CALLS[1:]),
    ):
        with pytest.raises(ValueError, match=r"cannot narrow \(conditions on args"):
            derive(runtime)
        failures, program = _compile_as_runc(derived)
        assert failures == []
        reference = _runtime_reference(runtime, frozenset())
        for label, arch, nr in abis:
            call = _abi_call(label, *point)
            assert _allows(_verdict(program, arch, nr, *call)), (label, point)
            assert not _allows(_verdict(reference, arch, nr, *call)), (label, point)
        with pytest.raises(AssertionError, match="wider than the runtime's program"):
            _assert_abis(program, reference)
    # Which programs disagree with their own rules there.
    for label, arch, nr in SOCKET_CALLS:
        call = _abi_call(label, 1, 2, 1, 0)
        assert _rules_allow(old, label, call) is False
    for label, arch, nr in SOCKET_CALLS[1:]:
        call = _abi_call(label, 16, 0, 0, 0)
        assert _rules_allow(narrow, label, call) is True
    # Accepted: one condition on any argument, or args[0] conditions only.
    for args, families in (
        ([], SOCKET_FAMILIES),
        ([_condition(3, ne, 40)], SOCKET_FAMILIES),
        ([_condition(0, ne, 16)], (1, 2, 10)),
        ([_condition(0, ne, 16), _condition(0, ne, (1 << 32) | 2)], (1, 10)),
    ):
        runtime = _archmap_runtime({**SOCKET_LOG, "args": args})
        derived = derive(runtime)
        for capabilities in CAPABILITY_SETS:
            _assert_every_abi(runtime, derived, capabilities, families)


# The property test: a fixed seed and a bounded number of draws (about 20 s).
PROPERTY_SEED = "workload seccomp property test"
PROPERTY_PROFILES = 150
PROPERTY_VALUES = (
    0,
    1,
    2,
    6,
    9,
    10,
    16,
    17,
    40,
    (1 << 32) | 40,
    (1 << 32) | 9,
    LOW_32_BITS,
)
PROPERTY_CAPABILITIES = ("CAP_AUDIT_WRITE", "CAP_IPC_LOCK", "CAP_NET_ADMIN")
PROPERTY_CAPABILITY_SETS = (
    *CAPABILITY_SETS,
    frozenset({"CAP_AUDIT_WRITE", "CAP_NET_ADMIN"}),
)
# (draws refused as not provably disjoint, derived/runtime pairs compared on all three ABIs)
PROPERTY_COUNTS = (93, 228)
# How often a drawn refusal leaves one allow unseparated, so that non-disjoint draws occur too.
PROPERTY_OVERLAP = 0.15


def _random_capability_condition(rng, entry):
    if rng.random() < 0.35:
        key = rng.choice(("includes", "excludes"))
        entry[key] = {"caps": [rng.choice(PROPERTY_CAPABILITIES)]}
    return entry


def _random_allow(rng, actions):
    """An accepted allow: no condition, one NE condition on any argument, or NE conditions on
    args[0] only; caps-only includes/excludes. Each rule runc adds keeps one action (keyed by its
    index and low 32 bits, as the 32-bit ABIs compare): two rules with the same conditions under
    ALLOW and LOG collide (``-EEXIST``), and runc then refuses the runtime itself. None when the
    draw's rules already disagree."""
    entry = {"names": ["socket"]}
    shape = rng.random()
    if shape < 0.2:
        conditions = []
    elif shape < 0.4:
        conditions = [
            (0, rng.choice(PROPERTY_VALUES)) for _ in range(rng.choice((2, 3)))
        ]
    else:
        conditions = [(rng.choice((0, 0, 1, 2, 2, 3)), rng.choice(PROPERTY_VALUES))]
    if conditions:
        entry["args"] = [_condition(i, "SCMP_CMP_NE", v) for i, v in conditions]
    keys = [(i, v & LOW_32_BITS) for i, v in conditions] or [()]
    known = {actions[key] for key in keys if key in actions}
    if len(known) > 1:
        return None
    entry["action"] = (
        known.pop() if known else rng.choice(("SCMP_ACT_ALLOW", "SCMP_ACT_LOG"))
    )
    actions.update(dict.fromkeys(keys, entry["action"]))
    return _random_capability_condition(rng, entry)


def _capabilities(entry, key):
    return set((entry.get(key) or {}).get("caps") or [])


def _random_refusal(rng, allows, action):
    """A kept refusal: EQ conditions, at most one per argument, separated from each allow by its NE
    value on that argument (b) or by a capability the other side's includes holds (a), except
    that with probability PROPERTY_OVERLAP an allow is left unseparated. One refusing action per
    draw, so its refusals never collide with one another."""
    conditions, caps = {}, {}
    for allow in allows:
        options = [
            ("arg", c["index"], c["value"])
            for c in allow.get("args") or []
            if conditions.get(c["index"], c["value"]) == c["value"]
        ]
        options += [("excludes", cap) for cap in _capabilities(allow, "includes")]
        options += [("includes", cap) for cap in _capabilities(allow, "excludes")]
        if not options or rng.random() < PROPERTY_OVERLAP:
            continue
        kind, *choice = rng.choice(options)
        if kind == "arg":
            conditions[choice[0]] = choice[1]
        else:
            caps.setdefault(kind, set()).add(choice[0])
    for index in (0, 1, 2, 3):
        if index not in conditions and rng.random() < 0.2:
            conditions[index] = rng.choice(PROPERTY_VALUES)
    args = [_condition(i, "SCMP_CMP_EQ", v) for i, v in conditions.items()]
    rng.shuffle(args)
    name, errno_ret = action
    refusal = _socket_refusal(*args, action=name, errno_ret=errno_ret)
    refusal.update({key: {"caps": sorted(value)} for key, value in caps.items()})
    return refusal


def _random_accepted_profile(rng):
    actions = {}
    allows = [_random_allow(rng, actions) for _ in range(rng.choice((1, 2, 3, 4)))]
    allows = [allow for allow in allows if allow is not None]
    action = rng.choice(
        (("SCMP_ACT_ERRNO", 13), ("SCMP_ACT_ERRNO", 22), ("SCMP_ACT_KILL_PROCESS", 0))
    )
    refusals = [
        _random_refusal(rng, allows, action) for _ in range(rng.choice((0, 1, 1, 2, 3)))
    ]
    entries = [*allows, *refusals]
    rng.shuffle(entries)
    return _archmap_runtime(*entries, default=rng.choice((ENOSYS, 13, 22)))


def _disjoint(refusal, allow):
    """The test's own reading of the two provable-disjointness conditions."""
    for one, other in ((refusal, allow), (allow, refusal)):
        if _capabilities(one, "excludes") & _capabilities(other, "includes"):
            return True
    equal = {(c["index"], c["value"]) for c in refusal.get("args") or []}
    return any((c["index"], c["value"]) in equal for c in allow.get("args") or [])


def test_native_profile_never_widens_random_accepted_profiles():
    """A seeded, bounded property test over the shapes derive() accepts: a draw whose refusal is
    not provably disjoint from an allow is refused, and every other draw passes ``_assert_every_abi``.
    """
    derive = runpy.run_path(str(PROFILE_SOURCE))["derive"]
    rng = random.Random(PROPERTY_SEED)
    refused, pairs = 0, 0
    for number in range(PROPERTY_PROFILES):
        runtime = _random_accepted_profile(rng)
        original = copy.deepcopy(runtime)
        socket = [entry for entry in runtime["syscalls"] if "socket" in entry["names"]]
        allows = [
            e for e in socket if e["action"] in ("SCMP_ACT_ALLOW", "SCMP_ACT_LOG")
        ]
        refusals = [e for e in socket if e not in allows]
        if not all(_disjoint(r, a) for r in refusals for a in allows):
            with pytest.raises(ValueError, match="not provably disjoint"):
                derive(runtime)
            refused += 1
            continue
        derived = derive(runtime)
        assert runtime == original
        for capabilities in PROPERTY_CAPABILITY_SETS:
            pairs += 1
            _assert_every_abi(runtime, derived, capabilities, ())
    assert (refused, pairs) == PROPERTY_COUNTS


# --- Nested namespaces, the new mount API, project quota and the container-root variant, on both
# profiles and every capability set (the root set included) ---

EPERM_VERDICT = 0x00050000 | 1
ENOSYS_VERDICT = 0x00050000 | ENOSYS
# The container-root placement's nine capabilities
# (src/chutes-agent/chutes_agent/workload_identity.py).
ROOT_CAPABILITY_SET = frozenset(
    f"CAP_{name}"
    for name in (
        "CHOWN",
        "DAC_OVERRIDE",
        "FOWNER",
        "FSETID",
        "SETUID",
        "SETGID",
        "KILL",
        "SYS_CHROOT",
        "NET_BIND_SERVICE",
    )
)
ALL_CAPABILITY_SETS = (*CAPABILITY_SETS, ROOT_CAPABILITY_SET)
CLONE3_ENOSYS = {"names": ["clone3"], "action": "SCMP_ACT_ERRNO", "errnoRet": ENOSYS}
CLONE_ALLOW = {
    "names": ["clone"],
    "action": "SCMP_ACT_ALLOW",
    "args": [
        {"index": 0, "value": 0x7E020000, "valueTwo": 0, "op": "SCMP_CMP_MASKED_EQ"}
    ],
}
FS_IOC_FSSETXATTR, FS_IOC_SETFLAGS, FS_IOC32_SETFLAGS = (
    0x401C5820,
    0x40086602,
    0x40046602,
)
QUOTA_IOCTLS = (FS_IOC_FSSETXATTR, FS_IOC_SETFLAGS, FS_IOC32_SETFLAGS)
QUOTA_IOCTL_REFUSALS = [
    {
        "names": ["ioctl"],
        "action": "SCMP_ACT_ERRNO",
        "errnoRet": 1,
        "args": [
            {
                "index": 1,
                "value": 0xFFFFFFFF,
                "valueTwo": request,
                "op": "SCMP_CMP_MASKED_EQ",
            }
        ],
    }
    for request in QUOTA_IOCTLS
]
# Requests every workload keeps: TCGETS, TIOCGWINSZ, FIONREAD, FIONBIO, FS_IOC_GETFLAGS (64 and 32
# bit), FS_IOC_FSGETXATTR, FICLONE, and the extremes.
KEPT_IOCTLS = (
    0x5401,
    0x5413,
    0x541B,
    0x5421,
    0x80086601,
    0x80046601,
    0x801C581F,
    0x40049409,
    0,
    0xFFFFFFFF,
)
CLONE_NAMESPACE_FLAGS = {
    "CLONE_NEWNS": 0x00020000,
    "CLONE_NEWCGROUP": 0x02000000,
    "CLONE_NEWUTS": 0x04000000,
    "CLONE_NEWIPC": 0x08000000,
    "CLONE_NEWUSER": 0x10000000,
    "CLONE_NEWPID": 0x20000000,
    "CLONE_NEWNET": 0x40000000,
}
SIGCHLD = 17
# glibc's fork, vfork and pthread_create (after clone3's ENOSYS) flags.
CLONE_FORK = 0x01200000 | SIGCHLD
CLONE_VFORK = 0x00004100 | SIGCHLD
CLONE_THREAD_FLAGS = 0x003D0F00
NAMESPACE_CALLS = (
    "unshare",
    "setns",
    "fsopen",
    "fsconfig",
    "fsmount",
    "fspick",
    "open_tree",
    "move_mount",
    "mount_setattr",
)
X86_ABIS = (
    ("x86_64", AUDIT_ARCH_X86_64),
    ("x86", AUDIT_ARCH_I386),
    ("x32", AUDIT_ARCH_X86_64),
)


def _ioctl_allows(module):
    return [
        {"names": ["ioctl"], "action": "SCMP_ACT_ALLOW", "args": [condition]}
        for condition in module["_ioctl_allow_conditions"]()
    ]


@functools.lru_cache(maxsize=None)
def _number(label, name):
    """``name``'s number on ``label`` as libseccomp resolves it (x32 carries its 0x40000000 bit)."""
    library, _ = _libseccomp()
    token = library.seccomp_arch_resolve_name(label.encode())
    assert token, label
    number = library.seccomp_syscall_resolve_name_arch(token, name.encode())
    assert number >= 0, (label, name)
    return number


def _width(label):
    return LOW_32_BITS if label == "x86" else (1 << 64) - 1


def _programs(profile, capabilities):
    failures, program = _compile_as_runc(_podman_filter(profile, capabilities))
    assert failures == [], (sorted(capabilities), failures)
    return program


def _pinned_derivations():
    module = runpy.run_path(str(PROFILE_SOURCE))
    runtime = _pinned_runtime_profile()
    return (
        module,
        runtime,
        {
            "default": module["derive"](runtime),
            "root": module["derive"](runtime, root=True),
            "traceme": module["derive"](runtime, traceme=True),
        },
    )


def test_both_profiles_refuse_nested_namespaces_and_the_new_mount_api():
    """Both derived profiles refuse ``unshare``, ``setns``, namespace ``clone`` flags, ``clone3``
    (ENOSYS, so glibc falls back to ``clone``) and the new mount API on every ABI and capability
    set; fork, vfork and thread ``clone`` stay allowed."""
    _module, runtime, derived = _pinned_derivations()
    for variant, profile in derived.items():
        for capabilities in ALL_CAPABILITY_SETS:
            program = _programs(profile, capabilities)
            reference = _programs(runtime, capabilities)
            for label, arch in X86_ABIS:
                where = (variant, sorted(capabilities), label)
                width = _width(label)
                for name in NAMESPACE_CALLS:
                    number = _number(label, name)
                    for flags in (0, CLONE_NAMESPACE_FLAGS["CLONE_NEWUSER"], 0x200):
                        assert _allows(_evaluate(reference, number, flags, arch=arch))
                        verdict = _evaluate(program, number, flags, arch=arch)
                        assert verdict == EPERM_VERDICT, (*where, name, hex(verdict))
                clone = _number(label, "clone")
                highs = (0,) if label == "x86" else (0, 1 << 32, 0xFFFFFFFF << 32)
                for flag_name, flag in CLONE_NAMESPACE_FLAGS.items():
                    for extra in (0, SIGCHLD, CLONE_THREAD_FLAGS, CLONE_FORK):
                        for high in highs:
                            flags = (flag | extra | high) & width
                            assert _allows(
                                _evaluate(reference, clone, flags, arch=arch)
                            )
                            verdict = _evaluate(program, clone, flags, arch=arch)
                            assert verdict == ENOSYS_VERDICT, (
                                *where,
                                flag_name,
                                hex(flags),
                            )
                for flags in (SIGCHLD, CLONE_FORK, CLONE_VFORK, CLONE_THREAD_FLAGS, 0):
                    for high in highs:
                        value = (flags | high) & width
                        verdict = _evaluate(program, clone, value, arch=arch)
                        assert _allows(verdict), (*where, hex(value), hex(verdict))
                clone3 = _number(label, "clone3")
                assert _allows(_evaluate(reference, clone3, 0, arch=arch))
                assert _evaluate(program, clone3, 0, arch=arch) == ENOSYS_VERDICT, where
                mount = _number(label, "mount")
                assert _evaluate(program, mount, 0, arch=arch) == EPERM_VERDICT, where


def test_both_profiles_refuse_the_project_quota_ioctls():
    """Both derived profiles refuse FS_IOC_FSSETXATTR (``chattr -p``) and FS_IOC_SETFLAGS /
    FS_IOC32_SETFLAGS (``chattr -P``) with EPERM on every ABI and capability set, whatever the
    request's high 32 bits, and allow every other request."""
    _module, runtime, derived = _pinned_derivations()
    rng = random.Random("seccomp ioctl sample")
    for variant, profile in derived.items():
        for capabilities in ALL_CAPABILITY_SETS:
            program = _programs(profile, capabilities)
            reference = _programs(runtime, capabilities)
            for label, arch in X86_ABIS:
                where = (variant, sorted(capabilities), label)
                width = _width(label)
                ioctl = _number(label, "ioctl")
                highs = (0,) if label == "x86" else (0, 1 << 32, 0xFFFFFFFF << 32)
                for request in QUOTA_IOCTLS:
                    for high in highs:
                        value = request | high
                        assert _allows(
                            _evaluate(reference, ioctl, 3, arch=arch, args1=value)
                        )
                        verdict = _evaluate(program, ioctl, 3, arch=arch, args1=value)
                        assert verdict == EPERM_VERDICT, (
                            *where,
                            hex(value),
                            hex(verdict),
                        )
                neighbours = [
                    (request ^ (1 << bit)) & width
                    for request in QUOTA_IOCTLS
                    for bit in range(64 if label != "x86" else 32)
                ]
                for value in (*KEPT_IOCTLS, *neighbours):
                    allowed = value & LOW_32_BITS not in QUOTA_IOCTLS
                    verdict = _evaluate(program, ioctl, 3, arch=arch, args1=value)
                    assert _allows(verdict) is allowed, (
                        *where,
                        hex(value),
                        hex(verdict),
                    )
                if capabilities:
                    continue
                for _ in range(300):
                    value = rng.getrandbits(64) & width
                    allowed = value & LOW_32_BITS not in QUOTA_IOCTLS
                    verdict = _evaluate(program, ioctl, 3, arch=arch, args1=value)
                    assert _allows(verdict) is allowed, (
                        *where,
                        hex(value),
                        hex(verdict),
                    )


def test_the_ioctl_cover_partitions_every_other_request():
    """The derived ``ioctl`` allows partition every low-32-bit request but the three refused ones
    (proven by counting), because beside the runtime's unconditional allow libseccomp 2.6.0
    compiles the refusals into a program that allows them."""
    module = runpy.run_path(str(PROFILE_SOURCE))
    cubes = module["_complement_cubes"](QUOTA_IOCTLS)
    assert cubes == module["_complement_cubes"](tuple(reversed(QUOTA_IOCTLS)))
    assert len(cubes) == 40
    module["_check_cover"](cubes, QUOTA_IOCTLS)
    for request in QUOTA_IOCTLS:
        assert not any(request & mask == value for mask, value in cubes)
    sizes = sum(1 << (32 - bin(mask).count("1")) for mask, _ in cubes)
    assert sizes == (1 << 32) - len(QUOTA_IOCTLS)
    for mask, value in cubes:
        assert mask <= LOW_32_BITS and value & ~mask == 0
    # Each broken cover fails the build: a missing cube, an overlap, a refused request inside.
    for broken in (
        cubes[1:],
        [*cubes, cubes[0]],
        [*cubes[:-1], (0, 0)],
        [*cubes, (LOW_32_BITS, FS_IOC_SETFLAGS)],
    ):
        with pytest.raises(ValueError, match="ioctl cover"):
            module["_check_cover"](broken, QUOTA_IOCTLS)
    assert module["ioctl_refusals"]() == QUOTA_IOCTL_REFUSALS
    # Why: the refusals beside the unconditional allow, in either order, load and allow the request.
    runtime = _pinned_runtime_profile()
    for syscalls in (
        [*QUOTA_IOCTL_REFUSALS, *runtime["syscalls"]],
        [*runtime["syscalls"], *QUOTA_IOCTL_REFUSALS],
    ):
        program = _programs({**runtime, "syscalls": syscalls}, frozenset())
        for request in QUOTA_IOCTLS:
            assert _allows(_evaluate(program, 16, 3, args1=request))


def test_the_root_profile_leaves_chroot_to_the_capability_rule():
    """The container-root variant differs from the default profile only in ``chroot``: it leaves
    ``DENIED`` and the runtime's own two ``chroot`` entries stay, so the root placement (which holds
    ``CAP_SYS_CHROOT``) may chroot and a workload without it may not; the default profile refuses
    ``chroot`` under every capability set. Every other DENIED refusal stays in both."""
    module, runtime, derived = _pinned_derivations()
    default, root = derived["default"], derived["root"]
    assert default["syscalls"][0]["names"] == sorted(module["DENIED"])
    assert root["syscalls"][0]["names"] == sorted(module["DENIED"] - {"chroot"})
    assert module["ROOT_PERMITTED"] == {"chroot"}
    chroot_entries = [
        entry for entry in runtime["syscalls"] if "chroot" in entry["names"]
    ]
    assert len(chroot_entries) == 2
    assert [e for e in root["syscalls"] if "chroot" in e["names"][:1]] == chroot_entries
    assert [e for e in root["syscalls"][1:] if e not in chroot_entries] == default[
        "syscalls"
    ][1:]
    assert {k: v for k, v in root.items() if k != "syscalls"} == {
        k: v for k, v in default.items() if k != "syscalls"
    }
    for capabilities in ALL_CAPABILITY_SETS:
        default_program = _programs(default, capabilities)
        root_program = _programs(root, capabilities)
        for label, arch in X86_ABIS:
            chroot = _number(label, "chroot")
            assert _evaluate(default_program, chroot, 0, arch=arch) == EPERM_VERDICT
            verdict = _evaluate(root_program, chroot, 0, arch=arch)
            if "CAP_SYS_CHROOT" in capabilities:
                assert _allows(verdict), (sorted(capabilities), label)
            else:
                assert verdict == EPERM_VERDICT, (sorted(capabilities), label)
            for name in ("mount", "ptrace", "keyctl", "bpf", "unshare", "fsopen"):
                number = _number(label, name)
                assert _evaluate(root_program, number, 0, arch=arch) == EPERM_VERDICT
    for profile in derived.values():
        _assert_runc_loads(profile, ALL_CAPABILITY_SETS)


def test_the_traceme_profile_allows_one_ptrace_request():
    """The PTRACE_TRACEME variant differs from the default profile only in ``ptrace`` and in two
    ``clone`` flags (the next test): request 0 is allowed on every ABI and under every capability
    set, and every other request, the ones that attach to, read or resume a process among them, is
    refused with EPERM. On x86_64, whose kernel
    reads the request as 64 bits, so is one whose low 32 bits are 0 (the 32-bit ABIs' kernel reads
    those bits only). Its libseccomp program agrees with the default profile's on every other
    call."""
    module, _runtime, derived = _pinned_derivations()
    default, traceme = derived["default"], derived["traceme"]
    assert traceme["syscalls"][0]["names"] == sorted(module["DENIED"] - {"ptrace"})
    clone = {**CLONE_ALLOW, "args": [{**CLONE_ALLOW["args"][0], "value": 0x7E02A000}]}
    assert CLONE_ALLOW in default["syscalls"]
    assert traceme["syscalls"][1:-2] == [
        clone if entry == CLONE_ALLOW else entry for entry in default["syscalls"][1:]
    ]
    assert traceme["syscalls"][-2:] == module["traceme_entries"]()
    assert {k: v for k, v in traceme.items() if k != "syscalls"} == {
        k: v for k, v in default.items() if k != "syscalls"
    }
    names = sorted(
        {name for entry in _runtime["syscalls"] for name in entry["names"]}
        | module["DENIED"]
    )
    library, _ = _libseccomp()
    for capabilities in ALL_CAPABILITY_SETS:
        default_program = _programs(default, capabilities)
        traceme_program = _programs(traceme, capabilities)
        for label, arch in X86_ABIS:
            where = (sorted(capabilities), label)
            ptrace = _number(label, "ptrace")
            assert _allows(_evaluate(traceme_program, ptrace, 0, arch=arch)), where
            requests = [*range(1, 34), *range(0x4200, 0x4220), 0xFFFFFFFF]
            if label == "x86_64":
                requests += [1 << 32, 0xFFFFFFFF << 32, 1 << 63]
            for request in requests:
                verdict = _evaluate(traceme_program, ptrace, request, arch=arch)
                assert verdict == EPERM_VERDICT, (*where, hex(request), hex(verdict))
                assert (
                    _evaluate(default_program, ptrace, request, arch=arch)
                    == EPERM_VERDICT
                )
            token = library.seccomp_arch_resolve_name(label.encode())
            for name in names:
                number = library.seccomp_syscall_resolve_name_arch(token, name.encode())
                if number < 0 or name == "ptrace":
                    continue
                for argument in (0, 1, 16, 0x5413):
                    assert _evaluate(
                        traceme_program, number, argument, arch=arch
                    ) == _evaluate(default_program, number, argument, arch=arch), (
                        *where,
                        name,
                    )
    _assert_runc_loads(traceme, ALL_CAPABILITY_SETS)


def test_the_traceme_profile_refuses_clone_parent_and_clone_ptrace():
    """A process of the PTRACE_TRACEME variant stays the child of the one that made it: ``clone`` with
    ``CLONE_PARENT`` or ``CLONE_PTRACE`` is refused on every ABI and under every capability set,
    alone or beside the flags of a fork or a thread, and ``clone3``, whose flags seccomp cannot read,
    is refused as in every profile. The other two profiles leave both flags alone."""
    _module, _runtime, derived = _pinned_derivations()
    for capabilities in ALL_CAPABILITY_SETS:
        programs = {name: _programs(derived[name], capabilities) for name in derived}
        for label, arch in X86_ABIS:
            clone, clone3 = _number(label, "clone"), _number(label, "clone3")
            highs = (0,) if label == "x86" else (0, 1 << 32, 0xFFFFFFFF << 32)
            for flag in (0x2000, 0x8000, 0xA000):
                for extra in (0, SIGCHLD, CLONE_FORK, CLONE_VFORK, CLONE_THREAD_FLAGS):
                    for high in highs:
                        flags = (flag | extra | high) & _width(label)
                        for name, program in programs.items():
                            verdict = _evaluate(program, clone, flags, arch=arch)
                            where = (name, label, hex(flags), hex(verdict))
                            if name == "traceme":
                                assert verdict == ENOSYS_VERDICT, where
                            else:
                                assert _allows(verdict), where
            verdict = _evaluate(programs["traceme"], clone3, 0, arch=arch)
            assert verdict == ENOSYS_VERDICT


def test_the_traceme_profile_never_allows_what_the_runtime_profile_refuses():
    """A runtime profile that names ``ptrace`` under a condition, refuses it or omits it derives no
    traceme variant; the other two still derive. The variants are separate."""
    module = runpy.run_path(str(PROFILE_SOURCE))
    derive = module["derive"]
    base = {"defaultAction": "SCMP_ACT_ERRNO", "defaultErrnoRet": ENOSYS}
    plain = {"names": ["read", "ptrace"], "action": "SCMP_ACT_ALLOW"}
    allowed = derive({**base, "syscalls": [plain]}, traceme=True)["syscalls"]
    assert allowed[1] == {"names": ["read"], "action": "SCMP_ACT_ALLOW"}
    for change in (
        {"args": [{"index": 0, "value": 0, "op": "SCMP_CMP_EQ"}]},
        {"includes": {"caps": ["CAP_SYS_PTRACE"]}},
        {"excludes": {"caps": ["CAP_SYS_PTRACE"]}},
        {"includes": {"minKernel": "4.8"}},
        {"action": "SCMP_ACT_ERRNO"},
    ):
        profile = {**base, "syscalls": [{**plain, **change}]}
        with pytest.raises(ValueError, match="names ptrace under"):
            derive(profile, traceme=True)
        derive(profile)
        derive(profile, root=True)
    with pytest.raises(ValueError, match="does not allow ptrace"):
        derive({**base, "syscalls": [{**plain, "names": ["read"]}]}, traceme=True)
    with pytest.raises(ValueError, match="separate profiles"):
        derive({**base, "syscalls": [plain]}, root=True, traceme=True)


def test_native_profile_cli_writes_the_traceme_variant(tmp_path):
    destination = tmp_path / "workload-seccomp-traceme.json"
    command = [sys.executable, str(PROFILE_SOURCE), "--traceme"]
    files = [str(RUNTIME_FIXTURE / "seccomp.json"), str(destination)]
    result = subprocess.run([*command, *files], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    assert digest == TRACEME_DERIVED_PROFILE_SHA256
    destination.unlink()
    result = subprocess.run(
        [*command, "--root", *files], capture_output=True, text=True
    )
    assert result.returncode == 2 and "not allowed with" in result.stderr
    assert not destination.exists()


def test_the_new_rules_never_widen_the_pinned_runtime_profile():
    """On every ABI and capability set, a clone, ioctl, namespace or mount call either derived
    program allows is allowed by the runtime's program.
    """
    _module, runtime, derived = _pinned_derivations()
    calls = (
        [
            ("clone", values, 0)
            for values in (
                0,
                SIGCHLD,
                CLONE_FORK,
                CLONE_THREAD_FLAGS,
                *CLONE_NAMESPACE_FLAGS.values(),
            )
        ]
        + [
            ("ioctl", 3, value)
            for value in (*KEPT_IOCTLS, *QUOTA_IOCTLS, (1 << 32) | FS_IOC_SETFLAGS)
        ]
        + [(name, 0, 0) for name in (*NAMESPACE_CALLS, "clone3", "chroot", "mount")]
    )
    for profile in derived.values():
        for name in ("file_setattr", "open_tree_attr"):
            naming = [e for e in profile["syscalls"] if name in e["names"]]
            assert naming == [profile["syscalls"][0]], name
        for capabilities in ALL_CAPABILITY_SETS:
            program = _programs(profile, capabilities)
            reference = _programs(runtime, capabilities)
            for label, arch in X86_ABIS:
                for name, args0, args1 in calls:
                    number = _number(label, name)
                    value0, value1 = args0 & _width(label), args1 & _width(label)
                    if _allows(
                        _evaluate(program, number, value0, arch=arch, args1=value1)
                    ):
                        assert _allows(
                            _evaluate(
                                reference, number, value0, arch=arch, args1=value1
                            )
                        ), (sorted(capabilities), label, name, hex(value0), hex(value1))
    assert not any(
        name in entry["names"]
        for entry in runtime["syscalls"]
        for name in ("file_setattr", "open_tree_attr")
    ), (
        "the pinned runtime profile names file_setattr or open_tree_attr: their DENIED entry must match it"
    )


# x86_64 and x86 share the numbers of calls added since Linux 5.1 (424 and up); x32 adds its bit.
NEW_CALL_NUMBERS = {"open_tree_attr": 467, "file_setattr": 469}


def test_the_new_kernel_calls_are_denied_by_name_in_both_profiles():
    """``file_setattr`` (a project-id setter) and ``open_tree_attr`` (a detached mount clone) are in
    ``DENIED``, so a runtime profile that allows them derives to a profile that refuses them on
    every ABI."""
    module = runpy.run_path(str(PROFILE_SOURCE))
    library, _ = _libseccomp()
    for name in NEW_CALL_NUMBERS:
        assert name in module["DENIED"]
        assert name not in module["ROOT_PERMITTED"]
    runtime = _pinned_runtime_profile()
    widened = copy.deepcopy(runtime)
    widened["syscalls"][1]["names"] = [
        *widened["syscalls"][1]["names"],
        *NEW_CALL_NUMBERS,
    ]
    assert widened["syscalls"][1]["action"] == "SCMP_ACT_ALLOW"
    for root in (False, True):
        derived = module["derive"](widened, root=root)
        assert derived == module["derive"](runtime, root=root)
        for name in NEW_CALL_NUMBERS:
            assert [e for e in derived["syscalls"] if name in e["names"]] == [
                derived["syscalls"][0]
            ]
        for capabilities in ALL_CAPABILITY_SETS:
            program = _programs(derived, capabilities)
            for label, arch in X86_ABIS:
                for name, number in NEW_CALL_NUMBERS.items():
                    if label == "x32":
                        number |= 0x40000000
                    resolved = library.seccomp_syscall_resolve_name(name.encode())
                    expected = ENOSYS_VERDICT if resolved < 0 else EPERM_VERDICT
                    verdict = _evaluate(program, number, 0, arch=arch)
                    assert verdict == expected, (root, label, name, hex(verdict))


def test_narrowed_calls_accept_only_unconditional_allows():
    """``clone`` and ``ioctl`` are narrowed only out of allows (or logs) with no argument condition
    and capability-only ``includes``/``excludes``; any other entry naming them fails the build."""
    derive = runpy.run_path(str(PROFILE_SOURCE))["derive"]

    def runtime(*entries, default=ENOSYS):
        return _archmap_runtime(*entries, default=default)

    for name in ("clone", "ioctl"):
        for entry in (
            {"names": [name], "action": "SCMP_ACT_ERRNO", "errnoRet": 1},
            {"names": [name, "read"], "action": "SCMP_ACT_KILL_PROCESS"},
            {
                "names": [name],
                "action": "SCMP_ACT_ALLOW",
                "args": [{"index": 1, "value": 3, "op": "SCMP_CMP_NE"}],
            },
            {"names": [name], "action": "SCMP_ACT_TRAP"},
            {
                "names": [name],
                "action": "SCMP_ACT_ALLOW",
                "excludes": {"arches": ["s390"]},
            },
            {
                "names": [name],
                "action": "SCMP_ACT_ALLOW",
                "includes": {"caps": "CAP_X"},
            },
        ):
            with pytest.raises(ValueError, match="cannot narrow"):
                derive(runtime(entry))
    # A capability-conditional allow is narrowed under the same condition; LOG becomes ALLOW.
    admin = {"caps": ["CAP_SYS_ADMIN"]}
    narrowed = derive(
        runtime(
            {"names": ["ioctl", "clone"], "action": "SCMP_ACT_LOG", "includes": admin},
            {"names": ["clone3"], "action": "SCMP_ACT_ALLOW"},
            default=13,
        )
    )
    allows = [e for e in narrowed["syscalls"] if e["names"] in (["ioctl"], ["clone"])]
    allows = [e for e in allows if e["action"] == "SCMP_ACT_ALLOW"]
    assert len(allows) == 41 and all(e["includes"] == admin for e in allows)
    assert CLONE3_ENOSYS in narrowed["syscalls"]
    for capabilities, admitted in (
        (frozenset(), False),
        (frozenset({"CAP_SYS_ADMIN"}), True),
    ):
        program = _programs(narrowed, capabilities)
        for label, arch in X86_ABIS:
            ioctl, clone = _number(label, "ioctl"), _number(label, "clone")
            assert (
                _allows(_evaluate(program, ioctl, 3, arch=arch, args1=0x5401))
                is admitted
            )
            assert _allows(_evaluate(program, clone, SIGCHLD, arch=arch)) is admitted
            assert (
                _evaluate(program, ioctl, 3, arch=arch, args1=FS_IOC_SETFLAGS)
                == EPERM_VERDICT
            )
            # The explicit ENOSYS holds under the profile's other default refusal (13).
            clone3 = _number(label, "clone3")
            assert _evaluate(program, clone3, 0, arch=arch) == ENOSYS_VERDICT
    untouched = {
        "defaultAction": "SCMP_ACT_ERRNO",
        "defaultErrnoRet": ENOSYS,
        "syscalls": [{"names": ["read", "write"], "action": "SCMP_ACT_ALLOW"}],
    }
    assert derive(untouched)["syscalls"][1:] == untouched["syscalls"]


def test_native_profile_cli_writes_the_root_variant(tmp_path):
    """The build task's ``--root`` form writes the measured container-root profile; a refused
    runtime profile writes nothing under it either."""
    source = tmp_path / "seccomp.json"
    destination = tmp_path / "workload-seccomp-root.json"
    fixture = (RUNTIME_FIXTURE / "seccomp.json").read_text()
    source.write_text(fixture.rstrip().removesuffix("}") + ', "defaulterrnoret": 1}')
    command = [
        sys.executable,
        str(PROFILE_SOURCE),
        "--root",
        str(source),
        str(destination),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode != 0 and "ignoring case" in result.stderr
    assert not destination.exists()
    source.write_text(fixture)
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    assert digest == ROOT_DERIVED_PROFILE_SHA256
    assert digest != DERIVED_PROFILE_SHA256
    assert oct(destination.stat().st_mode & 0o777) == "0o644"


# --- The build derives only from the pinned source bytes ---


def _role_derivation_tasks():
    tasks = yaml.safe_load(
        (REPO / "ansible/guest/roles/chutes-agent/tasks/main.yml").read_text()
    )
    return {
        task["name"]: task["ansible.builtin.command"]["argv"]
        for task in tasks
        if "prepare-workload-seccomp.py"
        in " ".join(task.get("ansible.builtin.command", {}).get("argv", []))
    }


def test_the_build_derives_both_profiles_from_the_pinned_source_digest():
    """Both build tasks pass the fixture's digest (the fixture test binds it to the fixture bytes
    and their provenance) for the runtime profile they derive from."""
    tasks = _role_derivation_tasks()
    assert set(tasks) == {
        "Build the measured native syscall policy from the pinned runtime baseline",
        "Build the measured container-root syscall policy from the runtime baseline",
    }
    for name, argv in tasks.items():
        option = argv.index("--source-sha256")
        assert argv[option + 1] == RUNTIME_PROFILE_SHA256, name
        assert argv[-2:][0] == "/usr/share/containers/seccomp.json", name
        assert argv[-1].startswith("/etc/chutes-agent/workload-seccomp"), name
        assert ("--root" in argv) is argv[-1].endswith("-root.json"), name


def test_the_cli_refuses_a_source_with_other_bytes(tmp_path):
    """A runtime profile whose sha256 differs from the pinned one fails before anything is
    written, for both variants, even when it would derive; the pinned bytes derive the measured
    profiles; a malformed digest is a usage error."""
    source = tmp_path / "seccomp.json"
    fixture = (RUNTIME_FIXTURE / "seccomp.json").read_bytes()
    for root, expected in (
        (False, DERIVED_PROFILE_SHA256),
        (True, ROOT_DERIVED_PROFILE_SHA256),
    ):
        destination = tmp_path / f"out-{root}.json"
        flags = ["--root"] if root else []
        source.write_bytes(fixture + b"\n")  # equivalent JSON, other bytes
        result = subprocess.run(
            [sys.executable, str(PROFILE_SOURCE), *flags, "--source-sha256",
             RUNTIME_PROFILE_SHA256, str(source), str(destination)],
            capture_output=True,
            text=True,
        )  # fmt: skip
        assert result.returncode != 0
        assert f"not the pinned {RUNTIME_PROFILE_SHA256}" in result.stderr
        assert not destination.exists()
        source.write_bytes(fixture)
        result = subprocess.run(
            [sys.executable, str(PROFILE_SOURCE), "--source-sha256",
             RUNTIME_PROFILE_SHA256, *flags, str(source), str(destination)],
            capture_output=True,
            text=True,
        )  # fmt: skip
        assert result.returncode == 0, result.stderr
        assert hashlib.sha256(destination.read_bytes()).hexdigest() == expected
    for value in ("886AE167" + "0" * 56, "abc", ""):
        result = subprocess.run(
            [sys.executable, str(PROFILE_SOURCE), "--source-sha256", value,
             str(source), str(tmp_path / "never.json")],
            capture_output=True,
            text=True,
        )  # fmt: skip
        assert result.returncode == 2 and "64 lowercase hex" in result.stderr
        assert not (tmp_path / "never.json").exists()
