#!/usr/bin/python3
"""Derive the measured native profile from the installed, pinned runtime profile.

The native profile is containers-common's ``/usr/share/containers/seccomp.json`` (byte-pinned by
``--source-sha256`` to ``tests/fixtures/containers_common_seccomp/``), narrowed so it never allows a call
the runtime profile refuses under the same capability set:

* ``socket`` only for the UNIX, INET, INET6 and NETLINK families (low 32 bits of ``args[0]``); ``socketcall``
  is refused.
* ``unshare``, ``setns``, the new mount API, ``file_setattr`` and ``open_tree_attr`` refused with EPERM;
  ``clone`` only without namespace flags; ``clone3`` refused with ENOSYS so glibc falls back to ``clone``.
* ``ioctl`` without the project-quota requests, so a workload cannot leave its quota project.

A runtime profile the derivation cannot narrow or keep safely fails the image build.
``--root`` writes the container-root variant, which leaves ``chroot`` to the runtime profile's
``CAP_SYS_CHROOT`` rule (OpenSSH chroots its pre-authentication child when sshd runs as root).
``--traceme`` writes the variant that allows one ``ptrace`` request, ``PTRACE_TRACEME``: a process
may ask its own parent to trace it. Every other request is refused with EPERM, as the native profile
refuses the call. Its ``clone`` also refuses ``CLONE_PARENT`` and ``CLONE_PTRACE``: every process
stays the child of the one that made it, so no second child of an exec's parent on the host can ask
to be traced there, and a traced process makes no traced child that its tracer did not ask for.
"""

import argparse
import copy
import hashlib
import json
import re
from pathlib import Path

DENIED = frozenset(
    {
        "mount",
        "umount",
        "umount2",
        "pivot_root",
        "chroot",
        "add_key",
        "keyctl",
        "request_key",
        "bpf",
        "kexec_load",
        "kexec_file_load",
        "init_module",
        "finit_module",
        "delete_module",
        "process_vm_readv",
        "process_vm_writev",
        "ptrace",
        "io_uring_setup",
        "io_uring_enter",
        "io_uring_register",
        "userfaultfd",
        "perf_event_open",
        "socketcall",
        # No nested namespace and no new mount API.
        "unshare",
        "setns",
        "fsopen",
        "fsconfig",
        "fsmount",
        "fspick",
        "open_tree",
        "move_mount",
        "mount_setattr",
        # Refused by name, not only because the runtime profile omits them.
        "file_setattr",
        "open_tree_attr",
    }
)
DENIED_ERRNO = 1  # EPERM
# The root variant leaves these to the runtime profile's own capability rules.
ROOT_PERMITTED = frozenset({"chroot"})
# The one request the traceme variant allows.
PTRACE_TRACEME = 0
# Refused with their own errno, ahead of every kept entry: clone3 with ENOSYS, so glibc falls back
# to clone (whose flags seccomp can read).
WITHHELD = {"clone3": 38}  # ENOSYS
# clone: no CLONE_NEW{NS,CGROUP,UTS,IPC,USER,PID,NET} (moby's mask, 2114060288).
CLONE_NAMESPACE_FLAGS = 0x7E020000
# The traceme variant's clone refuses these two as well.
CLONE_PTRACE = 0x00002000
CLONE_PARENT = 0x00008000
# The project-quota ioctl requests: _IOW('X', 32, struct fsxattr), _IOW('f', 2, long) and
# _IOW('f', 2, int).
FS_IOC_FSSETXATTR = 0x401C5820
FS_IOC_SETFLAGS = 0x40086602
FS_IOC32_SETFLAGS = 0x40046602
QUOTA_IOCTLS = (FS_IOC_FSSETXATTR, FS_IOC_SETFLAGS, FS_IOC32_SETFLAGS)
IOCTL_REQUEST_INDEX = 1
REQUEST_BITS = 32
# AF_UNIX, AF_INET, AF_INET6, AF_NETLINK.
SOCKET_FAMILIES = (1, 2, 10, 16)
LOW_32_BITS = 0xFFFFFFFF
ALLOWING_ACTIONS = frozenset({"SCMP_ACT_ALLOW", "SCMP_ACT_LOG"})
REFUSING_ACTIONS = frozenset(
    {
        "SCMP_ACT_ERRNO",
        "SCMP_ACT_KILL",
        "SCMP_ACT_KILL_PROCESS",
        "SCMP_ACT_KILL_THREAD",
    }
)
CONDITION_KEYS = frozenset({"index", "value", "valueTwo", "op"})
# The only comparison a kept refusing socket entry may make.
CONDITION_OPS_KEPT = frozenset({"SCMP_CMP_EQ"})
# The keys derive() reads. podman decodes the profile with Go's encoding/json, which matches a key
# to a field ignoring case and lets the last match win; derive() reads keys exactly.
READ_KEYS = frozenset(
    {
        "defaultAction",
        "defaultErrnoRet",
        "syscalls",
        "names",
        "action",
        "args",
        "includes",
        "excludes",
        "caps",
        *CONDITION_KEYS,
    }
)
FOLDED_READ_KEYS = {key.casefold(): key for key in READ_KEYS}
# The single-name field of moby's profile format, beside ``names``; derive() reads only ``names``,
# so an entry carrying it is refused rather than read differently.
SINGLE_NAME_KEY = "name"


def _empty(value):
    return value is None or value == {} or value == []


def _cannot_narrow(detail):
    return ValueError(
        "runtime profile allows socket under a condition the native profile cannot narrow"
        f" ({detail})"
    )


def _cannot_keep(detail):
    return ValueError(
        "runtime profile refuses socket under a condition the native profile cannot keep"
        f" ({detail})"
    )


def _integer(value, upper):
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value < upper


def _distinct_keys(pairs):
    """``json.loads``' ``object_pairs_hook``: a dict, refusing two keys equal ignoring case.

    Go's encoding/json keeps both readings of a repeated key (the last match wins, and a repeated
    object or array decodes into the earlier value), where ``json.loads`` keeps only the last.
    """
    folded = {}
    for key, _ in pairs:
        fold = key.casefold()
        if fold in folded:
            raise ValueError(
                f"runtime profile holds the keys {folded[fold]!r} and {key!r}, equal ignoring"
                " case"
            )
        folded[fold] = key
    return dict(pairs)


def _refuse_ambiguous_keys(value):
    """Refuse a key podman could read differently from derive().

    Two keys equal ignoring case in one object, or a key that equals one of ``READ_KEYS`` only
    when case is ignored (``defaultaction``, ``Names``), anywhere in the profile.
    """
    if isinstance(value, list):
        for item in value:
            _refuse_ambiguous_keys(item)
        return
    if not isinstance(value, dict):
        return
    for key in value:
        if not isinstance(key, str):
            raise ValueError(
                f"runtime profile holds a key that is not a string ({key!r})"
            )
    _distinct_keys(value.items())
    for key, item in value.items():
        fold = key.casefold()
        if fold in FOLDED_READ_KEYS and key not in READ_KEYS:
            raise ValueError(
                f"runtime profile key {key!r} equals {FOLDED_READ_KEYS[fold]!r} only ignoring"
                " case"
            )
        _refuse_ambiguous_keys(item)


def _well_formed(condition):
    return (
        isinstance(condition, dict)
        and {"index", "value", "op"} <= set(condition) <= CONDITION_KEYS
        and _integer(condition["index"], 6)
        and _integer(condition["value"], 1 << 64)
    )


def _capability_condition(entry, key):
    """Return a narrowable entry's non-empty ``includes``/``excludes``, or None when empty."""
    value = entry.get(key)
    if _empty(value):
        return None
    if not isinstance(value, dict) or set(value) != {"caps"}:
        raise _cannot_narrow(f"{key} {value!r} holds more than capabilities")
    caps = value["caps"]
    if not isinstance(caps, list) or not all(isinstance(cap, str) for cap in caps):
        raise _cannot_narrow(f"{key} {value!r} is not a list of capability names")
    return copy.deepcopy(value)


def _not_equal_conditions(entry):
    """Return a narrowable entry's ``args``: only ``SCMP_CMP_NE`` with ``valueTwo`` 0 or absent."""
    args = entry.get("args")
    if _empty(args):
        return []
    if not isinstance(args, list):
        raise _cannot_narrow(f"args {args!r}")
    for condition in args:
        if not _well_formed(condition):
            raise _cannot_narrow(f"malformed condition {condition!r}")
        if condition["op"] != "SCMP_CMP_NE":
            raise _cannot_narrow(f"{condition['op']!r} on args[{condition['index']}]")
        if "valueTwo" in condition and not _integer(condition["valueTwo"], 1):
            raise _cannot_narrow(f"SCMP_CMP_NE with valueTwo {condition['valueTwo']!r}")
    return args


def _check_kept_refusal(entry):
    """A refusing entry naming ``socket`` is kept as it is: ``SCMP_CMP_EQ`` conditions only.

    Each with ``valueTwo`` 0 or absent, at most one per argument: moby's and
    containers-common's NETLINK_AUDIT form. libseccomp 2.6.0 compiles a refusal that combines
    ``args[0] != v`` with a condition on another argument into wrong 32-bit code: its false branch
    reaches the derived family comparisons with that other argument still loaded.
    """
    args = entry.get("args")
    if _empty(args):
        return
    if not isinstance(args, list):
        raise _cannot_keep(f"args {args!r}")
    indexes = set()
    for condition in args:
        if not _well_formed(condition):
            raise _cannot_keep(f"malformed condition {condition!r}")
        if condition["op"] not in CONDITION_OPS_KEPT:
            raise _cannot_keep(f"{condition['op']!r} on args[{condition['index']}]")
        if "valueTwo" in condition and not _integer(condition["valueTwo"], 1):
            raise _cannot_keep(f"SCMP_CMP_EQ with valueTwo {condition['valueTwo']!r}")
        if condition["index"] in indexes:
            raise _cannot_keep(f"two conditions on args[{condition['index']}]")
        indexes.add(condition["index"])


def _family_allow(family, carried=(), includes=None, excludes=None):
    allow = {
        "names": ["socket"],
        "action": "SCMP_ACT_ALLOW",
        "args": [
            {
                "index": 0,
                "value": LOW_32_BITS,
                "valueTwo": family,
                "op": "SCMP_CMP_MASKED_EQ",
            },
            *(copy.deepcopy(condition) for condition in carried),
        ],
    }
    if includes is not None:
        allow["includes"] = copy.deepcopy(includes)
    if excludes is not None:
        allow["excludes"] = copy.deepcopy(excludes)
    return allow


def _narrowed_allows(entry):
    """The family allows that replace a narrowable entry's ``socket`` (each a subset of it)."""
    includes = _capability_condition(entry, "includes")
    excludes = _capability_condition(entry, "excludes")
    conditions = _not_equal_conditions(entry)
    excluded = {c["value"] & LOW_32_BITS for c in conditions if c["index"] == 0}
    carried = [c for c in conditions if c["index"] != 0]
    indexes = [c["index"] for c in carried]
    for index in sorted(set(indexes)):
        if indexes.count(index) > 1:
            # runc adds each condition of a rule that compares one argument twice as a rule of
            # its own, which would detach the family comparison from the derived allow.
            raise _cannot_narrow(f"{indexes.count(index)} conditions on args[{index}]")
    return [
        _family_allow(family, carried, includes, excludes)
        for family in SOCKET_FAMILIES
        if family not in excluded
    ]


def _narrow_socket(entry):
    """Classify one runtime entry naming ``socket``.

    None when it refuses (kept as it is); otherwise the derived allows that replace its ``socket``.
    """
    action = entry.get("action")
    if action in REFUSING_ACTIONS:
        _check_kept_refusal(entry)
        return None
    if action not in ALLOWING_ACTIONS:
        raise ValueError(
            f"runtime profile names socket under an unsupported action {action!r}"
        )
    return _narrowed_allows(entry)


def _capability_names(entry, key):
    """The names in an entry's ``includes``/``excludes`` ``caps``; None when not a list of names."""
    value = entry.get(key)
    if _empty(value):
        return set()
    if not isinstance(value, dict):
        return None
    caps = value.get("caps")
    if _empty(caps):
        return set()
    if not isinstance(caps, list) or not all(isinstance(cap, str) for cap in caps):
        return None
    return set(caps)


def _provably_disjoint(refusal, allow):
    """Whether no call under any capability set matches both a kept refusal and an allow.

    (a) Their capability conditions cannot hold together: one entry's ``excludes.caps`` shares a
    capability with the other's ``includes.caps``, so podman never keeps both. (b) Some argument
    has the refusal's ``SCMP_CMP_EQ`` value v and the allow's ``SCMP_CMP_NE`` value v (the same
    integer), so no call meets both conditions, on the 64-bit or the 32-bit ABIs.
    """
    for one, other in ((refusal, allow), (allow, refusal)):
        excluded = _capability_names(one, "excludes")
        included = _capability_names(other, "includes")
        if excluded and included and excluded & included:
            return True
    equal = {(c["index"], c["value"]) for c in refusal.get("args") or []}
    return any((c["index"], c["value"]) in equal for c in allow.get("args") or [])


def _check_disjoint(refusals, allows):
    """Refuse a kept refusing ``socket`` entry that may overlap an allowing one.

    libseccomp decides between a refusal and an allow that match one call by its node layout, not
    by entry position, and the layout differs between the runtime's rules and the derived ones.
    """
    for refusal in refusals:
        for allow in allows:
            if not _provably_disjoint(refusal, allow):
                raise ValueError(
                    "runtime profile refuses and allows socket under conditions not provably"
                    f" disjoint ({refusal!r} and {allow!r})"
                )


def _check_one_argument(entry):
    """A narrowable entry compares one argument at most (the compiled-program evidence).

    libseccomp 2.6.0 compiles ``SCMP_CMP_NE`` rules that compare two arguments into programs that
    disagree with their rules: a runtime program refuses calls its rules allow, a derived one allows
    calls its rules refuse.
    """
    indexes = sorted({condition["index"] for condition in entry.get("args") or []})
    if len(indexes) > 1:
        raise _cannot_narrow(
            "conditions on " + " and ".join(f"args[{index}]" for index in indexes)
        )


def family_allows():
    return [_family_allow(family) for family in SOCKET_FAMILIES]


def _complement_cubes(points, bits=REQUEST_BITS):
    """Disjoint ``(mask, value)`` cubes over the low ``bits`` bits covering every value but ``points``.

    A value v is in a cube when ``v & mask == value``. Deterministic for a given set.
    """
    cubes = []

    def split(group, mask, value, free):
        if not group:
            cubes.append((mask, value))
            return
        agreeing = [bit for bit in free if len({(p >> bit) & 1 for p in group}) == 1]
        for bit in agreeing:
            own = (group[0] >> bit) & 1
            cubes.append((mask | 1 << bit, value | (own ^ 1) << bit))
            mask, value = mask | 1 << bit, value | own << bit
        free = [bit for bit in free if bit not in agreeing]
        if not free:
            return
        bit, rest = free[0], free[1:]
        for own in (0, 1):
            split(
                [p for p in group if (p >> bit) & 1 == own],
                mask | 1 << bit,
                value | own << bit,
                rest,
            )

    split(sorted(set(points)), 0, 0, list(range(bits - 1, -1, -1)))
    return cubes


def _check_cover(cubes, points, bits=REQUEST_BITS):
    """Prove the partition: pairwise disjoint, no point inside, sizes summing to the complement."""
    for index, (mask, value) in enumerate(cubes):
        if value & ~mask or mask >> bits:
            raise ValueError(f"malformed cube {mask:#x}/{value:#x}")
        for other_mask, other_value in cubes[index + 1 :]:
            common = mask & other_mask
            if value & common == other_value & common:
                raise ValueError("ioctl cover cubes overlap")
    if any(point & mask == value for point in points for mask, value in cubes):
        raise ValueError("ioctl cover admits a refused request")
    size = sum(1 << (bits - bin(mask).count("1")) for mask, _ in cubes)
    if size != (1 << bits) - len(set(points)):
        raise ValueError("ioctl cover does not cover every other request")


def _masked_equal(index, mask, value):
    return {
        "index": index,
        "value": mask,
        "valueTwo": value,
        "op": "SCMP_CMP_MASKED_EQ",
    }


def _ioctl_allow_conditions():
    cubes = _complement_cubes(QUOTA_IOCTLS)
    _check_cover(cubes, QUOTA_IOCTLS)
    return [_masked_equal(IOCTL_REQUEST_INDEX, mask, value) for mask, value in cubes]


def ioctl_refusals():
    """The leading EPERM entries for the project-quota requests (low 32 bits of ``args[1]``)."""
    return [
        {
            "names": ["ioctl"],
            "action": "SCMP_ACT_ERRNO",
            "errnoRet": DENIED_ERRNO,
            "args": [_masked_equal(IOCTL_REQUEST_INDEX, LOW_32_BITS, request)],
        }
        for request in QUOTA_IOCTLS
    ]


# Each narrowed name and the single conditions its derived allows carry (one allow per condition).
NARROWED = {
    "clone": lambda: [_masked_equal(0, CLONE_NAMESPACE_FLAGS, 0)],
    "ioctl": _ioctl_allow_conditions,
}
TRACEME_CLONE_FLAGS = CLONE_NAMESPACE_FLAGS | CLONE_PTRACE | CLONE_PARENT
TRACEME_NARROWED = {
    **NARROWED,
    "clone": lambda: [_masked_equal(0, TRACEME_CLONE_FLAGS, 0)],
}


def _narrowed_name_allows(entry, name, narrowed=NARROWED):
    """The derived allows that replace ``name`` in one runtime entry (each a subset of it)."""
    if entry.get("action") not in ALLOWING_ACTIONS or not _empty(entry.get("args")):
        raise ValueError(
            f"runtime profile names {name} under an action or condition the native profile"
            f" cannot narrow ({entry!r})"
        )
    caps = {}
    for key in ("includes", "excludes"):
        value = entry.get(key)
        if _empty(value):
            continue
        if (
            not isinstance(value, dict)
            or set(value) != {"caps"}
            or not isinstance(value["caps"], list)
            or not all(isinstance(cap, str) for cap in value["caps"])
        ):
            raise ValueError(
                f"runtime profile allows {name} under {key} {value!r}, which the native"
                " profile cannot narrow"
            )
        caps[key] = copy.deepcopy(value)
    return [
        {"names": [name], "action": "SCMP_ACT_ALLOW", "args": [condition], **caps}
        for condition in narrowed[name]()
    ]


def traceme_entries():
    """``ptrace`` allowed for ``PTRACE_TRACEME`` alone, and refused for every other request."""

    def request(op):
        return [{"index": 0, "value": PTRACE_TRACEME, "op": op}]

    return [
        {
            "names": ["ptrace"],
            "action": "SCMP_ACT_ALLOW",
            "args": request("SCMP_CMP_EQ"),
        },
        {
            "names": ["ptrace"],
            "action": "SCMP_ACT_ERRNO",
            "errnoRet": DENIED_ERRNO,
            "args": request("SCMP_CMP_NE"),
        },
    ]


def _check_traceable(entry):
    """The traceme variant allows no more than the runtime profile, so the runtime profile has to
    allow every ``ptrace`` request, under any capability set."""
    if entry.get("action") not in ALLOWING_ACTIONS or not all(
        _empty(entry.get(key)) for key in ("args", "includes", "excludes")
    ):
        raise ValueError(
            "runtime profile names ptrace under an action or condition the native profile"
            f" cannot narrow ({entry!r})"
        )


def derive(profile, *, root=False, traceme=False):
    """The native profile; ``root``: the container-root variant (``chroot`` not in ``DENIED``);
    ``traceme``: the variant that allows ``PTRACE_TRACEME`` (``traceme_entries``) and refuses two
    more ``clone`` flags (``TRACEME_CLONE_FLAGS``)."""
    _refuse_ambiguous_keys(profile)
    if profile.get("defaultAction") != "SCMP_ACT_ERRNO" or not isinstance(
        profile.get("syscalls"), list
    ):
        raise ValueError(
            "native profile requires the pinned runtime's default-deny seccomp baseline"
        )
    default_errno = profile.get("defaultErrnoRet")
    if not _integer(default_errno, 1 << 16) or default_errno == DENIED_ERRNO:
        # runc skips a rule equal to the default action: under an EPERM default the DENIED entry
        # would be skipped, and on x86 each family allow would admit socketcall(SYS_SOCKET).
        raise ValueError(
            "native profile requires a default refusal other than EPERM, the DENIED entry's"
            f" errno (defaultErrnoRet {default_errno!r})"
        )
    if root and traceme:
        raise ValueError("the root and traceme variants are separate profiles")
    denied = DENIED - ROOT_PERMITTED if root else DENIED
    if traceme:
        denied = denied - {"ptrace"}
    narrowed = TRACEME_NARROWED if traceme else NARROWED
    result = dict(profile)
    # DENIED first, ahead of every kept entry: on x86 its unconditional socketcall refusal absorbs
    # libseccomp's socketcall rewrites of the socket rules, which would otherwise collide.
    head = [
        {"names": sorted(denied), "action": "SCMP_ACT_ERRNO", "errnoRet": DENIED_ERRNO}
    ]
    kept = []
    socket_allows, narrowed_allows = [], []
    withheld = set()
    traceable = False
    refusing, allowing = [], []
    for original in profile["syscalls"]:
        if any(key.casefold() == SINGLE_NAME_KEY for key in original):
            raise ValueError(
                f"runtime profile entry names a syscall through {SINGLE_NAME_KEY!r}"
                f" ({original!r})"
            )
        entry = dict(original)
        withheld.update(name for name in entry["names"] if name in WITHHELD)
        if traceme and "ptrace" in entry["names"]:
            _check_traceable(entry)
            traceable = True
            entry["names"] = [name for name in entry["names"] if name != "ptrace"]
        entry["names"] = [
            name
            for name in entry["names"]
            if name not in denied and name not in WITHHELD
        ]
        for name in narrowed:
            if name in entry["names"]:
                for allow in _narrowed_name_allows(entry, name, narrowed):
                    if allow not in narrowed_allows:
                        narrowed_allows.append(allow)
                entry["names"] = [other for other in entry["names"] if other != name]
        if "socket" in entry["names"]:
            allows = _narrow_socket(entry)
            if allows is None:
                refusing.append(entry)
            else:
                allowing.append(entry)
                entry["names"] = [name for name in entry["names"] if name != "socket"]
                for allow in allows:
                    if allow not in socket_allows:
                        socket_allows.append(allow)
        if entry["names"]:
            kept.append(entry)
    _check_disjoint(refusing, allowing)
    for entry in allowing:
        _check_one_argument(entry)
    head += [
        {"names": [name], "action": "SCMP_ACT_ERRNO", "errnoRet": WITHHELD[name]}
        for name in sorted(withheld)
    ]
    if any(allow["names"] == ["ioctl"] for allow in narrowed_allows):
        head += ioctl_refusals()
    if traceme and not traceable:
        raise ValueError("runtime profile does not allow ptrace, so no variant can")
    result["syscalls"] = head + kept + narrowed_allows + socket_allows
    if traceme:
        result["syscalls"] += traceme_entries()
    return result


def _sha256(value):
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise argparse.ArgumentTypeError(
            "--source-sha256 takes 64 lowercase hex characters"
        )
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument(
        "--root", action="store_true", help="the container-root variant"
    )
    variant.add_argument(
        "--traceme", action="store_true", help="the variant that allows PTRACE_TRACEME"
    )
    parser.add_argument(
        "--source-sha256",
        type=_sha256,
        help="refuse a runtime profile whose bytes have another sha256",
    )
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    arguments = parser.parse_args(argv)
    data = arguments.source.read_bytes()
    if arguments.source_sha256 is not None:
        actual = hashlib.sha256(data).hexdigest()
        if actual != arguments.source_sha256:
            raise SystemExit(
                f"runtime profile {arguments.source} has sha256 {actual}, not the pinned"
                f" {arguments.source_sha256}; re-read the fixture before deriving from it"
            )
    runtime = json.loads(data.decode("utf-8"), object_pairs_hook=_distinct_keys)
    arguments.destination.write_text(
        json.dumps(
            derive(runtime, root=arguments.root, traceme=arguments.traceme),
            sort_keys=True,
            indent=2,
        )
        + "\n"
    )
    arguments.destination.chmod(0o644)


if __name__ == "__main__":
    main()
