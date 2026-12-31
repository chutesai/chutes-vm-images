"""The L0 build-inputs lock: pinned, digest-checked inputs of an L0 (Chutes host image) build.

This module defines the lock's format (schema ``chutes.l0-build-inputs`` v1) and the fetch, stage
and verify steps of the L0 build (not in this repository). The lock pins one Ubuntu archive snapshot
(each suite's InRelease sha256) and, per build class, every out-of-snapshot object at its canonical
URL. Lock-mode setup re-checks the staged objects before installing anything; any digest mismatch
refuses, with no live fallback.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess  # nosec B404
import sys
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

SCHEMA = "chutes.l0-build-inputs"
SCHEMA_VERSION = 1
# The L0 build's lock file (L0 source, not in this repository; nothing here reads it).
LOCK_RELATIVE_PATH = "guest-tools/build-inputs/l0-1.14.0.json"
STAGE_DIR = (
    "/var/tmp/l0-lock"  # nosec B108 (the disposable build VM's staging directory)
)
CANONICAL_SNAPSHOT = "https://snapshot.ubuntu.com/ubuntu/"
SUITES = ("resolute", "resolute-updates", "resolute-backports", "resolute-security")
# The base cloud image's own archive URIs: the only ones lock mode rewrites to the snapshot.
CLOUD_IMAGE_URIS = (
    "http://archive.ubuntu.com/ubuntu",
    "http://security.ubuntu.com/ubuntu",
)
# Each canonical origin of the lock and its one fixed prefix on a --mirror.
MIRROR_PREFIXES = {
    "https://snapshot.ubuntu.com/ubuntu/": "/ubuntu/",
    "https://developer.download.nvidia.com/compute/cuda/repos/": "/nvidia/cuda/repos/",
    "https://download.01.org/intel-sgx/": "/intel-sgx/",
    "https://files.pythonhosted.org/": "/pypi-files/",
    "https://registry.npmjs.org/": "/npm/",
    "https://static.rust-lang.org/": "/rust/",
    "https://static.crates.io/": "/crates/",
    "https://github.com/": "/github/",
    "https://download.amd.com/developer/eula/sev/": "/amd-sev/",
}
NPM_REGISTRY = "https://registry.npmjs.org/"
# A package of Chutes' own lies beside the lock, in the same commit. The image holds it.
BESIDE_LOCK = "beside-the-lock:"
# AMD's public SEV firmware, installed under the subset names the ccp driver requests
# (amd/amd_sev_fam<FF>h_model<M>xh.sbin, drivers/crypto/ccp/sev-dev.c sev_get_firmware). Its version
# is "<major>.<minor>.<build>" as AMD names the release (1.58.04 = API 1.58, build 4).
SEV_FIRMWARE_MEMBER_RE = re.compile(
    r"amd_sev_fam[0-9a-f]{2}h_model[0-9a-f][0-9a-fx]h_[0-9]+\.[0-9]+\.[0-9]+\.sbin"
)
SEV_FIRMWARE_INSTALLED_RE = re.compile(
    r"usr/lib/firmware/updates/amd/amd_sev_fam([0-9a-f]{2})h_model([0-9a-f])xh\.sbin"
)
SEV_FIRMWARE_VERSION_RE = re.compile(r"([0-9]+)\.([0-9]+)\.([0-9]+)")
CLASS_KEYS = ("tee_type", "compute_type", "gpu_profile", "ubuntu_release")
SHA256_RE = re.compile(r"[0-9a-f]{64}")
TIMESTAMP_RE = re.compile(r"[0-9]{8}T[0-9]{6}Z")
NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+-]*")
VERSION_RE = re.compile(r"[0-9A-Za-z][0-9A-Za-z.+~:_-]*")
BASENAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+~-]*")
MIRROR_RE = re.compile(r"https?://([A-Za-z0-9][A-Za-z0-9.-]*)(:[0-9]{1,5})?")
# The URL forms each object kind may take (canonical origins only).
KIND_URL = {
    "deb": re.compile(
        r"https://(snapshot\.ubuntu\.com/ubuntu/[0-9]{8}T[0-9]{6}Z/pool/"
        r"|developer\.download\.nvidia\.com/compute/cuda/repos/ubuntu2604/x86_64/"
        r"|download\.01\.org/intel-sgx/sgx_repo/ubuntu/pool/)[A-Za-z0-9_.+~/-]+\.deb"
        r"|beside-the-lock:debs/[A-Za-z0-9_.+~-]+\.deb"
    ),
    "wheel": re.compile(
        r"https://files\.pythonhosted\.org/packages/[0-9a-f/]+/[A-Za-z0-9_.+-]+\.whl"
    ),
    "npm-prebuilt": re.compile(
        r"https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/releases/download/"
        r"[A-Za-z0-9_.+-]+/[A-Za-z0-9_.+-]+\.tar\.gz"
    ),
    "rust": re.compile(
        r"https://static\.rust-lang\.org/dist/[A-Za-z0-9_./-]+\.(toml|tar\.xz)"
    ),
    "crate": re.compile(
        r"https://static\.crates\.io/crates/[A-Za-z0-9_-]+/[A-Za-z0-9_.+-]+\.crate"
    ),
    "sev-firmware": re.compile(
        r"https://download\.amd\.com/developer/eula/sev/"
        r"amd_sev_fam[0-9a-f]{2}h_model[0-9a-f][0-9a-fx]h_[0-9]+\.[0-9]+\.[0-9]+\.zip"
    ),
}


class LockError(ValueError):
    """The lock, a staged object or the build state does not match the pinned inputs."""


@dataclass(frozen=True)
class LockObject:
    """One pinned object of a class: where it is fetched from and where it is staged."""

    kind: str
    name: str
    version: str
    url: str
    sha256: str
    relpath: str

    @property
    def label(self) -> str:
        return f"{self.kind} {self.name} {self.version}"


def _object(entry: object, kind: str, where: str) -> tuple[str, str, str, str]:
    if not isinstance(entry, dict) or set(entry) != {
        "name",
        "version",
        "url",
        "sha256",
    }:
        raise LockError(f"{where}: an object is exactly {{name, version, url, sha256}}")
    name, version, url, digest = (
        entry[k] for k in ("name", "version", "url", "sha256")
    )
    if not all(isinstance(v, str) for v in (name, version, url, digest)):
        raise LockError(f"{where}: object fields are strings")
    if not NAME_RE.fullmatch(name) or not VERSION_RE.fullmatch(version):
        raise LockError(f"{where}: bad name or version {name!r} {version!r}")
    if not SHA256_RE.fullmatch(digest):
        raise LockError(
            f"{where}: {name} {version}: sha256 is not 64 lowercase hex digits"
        )
    if not KIND_URL[kind].fullmatch(url) or ".." in url.split("/"):
        raise LockError(
            f"{where}: {name} {version}: {url} is not a canonical {kind} URL"
        )
    if not BASENAME_RE.fullmatch(url.rsplit("/", 1)[1]):
        raise LockError(f"{where}: {url} has an unsafe file name")
    return name, version, url, digest


def sev_firmware_installed(body: dict) -> list[str]:
    """Every path a release's one member is installed at: its own subset name, then ``also_installed``."""

    return [body["installed"], *body.get("also_installed", [])]


def sev_firmware_pin(body: dict, installed: str | None = None) -> dict:
    """The pinned SEV firmware's identity at one installed name: its SNP API version and build, and the CPUs.

    ``installed`` (default: the release's own name) gives the CPUs: model1xh is Genoa (family 19h
    models 10h-1Fh), modelaxh is Siena (A0h-AFh).
    """

    version = SEV_FIRMWARE_VERSION_RE.fullmatch(body["version"])
    path = body["installed"] if installed is None else installed
    match = SEV_FIRMWARE_INSTALLED_RE.fullmatch(path)
    if version is None or match is None:
        raise LockError(f"SEV firmware {body['name']}: bad version or installed path")
    return {
        "api_major": int(version.group(1)),
        "api_minor": int(version.group(2)),
        "build": int(version.group(3)),
        "cpu_family": int(match.group(1), 16),
        "cpu_model_high_nibble": int(match.group(2), 16),
    }


def validate_sev_firmware(name: str, body: object) -> None:
    """One AMD SEV firmware release: the zip at its canonical URL, its one .sbin member, the loader paths.

    ``also_installed`` lists other model ranges of the family that run the same image.
    """

    keys = {"name", "version", "url", "sha256", "member", "member_sha256", "installed"}
    if (
        not isinstance(body, dict)
        or set(body) - {"also_installed"} != keys
        or body["name"] != name
    ):
        raise LockError(
            f"SEV firmware {name!r} is exactly {sorted(keys)} (+ also_installed)"
        )
    _object(
        {k: body[k] for k in ("name", "version", "url", "sha256")},
        "sev-firmware",
        f"SEV firmware {name}",
    )
    if not SHA256_RE.fullmatch(str(body["member_sha256"])):
        raise LockError(f"SEV firmware {name}: member_sha256 is not a sha256")
    member, installed = str(body["member"]), str(body["installed"])
    if not SEV_FIRMWARE_MEMBER_RE.fullmatch(member):
        raise LockError(f"SEV firmware {name}: member is not an AMD SEV .sbin name")
    if not SEV_FIRMWARE_VERSION_RE.fullmatch(str(body["version"])):
        raise LockError(f"SEV firmware {name}: version is not major.minor.build")
    if not SEV_FIRMWARE_INSTALLED_RE.fullmatch(installed):
        raise LockError(
            f"SEV firmware {name}: installed is not usr/lib/firmware/updates/amd/"
            "amd_sev_fam<FF>h_model<M>xh.sbin"
        )
    stem = f"{installed.rsplit('/', 1)[1][: -len('.sbin')]}_{body['version']}"
    if member != f"{stem}.sbin" or body["url"].rsplit("/", 1)[1] != f"{stem}.zip":
        raise LockError(
            f"SEV firmware {name}: the zip, its member and the installed name are not one "
            f"release ({stem})"
        )
    if "also_installed" in body:
        also = body["also_installed"]
        family = SEV_FIRMWARE_INSTALLED_RE.fullmatch(installed).group(1)
        if (
            not isinstance(also, list)
            or not also
            or any(
                not isinstance(path, str)
                or (match := SEV_FIRMWARE_INSTALLED_RE.fullmatch(path)) is None
                or match.group(1) != family
                for path in also
            )
        ):
            raise LockError(
                f"SEV firmware {name}: also_installed is not a list of usr/lib/firmware/updates/amd/"
                f"amd_sev_fam{family}h_model<M>xh.sbin (the release's own CPU family)"
            )
        if len({installed, *also}) != 1 + len(also):
            raise LockError(f"SEV firmware {name}: one installed name is listed twice")


def validate(document: object) -> dict:
    """Check the whole lock; return it. Every rule failure raises LockError."""

    if not isinstance(document, dict):
        raise LockError("the lock is a JSON object")
    if document.get("schema") != SCHEMA or document.get("version") != SCHEMA_VERSION:
        raise LockError(f"the lock is not {SCHEMA} v{SCHEMA_VERSION}")
    snapshot = document.get("apt_snapshot")
    if not isinstance(snapshot, dict) or set(snapshot) != {
        "timestamp",
        "url",
        "inrelease_sha256",
    }:
        raise LockError("apt_snapshot is exactly {timestamp, url, inrelease_sha256}")
    timestamp = snapshot["timestamp"]
    if not isinstance(timestamp, str) or not TIMESTAMP_RE.fullmatch(timestamp):
        raise LockError("apt_snapshot.timestamp is YYYYMMDDTHHMMSSZ")
    if snapshot["url"] != CANONICAL_SNAPSHOT + timestamp:
        raise LockError(
            "apt_snapshot.url is the canonical snapshot URL of its timestamp"
        )
    sums = snapshot["inrelease_sha256"]
    if not isinstance(sums, dict) or set(sums) != set(SUITES):
        raise LockError(
            f"apt_snapshot.inrelease_sha256 names exactly {', '.join(SUITES)}"
        )
    for suite, digest in sums.items():
        if not isinstance(digest, str) or not SHA256_RE.fullmatch(digest):
            raise LockError(f"apt_snapshot.inrelease_sha256[{suite}] is not a sha256")
    houses = document.get("wheelhouses")
    prebuilts = document.get("npm_prebuilts")
    rust = document.get("rust")
    classes = document.get("classes")
    if (
        not all(isinstance(v, dict) for v in (houses, prebuilts, rust, classes))
        or not classes
    ):
        raise LockError(
            "the lock has classes, wheelhouses, npm_prebuilts and rust objects"
        )
    for house, body in houses.items():
        if (
            not NAME_RE.fullmatch(house)
            or not isinstance(body, dict)
            or set(body) != {"interpreter", "wheels"}
        ):
            raise LockError(f"wheelhouse {house!r} is {{interpreter, wheels}}")
        if not isinstance(body["wheels"], list) or not body["wheels"]:
            raise LockError(f"wheelhouse {house} lists wheels")
        names = [
            _object(e, "wheel", f"wheelhouse {house}")[0].lower()
            for e in body["wheels"]
        ]
        if len(names) != len(set(names)):
            raise LockError(f"wheelhouse {house} names a distribution twice")
    for name, body in prebuilts.items():
        keys = {
            "name",
            "version",
            "url",
            "sha256",
            "member",
            "member_sha256",
            "installed",
        }
        if not isinstance(body, dict) or set(body) != keys or body["name"] != name:
            raise LockError(f"npm prebuilt {name!r} is exactly {sorted(keys)}")
        _object(
            {k: body[k] for k in ("name", "version", "url", "sha256")},
            "npm-prebuilt",
            f"npm prebuilt {name}",
        )
        if not SHA256_RE.fullmatch(str(body["member_sha256"])):
            raise LockError(f"npm prebuilt {name}: member_sha256 is not a sha256")
        for key in ("member", "installed"):
            value = str(body[key])
            if (
                value.startswith("/")
                or ".." in value.split("/")
                or not re.fullmatch(r"[A-Za-z0-9_./@-]+", value)
            ):
                raise LockError(f"npm prebuilt {name}: {key} is not a relative path")
    for name, body in rust.items():
        keys = {
            "version",
            "target",
            "channel_manifest",
            "components",
            "tools",
            "crates",
        }
        if not isinstance(body, dict) or set(body) != keys:
            raise LockError(f"rust set {name!r} is exactly {sorted(keys)}")
        manifest = _object(body["channel_manifest"], "rust", f"rust {name} manifest")
        if (
            manifest[2]
            != f"https://static.rust-lang.org/dist/channel-rust-{body['version']}.toml"
        ):
            raise LockError(
                f"rust {name}: the channel manifest is channel-rust-{body['version']}.toml"
            )
        components = [
            _object(e, "rust", f"rust {name} components") for e in body["components"]
        ]
        if sorted(c[0] for c in components) != ["cargo", "rust-std", "rustc"]:
            raise LockError(
                f"rust {name}: components are exactly rustc, cargo and rust-std"
            )
        for collection in ("tools", "crates"):
            for entry in body[collection]:
                crate, version, url, _ = _object(
                    entry, "crate", f"rust {name} {collection}"
                )
                if (
                    url
                    != f"https://static.crates.io/crates/{crate}/{crate}-{version}.crate"
                ):
                    raise LockError(
                        f"rust {name}: {url} is not {crate} {version}'s crate URL"
                    )
        if not body["tools"] or not body["crates"]:
            raise LockError(f"rust {name} lists tools and crates")
    firmware = document.get("firmware", {})
    if not isinstance(firmware, dict):
        raise LockError("firmware is an object")
    for name, body in firmware.items():
        validate_sev_firmware(name, body)
    for cls, body in classes.items():
        expected = set(CLASS_KEYS) | {"debs", "wheelhouses", "npm_prebuilts"}
        if (
            not NAME_RE.fullmatch(cls)
            or not isinstance(body, dict)
            or set(body) - {"rust", "firmware", "gpu_profiles"} != expected
        ):
            raise LockError(
                f"class {cls!r} is exactly {sorted(expected)} (+ rust, firmware, gpu_profiles)"
            )
        if body["tee_type"] not in {"tdx", "sev-snp"} or body["compute_type"] not in {
            "cpu",
            "gpu",
        }:
            raise LockError(f"class {cls}: bad tee_type or compute_type")
        if (body["compute_type"] == "gpu") != isinstance(body["gpu_profile"], str):
            raise LockError(
                f"class {cls}: a gpu class names its gpu_profile, a cpu class none"
            )
        if "gpu_profiles" in body:
            validate_gpu_profiles(cls, body)
        if not isinstance(body["debs"], list):
            raise LockError(f"class {cls}: debs is a list")
        seen = set()
        for entry in body["debs"]:
            name = _object(entry, "deb", f"class {cls} debs")[0]
            if name in seen:
                raise LockError(f"class {cls} names deb {name} twice")
            seen.add(name)
        for key, pool in (("wheelhouses", houses), ("npm_prebuilts", prebuilts)):
            if not isinstance(body[key], list) or any(k not in pool for k in body[key]):
                raise LockError(f"class {cls}: {key} names an undefined set")
        if "rust" in body and body["rust"] not in rust:
            raise LockError(f"class {cls}: rust names an undefined set")
        if "firmware" in body:
            names = body["firmware"]
            if (
                not isinstance(names, list)
                or not names
                or any(n not in firmware for n in names)
            ):
                raise LockError(f"class {cls}: firmware names an undefined release")
            if body["tee_type"] != "sev-snp":
                raise LockError(f"class {cls}: SEV firmware is for sev-snp classes")
            # Every installed name across the class's releases, so no CPU model range has two pins.
            installed = [
                path for n in names for path in sev_firmware_installed(firmware[n])
            ]
            if len(installed) != len(set(installed)):
                raise LockError(f"class {cls} installs one firmware path twice")
    selectors = [tuple(body[k] for k in CLASS_KEYS) for body in classes.values()]
    if len(selectors) != len(set(selectors)):
        raise LockError("two classes have one selector")
    objects = [o for cls in classes for o in class_objects(document, cls, checked=True)]
    del objects
    return document


def load(path: str | os.PathLike) -> dict:
    try:
        document = json.loads(Path(path).read_bytes())
    except (OSError, ValueError) as exc:
        raise LockError(f"cannot read the build-inputs lock {path}: {exc}") from exc
    return validate(document)


def validate_gpu_profiles(cls: str, body: dict) -> None:
    """``gpu_profiles``: the GPU layouts of one host image, when it carries more than one.

    Sorted, at least two, among them the class's own ``gpu_profile``. The signed L0 document of a
    boot names the layout the host uses.
    """

    profiles = body["gpu_profiles"]
    if (
        not isinstance(profiles, list)
        or len(profiles) < 2
        or any(
            not isinstance(item, str) or not NAME_RE.fullmatch(item)
            for item in profiles
        )
        or profiles != sorted(set(profiles))
        or body["gpu_profile"] not in profiles
    ):
        raise LockError(
            f"class {cls}: gpu_profiles is a sorted list of at least two profiles, "
            "among them the class's gpu_profile"
        )


def class_gpu_profiles(document: dict, cls: str) -> tuple[str, ...]:
    """Every GPU layout of a class's image; one for most GPU classes, none for a CPU class."""

    body = document["classes"][cls]
    if body["gpu_profile"] is None:
        return ()
    return tuple(body.get("gpu_profiles") or (body["gpu_profile"],))


def select_class(
    document: dict,
    *,
    tee_type: str,
    compute_type: str,
    gpu_profile: str | None,
    ubuntu_release: str | None = None,
) -> str:
    """The class of one build; any other combination is refused by name."""

    profile = gpu_profile or None
    for cls, body in document["classes"].items():
        if (body["tee_type"], body["compute_type"], body["gpu_profile"]) == (
            tee_type,
            compute_type,
            profile,
        ):
            if ubuntu_release is not None and body["ubuntu_release"] != ubuntu_release:
                raise LockError(
                    f"the build-inputs lock's class {cls} is Ubuntu {body['ubuntu_release']}, not {ubuntu_release}"
                )
            return cls
    covered = ", ".join(
        f"{cls} ({b['tee_type']}/{b['compute_type']}{'/' + b['gpu_profile'] if b['gpu_profile'] else ''})"
        for cls, b in sorted(document["classes"].items())
    )
    raise LockError(
        f"L0 class {tee_type}/{compute_type}{'/' + profile if profile else ''} has no row in the build-inputs "
        f"lock: a locked build covers only {covered}"
    )


def class_objects(
    document: dict, cls: str, *, checked: bool = False
) -> list[LockObject]:
    """Every pinned object of a class with its staging path below the stage directory."""

    body = document["classes"][cls]
    objects: list[LockObject] = []
    for entry in body["debs"]:
        name, version, url, digest = (
            entry["name"],
            entry["version"],
            entry["url"],
            entry["sha256"],
        )
        objects.append(
            LockObject(
                "deb", name, version, url, digest, f"debs/{url.rsplit('/', 1)[1]}"
            )
        )
    for house in body["wheelhouses"]:
        for entry in document["wheelhouses"][house]["wheels"]:
            objects.append(
                LockObject(
                    "wheel",
                    entry["name"],
                    entry["version"],
                    entry["url"],
                    entry["sha256"],
                    f"wheels/{house}/{entry['url'].rsplit('/', 1)[1]}",
                )
            )
    for name in body["npm_prebuilts"]:
        entry = document["npm_prebuilts"][name]
        objects.append(
            LockObject(
                "npm-prebuilt",
                name,
                entry["version"],
                entry["url"],
                entry["sha256"],
                f"npm/{entry['url'].rsplit('/', 1)[1]}",
            )
        )
    for name in body.get("firmware", []):
        entry = document["firmware"][name]
        objects.append(
            LockObject(
                "sev-firmware",
                name,
                entry["version"],
                entry["url"],
                entry["sha256"],
                f"firmware/{entry['url'].rsplit('/', 1)[1]}",
            )
        )
    if "rust" in body:
        rust = document["rust"][body["rust"]]
        for entry in [rust["channel_manifest"], *rust["components"]]:
            objects.append(
                LockObject(
                    "rust",
                    entry["name"],
                    entry["version"],
                    entry["url"],
                    entry["sha256"],
                    f"rust/{entry['url'].rsplit('/', 1)[1]}",
                )
            )
        for entry in [*rust["tools"], *rust["crates"]]:
            objects.append(
                LockObject(
                    "crate",
                    entry["name"],
                    entry["version"],
                    entry["url"],
                    entry["sha256"],
                    f"crates/{entry['url'].rsplit('/', 1)[1]}",
                )
            )
    if checked:
        # One staging path per object; a URL two wheelhouses share (one wheel for two interpreters) has one digest.
        paths = [o.relpath for o in objects]
        if len(paths) != len(set(paths)):
            raise LockError(f"class {cls} names one staging path twice")
        digests: dict[str, str] = {}
        for obj in objects:
            if digests.setdefault(obj.url, obj.sha256) != obj.sha256:
                raise LockError(f"class {cls} pins {obj.url} with two digests")
            if obj.kind != "wheel" and sum(o.url == obj.url for o in objects) > 1:
                raise LockError(f"class {cls} names {obj.url} twice")
    return objects


def parse_mirror(mirror: str) -> tuple[str, str]:
    """(base URL, host) of a mirror: http(s)://host[:port], no path."""

    match = MIRROR_RE.fullmatch(mirror or "")
    if match is None:
        raise LockError("--mirror must be http(s)://HOST[:PORT] with no path")
    return mirror, match.group(1)


def mirror_url(url: str, mirror: str | None) -> str:
    """The URL a build fetches: the canonical one, or its mirror form under the origin's fixed prefix."""

    if mirror is None:
        return url
    base, _ = parse_mirror(mirror)
    for origin, prefix in MIRROR_PREFIXES.items():
        if url.startswith(origin):
            return base + prefix + url[len(origin) :]
    raise LockError(
        f"{url} has no mirror prefix: the fetcher refuses a URL outside the mirror's locations"
    )


def snapshot_base(document: dict, mirror: str | None) -> str:
    return mirror_url(document["apt_snapshot"]["url"], mirror)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise LockError(
            f"{req.full_url} redirected ({code}) to {newurl}: a mirror fetch follows no redirect"
        )


def sha256_file(path: str | os.PathLike) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_beside_lock(obj: LockObject, path: Path, beside, log) -> None:
    if beside is None:
        raise LockError(f"refusing {obj.label}: the lock's directory is not known")
    source = Path(beside) / obj.url[len(BESIDE_LOCK) :]
    if source.is_symlink() or not source.is_file():
        raise LockError(f"refusing {obj.label}: {source} is not a regular file")
    data = source.read_bytes()
    got = hashlib.sha256(data).hexdigest()
    if got != obj.sha256:
        raise LockError(
            f"refusing {obj.label}: {source} has sha256 {got}, the lock pins {obj.sha256}"
        )
    path.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
    path.write_bytes(data)
    log(f"[l0-lock] BESIDE {source.name} bytes={len(data)} sha256={got} OK ({obj.label})")


def fetch_objects(
    document: dict,
    cls: str,
    dest: str | os.PathLike,
    *,
    mirror: str | None = None,
    beside: str | os.PathLike | None = None,
    opener=None,
    log=print,
) -> None:
    """Fetch every object of a class into dest/<relpath>, each sha256-checked; refuse the first mismatch.

    ``beside`` is the lock's own directory, for the packages that lie there.
    """

    dest = Path(dest)
    if dest.exists() or dest.is_symlink():
        raise LockError(f"{dest} exists: the staging directory is created fresh")
    if opener is None:
        opener = (
            urllib.request.build_opener(_NoRedirect)
            if mirror is not None
            else urllib.request.build_opener()
        )
    objects = class_objects(document, cls, checked=True)
    dest.mkdir(mode=0o755)
    # The system wheelhouse directory /etc/pip.conf names always exists (empty for a class without one).
    (dest / "wheels" / "pccs-admin").mkdir(mode=0o755, parents=True)
    for obj in objects:
        path = dest / obj.relpath
        if obj.url.startswith(BESIDE_LOCK):
            _copy_beside_lock(obj, path, beside, log)
            continue
        target_url = mirror_url(obj.url, mirror)
        path.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".partial")
        digest = hashlib.sha256()
        size = 0
        try:
            with opener.open(target_url, timeout=600) as response, open(
                partial, "xb"
            ) as output:
                status = getattr(response, "status", 200)
                if status != 200:
                    raise LockError(f"{target_url}: HTTP {status}")
                for chunk in iter(lambda: response.read(1 << 20), b""):
                    digest.update(chunk)
                    output.write(chunk)
                    size += len(chunk)
        except OSError as exc:
            partial.unlink(missing_ok=True)
            raise LockError(f"refusing {obj.label}: {target_url}: {exc}") from exc
        except LockError:
            partial.unlink(missing_ok=True)
            raise
        got = digest.hexdigest()
        log(
            f"[l0-lock] FETCH {target_url} status={status} bytes={size} sha256={got} "
            f"{'OK' if got == obj.sha256 else 'MISMATCH'} ({obj.label})"
        )
        if got != obj.sha256:
            partial.unlink(missing_ok=True)
            raise LockError(
                f"refusing {obj.label}: {target_url} has sha256 {got}, the lock pins {obj.sha256}"
            )
        partial.replace(path)
    log(
        f"[l0-lock] staged {len(objects)} objects of class {cls} in {dest} "
        f"({'mirror ' + mirror if mirror else 'canonical URLs'})"
    )


def verify_staged(
    document: dict, cls: str, stage: str | os.PathLike = STAGE_DIR
) -> list[LockObject]:
    """Re-check every staged object of a class against the lock (before any package is installed)."""

    stage = Path(stage)
    objects = class_objects(document, cls, checked=True)
    for obj in objects:
        path = stage / obj.relpath
        if path.is_symlink() or not path.is_file():
            raise LockError(
                f"refusing {obj.label}: {path} is not a staged regular file"
            )
        got = sha256_file(path)
        if got != obj.sha256:
            raise LockError(
                f"refusing {obj.label}: staged {path} has sha256 {got}, the lock pins {obj.sha256}"
            )
    return objects


SEV_FIRMWARE_MAX_BYTES = 4 << 20


def sev_firmware_member(zip_path: str | os.PathLike, entry: dict) -> bytes:
    """The pinned .sbin member of a staged (already sha256-checked) AMD SEV firmware zip.

    Read into memory by name; it must hash to member_sha256 and carry the pinned version in its PSP
    image header ("$PS1" at 10h; build, minor, major at 60h, 61h, 63h). The PSP checks AMD's signature.
    """

    name = entry["name"]
    try:
        with zipfile.ZipFile(zip_path) as archive:
            try:
                info = archive.getinfo(entry["member"])
            except KeyError as exc:
                raise LockError(
                    f"SEV firmware {name}: the zip has no member {entry['member']}"
                ) from exc
            if info.is_dir() or info.file_size > SEV_FIRMWARE_MAX_BYTES:
                raise LockError(
                    f"SEV firmware {name}: the member is not a bounded file"
                )
            data = archive.read(info)
    except (OSError, zipfile.BadZipFile) as exc:
        raise LockError(f"SEV firmware {name}: cannot read {zip_path}: {exc}") from exc
    digest = hashlib.sha256(data).hexdigest()
    if digest != entry["member_sha256"]:
        raise LockError(
            f"SEV firmware {name}: member sha256 {digest}, the lock pins {entry['member_sha256']}"
        )
    pin = sev_firmware_pin(entry)
    if (
        len(data) < 0x100
        or data[0x10:0x14] != b"$PS1"
        or (data[0x63], data[0x61], data[0x60])
        != (pin["api_major"], pin["api_minor"], pin["build"])
    ):
        raise LockError(
            f"SEV firmware {name}: the image header does not carry version {entry['version']}"
        )
    return data


# The firmware loader's search order (drivers/base/firmware_loader/main.c fw_path): every directory
# uncompressed, then .zst, then .xz. The ccp driver asks for the specific model name before the subset
# name (sev-dev.c sev_get_firmware), so those files would load instead of the pin.
SEV_FIRMWARE_SUFFIXES = ("", ".zst", ".xz")
FIRMWARE_ROOTS = ("usr/lib/firmware", "lib/firmware")


def sev_firmware_preempting_paths(entry: dict, kernel_releases: list[str]) -> list[str]:
    """Every image path the kernel would load before the pin, on any CPU model one of the pin's subset names
    covers (each installed name in turn: the release's own, then ``also_installed``)."""

    directories = [
        *(f"updates/{release}" for release in kernel_releases),
        "updates",
        *kernel_releases,
        "",
    ]
    paths = []
    for installed in sev_firmware_installed(entry):
        pin = sev_firmware_pin(entry, installed)
        family, nibble = pin["cpu_family"], pin["cpu_model_high_nibble"]
        subset = installed.rsplit("/", 1)[1]
        specific = [
            f"amd_sev_fam{family:02x}h_model{(nibble << 4) | low:02x}h.sbin"
            for low in range(16)
        ]
        for root in FIRMWARE_ROOTS:
            for directory in directories:
                base = f"{root}/{directory}/amd" if directory else f"{root}/amd"
                for name in specific:
                    paths.extend(
                        f"{base}/{name}{suffix}" for suffix in SEV_FIRMWARE_SUFFIXES
                    )
            # Only the uncompressed subset name in updates/<release> comes before the pin.
            paths.extend(
                f"{root}/updates/{release}/amd/{subset}" for release in kernel_releases
            )
    return paths


def _member_path(name: str) -> str:
    name = name.strip().lstrip("./").lstrip("/")
    return "usr/" + name if name.startswith("lib/") else name


def check_sev_firmware_image(
    document: dict,
    cls: str,
    root: str | os.PathLike = "/",
    *,
    initrd_listings: list[list[str]] = (),
    cmdline_texts: list[str] = (),
) -> list[str]:
    """The finished image loads the pin and nothing else for the CPUs the pin covers; refuse otherwise.

    Checks the installed file, every preempting path in the root and the initrds, and that no kernel
    command line sets firmware_class.path. Returns the checked paths.
    """

    root = Path(root)
    names = document["classes"][cls].get("firmware", [])
    if not names:
        return []
    modules = root / "usr/lib/modules"
    releases = (
        sorted(p.name for p in modules.iterdir() if p.is_dir())
        if modules.is_dir()
        else []
    )
    for text in cmdline_texts:
        if "firmware_class.path" in text:
            raise LockError(
                "a kernel command line source sets firmware_class.path, which the loader searches before "
                "the pinned SEV firmware"
            )
    checked = []
    for name in names:
        entry = document["firmware"][name]
        paths = sev_firmware_installed(entry)
        for path in paths:
            installed = root / path
            if installed.is_symlink() or not installed.is_file():
                raise LockError(f"SEV firmware {name}: {path} is not a regular file")
            if sha256_file(installed) != entry["member_sha256"]:
                raise LockError(f"SEV firmware {name}: {path} is not the pinned member")
        preempting = sev_firmware_preempting_paths(entry, releases)
        present = [path for path in preempting if os.path.lexists(root / path)]
        if present:
            raise LockError(
                f"SEV firmware {name}: the kernel would load {present[0]} before the pin "
                f"({len(present)} such files in the image)"
            )
        for listing in initrd_listings:
            members = {_member_path(member) for member in listing if member.strip()}
            for path in paths:
                if path not in members:
                    raise LockError(
                        f"SEV firmware {name}: an initrd does not carry {path}"
                    )
            shadowing = sorted(members & {_member_path(path) for path in preempting})
            if shadowing:
                raise LockError(
                    f"SEV firmware {name}: an initrd carries {shadowing[0]}, which the kernel would load "
                    "before the pin"
                )
        checked.extend(paths)
    return checked


def snapshot_sources(text: str, *, target: str, accept: tuple[str, ...]) -> str:
    """The deb822 ubuntu.sources with every URIs value (each one of ``accept``) replaced by ``target``."""

    out, count = [], 0
    for line in text.splitlines(keepends=True):
        match = re.match(r"^URIs:[ \t]*(\S+)[ \t]*(\r?\n)?$", line)
        if line.startswith("URIs:") and match is None:
            raise LockError(
                f"ubuntu.sources: unsupported URIs line {line.strip()!r} (one URI per stanza)"
            )
        if match:
            if match.group(1).rstrip("/") not in accept:
                raise LockError(
                    f"ubuntu.sources names {match.group(1)}: lock mode rewrites only {', '.join(accept)}"
                )
            line = f"URIs: {target}{match.group(2) or ''}"
            count += 1
        out.append(line)
    if count == 0:
        raise LockError("ubuntu.sources has no URIs line")
    return "".join(out)


def inrelease_list_name(base: str, suite: str) -> str:
    """apt's /var/lib/apt/lists file name of a suite's InRelease under base (URItoFileName)."""

    parsed = urllib.parse.urlsplit(f"{base.rstrip('/')}/dists/{suite}/InRelease")
    name = parsed.netloc + parsed.path
    if not re.fullmatch(r"[A-Za-z0-9.:/-]+", name):
        raise LockError(f"{name}: a character apt would quote")
    return name.replace("/", "_")


def check_inreleases(
    document: dict, base: str, lists_dir: str | os.PathLike = "/var/lib/apt/lists"
) -> None:
    """After apt update: each suite's InRelease apt authenticated is the lock's bytes."""

    for suite, want in sorted(document["apt_snapshot"]["inrelease_sha256"].items()):
        path = Path(lists_dir) / inrelease_list_name(base, suite)
        if path.is_symlink() or not path.is_file():
            raise LockError(f"no InRelease {path} for {suite} after apt update")
        got = sha256_file(path)
        if got != want:
            raise LockError(
                f"{suite} InRelease sha256 {got} differs from the lock's {want}"
            )
        print(f"  ✓ {suite} InRelease = the lock's {want}")


def check_installed(document: dict, cls: str, runner=subprocess.run) -> None:
    """Every locked deb of the class is installed at its lock version (dpkg-query -W), and a package of
    our own is held there as well (``hi``)."""

    debs = document["classes"][cls]["debs"]
    if not debs:
        return
    names = [entry["name"] for entry in debs]
    result = runner(
        [
            "dpkg-query",
            "-W",
            "-f=${Package}\\t${Version}\\t${db:Status-Abbrev}\\n",
            *names,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    seen = {}
    for line in result.stdout.splitlines():
        fields = line.split("\t")
        if len(fields) == 3:
            seen[fields[0]] = (fields[1], fields[2].strip())
    wrong = [
        f"{e['name']} {seen.get(e['name'], ('absent', ''))[0]} (lock {e['version']})"
        for e in debs
        if seen.get(e["name"])
        != (e["version"], "hi" if e["url"].startswith(BESIDE_LOCK) else "ii")
    ]
    if wrong:
        raise LockError(
            "locked debs are not installed at their lock versions: " + "; ".join(wrong)
        )
    print(f"  ✓ {len(debs)} locked debs installed at their lock versions")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="the L0 build-inputs lock")
    sub = parser.add_subparsers(dest="command", required=True)
    for command in (
        "class",
        "gpu-profiles",
        "fetch",
        "check-installed",
        "sources",
        "check-sev-firmware",
    ):
        p = sub.add_parser(command)
        p.add_argument("--lock", required=True)
        if command in ("class", "fetch"):
            p.add_argument("--tee-type", required=True)
            p.add_argument("--compute-type", required=True)
            p.add_argument("--gpu-profile", default="")
        if command == "fetch":
            p.add_argument("--dest", required=True)
            p.add_argument("--mirror")
        if command in ("gpu-profiles", "check-installed", "check-sev-firmware"):
            p.add_argument("--class", dest="cls", required=True)
        if command == "check-sev-firmware":
            p.add_argument("--root", default="/")
            p.add_argument("--initrd-listing", action="append", default=[])
            p.add_argument("--cmdline-file", action="append", default=[])
        if command == "sources":
            p.add_argument("--file", required=True)
            p.add_argument("--mirror")
    p = sub.add_parser("mirror-host")
    p.add_argument("--mirror", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "mirror-host":
            print(parse_mirror(args.mirror)[1])
            return 0
        document = load(args.lock)
        if args.command in ("class", "fetch"):
            cls = select_class(
                document,
                tee_type=args.tee_type,
                compute_type=args.compute_type,
                gpu_profile=args.gpu_profile,
            )
            if args.command == "class":
                print(cls)
            else:
                if args.mirror is not None:
                    parse_mirror(args.mirror)
                fetch_objects(
                    document,
                    cls,
                    args.dest,
                    mirror=args.mirror,
                    beside=Path(args.lock).resolve().parent,
                )
        elif args.command == "gpu-profiles":
            if args.cls not in document["classes"]:
                raise LockError(f"no class {args.cls}")
            print(",".join(class_gpu_profiles(document, args.cls)))
        elif args.command == "check-installed":
            check_installed(document, args.cls)
        elif args.command == "check-sev-firmware":
            listings = [
                Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
                for path in args.initrd_listing
            ]
            texts = [
                Path(path).read_text(encoding="utf-8", errors="replace")
                for path in args.cmdline_file
                if Path(path).exists()
            ]
            for path in check_sev_firmware_image(
                document,
                args.cls,
                args.root,
                initrd_listings=listings,
                cmdline_texts=texts,
            ):
                print(
                    f"  ✓ /{path} is the pinned SEV firmware; no file the kernel tries first exists "
                    f"(root and {len(listings)} initrds)"
                )
        else:
            # The build's end state: ubuntu.sources names the canonical snapshot, whatever the build fetched through.
            path = Path(args.file)
            accept = (document["apt_snapshot"]["url"],)
            if args.mirror is not None:
                accept += (snapshot_base(document, args.mirror),)
            text = snapshot_sources(
                path.read_text(encoding="utf-8"),
                target=document["apt_snapshot"]["url"],
                accept=accept,
            )
            path.write_text(text, encoding="utf-8")
            print(f"  ✓ {path} names {document['apt_snapshot']['url']}")
    except LockError as exc:
        print(f"build-inputs lock: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
