"""The build-step Dockerfiles reach the snapshot archive through its https redirect.

snapshot.ubuntu.com answers every http request with a 301 to https, and the four bare bases carry no CA
bundle, so each Dockerfile turns TLS peer verification off for that one host while apt runs. These cases
keep the relaxation scoped: one host, apt's signature checking untouched (Signed-By, no trusted or
insecure-repository switch), and the snippet removed with the package lists.
"""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOCKERFILES = (
    "firmware/Dockerfile.edk2-toolchain",
    "guest-tools/kernel/Dockerfile.kernel-7.0.0-30",
    "guest-tools/kernel/Dockerfile.kernel-hwe-7.0.0-28",
    "guest-tools/tdx-measure/Dockerfile.qemu-acpi-dump-snp",
)
SNIPPET = "/etc/apt/apt.conf.d/99chutes-snapshot-signed-only"
SCOPED = (
    'Acquire::https::snapshot.ubuntu.com::Verify-Peer "false";',
    'Acquire::https::snapshot.ubuntu.com::Verify-Host "false";',
)


def _code(name):
    """The Dockerfile without its comment lines (the comments explain the relaxation in prose)."""
    text = (ROOT / name).read_text()
    return "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith("#")
    )


@pytest.mark.parametrize("name", DOCKERFILES)
def test_tls_verification_is_off_for_the_snapshot_host_only(name):
    code = _code(name)
    for setting in SCOPED:
        assert code.count(setting) == 1, setting
    # no global relaxation, no other host
    assert "Acquire::https::Verify" not in code
    assert code.count("Verify-Peer") == 1 and code.count("Verify-Host") == 1


@pytest.mark.parametrize("name", DOCKERFILES)
def test_apt_signature_checking_stays_on(name):
    code = _code(name)
    assert "Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg" in code
    for switch in (
        "trusted=yes",
        "AllowInsecureRepositories",
        "AllowUnauthenticated",
        "allow-unauthenticated",
        "AllowDowngradeToInsecureRepositories",
    ):
        assert switch not in code, switch


@pytest.mark.parametrize("name", DOCKERFILES)
def test_the_snippet_is_written_before_the_update_and_removed_with_the_lists(name):
    code = _code(name)
    written = code.index(f"> {SNIPPET}")
    assert written < code.index("apt-get update") < code.index("apt-get install")
    removed = code.index(f"rm -rf /var/lib/apt/lists/* {SNIPPET}")
    assert removed > code.index("apt-get install")
    assert code.count(SNIPPET) == 2


@pytest.mark.parametrize("name", DOCKERFILES)
def test_the_stated_integrity_basis_is_what_is_pinned(name):
    """The comments state the basis as pinned: the Signed-By keyring authenticates InRelease,
    whose hashes chain to every index and package at
    the pinned snapshot; only the named tools carry exact versions, and the rest of each closure
    (every package of the SEV-SNP dump image, which names no version) is fixed by the snapshot.
    """
    text = " ".join(
        line.lstrip("# ").strip()
        for line in (ROOT / name).read_text().splitlines()
        if line.lstrip().startswith("#")
    )
    assert (
        "the Signed-By keyring authenticates InRelease, whose hashes chain to every index and "
        "package at the pinned snapshot;"
    ) in text
    assert "is installed at the exact version given as a build argument" not in text
    versioned = (
        "the named tools are installed at exact versions; the rest of the closure is fixed by "
        "the snapshot."
    )
    install = _code(name).split("apt-get install", 1)[1].split("apt-get clean", 1)[0]
    if name.endswith("Dockerfile.qemu-acpi-dump-snp"):
        # The dump image installs its build dependencies without a version.
        assert "=${" not in install and "=" not in install.replace("--yes", "")
        assert (
            "this image names no package version, so its packages and their whole closure "
            "are fixed by the snapshot"
        ) in text
        assert versioned not in text
    else:
        # The versioned images pin their named tools by required build arguments.
        assert "=${" in install
        assert versioned in text


TOOLCHAIN_DOCKERFILES = DOCKERFILES[:3]
INSTALL_TIME_FILES = (
    "/var/log/dpkg.log",
    "/var/log/alternatives.log",
    "/var/log/apt/history.log",
    "/var/log/apt/term.log",
    "/var/log/apt/eipp.log.xz",
    "/var/cache/ldconfig/aux-cache",
)


def _args(name):
    """The build arguments beside a toolchain Dockerfile: NAME=VALUE lines, # comments."""
    values = {}
    for line in (ROOT / f"{name}.args").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        key, value = line.split("=", 1)
        assert key not in values, key
        values[key] = value
    return values


@pytest.mark.parametrize("name", TOOLCHAIN_DOCKERFILES)
def test_the_build_arguments_give_every_required_argument_and_the_snapshot_time(name):
    import calendar
    import re
    import time

    code = _code(name)
    required = set(re.findall(r"^ARG ([A-Z0-9_]+)$", code, re.M))
    values = _args(name)
    assert set(values) == required | {"SOURCE_DATE_EPOCH"}
    assert all(values.values())
    (snapshot,) = re.findall(r"^ARG SNAPSHOT=(\d{8}T\d{6}Z)$", code, re.M)
    epoch = calendar.timegm(time.strptime(snapshot, "%Y%m%dT%H%M%SZ"))
    assert values["SOURCE_DATE_EPOCH"] == str(epoch)


@pytest.mark.parametrize("name", TOOLCHAIN_DOCKERFILES)
def test_the_install_layer_drops_the_files_that_record_the_install_time(name):
    code = _code(name).replace("\\\n", " ")
    install = code.split("apt-get install", 1)[1]
    removal = install.split("rm -f ", 1)[1].split(";", 1)[0].split()
    assert set(INSTALL_TIME_FILES) <= set(removal)
