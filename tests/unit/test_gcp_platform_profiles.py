"""GCP per-shape platform profiles and the UEFI-defaults era.

The committed profiles and era are re-derived, byte for byte, from the raw logs committed beside
them (``tests/fixtures/gcp_platform_profiles/``: three recorded CCELs (``study-raw-log``
observations), never regenerated, and the raw logs of the stock VMs, pinned by
``SHA256SUMS``); their status is derived from the stock records, never stored; image confirmations
never touch a hashed input.
"""

import base64
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "guest-tools/scripts/gcp-platform-profile.py"
PROFILES_ROOT = REPO_ROOT / "guest-tools/gcp-platform-profiles"
FIXTURES = REPO_ROOT / "tests/fixtures/gcp_platform_profiles"

# The hashes of the three recorded raw logs (``study-raw-log`` observations; 262 144 bytes each).
RAW_LOGS = {
    "tdx-ubuntu-1.ccel": "4f27010864ab9e6e9ab37e7182adb6853da981393451180db5a3d2ed48a664d1",
    "gcpred-tdx-var-s8.ccel": "edcd5e0373a2d34c4bbbae8887a1ca2326fed881af30a9e10d827fe553f3bcd6",
    "gcpred-tdx-var-s22.ccel": "365e52759b91f6c5079233157230d386d35c8219e48e59a78e1e9e815e8f1a9b",
}
# The stock captures: one raw log per stock VM whose observations the
# committed stock records carry -- a TDX VM's CCEL (its profile's and the era's observations), a
# SEV-SNP VM's vTPM log (the era's) -- named per VM and pinned in SHA256SUMS. The TDX VMs booted
# Canonical's ubuntu-2404-noble-amd64-v20260918 (Secure Boot off and on, zones a and b), the
# "none" VMs rocky-linux-10-v20260910 (no initial Secure Boot state, Secure Boot off).
STOCK_LOGS = {
    "stock-none-a.ccel": "8e0c0bd5af7cc6e8ff2300d736fb79b4ee7af023f67ec2937e16d7040ae30a04",
    "stock-none-b.ccel": "8e0c0bd5af7cc6e8ff2300d736fb79b4ee7af023f67ec2937e16d7040ae30a04",
    "stock-snp2-a.tpmlog": "83ea4ad18ec6d65a54efa0e2ef3a5fe249a1ce209af423843e4ee25736d3a7d5",
    "stock-snp2-b.tpmlog": "83ea4ad18ec6d65a54efa0e2ef3a5fe249a1ce209af423843e4ee25736d3a7d5",
    "stock-snp4-a.tpmlog": "291e178c2f5993752fee99d87d7825cfd92f14db3c4bdab3fd537755a0f5b9d1",
    "stock-snp4-b.tpmlog": "291e178c2f5993752fee99d87d7825cfd92f14db3c4bdab3fd537755a0f5b9d1",
    "stock-tdx4-a-off.ccel": "4f27010864ab9e6e9ab37e7182adb6853da981393451180db5a3d2ed48a664d1",
    "stock-tdx4-a-on.ccel": "bab548fdeb4c93b934eb647439be1d0a31ef8834ccff22997095334f919a0a87",
    "stock-tdx4-b-off.ccel": "4f27010864ab9e6e9ab37e7182adb6853da981393451180db5a3d2ed48a664d1",
    "stock-tdx4-b-on.ccel": "bab548fdeb4c93b934eb647439be1d0a31ef8834ccff22997095334f919a0a87",
    "stock-tdx8-a-off.ccel": "11dfb71bb2ea1bbcc4c592757b02091608fa03a9d83831ba3e30a615785ce0ba",
    "stock-tdx8-a-on.ccel": "30bb6bf5428f30df457e3a9b9fae2e4ba4e3eff7a7aa7bc04f33e1ff45b76bce",
    "stock-tdx8-b-off.ccel": "11dfb71bb2ea1bbcc4c592757b02091608fa03a9d83831ba3e30a615785ce0ba",
    "stock-tdx8-b-on.ccel": "30bb6bf5428f30df457e3a9b9fae2e4ba4e3eff7a7aa7bc04f33e1ff45b76bce",
}
# The one-data-disk captures: one CCEL per stock VM booted with one blank 20 GB
# pd-balanced NVMe data disk attached at create (Canonical's ubuntu-2404-noble-amd64-v20260918,
# Secure Boot off), each bound to its TD quote; the pd1 profiles' observations.
PD1_STOCK_LOGS = {
    "pd1spike-tdx4-b.ccel": "49a12e03bce309869cf8810ba2cde9f17cdcbfa1bc759143ce4b4889bdc467b1",
    "pd1spike2-tdx4-a-d1.ccel": "49a12e03bce309869cf8810ba2cde9f17cdcbfa1bc759143ce4b4889bdc467b1",
    "pd1spike2-tdx4-a-d2.ccel": "49a12e03bce309869cf8810ba2cde9f17cdcbfa1bc759143ce4b4889bdc467b1",
    "pd1spike-tdx8-a.ccel": "8659ff685578c5095154a66e1fde1421e6655ddb62d872104d2ad9da5a8a46d1",
    "pd1spike-tdx8-b.ccel": "8659ff685578c5095154a66e1fde1421e6655ddb62d872104d2ad9da5a8a46d1",
}
# The one-data-disk captures' c3-standard-4 boot (us-central1-a) whose host served another ACPI
# generation: the observation of the ACPI variant profile tdx-c3-standard-4-acpi2-pd1.
PLACEMENT_VARIANT_LOGS = {
    "pd1spike-tdx4-a-acpi-variant.ccel": "834c5624d0ab1a586561b9c50fdde1222e7e8e193e9e05a508c8f1af959bb293",
}
# The ACPI captures: us-central1-c's c3 TDX hosts (firmware 624ac419..., FADT revision
# 6, DSDT \_SB.ADEN 1) served the acpi3 tables to every boot; the boots of one shape and topology
# were byte-identical, so one log each is committed (each boot is an observation). One stock boot
# per acpi3 profile in us-central1-a (on Google's build 624ac419 as well) logged the same
# committed bytes: each record's one zone-a observation.
ACPI3_LOGS = {
    "acpivar-tdx4-c.ccel": "53b5d8128a68513419462aba193257b48a5c728b0e1cc6f12deb8f4ff7c69ff7",
    "acpivar-tdx4-c-pd1.ccel": "8701e0b8c1385547373c47d4dc4e7ad4ae455e0ce8280c8985b9f1ffed3914b1",
    "acpivar-tdx8-c.ccel": "96869303abf486389284b727a4ab488b4d39eaf37afcb64ee14c20df51a58f82",
    "acpivar-tdx8-c-pd1.ccel": "959f7f7adeb11447154f7d4892baa1b14699d85f61de0291aa496a8e23919b60",
}
# The captures of 2026-12-11: c3 TDX hosts on Google's build 0ab78da0... (MRTD 8fd75eca...,
# endorsed 2026-10-02) served a fourth ACPI generation (FADT revision 6; DSDT revision 2 with
# \_SB.ADEN 1 and another PCI0 resource template; the firmware's own TPM SSDT rebuilt). Every boot of
# one shape and topology logged the same CCEL in each zone, so one log each is committed (each boot
# is an observation).
ACPI4_LOGS = {
    "acpi4-tdx4.ccel": "b34847fb1c02d402c114a212de3749b261e4c84a6a463557d33d68db7436b4a2",
    "acpi4-tdx4-pd1.ccel": "11bd03fb6a2292cd60074359b379bfa86caadee4db523b4ded52bb41accfd9bd",
    "acpi4-tdx8.ccel": "22ad91ee0b3c8488b316901c9c398b8737abdbde51362b61a4b94e95c8141e39",
    "acpi4-tdx8-pd1.ccel": "36f60570382d297510741b50703fb0b84a0f4df01d0d2ff8cbc9e03f09b6eae0",
}
# acpi4 profile -> its stock boots per VM zone (zone, boots), sorted by zone: those of 2026-12-11 and,
# for c3-standard-8, the us-central1-a boots of 2026-12-12 (ACPI4_LATER). Google's host registry lists
# every acpi4 host under us-central1-c, the hosts of the us-central1-a VMs included.
ACPI4_OBSERVATIONS = {
    "tdx-c3-standard-4-acpi4": [("us-central1-a", 6), ("us-central1-c", 3)],
    "tdx-c3-standard-4-acpi4-pd1": [("us-central1-a", 2), ("us-central1-c", 3)],
    "tdx-c3-standard-8-acpi4": [("us-central1-a", 2), ("us-central1-c", 3)],
    "tdx-c3-standard-8-acpi4-pd1": [("us-central1-a", 1), ("us-central1-c", 3)],
}
# The acpi4 observations dated after 2026-12-11: (profile, zone) -> date
ACPI4_LATER = {
    ("tdx-c3-standard-8-acpi4", "us-central1-a"): "2026-12-12",
    ("tdx-c3-standard-8-acpi4-pd1", "us-central1-a"): "2026-12-12",
}
# The firmware build (SP800-155 record) each ACPI generation's stock boots ran
ACPI_VARIANT_FIRMWARE = {
    "acpi2": "53c558fe06714203",
    "acpi3": "624ac419f063f0d1",
    "acpi4": "0ab78da00e5151d5",
}
# The owner-VM data-volume layout: one stock boot per c3 shape in us-central1-a with boot +
# owner-os + one data disk (pd2); both hosts served the acpi3 tables (Google's build 624ac419). The
# observations of the two acpi3-pd2 profiles, which have no base pd2 profile (only the stock-
# qualifiable host generation is profiled). One stock boot per shape in us-central1-c
# logged the committed zone-a CCEL byte for byte, so each record has two zones and is stock-qualified.
PD2_STOCK_LOGS = {
    "pd2spike-tdx4-a.ccel": "f6e2953b0a76c21f241932fb4547275e0e58d774816fcc298b45423356dbf87d",
    "pd2spike-tdx8-a.ccel": "755008bfc01cb8713f785ac5513312e7ad092107fe600a82c049a4c989ca135e",
}
# pd2 profile -> (log, machine type, the acpi3-pd1 profile it extends by the second data disk)
PD2_PROFILE_SOURCES = {
    "tdx-c3-standard-4-acpi3-pd2": (
        "pd2spike-tdx4-a.ccel",
        "c3-standard-4",
        "tdx-c3-standard-4-acpi3-pd1",
    ),
    "tdx-c3-standard-8-acpi3-pd2": (
        "pd2spike-tdx8-a.ccel",
        "c3-standard-8",
        "tdx-c3-standard-8-acpi3-pd1",
    ),
}
# The boot-order variants: stock boots (ubuntu-2404-noble-amd64-v20260918, Secure Boot off,
# acpi3 hosts, Google's build 624ac419) of the two boot-order variants, in us-central1-a and -c, each
# zone's CCEL byte-identical: one log each is committed (each boot is an observation).
BOOT_ORDER_VARIANT_LOGS = {
    "a4-tdx4-pd2-attached.ccel": "11d7cdd47e051698733c87053d52de67d3d666d0e0c89f6071b9a265fccccd3b",
    "a4-tdx8-pd2-attached.ccel": "13639328ff258d02806cc1f2502108152bcf06ea5de6c1c06d94a8518f659b9c",
    "a4-tdx4-pd1-detached.ccel": "1b3762f1282bb0a4164c4259497ed12e35957b1aecf3355db0706f2f28811970",
    "a4-tdx8-pd1-detached.ccel": "6294183251618a390f9ab9cb0ca4a09615fe94159f9e1f420d8a3fd7fbc4519a",
    # acpi4 hosts (Google's build 0ab78da0), 2026-12-12: us-central1-c and us-east1-c, each boot's CCEL byte-identical
    "ovml-tdx4-acpi4-pd1-detached.ccel": "08237f4ec05da43492a202e54aa608d955711e34fd22996f4a34d0026a3b7a56",
    "ovml-tdx8-acpi4-pd1-detached.ccel": "e8cd91e3050150a9839b8fd1ebd3010e833a101532bf093422758d392c3eacf0",
}
# boot-order variant -> (log, machine type, layout, its create-time source profile, observations)
# (its ACPI generation is its profile id's: acpi3 on Google's build 624ac419, boots of 2026-11-01; acpi4 on 0ab78da0, 2026-12-12)
BOOT_ORDER_VARIANT_DATES = {"acpi3": "2026-11-01", "acpi4": "2026-12-12"}
BOOT_ORDER_VARIANT_SOURCES = {
    "tdx-c3-standard-4-acpi3-pd2-attached": (
        "a4-tdx4-pd2-attached.ccel",
        "c3-standard-4",
        "pd2-attached",
        "tdx-c3-standard-4-acpi3-pd2",
        [("us-central1-a",)] * 3 + [("us-central1-c",)],
    ),
    "tdx-c3-standard-8-acpi3-pd2-attached": (
        "a4-tdx8-pd2-attached.ccel",
        "c3-standard-8",
        "pd2-attached",
        "tdx-c3-standard-8-acpi3-pd2",
        [("us-central1-a",), ("us-central1-c",)],
    ),
    "tdx-c3-standard-4-acpi3-pd1-detached": (
        "a4-tdx4-pd1-detached.ccel",
        "c3-standard-4",
        "pd1-detached",
        "tdx-c3-standard-4-acpi3-pd1",
        [("us-central1-a",), ("us-central1-c",)],
    ),
    "tdx-c3-standard-8-acpi3-pd1-detached": (
        "a4-tdx8-pd1-detached.ccel",
        "c3-standard-8",
        "pd1-detached",
        "tdx-c3-standard-8-acpi3-pd1",
        [("us-central1-a",), ("us-central1-c",)],
    ),
    "tdx-c3-standard-4-acpi4-pd1-detached": (
        "ovml-tdx4-acpi4-pd1-detached.ccel",
        "c3-standard-4",
        "pd1-detached",
        "tdx-c3-standard-4-acpi4-pd1",
        [("us-central1-c",)] * 2 + [("us-east1-c",)] * 2,
    ),
    "tdx-c3-standard-8-acpi4-pd1-detached": (
        "ovml-tdx8-acpi4-pd1-detached.ccel",
        "c3-standard-8",
        "pd1-detached",
        "tdx-c3-standard-8-acpi4-pd1",
        [("us-central1-c",)] * 2 + [("us-east1-c",)] * 2,
    ),
}


def _acpi_generation(profile_id):
    """acpi<n> of tdx-<machine>-acpi<n>-<layout>."""
    return next(part for part in profile_id.split("-") if part.startswith("acpi"))


# variant profile -> (log, machine type, topology, variant, observations, base profile)
ACPI_VARIANT_SOURCES = {
    "tdx-c3-standard-4-acpi2-pd1": (
        "pd1spike-tdx4-a-acpi-variant.ccel",
        "c3-standard-4",
        "pd1",
        "acpi2",
        1,
        "tdx-c3-standard-4-pd1",
    ),
    "tdx-c3-standard-4-acpi3": (
        "acpivar-tdx4-c.ccel",
        "c3-standard-4",
        None,
        "acpi3",
        4,
        "tdx-c3-standard-4",
    ),
    "tdx-c3-standard-4-acpi3-pd1": (
        "acpivar-tdx4-c-pd1.ccel",
        "c3-standard-4",
        "pd1",
        "acpi3",
        3,
        "tdx-c3-standard-4-pd1",
    ),
    "tdx-c3-standard-8-acpi3": (
        "acpivar-tdx8-c.ccel",
        "c3-standard-8",
        None,
        "acpi3",
        3,
        "tdx-c3-standard-8",
    ),
    "tdx-c3-standard-8-acpi3-pd1": (
        "acpivar-tdx8-c-pd1.ccel",
        "c3-standard-8",
        "pd1",
        "acpi3",
        3,
        "tdx-c3-standard-8-pd1",
    ),
    **{
        profile_id: (
            log_name,
            machine_type,
            topology,
            "acpi4",
            sum(count for _zone, count in ACPI4_OBSERVATIONS[profile_id]),
            base_id,
        )
        for profile_id, (log_name, machine_type, topology, base_id) in {
            "tdx-c3-standard-4-acpi4": (
                "acpi4-tdx4.ccel",
                "c3-standard-4",
                None,
                "tdx-c3-standard-4",
            ),
            "tdx-c3-standard-4-acpi4-pd1": (
                "acpi4-tdx4-pd1.ccel",
                "c3-standard-4",
                "pd1",
                "tdx-c3-standard-4-pd1",
            ),
            "tdx-c3-standard-8-acpi4": (
                "acpi4-tdx8.ccel",
                "c3-standard-8",
                None,
                "tdx-c3-standard-8",
            ),
            "tdx-c3-standard-8-acpi4-pd1": (
                "acpi4-tdx8-pd1.ccel",
                "c3-standard-8",
                "pd1",
                "tdx-c3-standard-8-pd1",
            ),
        }.items()
    },
}
# The owner-VM data-volume layouts on the acpi4 hosts (Google's build 0ab78da0...): stock boots of
# 2026-12-12 (ubuntu-2404-noble-amd64-v20260918, Secure Boot off) with boot + owner-os + one data disk
# at create (pd2), the data disk detached and another attached again (pd2 once more: the lowest free
# number), and with the data disk attached after a first boot without it (pd2-attached). Within one
# layout every boot re-derives one profile; the pd2 boots logged two CCELs (created, re-attached), the
# pd2-attached boots one, so each distinct log is committed (each boot is an observation).
ACPI4_LAYOUT_LOGS = {
    "pd2acpi4-tdx4.ccel": "3118a7cc4d082211c14d7c444a8d3e98d96eda01d47251fd327e11f564d39f66",
    "pd2acpi4-tdx4-reattached.ccel": "282c0b86e94e1162b064154b6c5b64d55f366280f7e32dd1648ad73c7ce2bad1",
    "pd2acpi4-tdx4-attached.ccel": "7af6573d9b928595caf04dc21e2e1912ecc40033417da42d526bac88dc28ad1e",
    "pd2acpi4-tdx8.ccel": "6bc1337b8f84bdac0656ed7514df0e8cc92065fd7644d5be93486ed8d5c887a3",
    "pd2acpi4-tdx8-reattached.ccel": "4d9a3bee80eccd06ac34f1f1a186c35326607edb305502443dd0a9a7d729e0b5",
    "pd2acpi4-tdx8-attached.ccel": "32b6e62c6a3a1a64a27f8b5e37569ed853122ca4b0edf9a8d821d083bc0cb05d",
}
# acpi4 layout profile -> (its logs, machine type, layout, the acpi3 profile of the same layout, its
# stock boots per VM zone (zone, boots), sorted by zone)
ACPI4_LAYOUT_SOURCES = {
    "tdx-c3-standard-4-acpi4-pd2": (
        ("pd2acpi4-tdx4.ccel", "pd2acpi4-tdx4-reattached.ccel"),
        "c3-standard-4",
        "pd2",
        "tdx-c3-standard-4-acpi3-pd2",
        [("us-central1-c", 4), ("us-east1-c", 4)],
    ),
    "tdx-c3-standard-4-acpi4-pd2-attached": (
        ("pd2acpi4-tdx4-attached.ccel",),
        "c3-standard-4",
        "pd2-attached",
        "tdx-c3-standard-4-acpi3-pd2-attached",
        [("us-central1-c", 1), ("us-east1-c", 2)],
    ),
    "tdx-c3-standard-8-acpi4-pd2": (
        ("pd2acpi4-tdx8.ccel", "pd2acpi4-tdx8-reattached.ccel"),
        "c3-standard-8",
        "pd2",
        "tdx-c3-standard-8-acpi3-pd2",
        [("us-central1-a", 2), ("us-central1-c", 4), ("us-east1-c", 4)],
    ),
    "tdx-c3-standard-8-acpi4-pd2-attached": (
        ("pd2acpi4-tdx8-attached.ccel",),
        "c3-standard-8",
        "pd2-attached",
        "tdx-c3-standard-8-acpi3-pd2-attached",
        [("us-central1-c", 1), ("us-east1-c", 2)],
    ),
}
# The derived statuses: the stock captures (two zones each) qualify c3-standard-4,
# c3-standard-8 and both halves of the era; c3-standard-22 has only its raw log; the one-data-disk
# captures (two zones each) qualify the two pd1 profiles.
STATUSES = {
    "tdx-c3-standard-4": "stock-qualified",
    "tdx-c3-standard-8": "stock-qualified",
    "tdx-c3-standard-22": "provisional",
    "tdx-c3-standard-4-pd1": "stock-qualified",
    "tdx-c3-standard-8-pd1": "stock-qualified",
    # acpi2: one us-central1-a host, one zone. acpi3: us-central1-c and us-central1-a (Google's
    # build 624ac419 in both): each acpi3 record's zone-a stock boot logged the committed zone-c
    # CCEL byte for byte, so two zones qualify it. acpi4 (Google's build 0ab78da0): a profile whose
    # boots logged its CCEL in two zones is stock-qualified, one zone stays provisional.
    **{
        profile_id: (
            "provisional"
            if "-acpi2" in profile_id
            or (profile_id in ACPI4_OBSERVATIONS and len(ACPI4_OBSERVATIONS[profile_id]) < 2)
            else "stock-qualified"
        )
        for profile_id in ACPI_VARIANT_SOURCES
    },
    # acpi3-pd2: us-central1-a and us-central1-c, the same CCEL
    **{profile_id: "stock-qualified" for profile_id in PD2_PROFILE_SOURCES},
    # acpi4's data-volume layouts: boots in two or three zones each
    **{profile_id: "stock-qualified" for profile_id in ACPI4_LAYOUT_SOURCES},
    # The boot-order variants: us-central1-a and -c, the same CCEL per layout
    **{profile_id: "stock-qualified" for profile_id in BOOT_ORDER_VARIANT_SOURCES},
    "gce-2026-10": "stock-qualified",
}
PROFILE_SOURCES = {
    "tdx-c3-standard-4": ("tdx-ubuntu-1.ccel", "c3-standard-4"),
    "tdx-c3-standard-8": ("gcpred-tdx-var-s8.ccel", "c3-standard-8"),
    "tdx-c3-standard-22": ("gcpred-tdx-var-s22.ccel", "c3-standard-22"),
}
PD1_PROFILE_SOURCES = {
    "tdx-c3-standard-4-pd1": ("pd1spike-tdx4-b.ccel", "c3-standard-4"),
    "tdx-c3-standard-8-pd1": ("pd1spike-tdx8-a.ccel", "c3-standard-8"),
}
ERA = "gce-2026-10"
# Google's default dbx of a fresh instance (11 936 bytes).
DEFAULT_DBX_SHA256 = "14bbeada46dcb45efb204f3dce6b80b346b87294c04690a1dd121c4136afaca9"
# The SHA-384 event digests of Google's PK, KEK and db as every observed boot measured them: the
# three recorded 24.04 logs and a 26.04 first boot.
OBSERVED_KEY_DIGESTS = {
    "pk": "a763553c9606770cd3a5e607f8e0c1ef01cdf2555af753fa3a1f6afe43eb7b2a0af4a6f80fd8e4dd10459668f3b011e0",
    "kek": "fd111537e6c0f7ca64fd189ee784cde86214e8495dbc36cd0ccbb5006377d250ab352fe05378bac5a81fa3132c58851e",
    "db": "0968b4cf1dde5df9983f718588e67eca142ba481ba1e517e97c701e740641027ad891a7e9da539cae4e17df0a9d22322",
}


def _load_script():
    spec = importlib.util.spec_from_file_location("gcp_platform_profile", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


gpp = _load_script()


def _log(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


def _copy_root(tmp_path: Path) -> Path:
    root = tmp_path / "profiles-root"
    shutil.copytree(PROFILES_ROOT, root)
    return root


def _observation(
    log_name, *, kind="stock-capture", zone="us-central1-a", state="set", log=None
):
    data = log if log is not None else _log(log_name)
    return {
        "kind": kind,
        "log_sha256": hashlib.sha256(data).hexdigest(),
        "stock_image": "ubuntu-2404-noble-amd64-v20260918",
        "image_initial_state": state,
        "zone": zone,
        "date": "2026-10-05",
        "observed_uefi_sha384": None,
    }


def _write_record(root: Path, subject: str, observations: list) -> None:
    path = root / "qualifications" / f"{subject}.stock.json"
    record = json.loads(path.read_text())
    record["observations"] = observations
    path.write_text(gpp.render(record))


def _status(statuses, subject):
    return next(item for item in statuses if item["subject"] == subject)


def test_the_fixture_logs_match_their_recorded_digests():
    lines = (FIXTURES / "SHA256SUMS").read_text().splitlines()
    recorded = {name: digest for digest, name in (line.split() for line in lines)}
    # the three recorded raw logs and every capture's log are pinned by SHA256SUMS
    assert recorded == {
        **RAW_LOGS,
        **STOCK_LOGS,
        **PD1_STOCK_LOGS,
        **PLACEMENT_VARIANT_LOGS,
        **ACPI3_LOGS,
        **ACPI4_LOGS,
        **PD2_STOCK_LOGS,
        **BOOT_ORDER_VARIANT_LOGS,
        **ACPI4_LAYOUT_LOGS,
    }
    assert len(lines) == len(recorded)
    assert {path.name for path in FIXTURES.iterdir()} == {"SHA256SUMS", *recorded}
    for name, digest in RAW_LOGS.items():
        data = _log(name)
        assert len(data) == 262144
        assert hashlib.sha256(data).hexdigest() == digest
    for name, digest in {
        **STOCK_LOGS,
        **PD1_STOCK_LOGS,
        **PLACEMENT_VARIANT_LOGS,
        **ACPI3_LOGS,
        **ACPI4_LOGS,
        **PD2_STOCK_LOGS,
        **BOOT_ORDER_VARIANT_LOGS,
        **ACPI4_LAYOUT_LOGS,
    }.items():
        data = _log(name)
        assert hashlib.sha256(data).hexdigest() == digest
        if name.endswith(".ccel"):
            assert len(data) == 262144


def test_verify_rederives_every_committed_profile_and_the_era_from_the_raw_logs(capsys):
    statuses, errors = gpp.verify(PROFILES_ROOT, FIXTURES)
    assert errors == []
    assert {item["subject"] for item in statuses} == {
        *PROFILE_SOURCES,
        *PD1_PROFILE_SOURCES,
        *ACPI_VARIANT_SOURCES,
        *PD2_PROFILE_SOURCES,
        *BOOT_ORDER_VARIANT_SOURCES,
        *ACPI4_LAYOUT_SOURCES,
        ERA,
    }
    # the three recorded raw logs are not stock captures; the stock captures from two zones qualify
    # c3-standard-4, c3-standard-8 and both halves of the era, and c3-standard-22 stays provisional
    assert {item["subject"]: item["status"] for item in statuses} == STATUSES
    assert _status(statuses, ERA)["halves"] == {"pk_kek_db": True, "dbx": True}
    assert _status(statuses, "tdx-c3-standard-22")["reasons"] == [
        "fewer than two stock-capture observations from two zones"
    ]
    assert gpp.main(["verify", "--evidence-dir", str(FIXTURES)]) == 0
    printed = capsys.readouterr().out
    for subject, status in STATUSES.items():
        assert f"{subject} {status}" in printed


@pytest.mark.parametrize("profile_id", sorted(PROFILE_SOURCES))
def test_capture_reproduces_each_committed_profile_byte_for_byte(
    profile_id, tmp_path, capsys
):
    log_name, machine_type = PROFILE_SOURCES[profile_id]
    out = tmp_path / f"{profile_id}.json"
    assert (
        gpp.main(
            [
                "capture",
                "profile",
                "--log",
                str(FIXTURES / log_name),
                "--machine-type",
                machine_type,
                "--era",
                ERA,
                "--out",
                str(out),
            ]
        )
        == 0
    )
    committed = PROFILES_ROOT / "profiles" / f"{profile_id}.json"
    assert out.read_bytes() == committed.read_bytes()
    stderr = capsys.readouterr().err
    assert f"sha256 {gpp.document_sha256(json.loads(committed.read_text()))}" in stderr
    # the firmware build the SP800-155 record names: Google's May build, as on every recorded TDX boot
    assert "observed_uefi_sha384 53c558fe06714203" in stderr


@pytest.mark.parametrize("profile_id", sorted(PD1_PROFILE_SOURCES))
def test_capture_reproduces_each_pd1_profile_byte_for_byte(
    profile_id, tmp_path, capsys
):
    log_name, machine_type = PD1_PROFILE_SOURCES[profile_id]
    out = tmp_path / f"{profile_id}.json"
    arguments = [
        "capture",
        "profile",
        "--log",
        str(FIXTURES / log_name),
        "--machine-type",
        machine_type,
        "--era",
        ERA,
        "--out",
        str(out),
    ]
    assert gpp.main(arguments + ["--topology", "pd1"]) == 0
    committed = PROFILES_ROOT / "profiles" / f"{profile_id}.json"
    assert out.read_bytes() == committed.read_bytes()
    stderr = capsys.readouterr().err
    assert f"sha256 {gpp.document_sha256(json.loads(committed.read_text()))}" in stderr
    assert "observed_uefi_sha384 53c558fe06714203" in stderr
    # the topologies never cross: a pd1 log is no boot-disk-only profile (its image option is Boot0003)
    assert gpp.main(arguments) == 1
    assert "is not the Boot0002 variable" in capsys.readouterr().err


def test_a_one_disk_log_is_no_pd1_profile():
    with pytest.raises(gpp.ProfileError, match="is not the Boot0003 variable"):
        gpp.derive_profile(
            _log("stock-tdx4-a-off.ccel"),
            machine_type="c3-standard-4",
            era=ERA,
            topology="pd1",
        )
    with pytest.raises(gpp.ProfileError, match="unknown disk topology"):
        gpp.derive_profile(
            _log("pd1spike-tdx4-b.ccel"),
            machine_type="c3-standard-4",
            era=ERA,
            topology="pd3",
        )
    # a pd1 log (one data disk) is no pd2 profile, and a pd2 log (two) no pd1 profile
    with pytest.raises(gpp.ProfileError, match="is not the Boot0004 variable"):
        gpp.derive_profile(
            _log("pd1spike-tdx4-b.ccel"),
            machine_type="c3-standard-4",
            era=ERA,
            topology="pd2",
        )
    with pytest.raises(gpp.ProfileError, match="is not the Boot0003 variable"):
        gpp.derive_profile(
            _log("pd2spike-tdx4-a.ccel"),
            machine_type="c3-standard-4",
            era=ERA,
            topology="pd1",
        )


@pytest.mark.parametrize("profile_id", sorted(PD2_PROFILE_SOURCES))
def test_capture_reproduces_each_pd2_profile_byte_for_byte(tmp_path, profile_id):
    """Each committed acpi3-pd2 profile (an owner VM's data-volume layout) is its stock CCEL's
    derivation."""
    log_name, machine_type, _pd1 = PD2_PROFILE_SOURCES[profile_id]
    out = tmp_path / "profile.json"
    arguments = [
        "capture",
        "profile",
        "--log",
        str(FIXTURES / log_name),
        "--machine-type",
        machine_type,
        "--era",
        ERA,
        "--topology",
        "pd2",
        "--acpi-variant",
        "acpi3",
        "--out",
        str(out),
    ]
    assert gpp.main(arguments) == 0
    assert (
        out.read_bytes()
        == (PROFILES_ROOT / "profiles" / f"{profile_id}.json").read_bytes()
    )


@pytest.mark.parametrize("profile_id", sorted(PD2_PROFILE_SOURCES))
def test_a_pd2_profile_is_the_pd1_profile_and_the_second_data_disks_option(profile_id):
    """The data volume is the firmware's Boot0003, Boot0001's device path on NVMe namespace 3; the
    rest of the platform part is the acpi3-pd1 profile's (the observed log equals the carried
    rule), and the pd2 log measures BootOrder 0004,0001,0002,0003,0000."""
    _log_name, _machine, pd1_id = PD2_PROFILE_SOURCES[profile_id]
    pd1 = gpp.load_profile(PROFILES_ROOT, pd1_id)
    pd2 = gpp.load_profile(PROFILES_ROOT, profile_id)
    assert set(pd2) - set(pd1) == {"boot0003"}
    assert gpp.TOPOLOGY_KEYS["pd2"] == {"topology", "boot0002", "boot0003"}
    ignored = {"profile_id", "topology", "boot0003"}
    assert {k: v for k, v in pd2.items() if k not in ignored} == {
        k: v for k, v in pd1.items() if k not in ignored
    }
    assert pd2["topology"] == "pd2" and pd2["acpi_variant"] == "acpi3"
    prefix = bytes.fromhex(pd2["boot_device_path_prefix"]) + gpp.END_OF_DEVICE_PATH
    assert gpp.device_path_of_load_option(
        bytes.fromhex(pd2["boot0003"])
    ) == gpp.with_nvme_namespace(prefix, 3)
    assert gpp.BOOT_ORDERS["pd2"] == (4, 1, 2, 3, 0)
    assert [name for _type, name in gpp.PLATFORM_SHAPES["pd2"][11:]] == [
        "BootOrder",
        "Boot0004",
        "Boot0001",
        "Boot0002",
        "Boot0003",
        "Boot0000",
    ]
    # the pd1 rule holds as well
    assert gpp.PLATFORM_SHAPES["pd1"] == gpp.RTMR0_PLATFORM_SHAPE_PD1
    assert [name for _type, name in gpp.RTMR0_PLATFORM_SHAPE_PD1[11:]] == [
        "BootOrder",
        "Boot0003",
        "Boot0001",
        "Boot0002",
        "Boot0000",
    ]
    assert gpp.BOOT_ORDERS["pd1"] == (3, 1, 2, 0)
    assert gpp.TOPOLOGY_KEYS["pd1"] == {"topology", "boot0002"}
    # the second data disk's option on another namespace is no pd2 profile
    with pytest.raises(gpp.ProfileError, match="boot0003 is not .* NVMe namespace 3"):
        gpp.validate_profile({**pd2, "boot0003": pd2["boot0002"]})
    with pytest.raises(gpp.ProfileError, match="keys must be exactly"):
        gpp.validate_profile({k: v for k, v in pd2.items() if k != "boot0003"})


@pytest.mark.parametrize("shape", ["4", "8"])
def test_a_pd1_profile_is_the_one_disk_profile_and_the_data_disks_boot_option(shape):
    one_disk = gpp.load_profile(PROFILES_ROOT, f"tdx-c3-standard-{shape}")
    pd1 = gpp.load_profile(PROFILES_ROOT, f"tdx-c3-standard-{shape}-pd1")
    assert (
        set(pd1) - set(one_disk) == {"topology", "boot0002"} == gpp.TOPOLOGY_KEYS["pd1"]
    )
    assert pd1["topology"] == "pd1"
    assert pd1["profile_id"] == one_disk["profile_id"] + "-pd1"
    # nothing of the boot-disk-only content moves: TD HOB, ACPI, Boot0001, Boot0000, the era
    assert {key: pd1[key] for key in one_disk if key != "profile_id"} == {
        key: value for key, value in one_disk.items() if key != "profile_id"
    }
    # Boot0002 is the data disk: Boot0001's device path on NVMe namespace 2, "UEFI nvme_card-pd 2"
    boot0001 = bytes.fromhex(pd1["boot0001"])
    boot0002 = bytes.fromhex(pd1["boot0002"])
    assert gpp.device_path_of_load_option(boot0002) == gpp.with_nvme_namespace(
        gpp.device_path_of_load_option(boot0001), 2
    )
    assert "UEFI nvme_card-pd 2\0".encode("utf-16-le") in boot0002
    # the boot-disk-only profiles keep their committed digests (byte-identical)
    assert (
        gpp.document_sha256(one_disk)
        == {
            "4": "fc94f604fc333573f941876948c6e7449132febe9fc9b73789d6d300b0628a2d",
            "8": "982f7697a29e82c67f113fc0e5a577e1fc38d9d5cf68405e9c826de27a44d96e",
        }[shape]
    )


@pytest.mark.parametrize(
    "pd1_log, one_disk_log, profile_id",
    [
        ("pd1spike-tdx4-b.ccel", "stock-tdx4-a-off.ccel", "tdx-c3-standard-4-pd1"),
        ("pd1spike-tdx8-a.ccel", "stock-tdx8-a-off.ccel", "tdx-c3-standard-8-pd1"),
    ],
)
def test_the_data_disk_moves_only_rtmr0s_boot_options(
    pd1_log, one_disk_log, profile_id
):
    """Same stock image, same shape: the data disk adds the firmware's Boot0002 and reorders
    BootOrder; every other event of every register is the boot-disk-only boot's."""

    def events(name):
        return [
            (event.mr_index, event.event_type, event.digests[gpp.SHA384])
            for event in gpp.parse_log(_log(name))
            if event.event_type != gpp.EV_NO_ACTION
        ]

    pd1, one_disk = events(pd1_log), events(one_disk_log)
    for mr_index in (2, 3):  # RTMR1, RTMR2 (the CCEL's MR index is the RTMR's plus one)
        assert [e for e in pd1 if e[0] == mr_index] == [
            e for e in one_disk if e[0] == mr_index
        ]
    rtmr0_pd1 = [e for e in pd1 if e[0] == gpp.CCEL_RTMR0_INDEX]
    rtmr0_one = [e for e in one_disk if e[0] == gpp.CCEL_RTMR0_INDEX]
    # BootOrder (index 11) differs; the data disk's Boot0002 is inserted after Boot0001 (index 14)
    assert rtmr0_pd1[:11] == rtmr0_one[:11]
    assert rtmr0_pd1[11] != rtmr0_one[11]
    assert rtmr0_pd1[12:14] == rtmr0_one[12:14]
    assert rtmr0_pd1[15:] == rtmr0_one[14:]
    profile = gpp.load_profile(PROFILES_ROOT, profile_id)
    assert (
        rtmr0_pd1[14][2] == hashlib.sha384(bytes.fromhex(profile["boot0002"])).digest()
    )


def test_the_placement_variant_log_rederives_other_acpi_content():
    """The one-data-disk captures' c3-standard-4 boot on a host with another ACPI generation: its boot options
    are the pd1 shape, its three ACPI digests are not the profile's -- the ACPI host variant
    acpi2 (README, ACPI host variants)."""
    profile = gpp.load_profile(PROFILES_ROOT, "tdx-c3-standard-4-pd1")
    variant = gpp.derive_profile(
        _log("pd1spike-tdx4-a-acpi-variant.ccel"),
        machine_type="c3-standard-4",
        era=ERA,
        topology="pd1",
    )
    assert {key for key in profile if variant[key] != profile[key]} == {"acpi_digests"}
    assert all(
        mine != theirs
        for mine, theirs in zip(variant["acpi_digests"], profile["acpi_digests"])
    )


@pytest.mark.parametrize("profile_id", sorted(ACPI_VARIANT_SOURCES))
def test_capture_reproduces_each_acpi_variant_profile_byte_for_byte(
    profile_id, tmp_path, capsys
):
    log_name, machine_type, topology, variant, _count, base_id = ACPI_VARIANT_SOURCES[
        profile_id
    ]
    out = tmp_path / f"{profile_id}.json"
    arguments = [
        "capture",
        "profile",
        "--log",
        str(FIXTURES / log_name),
        "--machine-type",
        machine_type,
        "--era",
        ERA,
        "--acpi-variant",
        variant,
        "--out",
        str(out),
    ] + (["--topology", topology] if topology else [])
    assert gpp.main(arguments) == 0
    committed = PROFILES_ROOT / "profiles" / f"{profile_id}.json"
    assert out.read_bytes() == committed.read_bytes()
    stderr = capsys.readouterr().err
    # acpi2's host ran Google's May build, acpi3's hosts build 624ac419, acpi4's build 0ab78da0
    assert f"observed_uefi_sha384 {ACPI_VARIANT_FIRMWARE[variant]}" in stderr
    profile = gpp.load_profile(PROFILES_ROOT, profile_id)
    base = gpp.load_profile(PROFILES_ROOT, base_id)
    assert profile["profile_id"] == gpp.profile_id_for(machine_type, topology, variant)
    # a variant is its base profile with other ACPI tables, nothing else
    gpp.check_acpi_variant(base, profile)
    assert {key for key in base if base[key] != profile[key]} == {
        "profile_id",
        "acpi_digests",
    }
    assert set(profile) - set(base) == {"acpi_variant"}
    assert gpp.acpi_variant_ids(PROFILES_ROOT, machine_type, topology) == sorted(
        pid
        for pid, source in ACPI_VARIANT_SOURCES.items()
        if source[1:3] == (machine_type, topology)
    )


def test_a_host_serves_one_variants_tables_with_and_without_the_data_disk():
    """acpi3's and acpi4's two topologies carry the same three ACPI digests (as the base profiles
    do): the data disk moves only the boot options."""
    for machine_type in ("c3-standard-4", "c3-standard-8"):
        for variant in ("acpi3", "acpi4"):
            one = gpp.load_profile(PROFILES_ROOT, f"tdx-{machine_type}-{variant}")
            pd1 = gpp.load_profile(PROFILES_ROOT, f"tdx-{machine_type}-{variant}-pd1")
            assert one["acpi_digests"] == pd1["acpi_digests"]
        # acpi4 serves other tables than acpi3 in each of the three ACPI events
        acpi3 = gpp.load_profile(PROFILES_ROOT, f"tdx-{machine_type}-acpi3")
        acpi4 = gpp.load_profile(PROFILES_ROOT, f"tdx-{machine_type}-acpi4")
        assert all(
            mine != theirs
            for mine, theirs in zip(acpi4["acpi_digests"], acpi3["acpi_digests"])
        )
        base = gpp.load_profile(PROFILES_ROOT, f"tdx-{machine_type}")
        assert (
            base["acpi_digests"]
            == gpp.load_profile(PROFILES_ROOT, f"tdx-{machine_type}-pd1")[
                "acpi_digests"
            ]
        )
    # acpi2 and acpi3 differ in the third (the tables themselves: DSDT \_SB.ADEN)
    acpi2 = gpp.load_profile(PROFILES_ROOT, "tdx-c3-standard-4-acpi2-pd1")
    acpi3 = gpp.load_profile(PROFILES_ROOT, "tdx-c3-standard-4-acpi3-pd1")
    assert acpi2["acpi_digests"][:2] == acpi3["acpi_digests"][:2]
    assert acpi2["acpi_digests"][2] != acpi3["acpi_digests"][2]


def test_an_acpi_variant_differs_from_its_base_in_the_acpi_tables_only():
    base = gpp.load_profile(PROFILES_ROOT, "tdx-c3-standard-4")
    variant = gpp.load_profile(PROFILES_ROOT, "tdx-c3-standard-4-acpi3")
    gpp.check_acpi_variant(base, variant)
    with pytest.raises(gpp.ProfileError, match="beyond its ACPI tables"):
        gpp.check_acpi_variant(base, {**variant, "td_hob_digest": "0" * 96})
    with pytest.raises(gpp.ProfileError, match="beyond its ACPI tables"):
        gpp.check_acpi_variant(
            gpp.load_profile(PROFILES_ROOT, "tdx-c3-standard-8"), variant
        )
    with pytest.raises(gpp.ProfileError, match="carries .* ACPI tables"):
        gpp.check_acpi_variant(
            base, {**variant, "acpi_digests": list(base["acpi_digests"])}
        )
    with pytest.raises(gpp.ProfileError, match="no ACPI variant"):
        gpp.check_acpi_variant(variant, variant)
    with pytest.raises(gpp.ProfileError, match="no ACPI variant"):
        gpp.check_acpi_variant(base, base)
    # the id grammar: acpi<n>, between the machine type and the topology
    assert (
        gpp.profile_id_for("c3-standard-4", "pd1", "acpi3")
        == "tdx-c3-standard-4-acpi3-pd1"
    )
    for bad in ("acpi", "acpiX", "v2", "acpi1234"):
        with pytest.raises(gpp.ProfileError, match="invalid ACPI variant"):
            gpp.profile_id_for("c3-standard-4", None, bad)
    with pytest.raises(gpp.ProfileError, match="acpi_variant must be acpi<n>"):
        gpp.validate_profile({**variant, "acpi_variant": "v3"})
    with pytest.raises(
        gpp.ProfileError, match="profile_id must be tdx-<machine_type>-acpi3"
    ):
        gpp.validate_profile({**variant, "profile_id": "tdx-c3-standard-4"})
    with pytest.raises(gpp.ProfileError, match="acpi_variant must be acpi<n>"):
        gpp.validate_profile({**base, "acpi_variant": None})


@pytest.mark.parametrize(
    "profile_id, log_name",
    [
        (profile_id, log_name)
        for profile_id, source in sorted(ACPI4_LAYOUT_SOURCES.items())
        for log_name in source[0]
    ],
)
def test_capture_reproduces_each_acpi4_layout_profile_byte_for_byte(
    profile_id, log_name, tmp_path, capsys
):
    """Each committed log of an acpi4 data-volume layout re-derives its profile (the pd2 profile from the
    created and the re-attached boots alike), on Google's build 0ab78da0."""
    _logs, machine_type, layout, _acpi3, _zones = ACPI4_LAYOUT_SOURCES[profile_id]
    out = tmp_path / "profile.json"
    arguments = ["capture", "profile", "--log", str(FIXTURES / log_name)]
    arguments += ["--machine-type", machine_type, "--era", ERA, "--topology", layout]
    arguments += ["--acpi-variant", "acpi4", "--out", str(out)]
    assert gpp.main(arguments) == 0
    assert (
        out.read_bytes()
        == (PROFILES_ROOT / "profiles" / f"{profile_id}.json").read_bytes()
    )
    assert f"observed_uefi_sha384 {ACPI_VARIANT_FIRMWARE['acpi4']}" in capsys.readouterr().err


@pytest.mark.parametrize("profile_id", sorted(ACPI4_LAYOUT_SOURCES))
def test_an_acpi4_layout_is_its_acpi3_layout_with_the_acpi4_tables(profile_id):
    """An acpi4 data-volume layout differs from the acpi3 profile of the same layout in its ACPI tables
    only (check_acpi_sibling: neither has a base profile), those tables are the acpi4 pd1 profile's (a
    host serves one generation's tables with any disks), and pd2-attached is acpi4-pd2's boot-order
    variant."""
    _logs, machine_type, layout, acpi3_id, _zones = ACPI4_LAYOUT_SOURCES[profile_id]
    profile = gpp.load_profile(PROFILES_ROOT, profile_id)
    acpi3 = gpp.load_profile(PROFILES_ROOT, acpi3_id)
    assert profile["profile_id"] == gpp.profile_id_for(machine_type, layout, "acpi4")
    gpp.check_acpi_sibling(acpi3, profile)
    gpp.check_acpi_sibling(profile, acpi3)
    assert {key for key in profile if profile[key] != acpi3[key]} == {
        "profile_id",
        "acpi_variant",
        "acpi_digests",
    }
    pd1 = gpp.load_profile(PROFILES_ROOT, f"tdx-{machine_type}-acpi4-pd1")
    assert profile["acpi_digests"] == pd1["acpi_digests"]
    if layout == "pd2-attached":
        source = gpp.load_profile(PROFILES_ROOT, f"tdx-{machine_type}-acpi4-pd2")
        gpp.check_boot_order_variant(source, profile)
    # the pd2 layouts' ACPI variants, in variant order (the first is a pd2 row's template)
    assert gpp.acpi_variant_ids(PROFILES_ROOT, machine_type, layout) == [
        acpi3_id,
        profile_id,
    ]


def test_an_acpi_sibling_differs_from_its_layouts_other_variant_in_the_acpi_tables_only():
    acpi3 = gpp.load_profile(PROFILES_ROOT, "tdx-c3-standard-4-acpi3-pd2")
    acpi4 = gpp.load_profile(PROFILES_ROOT, "tdx-c3-standard-4-acpi4-pd2")
    gpp.check_acpi_sibling(acpi3, acpi4)
    with pytest.raises(gpp.ProfileError, match="beyond its ACPI tables"):
        gpp.check_acpi_sibling(acpi3, {**acpi4, "td_hob_digest": "0" * 96})
    with pytest.raises(gpp.ProfileError, match="beyond its ACPI tables"):
        gpp.check_acpi_sibling(acpi3, {**acpi4, "boot0003": acpi4["boot0002"]})
    with pytest.raises(gpp.ProfileError, match="beyond its ACPI tables"):
        gpp.check_acpi_sibling(
            acpi3, gpp.load_profile(PROFILES_ROOT, "tdx-c3-standard-8-acpi4-pd2")
        )
    with pytest.raises(gpp.ProfileError, match="beyond its ACPI tables"):
        gpp.check_acpi_sibling(
            acpi3,
            gpp.load_profile(PROFILES_ROOT, "tdx-c3-standard-4-acpi4-pd2-attached"),
        )
    with pytest.raises(gpp.ProfileError, match="carries .* ACPI tables"):
        gpp.check_acpi_sibling(
            acpi3,
            {**acpi4, "acpi_digests": list(acpi3["acpi_digests"])},
        )
    # the same generation, or a base profile on either side, is no sibling
    with pytest.raises(gpp.ProfileError, match="no other ACPI variant"):
        gpp.check_acpi_sibling(acpi4, acpi4)
    base = {k: v for k, v in acpi3.items() if k != "acpi_variant"}
    with pytest.raises(gpp.ProfileError, match="no other ACPI variant"):
        gpp.check_acpi_sibling(base, acpi4)
    with pytest.raises(gpp.ProfileError, match="no other ACPI variant"):
        gpp.check_acpi_sibling(acpi4, base)


def test_the_era_is_rederived_from_a_log_of_an_image_without_an_initial_state(tmp_path):
    out = tmp_path / "era.json"
    log = str(FIXTURES / "gcpred-tdx-var-s22.ccel")
    arguments = ["capture", "era", "--log", log, "--era", ERA, "--out", str(out)]
    assert gpp.main(arguments + ["--image-initial-state", "none"]) == 0
    assert out.read_bytes() == (PROFILES_ROOT / "eras" / f"{ERA}.json").read_bytes()
    # an image that sets an initial state measures its own dbx: no era from it
    assert gpp.main(arguments + ["--image-initial-state", "set"]) == 1


def test_c3_standard_8_and_22_differ_from_4_in_exactly_the_hob_and_acpi_digests():
    profiles = {
        profile_id: gpp.load_profile(PROFILES_ROOT, profile_id)
        for profile_id in PROFILE_SOURCES
    }
    base = profiles["tdx-c3-standard-4"]
    for other in ("tdx-c3-standard-8", "tdx-c3-standard-22"):
        differing = {
            key for key in gpp.PROFILE_KEYS if profiles[other][key] != base[key]
        } - {"profile_id", "machine_type"}
        assert differing == {"td_hob_digest", "acpi_digests"}, other
        assert all(
            mine != theirs
            for mine, theirs in zip(
                base["acpi_digests"], profiles[other]["acpi_digests"]
            )
        )
    assert base["td_hob_digest"].startswith("d587edd195019c7d")
    assert base["acpi_digests"][0].startswith("f60c35e53bb21b46")


def test_the_era_holds_googles_default_dbx_and_the_observed_pk_kek_db():
    era = gpp.load_era(PROFILES_ROOT, ERA)
    values = gpp.era_values(era)
    assert len(values["dbx"]) == 11936
    assert hashlib.sha256(values["dbx"]).hexdigest() == DEFAULT_DBX_SHA256
    # re-derived from the -8 and -22 logs, whose images had no initial state
    for name in ("gcpred-tdx-var-s8.ccel", "gcpred-tdx-var-s22.ccel"):
        assert gpp.era_variables(_log(name)) == values
    # Canonical's stock image sets dbxs and measures its own 17 836-byte dbx (PK/KEK/db Google's)
    canonical = gpp.era_variables(_log("tdx-ubuntu-1.ccel"))
    assert len(canonical["dbx"]) == 17836
    assert {key: canonical[key] for key in ("pk", "kek", "db")} == {
        key: values[key] for key in ("pk", "kek", "db")
    }
    for key, digest in OBSERVED_KEY_DIGESTS.items():
        measured = gpp.uefi_variable_data(
            gpp.ERA_VARIABLE_GUIDS[key], gpp.ERA_VARIABLE_NAMES[key], values[key]
        )
        assert hashlib.sha384(measured).hexdigest() == digest, key


def _keys(node):
    if isinstance(node, dict):
        for key, value in node.items():
            yield key
            yield from _keys(value)
    elif isinstance(node, list):
        for item in node:
            yield from _keys(item)


@pytest.mark.parametrize("profile_id", sorted(BOOT_ORDER_VARIANT_SOURCES))
def test_capture_reproduces_each_boot_order_variant_byte_for_byte(tmp_path, profile_id):
    """Each committed boot-order variant is its stock CCEL's derivation."""
    log_name, machine_type, layout, _source, _zones = BOOT_ORDER_VARIANT_SOURCES[profile_id]
    out = tmp_path / "profile.json"
    arguments = ["capture", "profile", "--log", str(FIXTURES / log_name)]
    arguments += ["--machine-type", machine_type, "--era", ERA, "--topology", layout]
    arguments += ["--acpi-variant", _acpi_generation(profile_id), "--out", str(out)]
    assert gpp.main(arguments) == 0
    assert (
        out.read_bytes()
        == (PROFILES_ROOT / "profiles" / f"{profile_id}.json").read_bytes()
    )


@pytest.mark.parametrize("profile_id", sorted(BOOT_ORDER_VARIANT_SOURCES))
def test_a_boot_order_variant_is_its_create_time_profile_but_for_bootorder(profile_id):
    """The variant carries every load option of its create-time profile under its own numbers
    (pd2-attached: the volume's namespace-3 option as boot0004; pd1-detached: boot0002); only BootOrder
    and the option numbers differ."""
    _log_name, _machine, layout, source_id, _zones = BOOT_ORDER_VARIANT_SOURCES[profile_id]
    source = gpp.load_profile(PROFILES_ROOT, source_id)
    variant = gpp.load_profile(PROFILES_ROOT, profile_id)
    gpp.check_boot_order_variant(source, variant)
    assert variant["topology"] == layout and variant["acpi_variant"] == _acpi_generation(profile_id)
    if layout == "pd2-attached":
        assert set(variant) - set(source) == {"boot0004"}
        assert set(source) - set(variant) == {"boot0003"}
        assert variant["boot0004"] == source["boot0003"]
        assert gpp.BOOT_ORDERS[layout] == (3, 1, 2, 4, 0)
    else:
        assert set(variant) == set(source)
        assert gpp.BOOT_ORDERS[layout] == (4, 1, 2, 0)
    # a variant of another source, a changed option or another ACPI generation is refused
    # (acpi4 has no committed pd2 profile: its pd1-detached variant is checked against the boot-disk-only profile)
    other_id = source_id.replace("pd1", "pd2") if layout == "pd1-detached" else source_id.replace("pd2", "pd1")
    if not (PROFILES_ROOT / "profiles" / f"{other_id}.json").is_file():
        other_id = source_id.rsplit("-pd1", 1)[0]
    other = gpp.load_profile(PROFILES_ROOT, other_id)
    with pytest.raises(gpp.ProfileError, match="no boot-order variant"):
        gpp.check_boot_order_variant(other, variant)
    with pytest.raises(gpp.ProfileError, match="no boot-order variant"):
        gpp.check_boot_order_variant(variant, variant)
    changed = dict(variant, boot0002=source["boot0001"])
    with pytest.raises(gpp.ProfileError, match="other data-disk options"):
        gpp.check_boot_order_variant(source, changed)
    hob = dict(variant, td_hob_digest="0" * 96)
    with pytest.raises(gpp.ProfileError, match="beyond its BootOrder"):
        gpp.check_boot_order_variant(source, hob)
    acpi = dict(variant, acpi_variant="acpi2")
    with pytest.raises(gpp.ProfileError, match="beyond its BootOrder"):
        gpp.check_boot_order_variant(source, acpi)


@pytest.mark.parametrize(
    "log_name, wrong",
    [
        ("a4-tdx4-pd2-attached.ccel", "pd2"),
        ("a4-tdx4-pd2-attached.ccel", "pd1"),
        ("a4-tdx4-pd1-detached.ccel", "pd1"),
        ("a4-tdx4-pd1-detached.ccel", "pd2-attached"),
        ("pd2spike-tdx4-a.ccel", "pd2-attached"),
        ("pd2spike-tdx4-a.ccel", "pd1-detached"),
        ("acpivar-tdx4-c-pd1.ccel", "pd1-detached"),
        ("acpivar-tdx4-c-pd1.ccel", "pd2-attached"),
    ],
)
def test_a_layouts_log_is_no_other_layouts_profile(log_name, wrong):
    """A pd2-attached CCEL is refused as pd2 (and the reverse), a pd1-detached CCEL as pd1 (and the
    reverse): the measured BootOrder (or the boot variable names) must be the layout's.
    """
    with pytest.raises(gpp.ProfileError):
        gpp.derive_profile(
            _log(log_name),
            machine_type="c3-standard-4",
            era=ERA,
            topology=wrong,
            acpi_variant="acpi3",
        )


def test_the_four_layouts_are_closed_and_their_bootorders_distinct():
    assert gpp.TOPOLOGY_SPECS == {
        "pd1": {"disks": 1, "image": 3, "data": (2,)},
        "pd2": {"disks": 2, "image": 4, "data": (2, 3)},
        "pd2-attached": {"disks": 2, "image": 3, "data": (2, 4)},
        "pd1-detached": {"disks": 1, "image": 4, "data": (2,)},
    }
    assert gpp.BOOT_ORDER_VARIANTS == {
        "pd1": ("pd1-detached",),
        "pd2": ("pd2-attached",),
    }
    orders = [gpp.BOOT_ORDERS[topology] for topology in gpp.TOPOLOGIES]
    assert len(set(orders)) == len(orders)
    assert gpp.TOPOLOGY_KEYS["pd2-attached"] == {"topology", "boot0002", "boot0004"}
    assert gpp.TOPOLOGY_KEYS["pd1-detached"] == {"topology", "boot0002"}
    assert [n for _t, n in gpp.PLATFORM_SHAPES["pd2-attached"][11:]] == [
        "BootOrder",
        "Boot0003",
        "Boot0001",
        "Boot0002",
        "Boot0004",
        "Boot0000",
    ]
    assert [n for _t, n in gpp.PLATFORM_SHAPES["pd1-detached"][11:]] == [
        "BootOrder",
        "Boot0004",
        "Boot0001",
        "Boot0002",
        "Boot0000",
    ]
    assert gpp.profile_id_for("c3-standard-4", "pd2-attached", "acpi3") == (
        "tdx-c3-standard-4-acpi3-pd2-attached"
    )


def test_no_hashed_file_carries_a_qualification_evidence_or_observation_key():
    forbidden = {"qualified", "qualification", "status", "evidence", "observations"}
    forbidden |= gpp.OBSERVATION_KEYS
    hashed = [
        *(PROFILES_ROOT / "profiles").glob("*.json"),
        *(PROFILES_ROOT / "eras").glob("*.json"),
    ]
    assert len(hashed) == (
        6
        + len(ACPI_VARIANT_SOURCES)
        + len(PD2_PROFILE_SOURCES)
        + len(BOOT_ORDER_VARIANT_SOURCES)
        + len(ACPI4_LAYOUT_SOURCES)
    )
    for path in hashed:
        assert not forbidden & set(_keys(json.loads(path.read_text()))), path.name


def test_raw_log_records_and_one_zone_stay_provisional_two_zones_qualify(tmp_path):
    root = _copy_root(tmp_path)
    subject = "tdx-c3-standard-4"
    # only study-raw-log observations (the committed record also holds the stock captures)
    _write_record(
        root, subject, [_observation("tdx-ubuntu-1.ccel", kind="study-raw-log")]
    )
    assert gpp.qualification(root, subject)["status"] == gpp.PROVISIONAL
    # two stock captures from one zone
    one_zone = [_observation("tdx-ubuntu-1.ccel"), _observation("tdx-ubuntu-1.ccel")]
    _write_record(root, subject, one_zone)
    statuses, errors = gpp.verify(root, FIXTURES)
    assert errors == []
    assert _status(statuses, subject)["status"] == gpp.PROVISIONAL
    # two stock captures from two zones, each re-deriving the content
    two_zones = [
        _observation("tdx-ubuntu-1.ccel"),
        _observation("tdx-ubuntu-1.ccel", zone="us-central1-b"),
    ]
    _write_record(root, subject, two_zones)
    statuses, errors = gpp.verify(root, FIXTURES)
    assert errors == []
    assert _status(statuses, subject)["status"] == gpp.STOCK_QUALIFIED
    assert gpp.qualification(root, subject)["status"] == gpp.STOCK_QUALIFIED


def test_an_observation_that_rederives_other_content_keeps_the_profile_provisional(
    tmp_path,
):
    root = _copy_root(tmp_path)
    evidence = tmp_path / "evidence"
    shutil.copytree(FIXTURES, evidence)
    log = _log("tdx-ubuntu-1.ccel")
    digest = bytes.fromhex(
        gpp.load_profile(root, "tdx-c3-standard-4")["acpi_digests"][0]
    )
    assert log.count(digest) == 1
    moved = log.replace(
        digest, bytes([digest[0] ^ 1]) + digest[1:]
    )  # another ACPI table
    (evidence / "moved-acpi.ccel").write_bytes(moved)
    _write_record(
        root,
        "tdx-c3-standard-4",
        [
            _observation("tdx-ubuntu-1.ccel"),
            _observation("tdx-ubuntu-1.ccel", zone="us-central1-b"),
            _observation(None, zone="us-central1-c", log=moved),
        ],
    )
    statuses, errors = gpp.verify(root, evidence)
    assert any("re-derives other content" in error for error in errors)
    status = _status(statuses, "tdx-c3-standard-4")
    assert status["status"] == gpp.PROVISIONAL
    assert any("re-derives other content" in reason for reason in status["reasons"])


def test_an_era_qualifies_in_two_halves(tmp_path):
    root = _copy_root(tmp_path)
    # stock captures of images that set an initial state (Canonical's) qualify PK/KEK/db only
    keys_only = [
        _observation("tdx-ubuntu-1.ccel"),
        _observation("tdx-ubuntu-1.ccel", zone="us-central1-b"),
    ]
    _write_record(root, ERA, keys_only)
    statuses, errors = gpp.verify(root, FIXTURES)
    assert errors == []
    era = _status(statuses, ERA)
    assert era["halves"] == {"pk_kek_db": True, "dbx": False}
    assert era["status"] == gpp.PROVISIONAL
    # two more from two zones of images with no initial state re-derive the default dbx
    _write_record(
        root,
        ERA,
        keys_only
        + [
            _observation("gcpred-tdx-var-s8.ccel", state="none"),
            _observation("gcpred-tdx-var-s22.ccel", state="none", zone="us-central1-b"),
        ],
    )
    statuses, errors = gpp.verify(root, FIXTURES)
    assert errors == []
    era = _status(statuses, ERA)
    assert era["halves"] == {"pk_kek_db": True, "dbx": True}
    assert era["status"] == gpp.STOCK_QUALIFIED


def test_a_missing_raw_log_is_an_error(tmp_path):
    root = _copy_root(tmp_path)
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    shutil.copy(FIXTURES / "tdx-ubuntu-1.ccel", evidence)
    statuses, errors = gpp.verify(root, evidence)
    assert any("raw log is not in" in error for error in errors)
    assert (
        gpp.main(["verify", "--root", str(root), "--evidence-dir", str(evidence)]) == 1
    )


def _capture_document(log: bytes) -> bytes:
    return json.dumps(
        {"capture": {"raw": {"ccel_event_log": base64.b64encode(log).decode()}}}
    ).encode()


def test_confirm_appends_an_image_confirmation_and_moves_no_hashed_byte(tmp_path):
    root = _copy_root(tmp_path)
    hashed = {
        path.relative_to(root): path.read_bytes()
        for path in [
            *(root / "profiles").glob("*.json"),
            *(root / "eras").glob("*.json"),
        ]
    }
    sums = {
        "profile": gpp.document_sha256(gpp.load_profile(root, "tdx-c3-standard-4")),
        "era": gpp.document_sha256(gpp.load_era(root, ERA)),
    }
    # The committed root already holds the image confirmations of this
    # profile; confirm appends after them and keeps every committed entry as it was.
    image_path = root / "qualifications" / "tdx-c3-standard-4.image.json"
    committed = json.loads(image_path.read_text())["confirmations"]
    provenance = tmp_path / "provenance.json"
    provenance.write_bytes(b'{"schema_version": 1}')
    capture = tmp_path / "capture.json"
    capture.write_bytes(_capture_document(_log("tdx-ubuntu-1.ccel")))
    arguments = [
        "confirm",
        "--root",
        str(root),
        "--profile",
        "tdx-c3-standard-4",
        "--image",
        "cpu-gcp-tdx-1.14.0",
        "--provenance",
        str(provenance),
        "--capture",
        str(capture),
        "--zone",
        "us-central1-a",
        "--date",
        "2026-10-05",
    ]
    assert gpp.main(arguments) == 0
    assert gpp.main(arguments[:-1] + ["2026-10-06"]) == 0
    record = json.loads(image_path.read_text())
    assert record["subject_sha256"] == sums["profile"]
    assert record["confirmations"][: len(committed)] == committed
    appended = record["confirmations"][len(committed) :]
    assert [entry["date"] for entry in appended] == [
        "2026-10-05",
        "2026-10-06",
    ]
    assert (
        appended[0]["provenance_sha256"]
        == hashlib.sha256(provenance.read_bytes()).hexdigest()
    )
    assert (
        appended[0]["capture_sha256"]
        == hashlib.sha256(capture.read_bytes()).hexdigest()
    )
    assert {
        path.relative_to(root): path.read_bytes()
        for path in [
            *(root / "profiles").glob("*.json"),
            *(root / "eras").glob("*.json"),
        ]
    } == hashed
    assert (
        gpp.document_sha256(gpp.load_profile(root, "tdx-c3-standard-4"))
        == sums["profile"]
    )
    assert gpp.document_sha256(gpp.load_era(root, ERA)) == sums["era"]
    statuses, errors = gpp.verify(root, FIXTURES)
    assert errors == []
    # a capture on another shape does not show this profile's firmware events
    recorded = image_path.read_bytes()
    capture.write_bytes(_capture_document(_log("gcpred-tdx-var-s8.ccel")))
    assert gpp.main(arguments) == 1
    assert image_path.read_bytes() == recorded


# The image confirmations of the managed GCP build: two development builds (a development identity
# and provenance key, not a release qualification) of one TDX image name (``CONFIRMED_IMAGE``, a
# recorded name), told apart by their provenance digests. `confirm` appended one entry per passing
# fresh-first-boot capture: three on c3-standard-4 and three on c3-standard-8, each shape
# us-central1-a twice and us-central1-b once; the first build's three entries first, the second's
# appended after them. The capture digests are those of the signed evidence documents, which this
# repository does not hold.
CONFIRMED_IMAGE = "gcp-tdx-confirmation"
CONFIRMED_BUILDS = {
    # build -> (the provenance sha256 of its TDX build, the confirmation date)
    "first": (
        "106a8f7c542d0d0b3615e03b7014d9669b159e55ce1179e890b12ee22ba798e5",
        "2026-10-08",
    ),
    "second": (
        "947016eeed73916b41f28b11da1c1a34a612f655d7015c766d56b46116137713",
        "2026-10-09",
    ),
}
IMAGE_CONFIRMATIONS = {
    "tdx-c3-standard-4": (
        (
            "8f47d277bb9395b277579afb661c13e1f8e9956cd046d2e8411912391ad692e8",
            "us-central1-a",
            "first",
        ),
        (
            "8eef7e826bd3a045d4afe99fa068e18152e4378a78a6454f5583041523817bf9",
            "us-central1-a",
            "first",
        ),
        (
            "91c3fb1d57c3d9fc6509aa408cbb22aaa109c9b1dafa3a15caf01f2be7e386f3",
            "us-central1-b",
            "first",
        ),
        # the second build's three recorded captures
        (
            "863bb97e67cf9af7634df9514f5650ae93bb17455bd385b013677892d9bae0bb",
            "us-central1-a",
            "second",
        ),
        (
            "a34d8daf5f26bc8f65bd1947d88c9e164a910f0acbceb5afbd3f1d78186de26a",
            "us-central1-a",
            "second",
        ),
        (
            "1da07c2eecab67cda16572325185cd570e7bb340a82adb5ab28729be9a4cf931",
            "us-central1-b",
            "second",
        ),
    ),
    "tdx-c3-standard-8": (
        (
            "7eb2add8495bef722540630d6f90e79812bc7d5f77bdbf13da1c1985f4d2b6d1",
            "us-central1-a",
            "first",
        ),
        (
            "d26e130ae9e6c5332dd705d4a0b8d4531d11d526dffed9010d37b5d9b2a82a5f",
            "us-central1-a",
            "first",
        ),
        (
            "b88691f6e20df5e6df8f85e23afac0704f53a63152c0121ba5b38f1fa75c3019",
            "us-central1-b",
            "first",
        ),
        # the second build's three recorded captures
        (
            "dd0bac0408ed21b1ac736eb0e9f0420f687f5bb106ece5c0cf744f4876b71bb1",
            "us-central1-a",
            "second",
        ),
        (
            "70a53064c23832ebb07cae7c36af80424694420086f02928291ef57cb62541ae",
            "us-central1-a",
            "second",
        ),
        (
            "428b83b3c66b79d7a609d95d454bf51c65652dc97b14015c636e4bf43b947bd7",
            "us-central1-b",
            "second",
        ),
    ),
}


def test_the_committed_image_confirmations_are_development_captures():
    records = sorted((PROFILES_ROOT / "qualifications").glob("*.image.json"))
    assert [path.name for path in records] == [
        f"{subject}.image.json" for subject in sorted(IMAGE_CONFIRMATIONS)
    ]
    for subject, expected in IMAGE_CONFIRMATIONS.items():
        path = PROFILES_ROOT / "qualifications" / f"{subject}.image.json"
        record = gpp.validate_image_record(
            json.loads(path.read_text()), where=path.name
        )
        assert path.read_text() == gpp.render(record)
        assert record["subject"] == subject
        assert record["subject_sha256"] == gpp.document_sha256(
            gpp.load_profile(PROFILES_ROOT, subject)
        )
        # each build's three entries, the first build's before the second's, in order
        assert [
            (entry["capture_sha256"], entry["zone"])
            for entry in record["confirmations"]
        ] == [(capture, zone) for capture, zone, _build in expected]
        for entry, (_capture, _zone, build) in zip(
            record["confirmations"], expected, strict=True
        ):
            provenance, date = CONFIRMED_BUILDS[build]
            assert entry["image"] == CONFIRMED_IMAGE
            assert entry["provenance_sha256"] == provenance
            assert entry["date"] == date
    # verify re-derives every profile and the era and checks that each image record names the
    # committed content
    statuses, errors = gpp.verify(PROFILES_ROOT, FIXTURES)
    assert errors == []
    assert {status["subject"]: status["status"] for status in statuses} == STATUSES


def test_documents_are_parsed_exactly():
    profile = gpp.load_profile(PROFILES_ROOT, "tdx-c3-standard-4")
    with pytest.raises(gpp.ProfileError, match="keys must be exactly"):
        gpp.validate_profile({**profile, "qualified": True})
    with pytest.raises(gpp.ProfileError, match="profile_id"):
        gpp.validate_profile({**profile, "profile_id": "tdx-c3-standard-8"})
    with pytest.raises(gpp.ProfileError, match="Boot0001's device path"):
        gpp.validate_profile({**profile, "boot_device_path_prefix": "00"})
    pd1 = gpp.load_profile(PROFILES_ROOT, "tdx-c3-standard-4-pd1")
    with pytest.raises(
        gpp.ProfileError, match="profile_id must be tdx-<machine_type>-pd1"
    ):
        gpp.validate_profile({**pd1, "profile_id": "tdx-c3-standard-4"})
    with pytest.raises(gpp.ProfileError, match="keys must be exactly"):
        gpp.validate_profile({**profile, "topology": "pd1"})
    with pytest.raises(gpp.ProfileError, match="keys must be exactly"):
        gpp.validate_profile({**profile, "boot0002": pd1["boot0002"]})
    with pytest.raises(gpp.ProfileError, match="unknown topology"):
        gpp.validate_profile({**pd1, "topology": "pd3"})
    # a pd2 profile carries the second data disk's option too
    with pytest.raises(gpp.ProfileError, match="missing \\['boot0003'\\]"):
        gpp.validate_profile({**pd1, "topology": "pd2"})
    # the data disk's option on the boot disk's own namespace is no pd1 profile
    with pytest.raises(gpp.ProfileError, match="NVMe namespace 2"):
        gpp.validate_profile({**pd1, "boot0002": pd1["boot0001"]})
    era = gpp.load_era(PROFILES_ROOT, ERA)
    with pytest.raises(gpp.ProfileError, match="sha256 does not match"):
        gpp.validate_era({**era, "dbx": {**era["dbx"], "sha256": "0" * 64}})
    record = json.loads(
        (PROFILES_ROOT / "qualifications" / f"{ERA}.stock.json").read_text()
    )
    bad = {**record, "observations": [{**record["observations"][0], "kind": "trusted"}]}
    with pytest.raises(gpp.ProfileError, match="kind"):
        gpp.validate_stock_record(bad, where="record")


def test_an_unknown_platform_event_shape_is_refused():
    log = _log("tdx-ubuntu-1.ccel")
    # the RTMR0 SecureBoot event re-typed: not the GCE platform shape
    platform = [
        event
        for event in gpp.parse_log(log)
        if event.mr_index == 1 and event.event_type != gpp.EV_NO_ACTION
    ]
    offset = platform[2].offset
    retyped = log[: offset + 4] + (0x80000002).to_bytes(4, "little") + log[offset + 8 :]
    with pytest.raises(gpp.ProfileError, match="unknown GCE platform event shape"):
        gpp.derive_profile(retyped, machine_type="c3-standard-4", era=ERA)


def test_the_schema_documents_name_the_tool_key_sets():
    schemas = {
        "gcp-platform-profile.schema.json": gpp.PROFILE_KEYS,
        "gcp-uefi-era.schema.json": gpp.ERA_KEYS,
        "gcp-platform-stock-qualification.schema.json": gpp.STOCK_KEYS,
        "gcp-platform-image-confirmation.schema.json": gpp.IMAGE_KEYS,
    }
    for name, keys in schemas.items():
        schema = json.loads((PROFILES_ROOT / "schema" / name).read_text())
        assert set(schema["required"]) == set(keys), name
        assert schema["additionalProperties"] is False
    profile = json.loads(
        (PROFILES_ROOT / "schema" / "gcp-platform-profile.schema.json").read_text()
    )
    # a topology adds exactly its keys, each requiring the other; an ACPI host variant
    # adds its id
    assert set(profile["properties"]) == (
        gpp.PROFILE_KEYS
        | set().union(*gpp.TOPOLOGY_KEYS.values())
        | {gpp.ACPI_VARIANT_KEY}
    )
    assert profile["properties"]["acpi_variant"]["pattern"] == "^acpi[0-9]{1,3}$"
    assert profile["properties"]["topology"]["enum"] == list(gpp.TOPOLOGIES)
    assert gpp.TOPOLOGIES == ("pd1", "pd2", "pd2-attached", "pd1-detached")
    assert profile["dependentRequired"] == {
        "boot0002": ["topology"],
        "boot0003": ["topology", "boot0002"],
        "boot0004": ["topology", "boot0002"],
        "topology": ["boot0002"],
    }
    stock = json.loads(
        (
            PROFILES_ROOT / "schema" / "gcp-platform-stock-qualification.schema.json"
        ).read_text()
    )
    assert (
        set(stock["properties"]["observations"]["items"]["required"])
        == gpp.OBSERVATION_KEYS
    )


def test_the_stock_records_name_each_log_with_its_kind_and_date():
    seen, stock, pd1, pd2, variants, boot_order = set(), set(), set(), set(), {}, {}
    acpi4_layouts = {}
    for path in (PROFILES_ROOT / "qualifications").glob("*.stock.json"):
        record = gpp.validate_stock_record(
            json.loads(path.read_text()), where=path.name
        )
        for observation in record["observations"]:
            # the three recorded raw logs are study-raw-log observations of 2026-10-03; the stock captures'
            # are stock-capture observations of 2026-10-06, the one-data-disk captures' of 2026-10-27
            if observation["kind"] == "study-raw-log":
                assert observation["date"] == "2026-10-03"
                seen.add(observation["log_sha256"])
            elif record["subject"] in ACPI4_LAYOUT_SOURCES:
                # acpi4's data-volume layouts: the stock boots of 2026-12-12, checked below
                assert observation["kind"] == "stock-capture"
                acpi4_layouts.setdefault(record["subject"], []).append(observation)
            elif record["subject"] in BOOT_ORDER_VARIANT_SOURCES:
                # the boot-order variants' stock boots: acpi3's of 2026-11-01 in zones a and c, acpi4's of
                # 2026-12-12 in us-central1-c and us-east1-c
                assert observation["kind"] == "stock-capture"
                assert observation["date"] == BOOT_ORDER_VARIANT_DATES[_acpi_generation(record["subject"])]
                boot_order.setdefault(record["subject"], []).append(observation)
            elif record["subject"] in PD2_PROFILE_SOURCES:
                # the us-central1-a stock boot per shape (2026-10-31) and the us-central1-c one
                # (2026-11-01), which logged the same CCEL
                assert observation["kind"] == "stock-capture"
                assert (observation["zone"], observation["date"]) in (
                    ("us-central1-a", "2026-10-31"),
                    ("us-central1-c", "2026-11-01"),
                )
                pd2.add(observation["log_sha256"])
            elif record["subject"] in ACPI_VARIANT_SOURCES:
                # the ACPI captures of 2026-10-27 (acpi2: the one-data-disk captures' boot of that day),
                # acpi3's zone-a boots of 2026-10-29 and acpi4's boots of 2026-12-11/12: each zone's date
                # is checked below
                assert observation["kind"] == "stock-capture"
                variants.setdefault(record["subject"], []).append(observation)
            elif record["subject"].endswith("-pd1"):
                assert observation["kind"] == "stock-capture"
                assert observation["date"] == "2026-10-27"
                pd1.add(observation["log_sha256"])
            else:
                assert observation["kind"] == "stock-capture"
                assert observation["date"] == "2026-10-06"
                stock.add(observation["log_sha256"])
    assert seen == set(RAW_LOGS.values())
    assert stock == set(STOCK_LOGS.values())
    assert pd1 == set(PD1_STOCK_LOGS.values())
    assert pd2 == set(PD2_STOCK_LOGS.values())
    assert set(boot_order) == set(BOOT_ORDER_VARIANT_SOURCES)
    for subject, observations in boot_order.items():
        log_name, _machine, _layout, _source, zones = BOOT_ORDER_VARIANT_SOURCES[subject]
        assert [(item["zone"],) for item in observations] == zones
        assert {item["log_sha256"] for item in observations} == {
            hashlib.sha256(_log(log_name)).hexdigest()
        }
        assert {item["observed_uefi_sha384"][:16] for item in observations} == {
            ACPI_VARIANT_FIRMWARE[_acpi_generation(subject)]
        }
    # each variant's observations are its boots, each of its one committed log: acpi2's one
    # us-central1-a boot of 2026-10-27 (Google's May build 53c558fe); acpi3's us-central1-c boots
    # of 2026-10-27 and one us-central1-a boot of 2026-10-29, all on Google's build 624ac419;
    # acpi4's boots of 2026-12-11 and 2026-12-12, all on Google's build 0ab78da0
    assert set(variants) == set(ACPI_VARIANT_SOURCES)
    for subject, observations in variants.items():
        log_name, _machine, _topology, variant, count, _base = ACPI_VARIANT_SOURCES[
            subject
        ]
        assert len(observations) == count
        assert {item["log_sha256"] for item in observations} == {
            hashlib.sha256(_log(log_name)).hexdigest()
        }
        if variant == "acpi4":
            # the boots zone by zone, each zone's date (2026-12-11 unless ACPI4_LATER names it)
            expected = [
                (zone, ACPI4_LATER.get((subject, zone), "2026-12-11"))
                for zone, boots in ACPI4_OBSERVATIONS[subject]
                for _ in range(boots)
            ]
        elif variant == "acpi2":
            expected = [("us-central1-a", "2026-10-27")]
        else:
            expected = [("us-central1-a", "2026-10-29")] + [
                ("us-central1-c", "2026-10-27")
            ] * (count - 1)
        assert sorted((item["zone"], item["date"]) for item in observations) == expected
        assert {item["observed_uefi_sha384"][:16] for item in observations} == {
            ACPI_VARIANT_FIRMWARE[variant]
        }
    # no variant log is an observation of a base profile
    assert not {
        *PLACEMENT_VARIANT_LOGS.values(),
        *ACPI3_LOGS.values(),
        *ACPI4_LOGS.values(),
    } & (seen | stock | pd1)
    # acpi4's data-volume layouts: each profile's boots zone by zone, all of 2026-12-12 on Google's
    # build 0ab78da0, each boot's log one of the profile's committed logs, every committed log observed
    assert set(acpi4_layouts) == set(ACPI4_LAYOUT_SOURCES)
    for subject, observations in acpi4_layouts.items():
        log_names, _machine, _layout, _acpi3, zones = ACPI4_LAYOUT_SOURCES[subject]
        assert sorted((item["zone"], item["date"]) for item in observations) == [
            (zone, "2026-12-12") for zone, boots in zones for _ in range(boots)
        ]
        assert {item["log_sha256"] for item in observations} == {
            ACPI4_LAYOUT_LOGS[name] for name in log_names
        }
        assert {item["observed_uefi_sha384"][:16] for item in observations} == {
            ACPI_VARIANT_FIRMWARE["acpi4"]
        }
        assert {item["stock_image"] for item in observations} == {
            "ubuntu-2404-noble-amd64-v20260918"
        }
    assert not set(ACPI4_LAYOUT_LOGS.values()) & (seen | stock | pd1 | pd2)
