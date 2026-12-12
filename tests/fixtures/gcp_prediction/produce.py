#!/usr/bin/env python3
"""Producer of ``tests/fixtures/gcp_prediction/``.

Reads only the capture directory named by ``--gp`` (extracted GCP guest images and the boot logs
captured from them) and writes, deterministically: the ``chutes.gcp-prediction-inputs.v1`` digest
manifests ``inputs-*.json`` (only digests and the small boot-chain inputs, never a kernel, initrd,
firmware or EFI binary), ``evidence-events.json`` (event-digest extracts of the captured logs) and
``static-golden.json`` (the GRUB events the predictor emits for a static ``grub.cfg``).

Usage: ``produce.py --gp <capture root> --out tests/fixtures/gcp_prediction``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parents[2] / "guest-tools" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import gcp_prediction as model  # noqa: E402

# The kernel releases of the recorded 1.11.0 images and of the stock Ubuntu control.
RECORDED_KERNEL = "7.0.0-28-generic"
KERNEL_STOCK = "7.0.0-1011-gcp"
# The 1.11.0 TDX image's verity root hash, from its first boot's kernel command line.
RECORDED_TDX_ROOTHASH = "405c92d3903bd2f80624877871eea3144b0b7ac67aadbc8c1ae0c6914dc14cba"
# The recorded 1.11.0 TDX boots whose event dumps go to ``aug-tdx-dumps``.
RECORDED_TDX_BOOTS = [f"boot-{index}" for index in range(1, 9)] + [
    f"capture-{index}" for index in range(1, 5)
]
CCEL_REGISTERS = {1: "RTMR0", 2: "RTMR1", 3: "RTMR2"}
VTPM_REGISTERS = {0: "PCR0", 4: "PCR4", 7: "PCR7", 8: "PCR8", 9: "PCR9"}
_DUMP_LINE = re.compile(r"\s*(\d+) mr(\d) (EV_[A-Z0-9_]+)\s+([0-9a-f]{32}|-)\s.*")
_DUMP_TYPES = {
    "EV_EFI_HANDOFF_TABLES2": model.EV_EFI_HANDOFF_TABLES2,
    "EV_EFI_PLATFORM_FIRMWARE_BLOB2": model.EV_EFI_PLATFORM_FIRMWARE_BLOB2,
    "EV_EFI_VARIABLE_DRIVER_CONFIG": model.EV_EFI_VARIABLE_DRIVER_CONFIG,
    "EV_SEPARATOR": model.EV_SEPARATOR,
    "EV_PLATFORM_CONFIG_FLAGS": model.EV_PLATFORM_CONFIG_FLAGS,
    "EV_EFI_VARIABLE_BOOT": model.EV_EFI_VARIABLE_BOOT,
    "EV_EFI_ACTION": model.EV_EFI_ACTION,
    "EV_EFI_GPT_EVENT": model.EV_EFI_GPT_EVENT,
    "EV_EFI_BOOT_SERVICES_APPLICATION": model.EV_EFI_BOOT_SERVICES_APPLICATION,
    "EV_EFI_VARIABLE_AUTHORITY": model.EV_EFI_VARIABLE_AUTHORITY,
    "EV_IPL": model.EV_IPL,
    "EV_NO_ACTION": model.EV_NO_ACTION,
}


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / filename)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


predictor = _load("gcp_produce_predictor", "gcp-predict-measurements.py")
ccel = _load("gcp_produce_tdx_ccel", "tdx-ccel.py")


def _write(path: Path, document) -> None:
    path.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n")


def _event_text(event) -> str:
    data = event.data
    if event.event_type in (
        model.EV_EFI_VARIABLE_DRIVER_CONFIG,
        model.EV_EFI_VARIABLE_BOOT,
        model.EV_EFI_VARIABLE_AUTHORITY,
    ):
        name_length = int.from_bytes(data[16:24], "little")
        return "var " + data[32 : 32 + 2 * name_length].decode("utf-16-le")
    stripped = data.rstrip(b"\0")
    try:
        text = stripped.decode("ascii")
    except UnicodeDecodeError:
        return "hex " + data.hex()
    if all(32 <= ord(char) < 127 or char in "\t\n" for char in text):
        return text
    return "hex " + data.hex()


def _log_extract(log: bytes, registers: dict, algorithm: int) -> dict:
    events = ccel.parse_event_log(log)
    by_register: dict = {name: [] for name in registers.values()}
    for event in events:
        if event.event_type == model.EV_NO_ACTION or event.mr_index not in registers:
            continue
        by_register[registers[event.mr_index]].append(
            [
                event.event_type,
                event.digests[algorithm].hex().upper(),
                _event_text(event),
            ]
        )
    return by_register


def _replay(extract: dict, algorithm: str) -> dict:
    return {
        register: model.replay((bytes.fromhex(item[1]) for item in events), algorithm)
        for register, events in extract.items()
    }


def _dump_extract(text: str) -> dict:
    """The digest prefixes of RTMR0 and RTMR1 in one captured TDX CCEL dump."""
    out: dict = {"RTMR0": [], "RTMR1": []}
    for line in text.splitlines():
        match = _DUMP_LINE.fullmatch(line)
        if match is None or match.group(3) == "EV_NO_ACTION":
            continue
        register = CCEL_REGISTERS.get(int(match.group(2)))
        if register in out:
            out[register].append([_DUMP_TYPES[match.group(3)], match.group(4).upper()])
    return out


def manifests(gp: Path, out: Path) -> dict:
    update = (gp / "img/2dc7/tdx/rootfs-extract/dbxupdate_x64.bin").read_bytes()
    trees = {
        "inputs-2dc7-tdx.json": ("img/2dc7/tdx", RECORDED_KERNEL),
        "inputs-2dc7-snp.json": ("img/2dc7/snp", RECORDED_KERNEL),
        "inputs-dbg-snp.json": ("img/dbg/snp", RECORDED_KERNEL),
        "inputs-ubuntu-v20260918.json": ("img/ubuntu-v20260918", KERNEL_STOCK),
    }
    written = {}
    for name, (tree, release) in trees.items():
        root = gp / tree
        esp = root / "esp" if (root / "esp").is_dir() else gp / "img/2dc7/snp/esp"
        manifest = predictor.build_inputs(
            sectors=(root / "disk/lba0-33.bin").read_bytes(),
            esp=esp,
            boot=root / "boot",
            dbx_update=update,
            kernel_release=release,
            require_static=False,
        )
        (out / name).write_bytes(predictor.canonical_bytes(manifest))
        written[name] = manifest
    return written


def evidence(gp: Path, out: Path) -> None:
    live = gp / "evidence/live"
    document: dict = {"aug-tdx-dumps": {}, "aug-snp-quotes": {}}
    for boot in RECORDED_TDX_BOOTS:
        dump = gp / "out" / f"tdx-2dc7-{boot}.events.txt"
        document["aug-tdx-dumps"][boot] = _dump_extract(dump.read_text())
    for name, path in (
        ("tdx-orig-1", live / "tdx-orig-1.ccel"),
        ("tdx-orig-1-boot2", live / "tdx-orig-1-boot2.ccel"),
    ):
        extract = _log_extract(path.read_bytes(), CCEL_REGISTERS, ccel.TPM_ALG_SHA384)
        document[name] = {"registers": _replay(extract, "sha384"), "events": extract}
    for boot in ("boot-1", "boot-2", "boot-3"):
        quoted = json.loads((gp / "out" / f"snp2dc7-{boot}.json").read_text())
        document["aug-snp-quotes"][boot] = {
            register: quoted[register]["quoted"]
            for register in ("PCR0", "PCR4", "PCR7", "PCR8", "PCR9")
        }
    for name in ("gcpred-snp-dbg-sboff", "gcpred-snp-dbg-sbon", "gcpred-snp-var-4"):
        extract = _log_extract(
            (live / name / "tpmlog.bin").read_bytes(), VTPM_REGISTERS, 0x000B
        )
        quoted = json.loads((live / name / "pcr256.json").read_text())
        document[name] = {
            "registers": {
                f"PCR{index}": quoted[str(index)].upper() for index in (0, 4, 7, 8, 9)
            },
            "events": extract,
        }
    _write(out / "evidence-events.json", document)


def golden(out: Path) -> None:
    """The GRUB events of a static ``grub.cfg`` over the 1.11.0 TDX manifest's binaries."""
    manifest = json.loads((out / "inputs-2dc7-tdx.json").read_text())
    cmdline = model.gcp_static_cmdline(RECORDED_TDX_ROOTHASH, debug_build=False)
    grub_cfg = model.render_static_grub_cfg(RECORDED_KERNEL, cmdline)
    manifest["boot"]["grub_cfg"] = {
        "bytes": grub_cfg.hex(),
        "digests": model.digests_of(grub_cfg),
    }
    manifest["boot"]["kernel_cmdline"] = cmdline
    pcr8, pcr9 = model.vtpm_grub_events(manifest)
    document = {
        "kernel_release": RECORDED_KERNEL,
        "kernel_cmdline": cmdline,
        "grub_cfg": grub_cfg.decode(),
        "RTMR2": [event.entry("sha384") for event in model.tdx_rtmr2_events(manifest)],
        "PCR8": [event.entry("sha256") for event in pcr8],
        "PCR9": [event.entry("sha256") for event in pcr9],
    }
    _write(out / "static-golden.json", document)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gp", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    manifests(args.gp, args.out)
    evidence(args.gp, args.out)
    golden(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
