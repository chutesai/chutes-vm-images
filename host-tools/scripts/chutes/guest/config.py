"""Strict immutable direct-TDX GPU launch YAML parser.

Validates a launch file against ``host-tools/scripts/config/config-schema.json`` and prints its
values as shell assignments. The schema and the launch script that calls this module are L0
components, not in this repository.
"""

from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path

import jsonschema
import yaml

SCHEMA = Path(__file__).resolve().parents[2] / "config/config-schema.json"


def parse_config(path: Path) -> dict[str, str]:
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        schema = json.loads(SCHEMA.read_text(encoding="ascii"))
        jsonschema.validate(document, schema)
    except (
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        yaml.YAMLError,
        jsonschema.ValidationError,
    ) as exc:
        raise ValueError(f"immutable GPU launch config is invalid: {exc}") from exc
    launch = document["launch"]
    artifacts = document["artifacts"]
    process = document["process"]
    provenance = document["provenance"]
    network = document["network"]
    volumes = document["volumes"]
    mode = launch["management_mode"]
    gpu_infra = volumes.get("gpu_infra", "")
    if (mode == "miner") != bool(gpu_infra):
        raise ValueError("gpu_infra attachment must match management_mode")
    return {
        "MANAGEMENT_MODE": mode,
        "GPU_PROFILE": launch["profile"],
        "GPU_ASSIGNMENT": launch["assignment"],
        "EXPECTED_ARGV_SHA256": launch["expected_argv_sha256"],
        "MACHINE_TYPE": launch["machine_type"],
        "GPU_IMAGE": artifacts["image"]["path"],
        "IMAGE_SHA256": artifacts["image"]["sha256"],
        "QEMU_BINARY": artifacts["qemu"]["path"],
        "QEMU_SHA256": artifacts["qemu"]["sha256"],
        "TDVF": artifacts["tdvf"]["path"],
        "TDVF_SHA256": artifacts["tdvf"]["sha256"],
        "KERNEL": artifacts["kernel"]["path"],
        "KERNEL_SHA256": artifacts["kernel"]["sha256"],
        "INITRD": artifacts["initrd"]["path"],
        "INITRD_SHA256": artifacts["initrd"]["sha256"],
        "MODE_CMDLINE": artifacts["cmdline"]["path"],
        "CMDLINE_SHA256": artifacts["cmdline"]["sha256"],
        "INSTANCE_ID": process["instance_id"],
        "PROCESS_NAME": process["name"],
        "GUEST_CID": str(process["guest_cid"]),
        "TAP_INTERFACE": network["tap_interface"],
        "CONFIG_VOLUME": volumes["config"],
        "SCRATCH_VOLUME": volumes["scratch"],
        "GPU_INFRA_VOLUME": gpu_infra,
        "PROVENANCE": provenance["path"],
        "PROVENANCE_SIGNATURE": provenance["signature"],
        "PROVENANCE_PUBLIC_KEY": provenance["public_key"],
    }


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: python3 -m chutes.guest.config <launch.yaml>", file=sys.stderr)
        return 2
    try:
        values = parse_config(Path(sys.argv[1]))
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    for key in sorted(values):
        print(f"{key}={shlex.quote(values[key])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
