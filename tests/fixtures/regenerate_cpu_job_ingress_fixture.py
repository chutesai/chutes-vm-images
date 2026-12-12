#!/usr/bin/env python3
"""Regenerate ``cpu_job_ingress_contract_v1.json`` (the CPU job-ingress contract).

The fixture pins every wire and argv contract of job ingress in one document: the ``job_ports``
shape of ``deploy_chute``, the podman publication argv, the ``CHUTES_PORT_<PROTO>_<port>`` env
names, the nftables workload-set update text and the ``/provision/owner-secrets`` response shape.

Run from the repository root::

    python tests/fixtures/regenerate_cpu_job_ingress_fixture.py [--fixtures-dir DIR] [--copy-to DIR ...]

It writes the canonical JSON file to ``tests/fixtures/`` (or ``--fixtures-dir``) and to every
``--copy-to`` directory, then prints its sha256.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

FIXTURES = Path(__file__).resolve().parent
REPO_ROOT = FIXTURES.parents[1]
# This directory holds pytest fixture modules (http.py, env.py, ...); http.py shadows the stdlib
# package when the directory leads sys.path, as it does when this file is executed.
sys.path[:] = [
    entry for entry in sys.path if entry and Path(entry).resolve() != FIXTURES
]
for _path in (REPO_ROOT / "src" / "chutes-agent", REPO_ROOT / "src" / "chutes-guest-common"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from chutes_agent import ingress_policy  # noqa: E402

FIXTURE_NAME = "cpu_job_ingress_contract_v1.json"

JOB_PORTS = [
    {"port": 8888, "proto": "http"},
    {"port": 9999, "proto": "udp"},
    {"port": 2202, "proto": "tcp"},
    {"port": 8080, "proto": "tcp"},
]
CHUTE_PORTS = {"primary": 8000, "logging": 8001, "attestation": 8002}
OVERLAY_IP = "10.66.0.1"
_PORT_ENV = re.compile(r"^CHUTES_PORT_(TCP|UDP|HTTP)_([0-9]+)")


def _expected_port_mappings(env: dict[str, str]) -> list[dict]:
    """The harness's ``port_mappings`` entries for the job-port env (sorted env keys, the order a
    consumer iterating the canonical fixture observes)."""
    mappings = []
    for key in sorted(env):
        match = _PORT_ENV.match(key)
        if match and env[key].isdigit():
            mappings.append(
                {
                    "proto": match.group(1),
                    "internal_port": int(match.group(2)),
                    "external_port": int(env[key]),
                    "default": False,
                }
            )
    return mappings


def render() -> dict:
    normalized = ingress_policy.normalize_job_ports(
        JOB_PORTS, ingress_policy.reserved_ports({"ports": CHUTE_PORTS})
    )
    env = ingress_policy.env_pairs(normalized)
    return {
        "schema": "chutes.cpu-job-ingress-contract",
        "version": 1,
        "job_ports": JOB_PORTS,
        "chute_ports": CHUTE_PORTS,
        "overlay_ip": OVERLAY_IP,
        "publish_args": ingress_policy.publish_args(normalized, OVERLAY_IP),
        "publish_args_unenforced": ingress_policy.publish_args(
            normalized,
            "127.0.0.1",  # the unenforced loopback shape
        ),
        "env": env,
        "workload_rules": ingress_policy.render_workload_rules(normalized),
        "expected_port_mappings": _expected_port_mappings(env),
        "owner_secrets_response": {
            "server_id": "chute-fixture",
            "secrets": {"jupyter_token": "fixture-token"},
        },
    }


def canonical_bytes(document: dict) -> bytes:
    return (
        json.dumps(document, sort_keys=True, indent=2, ensure_ascii=True) + "\n"
    ).encode("ascii")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fixtures-dir", type=Path, default=FIXTURES)
    parser.add_argument("--copy-to", type=Path, nargs="*", default=[])
    args = parser.parse_args(argv)
    raw = canonical_bytes(render())
    targets = [args.fixtures_dir / FIXTURE_NAME] + [
        d / FIXTURE_NAME for d in args.copy_to
    ]
    for target in targets:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        print(f"wrote {target}")
    print(f"sha256 {hashlib.sha256(raw).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
