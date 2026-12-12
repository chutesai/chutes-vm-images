"""chutes-runtime-events/v1 logs as a TDX guest with runtime events serves them, for the capture and
render tests.

Built with the protocol module's own helpers, the way the guest's store builds the log: the baseline
is the register's value at the agent's first start (lowercase hex), each event's body is canonical
JSON and its digest ``H(label || 0x00 || body)``, and the register is extended by each digest in turn.
"""

from __future__ import annotations

from chutes_guest_common import runtime_events as rt

ALGORITHM = rt.REGISTERS["rtmr3"][0]


def agent_ready(
    spki_sha256: str, *, boot_id: str = "boot-1", server_id: str = "server-1"
) -> tuple[str, dict]:
    """The event the agent extends at each start, naming its attested TLS key."""
    return rt.AGENT_READY, {
        "boot_id": boot_id,
        "server_id": server_id,
        "agent_spki_sha256": spki_sha256,
    }


def guest_ops(
    *, boot_id: str = "boot-1", server_id: str = "server-1"
) -> tuple[str, dict]:
    """An operator guest login granted in this boot."""
    return rt.GUEST_OPS, {
        "boot_id": boot_id,
        "server_id": server_id,
        "enrollment_generation": 1,
        "jti_sha256": "ab" * 32,
        "ssh_key_sha256": None,
        "secrets": False,
    }


def teardown(*, config_id: str = "config-1") -> tuple[str, dict]:
    """A placement's teardown."""
    return rt.TEARDOWN, {
        "config_id": config_id,
        "placement_generation": 1,
        "reason": "stop",
    }


def entry(label: str, body: dict) -> tuple[str, bytes, bytes]:
    raw = rt.canonical(body)
    return label, raw, rt.event_digest(label, raw, ALGORITHM)


def rtmr3_log(boot_rtmr3: str, events) -> tuple[dict, list[str]]:
    """The served log of ``events`` ((label, body) pairs) over ``boot_rtmr3``, and the RTMR3 each
    prefix of it leaves (upper hex): ``[boot, after the first event, ...]``."""
    entries = [entry(label, body) for label, body in events]
    document = rt.build_document("rtmr3", boot_rtmr3.lower(), entries)
    registers = [
        rt.replay(
            bytes.fromhex(boot_rtmr3),
            [digest for *_, digest in entries[:count]],
            ALGORITHM,
        )
        .hex()
        .upper()
        for count in range(len(entries) + 1)
    ]
    return document, registers
