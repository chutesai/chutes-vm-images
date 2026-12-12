"""chutes-runtime-events/v1 on the guest: the store (register, log, lock, crash recovery), the
agent's records and the copies of the protocol module the verifiers share."""

import asyncio
import hashlib
import json
import struct
from pathlib import Path

import pytest
from chutes_guest_common import runtime_event_log as log
from chutes_guest_common import runtime_events as rt

ROOT = Path(__file__).resolve().parents[2]
BOOT_RTMR3 = bytes.fromhex("11" * 48)
SPKI = "ab" * 32


class FakeRegister:
    """An in-memory register: the hardware rule register = H(register || digest)."""

    def __init__(self, name="rtmr3", value=None):
        self.name = name
        self.algorithm, self.size = rt.REGISTERS[name]
        self.value = bytes(value if value is not None else bytes(self.size))
        self.extended = []
        self.fail = False

    def read(self):
        return self.value

    def extend(self, digest):
        if self.fail:
            raise log.RegisterError("the register refused")
        self.extended.append(bytes(digest))
        self.value = hashlib.new(self.algorithm, self.value + bytes(digest)).digest()


def make_store(tmp_path, name="rtmr3", value=BOOT_RTMR3):
    backend = FakeRegister(name, value) if name != "report-data" else None
    store = log.Store(name, backend=backend, state_dir=tmp_path / "events")
    store.initialize()
    return store, backend


def ready():
    return {"boot_id": "b", "server_id": "srv", "agent_spki_sha256": SPKI}


def launch(config_id="cfg-1", **changes):
    value = {
        "config_id": config_id,
        "user_id": "user-1",
        "job_id": "job-1",
        "chute_id": "chute-1",
        "container_repository": "org/image",
        "container_manifest_digest": "sha256:" + "cd" * 32,
        "code_sha256": "ef" * 32,
        "launch_token_sha256": "01" * 32,
        "enrollment_generation": 1,
        "placement_generation": 2,
        "storage_mode": "member_volume",
        "isolated_netuid": None,
        "container_root": False,
        "ssh_enabled": True,
        "image_encryption": None,
        "member_volume": {
            "storage_uuid": "8d3b0f0e-0000-4000-8000-000000000001",
            "profile_id": "p",
            "custody": "owner",
        },
    }
    value.update(changes)
    return value


def verified(store, backend):
    """The verifier's view of this store's log."""
    document = store.document()
    return rt.verify_log(
        document,
        register=store.register_name,
        baseline=BOOT_RTMR3.hex() if store.register_name == "rtmr3" else rt.default_baseline(store.register_name),
        quoted=backend.read().hex() if backend is not None else None,
    )


# --- the shared module is the verifiers' byte copy ---------------------------------------------


def test_the_protocol_module_is_one_byte_copy_with_the_statement_beside_it():
    """chutes_guest_common/runtime_events.py and runtime_statement.py are byte copies of
    chutes-attest's runtime_events.py and statement.py (and of the validator's). The verifier's
    copy is compared when the submodule carries it."""
    ours = ROOT / "src/chutes-guest-common/chutes_guest_common/runtime_events.py"
    theirs = ROOT / "external/chutes-attest/chutes_attest/runtime_events.py"
    if theirs.is_file():
        assert ours.read_bytes() == theirs.read_bytes()
    text = ours.read_text(encoding="utf-8")
    assert "import chutes_" not in text and "from chutes_" not in text


# --- the store ------------------------------------------------------------------------------------


def test_extensions_replay_and_verify(tmp_path):
    store, backend = make_store(tmp_path)
    store.extend(rt.AGENT_READY, ready())
    from chutes_agent import runtime_events_agent as agent

    store.extend(rt.PLACEMENT, agent.placement_body(launch(), "srv"))
    state = verified(store, backend)
    assert state.current["config_id"] == "cfg-1"
    assert json.loads((tmp_path / "events" / log.LOG_NAME).read_bytes()) == store.document()
    assert ((tmp_path / "events" / log.LOG_NAME).stat().st_mode & 0o777) == 0o644
    assert not (tmp_path / "events" / log.PENDING_NAME).exists()


def test_a_second_start_keeps_the_log(tmp_path):
    store, backend = make_store(tmp_path)
    store.extend(rt.AGENT_READY, ready())
    again = log.Store("rtmr3", backend=backend, state_dir=tmp_path / "events")
    again.initialize()
    assert len(again.document()["events"]) == 1
    assert again.document()["baseline"] == BOOT_RTMR3.hex()


def test_pcr15_must_be_zero_at_the_first_start(tmp_path):
    with pytest.raises(log.RegisterError):
        make_store(tmp_path, "pcr15", value=b"\x01" * 32)
    store, backend = make_store(tmp_path / "zero", "pcr15", value=bytes(32))
    store.extend(rt.AGENT_READY, ready())
    verified(store, backend)


def test_a_refused_extension_records_nothing_and_settles(tmp_path):
    store, backend = make_store(tmp_path)
    store.extend(rt.AGENT_READY, ready())
    backend.fail = True
    with pytest.raises(log.RegisterError):
        store.extend(rt.TEARDOWN, {"config_id": "c", "placement_generation": 1, "reason": "stop"})
    backend.fail = False
    # The pending event was never extended: it is dropped, and the log still replays.
    assert len(store.document()["events"]) == 1
    assert not (tmp_path / "events" / log.PENDING_NAME).exists()


def test_an_extension_interrupted_after_the_register_is_kept(tmp_path):
    store, backend = make_store(tmp_path)
    store.extend(rt.AGENT_READY, ready())

    def crash(document):
        raise KeyboardInterrupt

    store._write_document, original = crash, store._write_document
    with pytest.raises(KeyboardInterrupt):
        store.extend(rt.GUEST_OPS, {
            "boot_id": "b", "server_id": "srv", "enrollment_generation": 1,
            "jti_sha256": "02" * 32, "ssh_key_sha256": None, "secrets": False,
        })
    store._write_document = original
    assert (tmp_path / "events" / log.PENDING_NAME).exists()
    # The register took the guest-ops event; recovery keeps it, and the verifier refuses the boot.
    document = store.document()
    assert [item["label"] for item in document["events"]] == [rt.AGENT_READY, rt.GUEST_OPS]
    with pytest.raises(rt.RuntimeEventsRefused) as refused:
        verified(store, backend)
    assert refused.value.code == "guest_ops_seen"


def test_a_register_that_does_not_replay_refuses_every_later_use(tmp_path):
    store, backend = make_store(tmp_path)
    store.extend(rt.AGENT_READY, ready())
    backend.extend(b"\x07" * 48)  # extended outside the log
    with pytest.raises(log.RegisterError):
        store.document()
    with pytest.raises(log.RegisterError):
        store.extend(rt.AGENT_READY, ready())


def test_report_data_mode_keeps_a_log_without_a_register(tmp_path):
    store, _ = make_store(tmp_path, "report-data")
    store.extend(rt.AGENT_READY, ready())
    assert store.document()["baseline"] is None
    assert not log.has_register(store)
    verified(store, None)


def test_close_placement_is_idempotent(tmp_path):
    from chutes_agent import runtime_events_agent as agent

    store, backend = make_store(tmp_path)
    store.extend(rt.AGENT_READY, ready())
    store.extend(rt.PLACEMENT, agent.placement_body(launch(), "srv"))
    assert store.close_placement("cfg-1", "stop") is True
    assert store.close_placement("cfg-1", "stop") is False
    assert store.close_placement("cfg-9", "stop") is False
    assert verified(store, backend).current is None
    teardown = json.loads(
        __import__("base64").b64decode(store.document()["events"][-1]["body_b64"])
    )
    assert teardown == {"config_id": "cfg-1", "placement_generation": 2, "reason": "stop"}


def test_an_agent_restart_interrupts_the_placement_until_its_teardown(tmp_path):
    """A restarted agent's agent-ready leaves the open placement interrupted: the evidence still
    verifies (no open placement), no new placement opens before the restart teardown, and the
    teardown closes it."""
    from chutes_agent import runtime_events_agent as agent

    store, backend = make_store(tmp_path)
    store.extend(rt.AGENT_READY, ready())
    agent.record_placement(launch(), "srv", store)
    store.extend(rt.AGENT_READY, ready())
    state = verified(store, backend)
    assert state.current is None and state.interrupted["config_id"] == "cfg-1"
    with pytest.raises(RuntimeError, match="placement_not_closed"):
        agent.record_placement(launch("cfg-2"), "srv", store)
    asyncio.run(agent.retire_open_placement(store))
    agent.record_placement(launch("cfg-2"), "srv", store)
    state = verified(store, backend)
    assert state.current["config_id"] == "cfg-2" and state.earlier_placements == 1


def test_a_redelivered_launch_records_nothing_but_another_under_the_same_ids_refuses(tmp_path):
    from chutes_agent import runtime_events_agent as agent

    store, _ = make_store(tmp_path)
    store.extend(rt.AGENT_READY, ready())
    agent.record_placement(launch(), "srv", store)
    agent.record_placement(launch(launch_token_sha256="02" * 32), "srv", store)
    assert len(store.document()["events"]) == 2
    with pytest.raises(RuntimeError, match="placement_not_closed"):
        agent.record_placement(
            launch(container_manifest_digest="sha256:" + "00" * 32), "srv", store
        )


def test_the_log_refuses_growth_past_its_bound(tmp_path, monkeypatch):
    store, _ = make_store(tmp_path)
    monkeypatch.setattr(rt, "MAX_EVENTS", 2)
    store.extend(rt.AGENT_READY, ready())
    store.extend(rt.AGENT_READY, ready())
    with pytest.raises(log.RegisterError, match="full"):
        store.extend(rt.AGENT_READY, ready())


def test_frozen_holds_extensions_until_the_quote_is_taken(tmp_path):
    store, backend = make_store(tmp_path)
    store.extend(rt.AGENT_READY, ready())
    order = []

    async def scenario():
        async with store.frozen() as document:
            extension = asyncio.create_task(asyncio.to_thread(
                store.extend, rt.AGENT_READY, ready()
            ))
            await asyncio.sleep(0.3)
            order.append(("quoted", backend.read(), len(document["events"])))
        await extension
        order.append(("extended", backend.read()))

    asyncio.run(scenario())
    quoted, value, count = order[0]
    assert count == 1
    assert value == rt.replay(BOOT_RTMR3, [bytes.fromhex(store.document()["events"][0]["digest"])], "sha384")
    assert order[1][1] != value


def test_the_lock_times_out_instead_of_hanging(tmp_path):
    store, _ = make_store(tmp_path)
    other = log.Store("rtmr3", backend=FakeRegister(), state_dir=tmp_path / "events", lock_timeout=0.2)
    with store._locked():
        with pytest.raises(log.RegisterError, match="locked"):
            other.document()


def test_the_capability_file(tmp_path, monkeypatch):
    path = tmp_path / "cap.json"
    monkeypatch.setattr(log, "CAPABILITY_PATH", path)
    assert log.capability() is False
    path.write_text(json.dumps({"protocol": rt.PROTOCOL}))
    assert log.capability() is True
    path.write_text(json.dumps({"protocol": "chutes-runtime-events/v2"}))
    with pytest.raises(log.RegisterError):
        log.capability()


def test_the_vtpm_commands():
    digest = b"\x05" * 32
    command = log.VtpmPcr15.extend_command(digest)
    tag, size, code = struct.unpack(">HII", command[:10])
    assert (tag, size, code) == (log.TPM_ST_SESSIONS, len(command), log.TPM_CC_PCR_EXTEND)
    assert struct.unpack(">I", command[10:14])[0] == 15 and command.endswith(digest)
    answer = (
        struct.pack(">HII", 0x8001, 0, 0)
        + struct.pack(">I", 7)
        + struct.pack(">I", 1)
        + struct.pack(">HB", log.TPM_ALG_SHA256, 3)
        + bytes([0, 0x80, 0])
        + struct.pack(">I", 1)
        + struct.pack(">H", 32)
        + b"\x09" * 32
    )
    assert log.VtpmPcr15.parse_read(answer) == b"\x09" * 32
    with pytest.raises(log.RegisterError):
        log.VtpmPcr15.parse_read(answer[:20])


def test_the_rtmr3_extender_argv(tmp_path):
    calls = []
    register = log.TdxRtmr3(path=tmp_path / "rtmr3", run=lambda argv, **_: calls.append(argv))
    register.extend(b"\x01" * 48)
    assert calls == [[log.RTMR_EXTENDER, "--index", "3", "--data", "01" * 48]]
    with pytest.raises(log.RegisterError):
        register.extend(b"\x01" * 32)


# --- the agent's records --------------------------------------------------------------------------


def test_the_placement_body_has_the_protocols_shape():
    from chutes_agent import runtime_events_agent as agent

    body = agent.placement_body(
        launch(
            image_encryption={
                "scheme": "ocicrypt-jwe/v1",
                "config_digest": "sha256:" + "aa" * 32,
                "recipient_spki_sha256": "bb" * 32,
            },
            endpoint_isolation={"mode": "isolated", "callers": [], "callers_sha256": "cc" * 32},
            isolated_netuid=None,
        ),
        "srv",
    )
    rt.validate_body(rt.PLACEMENT, body)
    assert body["owner"] == "user-1"
    assert body["image_key"]["config_digest"] == "sha256:" + "aa" * 32
    assert body["isolation"]["endpoint_callers_sha256"] == "cc" * 32
    assert body["volumes"] == [
        {"kind": "member", "id": "8d3b0f0e-0000-4000-8000-000000000001", "custody": "owner"}
    ]


def test_record_placement_refuses_after_guest_ops(tmp_path):
    from chutes_agent import runtime_events_agent as agent

    store, _ = make_store(tmp_path)
    store.extend(rt.AGENT_READY, ready())
    store.extend(rt.GUEST_OPS, {
        "boot_id": "b", "server_id": "srv", "enrollment_generation": 1,
        "jti_sha256": "02" * 32, "ssh_key_sha256": None, "secrets": True,
    })
    with pytest.raises(RuntimeError, match="guest_ops_seen"):
        agent.record_placement(launch(), "srv", store)
    assert [e["label"] for e in store.document()["events"]][-1] == rt.GUEST_OPS


def test_record_placement_refuses_beside_an_open_placement(tmp_path):
    from chutes_agent import runtime_events_agent as agent

    store, _ = make_store(tmp_path)
    store.extend(rt.AGENT_READY, ready())
    agent.record_placement(launch(), "srv", store)
    with pytest.raises(RuntimeError, match="placement_not_closed"):
        agent.record_placement(launch("cfg-2"), "srv", store)


def test_records_without_a_store_are_no_ops():
    from chutes_agent import runtime_events_agent as agent

    log.activate(None)
    agent.record_placement(launch(), "srv")
    asyncio.run(agent.record_key_release("cfg-1", "image-key", None, "owner-post"))
    asyncio.run(agent.record_teardown("cfg-1", 1, "stop"))
    assert agent.request_log({"x": 1}) is None


def test_start_extends_agent_ready_with_the_attested_key(tmp_path, monkeypatch):
    from chutes_agent import runtime_events_agent as agent
    from chutes_guest_services.providers import base

    cap = tmp_path / "cap.json"
    cap.write_text(json.dumps({"protocol": rt.PROTOCOL}))
    monkeypatch.setattr(log, "CAPABILITY_PATH", cap)
    boot = tmp_path / "boot_id"
    boot.write_text("boot-1\n")
    monkeypatch.setattr(log, "BOOT_ID_PATH", boot)
    monkeypatch.setattr(base, "detect_tee_type", lambda: "tdx")
    monkeypatch.setattr(base, "compute_cert_pubkey_hash", lambda _path: SPKI)
    backend = FakeRegister("rtmr3", BOOT_RTMR3)

    def factory(name):
        assert name == "rtmr3"
        return log.Store(name, backend=backend, state_dir=tmp_path / "events")

    config = type("C", (), {"cert_path": "/x"})()
    try:
        store = asyncio.run(agent.start(config, "srv-1", model_b=False, store_factory=factory))
        assert log.current() is store
        state = verified(store, backend)
        assert state.agent_spki_sha256 == SPKI
        body = json.loads(
            __import__("base64").b64decode(store.document()["events"][0]["body_b64"])
        )
        assert body == {"boot_id": "boot-1", "server_id": "srv-1", "agent_spki_sha256": SPKI}
        assert agent.request_log(store.document()) is not None
    finally:
        log.activate(None)
    monkeypatch.setattr(log, "CAPABILITY_PATH", tmp_path / "absent.json")
    assert asyncio.run(agent.start(config, "srv-1", model_b=False)) is None


def test_the_register_by_platform():
    from chutes_agent import runtime_events_agent as agent

    assert agent.register_name("tdx", model_b=False) == "rtmr3"
    assert agent.register_name("tdx", model_b=True) == "rtmr3"
    assert agent.register_name("sev-snp", model_b=False) == "pcr15"
    assert agent.register_name("sev-snp", model_b=True) == "report-data"
    with pytest.raises(log.RegisterError):
        agent.register_name(None, model_b=False)


def test_the_member_volume_quote_is_taken_under_the_log_and_carries_it(tmp_path, monkeypatch):
    """luks_quote holds the log's lock across the quote (no extension can land between the log
    it sends and the register the quote carries) and sends that log."""
    from types import SimpleNamespace

    from chutes_agent import member_volume
    from chutes_guest_services.providers import base

    store, backend = make_store(tmp_path)
    store.extend(rt.AGENT_READY, ready())
    other = log.Store("rtmr3", backend=backend, state_dir=tmp_path / "events", lock_timeout=0.2)
    held = []

    class Provider:
        last_cert_chain = None

        async def get_quote(self, slot, cert_path=None):
            try:
                other.document()
            except log.RegisterError:
                held.append(True)
            return b"quote"

    monkeypatch.setattr(base, "detect_tee_type", lambda: "tdx")
    monkeypatch.setattr(base, "get_quote_provider", lambda tee: Provider())
    log.activate(store)
    try:
        body = asyncio.run(
            member_volume.luks_quote(SimpleNamespace(cert_path="/x"), "ab" * 32, "cd" * 32)
        )
    finally:
        log.activate(None)
    assert held == [True]
    assert body["runtime_events"] == store.document()


def test_the_protocol_module_is_the_canonical_shared_copy():
    """chutes_guest_common/runtime_events.py is byte for byte the protocol module the verifiers,
    the key service and the validator carry (chutes-runtime-events/v1)."""
    import hashlib

    module = ROOT / "src/chutes-guest-common/chutes_guest_common/runtime_events.py"
    assert (
        hashlib.sha256(module.read_bytes()).hexdigest()
        == "0f75157be441cc8605e79e306cb7d8ec9264eaadfd7343438b420d87b289cb5f"
    )
