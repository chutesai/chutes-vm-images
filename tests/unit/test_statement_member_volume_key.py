"""The runtime statement's ``member_volume_key``: how an owner-held member volume's key arrived.

Absent (never null) without an owner-held volume, so a statement without one keeps its bytes; with
one, exactly ``{storage_uuid, key_check, initialized_this_boot, key_source}``. The agent states it
for the placement's open owner-held volume only.
"""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from chutes_guest_common import runtime_statement as wire

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = json.loads((ROOT / "tests/fixtures/runtime_statement_v1.json").read_text())
STORAGE_UUID = "9f0c6b3c-2f4c-4b8e-9d55-0a6f3c1e7b21"
FACTS = {
    "storage_uuid": STORAGE_UUID,
    "key_check": "a" * 64,
    "initialized_this_boot": True,
    "key_source": "prompt",
}


def _statement(**extra):
    statement = copy.deepcopy(FIXTURE["statement"])
    statement.update(extra)
    return statement


def test_a_statement_without_an_owner_held_volume_keeps_its_bytes():
    statement = _statement()
    model = wire.RuntimeStatementV1.model_validate(statement)
    assert "member_volume_key" not in model.model_dump(by_alias=True)
    assert wire.canonical(model.model_dump(by_alias=True)) == wire.canonical(statement)
    with pytest.raises(ValidationError, match="never null"):
        wire.RuntimeStatementV1.model_validate(_statement(member_volume_key=None))


@pytest.mark.parametrize("source", ["prompt", "posted"])
@pytest.mark.parametrize("initialized", [True, False])
def test_the_facts_of_an_owner_held_volume_round_trip(source, initialized):
    facts = {**FACTS, "key_source": source, "initialized_this_boot": initialized}
    model = wire.RuntimeStatementV1.model_validate(_statement(member_volume_key=facts))
    dumped = model.model_dump(by_alias=True)
    assert dumped["member_volume_key"] == facts
    assert wire.canonical(dumped) == wire.canonical(_statement(member_volume_key=facts))


@pytest.mark.parametrize(
    "facts",
    [
        {**FACTS, "extra": 1},
        {k: v for k, v in FACTS.items() if k != "key_source"},
        {**FACTS, "storage_uuid": STORAGE_UUID.upper()},
        {**FACTS, "storage_uuid": "volume-1"},
        {**FACTS, "key_check": "A" * 64},
        {**FACTS, "key_check": "a" * 63},
        {**FACTS, "key_check": None},
        {**FACTS, "initialized_this_boot": 1},
        {**FACTS, "initialized_this_boot": "true"},
        {**FACTS, "key_source": "typed"},
        {**FACTS, "key_source": None},
        [],
    ],
)
def test_any_other_shape_is_refused(facts):
    with pytest.raises(ValidationError):
        wire.RuntimeStatementV1.model_validate(_statement(member_volume_key=facts))


def test_the_agent_states_the_open_owner_held_volume_only():
    from chutes_agent import member_volume as mv

    def volume(custody, mounted=True, generation=3, delivery="posted"):
        value = mv.MemberVolume.__new__(mv.MemberVolume)
        value.storage_uuid = STORAGE_UUID
        value.custody = custody
        value.mounted = mounted
        value.generation = generation
        value.initialized = True
        value.key_check = "b" * 64 if custody == mv.OWNER_CUSTODY else None
        value.key_delivery = delivery
        value._key_source = {
            mv.OWNER_CUSTODY: mv.KEY_SOURCE_OWNER,
            mv.VAULT_CUSTODY: mv.KEY_SOURCE_SERVICE,
            None: mv.KEY_SOURCE_ESCROW,
        }[custody]
        value.vault_kid = value.approval_sha256 = value.approval_sequence = None
        value.approval_key = None
        return value

    assert volume(mv.OWNER_CUSTODY).member_volume_key() == {
        "storage_uuid": STORAGE_UUID,
        "key_check": "b" * 64,
        "initialized_this_boot": True,
        "key_source": "posted",
    }
    assert volume(None).member_volume_key() is None
    assert volume(mv.OWNER_CUSTODY, mounted=False).member_volume_key() is None
    assert volume(mv.OWNER_CUSTODY, generation=None).member_volume_key() is None
    with pytest.raises(RuntimeError, match="delivery path"):
        volume(mv.OWNER_CUSTODY, delivery=None).member_volume_key()
    source = (ROOT / "src/chutes-agent/chutes_agent/runtime_statement.py").read_text()
    assert 'statement["member_volume_key"] = member_volume_key' in source
    runner = SimpleNamespace(_member_volumes={})
    assert getattr(runner, "_member_volumes", {}).get("absent") is None


def test_the_statement_module_is_the_canonical_shared_copy():
    """chutes_guest_common/runtime_statement.py is byte for byte the statement module the
    verifier and the validator carry."""
    import hashlib

    module = ROOT / "src/chutes-guest-common/chutes_guest_common/runtime_statement.py"
    assert (
        hashlib.sha256(module.read_bytes()).hexdigest()
        == "f36b5739ffc26ab5cea5afd8d8454c67b8ece5f6185e284fe2c3565404700bab"
    )
