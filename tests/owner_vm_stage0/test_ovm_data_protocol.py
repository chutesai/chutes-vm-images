"""data-volumes/v1 on the wire: the v2 keys
message beside v1, every entry rule (a shape failure is claim_key_mismatch, refused unread, every decoded
key zeroed), the shared mount-path vectors, the v2 result document and the data-volume record.
"""

import json
import uuid

import pytest
from chutes_owner_vm_stage0 import protocol
from chutes_owner_vm_stage0 import record as rec
from chutes_owner_vm_stage0.protocol import Refusal

from .conftest import BOOT_ID, RELEASE, REPO_ROOT, a_record, raw

VECTORS = REPO_ROOT / "tests/fixtures/owner-vm-volume-mount-paths.v1.json"
VOLUME_A = str(uuid.uuid5(uuid.NAMESPACE_URL, "chutes-test-volume-a"))
VOLUME_B = str(uuid.uuid5(uuid.NAMESPACE_URL, "chutes-test-volume-b"))
KEY_A = bytes([0xA1]) * 32
KEY_B = bytes([0xB2]) * 32
HEADER = "cc" * 32


def entry(
    volume_id=VOLUME_A,
    *,
    mode="first_use",
    key=KEY_A,
    header=None,
    floor=0,
    path="/data",
    accept=False,
    **changes,
) -> dict:
    item = {
        "volume_id": volume_id,
        "device_name": protocol.data_device_name(volume_id),
        "mode": mode,
        "expected_header_sha256": header,
        "volume_key": protocol.b64(key),
        "generation_floor": floor,
        "mount_path": path,
        "accept_counters": accept,
    }
    item.update(changes)
    return item


def keys_v2(owner, claim_message, volumes, **changes) -> bytes:
    unlock = claim_message["mode"] != "first_claim"
    message = owner.keys(
        claim_message,
        source=None if unlock else "seed",
        floor=3 if unlock else 0,
        schema=protocol.KEYS_V2_SCHEMA,
        volumes=volumes,
        **changes,
    )
    return raw(message)


def parse(owner, claim_message, volumes, *, max_volumes=1, **changes):
    return protocol.parse_keys(
        keys_v2(owner, claim_message, volumes, **changes),
        protocol.parse_claim(raw(claim_message)),
        boot_id=BOOT_ID,
        max_volumes=max_volumes,
    )


def refused(owner, claim_message, volumes, *, max_volumes=1, **changes):
    with pytest.raises(Refusal) as caught:
        parse(owner, claim_message, volumes, max_volumes=max_volumes, **changes)
    assert caught.value.code == "claim_key_mismatch"


@pytest.fixture
def unlock_claim(owner):
    return owner.claim(mode="unlock", header="aa" * 32)


# --- v1 and v2 ------------------------------------------------------------------------------------


def test_a_v1_message_means_no_volumes(owner, unlock_claim):
    keys = protocol.parse_keys(
        raw(owner.keys(unlock_claim, source=None, floor=3)),
        protocol.parse_claim(raw(unlock_claim)),
        boot_id=BOOT_ID,
        max_volumes=1,
    )
    assert (keys.version, keys.volumes) == (1, [])


def test_a_v2_message_names_its_volumes(owner, unlock_claim):
    keys = parse(owner, unlock_claim, [])
    assert (keys.version, keys.volumes) == (2, [])
    keys = parse(
        owner,
        unlock_claim,
        [entry(mode="open", header=HEADER, floor=4, path="/srv/x", accept=True)],
    )
    (volume,) = keys.volumes
    assert volume.volume_id == VOLUME_A
    assert volume.device_name == "ovol-" + uuid.UUID(VOLUME_A).hex
    assert (volume.mode, volume.expected_header_sha256) == ("open", HEADER)
    assert (volume.generation_floor, volume.mount_path, volume.accept_counters) == (
        4,
        "/srv/x",
        True,
    )
    assert bytes(volume.volume_key) == KEY_A
    keys.zero()
    assert bytes(volume.volume_key) == bytes(32) and bytes(keys.volume_key) == bytes(32)


def test_the_two_key_sets_never_mix(owner, unlock_claim):
    """The v2 schema carries ``volumes``; the v1 schema never does."""
    claim = protocol.parse_claim(raw(unlock_claim))
    v1_with_volumes = owner.keys(unlock_claim, source=None, floor=3, volumes=[])
    v2_without = owner.keys(
        unlock_claim, source=None, floor=3, schema=protocol.KEYS_V2_SCHEMA
    )
    other_schema = owner.keys(
        unlock_claim,
        source=None,
        floor=3,
        schema="chutes-owner-vm/v3/keys",
        volumes=[],
    )
    for message in (v1_with_volumes, v2_without, other_schema):
        with pytest.raises(Refusal) as caught:
            protocol.parse_keys(raw(message), claim, boot_id=BOOT_ID, max_volumes=1)
        assert caught.value.code == "claim_key_mismatch"
    # a v2 message is OCK-signed as v1: another key's signature is refused
    from cryptography.hazmat.primitives.asymmetric import ed25519

    forged = owner.keys(
        unlock_claim,
        source=None,
        floor=3,
        schema=protocol.KEYS_V2_SCHEMA,
        volumes=[],
        key=ed25519.Ed25519PrivateKey.generate(),
    )
    with pytest.raises(Refusal):
        protocol.parse_keys(raw(forged), claim, boot_id=BOOT_ID, max_volumes=1)


@pytest.mark.parametrize(
    "changes",
    [
        {"volume_id": "not-a-uuid"},
        {"volume_id": VOLUME_A.upper()},
        {"device_name": "ovol-" + "0" * 32},
        {"device_name": "owner-os"},
        {"mode": "format"},
        {"mode": None},
        {"expected_header_sha256": HEADER},  # a first use names no header
        {"generation_floor": 1},  # a first use reads 0
        {"generation_floor": True},
        {"mount_path": "/etc"},
        {"mount_path": None},  # always a path
        {"accept_counters": True},  # only open or recover
        {"accept_counters": 1},
        {"volume_key": protocol.b64(bytes(16))},
        {"volume_key": "not base64!"},
        {"extra": 1},
    ],
)
def test_every_first_use_entry_rule(owner, unlock_claim, changes):
    refused(owner, unlock_claim, [{**entry(), **changes}])


def test_a_missing_entry_key_is_refused(owner, unlock_claim):
    item = entry()
    del item["accept_counters"]
    refused(owner, unlock_claim, [item])
    refused(owner, unlock_claim, ["ovol"])


@pytest.mark.parametrize(
    "mode, header, floor, ok",
    [
        ("open", HEADER, 1, True),
        ("open", HEADER, 0, False),  # open: >= 1
        ("open", None, 1, False),  # open names its pin
        ("open", "CC" * 32, 1, False),
        ("recover", HEADER, 0, True),  # recover: the restored floor, >= 0
        ("recover", HEADER, 7, True),
        ("recover", None, 0, False),
        ("recover", HEADER, -1, False),
        ("resume_first_use", None, 0, True),
        ("resume_first_use", HEADER, 0, False),
        ("resume_first_use", None, 1, False),
        ("first_use", None, 0, True),
    ],
)
def test_the_mode_header_and_floor_rules(owner, unlock_claim, mode, header, floor, ok):
    volumes = [entry(mode=mode, header=header, floor=floor)]
    if ok:
        assert parse(owner, unlock_claim, volumes).volumes[0].mode == mode
    else:
        refused(owner, unlock_claim, volumes)


@pytest.mark.parametrize("mode", ["open", "recover"])
def test_accept_counters_is_for_open_and_recover(owner, unlock_claim, mode):
    volume = entry(mode=mode, header=HEADER, floor=1, accept=True)
    assert parse(owner, unlock_claim, [volume]).volumes[0].accept_counters is True


def test_at_most_data_volumes_max_entries(owner, unlock_claim):
    one, two = entry(), entry(VOLUME_B, key=KEY_B, path="/srv")
    pair = sorted([one, two], key=lambda item: item["volume_id"])
    refused(owner, unlock_claim, [one], max_volumes=0)
    refused(owner, unlock_claim, pair, max_volumes=1)
    assert len(parse(owner, unlock_claim, pair, max_volumes=2).volumes) == 2
    # sorted by volume_id, each named once
    refused(owner, unlock_claim, list(reversed(pair)), max_volumes=2)
    refused(owner, unlock_claim, [one, one], max_volumes=2)
    refused(owner, unlock_claim, {"volume": one})


def test_every_key_is_distinct(owner, unlock_claim):
    refused(owner, unlock_claim, [entry(key=owner.volume_key)])  # the OS key
    pair = sorted(
        [entry(), entry(VOLUME_B, key=KEY_A, path="/srv")],
        key=lambda item: item["volume_id"],
    )
    refused(owner, unlock_claim, pair, max_volumes=2)


@pytest.mark.parametrize(
    "mode, ok",
    [
        ("open", True),
        ("recover", True),
        ("first_use", False),
        ("resume_first_use", False),
    ],
)
def test_a_rescue_opens_only_volumes_that_hold_a_filesystem(owner, mode, ok):
    """A rescue claim's entries are open or recover; others are a malformed message."""
    claim = owner.claim(mode="unlock", header="aa" * 32, rescue=True)
    header = HEADER if mode in ("open", "recover") else None
    volumes = [entry(mode=mode, header=header, floor=1 if mode == "open" else 0)]
    if ok:
        assert parse(owner, claim, volumes).volumes[0].mode == mode
    else:
        refused(owner, claim, volumes)


def test_a_failed_parse_zeroes_every_decoded_key(owner, unlock_claim, monkeypatch):
    """The OS key, the image key and every data key decoded before a later rule fails are zeroed."""
    decoded = []
    real = protocol._parse_volume

    def spy(item, *, rescue):
        volume = real(item, rescue=rescue)
        decoded.append(volume)
        return volume

    monkeypatch.setattr(protocol, "_parse_volume", spy)
    pair = sorted(
        [entry(), entry(VOLUME_B, key=KEY_A, path="/srv")],
        key=lambda item: item["volume_id"],
    )
    refused(owner, unlock_claim, pair, max_volumes=2)
    assert len(decoded) == 2
    assert all(bytes(volume.volume_key) == bytes(32) for volume in decoded)


def test_a_source_mismatch_zeroes_the_data_keys_too(owner, monkeypatch):
    decoded = []
    real = protocol._parse_volume

    def spy(item, *, rescue):
        decoded.append(real(item, rescue=rescue))
        return decoded[-1]

    monkeypatch.setattr(protocol, "_parse_volume", spy)
    claim = owner.claim(source_sha256="f" * 64)
    with pytest.raises(Refusal) as caught:
        parse(owner, claim, [entry()])
    assert caught.value.code == "image_source_mismatch"
    assert bytes(decoded[0].volume_key) == bytes(32)


# --- the mount path and the device name ---------------------------------------------------------


def test_the_shared_mount_path_vectors():
    vectors = json.loads(VECTORS.read_text(encoding="utf-8"))
    assert vectors["schema"] == "chutes-owner-vm/v1/volume-mount-path-vectors"
    assert vectors["accept"] and vectors["refuse"]
    for path in vectors["accept"]:
        assert protocol.valid_mount_path(path), path
    for path in vectors["refuse"]:
        assert not protocol.valid_mount_path(path), path
    # the module's exact and prefix lists, all covered by the vectors
    for path in protocol.MOUNT_PATH_REFUSED:
        assert path in vectors["refuse"], path
    for prefix in protocol.MOUNT_PATH_REFUSED_UNDER:
        assert any(path.startswith(prefix) for path in vectors["refuse"]), prefix
    assert "/data" in vectors["accept"] and "/var/lib/docker" in vectors["accept"]


@pytest.mark.parametrize("path", [None, 7, b"/data", ["/data"], {"path": "/data"}])
def test_a_mount_path_is_text(path):
    assert not protocol.valid_mount_path(path)


def test_the_device_name_is_the_volumes_hex():
    volume_id = "6f1c8f0e-4b8b-5f0e-9a1d-2b3c4d5e6f70"
    assert (
        protocol.data_device_name(volume_id) == "ovol-6f1c8f0e4b8b5f0e9a1d2b3c4d5e6f70"
    )


# --- the v2 result ------------------------------------------------------------------------------


def _result(volumes=None):
    return protocol.result_document(
        vm_id="6f1c8f0e-4b8b-5f0e-9a1d-2b3c4d5e6f70",
        boot_id=BOOT_ID,
        stage0_release=RELEASE,
        generation_read=3,
        generation_written=4,
        luks_uuid="0f1e2d3c-4b5a-4968-8776-655443322110",
        header_sha256="aa" * 32,
        header_bytes=16 * 1024 * 1024,
        ssh_host_key="ssh-ed25519 AAAA",
        wireguard={},
        image_plaintext_sha256=None,
        rescue_host_key=None,
        fs_check=None,
        fs_counters_ok=True,
        volumes=volumes,
    )


def test_the_v2_result_is_the_v1_result_plus_volumes():
    v1 = _result()
    assert v1["schema"] == protocol.RESULT_SCHEMA and set(v1) == protocol.RESULT_KEYS
    v2 = _result([])
    assert v2["schema"] == protocol.RESULT_V2_SCHEMA
    assert set(v2) == protocol.RESULT_KEYS | {"volumes"} and v2["volumes"] == []
    assert {k: v for k, v in v2.items() if k not in ("schema", "volumes")} == {
        k: v for k, v in v1.items() if k != "schema"
    }
    volume = dict.fromkeys(protocol.VOLUME_RESULT_KEYS)
    volume["volume_id"] = VOLUME_A
    assert _result([volume])["volumes"] == [volume]
    with pytest.raises(ValueError):
        _result([{**volume, "extra": 1}])


def test_the_codes_are_closed():
    for code in protocol.VOLUME_REFUSAL_CODES:
        assert code.startswith("volume_data_")
    assert "volume_data_too_many" not in protocol.REFUSAL_CODES
    assert Refusal("volume_data_too_many").status == 409
    for code in ("volume_data_unused", "volume_data_io_error", "volume_data_foreign"):
        with pytest.raises(ValueError):
            Refusal(code)  # result-only codes are never a refusal


# --- the data-volume record ---------------------------------------------------------------------


def a_volume_record(generation=1, volume_id=VOLUME_A, counters=(100, 7)):
    return rec.VolumeRecord(
        volume_id=volume_id,
        generation=generation,
        stage0_release=RELEASE,
        written_at=1,
        counters=rec.Counters(*counters),
    )


def test_the_volume_record_has_its_own_label():
    record = a_volume_record(5, counters=(9, 2))
    block = rec.encode_volume(record)
    assert len(block) == rec.RECORD_BYTES
    assert block.startswith(b"chutes-owner-vm/v1/volume-generation\0{")
    assert rec.decode_volume(block) == record
    assert rec.decode_volume(bytes(rec.RECORD_BYTES)) is None
    assert record.document()["volume_id"] == VOLUME_A


def test_an_os_record_and_a_volume_record_never_stand_in_for_each_other():
    with pytest.raises(rec.RecordInvalid):
        rec.decode_volume(rec.encode(a_record(3)))
    with pytest.raises(rec.RecordInvalid):
        rec.decode(rec.encode_volume(a_volume_record(3)))


@pytest.mark.parametrize(
    "mangle",
    [
        lambda b: b.replace(b'"generation":1', b'"generation":0'),
        lambda b: b.replace(VOLUME_A.encode(), b"x" * len(VOLUME_A)),
        lambda b: b.replace(b'"volume_id"', b'"vm_id"\x20\x20\x20\x20', 1)[:4096],
        lambda b: b[:-1] + b"\x01",
        lambda b: b"x" * 4096,
        lambda b: b[:100],
    ],
)
def test_a_malformed_volume_record_is_refused(mangle):
    with pytest.raises(rec.RecordInvalid):
        rec.decode_volume(mangle(rec.encode_volume(a_volume_record(1))))
