import base64
import hashlib
import importlib.util
import json
import struct
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "guest-tools/scripts/tdx-ccel.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("tdx_ccel", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


tdx_ccel = _load_script()


def _event_log(digest: bytes, event_data: bytes = b"ACPI DATA") -> bytes:
    spec_data = (
        b"Spec ID Event03\x00"
        + struct.pack("<I", 0)
        + bytes([0, 2, 0, 2])
        + struct.pack("<IHHB", 1, tdx_ccel.TPM_ALG_SHA384, 48, 0)
    )
    first = (
        struct.pack("<II", 1, tdx_ccel.EV_NO_ACTION)
        + bytes(20)
        + struct.pack("<I", len(spec_data))
        + spec_data
    )
    second = (
        struct.pack("<IIIH", 1, 0x0A, 1, tdx_ccel.TPM_ALG_SHA384)
        + digest
        + struct.pack("<I", len(event_data))
        + event_data
    )
    return first + second


def test_parse_and_replay_sha384_event_log():
    digest = hashlib.sha384(b"measured platform data").digest()
    events = tdx_ccel.parse_event_log(_event_log(digest))

    replayed = tdx_ccel.replay_sha384(events)

    assert len(events) == 2
    assert events[1].data == b"ACPI DATA"
    assert replayed["RTMR0"] == hashlib.sha384(bytes(48) + digest).hexdigest().upper()
    assert replayed["RTMR1"] == bytes(48).hex().upper()


def test_parser_accepts_zero_padding():
    digest = bytes(range(48))

    events = tdx_ccel.parse_event_log(_event_log(digest) + bytes(128))

    assert len(events) == 2


def test_parser_rejects_undeclared_digest_algorithm():
    payload = bytearray(_event_log(bytes(48)))
    second_algorithm_offset = len(payload) - len(b"ACPI DATA") - 4 - 48 - 2
    payload[second_algorithm_offset : second_algorithm_offset + 2] = struct.pack(
        "<H", 0x000B
    )

    with pytest.raises(ValueError, match="undeclared algorithm"):
        tdx_ccel.parse_event_log(bytes(payload))


def test_quote_rtmrs_extracts_hardware_anchor(tmp_path):
    quote = bytearray(636)
    struct.pack_into("<HHI", quote, 0, 4, 2, 0x81)
    report = memoryview(quote)[48:632]
    for index, offset in enumerate((328, 376, 424, 472), start=1):
        report[offset : offset + 48] = bytes([index]) * 48
    path = tmp_path / "quote.bin"
    path.write_bytes(quote)

    assert tdx_ccel.quote_rtmrs(path) == {
        "RTMR0": "01" * 48,
        "RTMR1": "02" * 48,
        "RTMR2": "03" * 48,
        "RTMR3": "04" * 48,
    }


def test_read_artifact_accepts_service_json_wrappers(tmp_path):
    event_log = _event_log(bytes(48))
    event_path = tmp_path / "event.json"
    event_path.write_text(
        json.dumps({"event_log": base64.b64encode(event_log).decode()})
    )
    quote = bytearray(636)
    struct.pack_into("<HHI", quote, 0, 4, 2, 0x81)
    quote_path = tmp_path / "quote.json"
    quote_path.write_text(json.dumps(base64.b64encode(quote).decode()))

    assert (
        tdx_ccel.read_artifact(
            event_path,
            wrapper_key="event_log",
            max_bytes=tdx_ccel.MAX_EVENT_LOG_BYTES,
        )
        == event_log
    )
    assert tdx_ccel.quote_rtmrs(quote_path) == {
        "RTMR0": "00" * 48,
        "RTMR1": "00" * 48,
        "RTMR2": "00" * 48,
        "RTMR3": "00" * 48,
    }


# --- The GCE vTPM log's SHA-256 PCR replay -----------------

VTPM_LOGS = REPO_ROOT / "tests/fixtures/gcp_vtpm_logs"
VTPM_LOG_NAMES = ("gcpred-snp-dbg-sboff", "gcpred-snp-dbg-sbon", "gcpred-snp-var-4")
# Digests of three captured GCP SEV-SNP vTPM logs and their sysfs PCR files, copied byte for
# byte, never regenerated.
VTPM_LOG_SHA256 = {
    "gcpred-snp-dbg-sboff/tpmlog.bin": "044fef1889f570c66fd8e5b8186b8054fd3e4da77a3d3a3945e7d35de9250c0f",
    "gcpred-snp-dbg-sboff/pcr256.json": "064d14bd008ceda1354bbf7092569e186b45e7fbeaff411988954aac3f177aec",
    "gcpred-snp-dbg-sbon/tpmlog.bin": "1062a70018bcfb6446bc20269d8731e1cf09e242df7b4436ac8c64e110d7a915",
    "gcpred-snp-dbg-sbon/pcr256.json": "5b710b4d020f55b3c650ee2f324da97e275a0fab163dacc1d1ee3c73288c3b24",
    "gcpred-snp-var-4/tpmlog.bin": "e3f97dd975e61e059acd8691e3a99af3839e5d582e6f93f7e0db70148847c4ef",
    "gcpred-snp-var-4/pcr256.json": "335f47b65f238247e821e1d97014adf3d85f0250298e1343c29253c3a413852f",
}
VTPM_LOG_SIZES = {
    "gcpred-snp-dbg-sboff": 47818,
    "gcpred-snp-dbg-sbon": 50998,
    "gcpred-snp-var-4": 47818,
}


def _vtpm_events(name: str):
    return tdx_ccel.parse_event_log((VTPM_LOGS / name / "tpmlog.bin").read_bytes())


def _quoted(name: str) -> dict[str, str]:
    return json.loads((VTPM_LOGS / name / "pcr256.json").read_text())


def test_the_vtpm_log_fixtures_are_the_captured_bytes():
    lines = (VTPM_LOGS / "SHA256SUMS").read_text().splitlines()
    sums = {path: digest for digest, path in (line.split("  ", 1) for line in lines)}
    assert sums == VTPM_LOG_SHA256
    for path, digest in sums.items():
        assert hashlib.sha256((VTPM_LOGS / path).read_bytes()).hexdigest() == digest
    for name, size in VTPM_LOG_SIZES.items():
        assert (VTPM_LOGS / name / "tpmlog.bin").stat().st_size == size


@pytest.mark.parametrize("name", VTPM_LOG_NAMES)
def test_the_gce_vtpm_logs_replay_to_their_quoted_pcrs(name):
    events = _vtpm_events(name)
    quoted = _quoted(name)
    replayed = tdx_ccel.replay_sha256_pcrs(events)
    # The boot chain's PCRs (0-9 and the MOK mirror's 14); PCR10 is IMA's, not this log's.
    assert set(replayed) == {str(index) for index in (*range(10), 14)}
    for index in replayed:
        assert replayed[index] == quoted[index].upper(), index
    # PCR0's statement: GCE's firmware SVN-2 SEV-SNP value (gce_pcr0(2, "sev-snp")).
    assert replayed["0"].startswith("50597A27")
    # The Spec ID event and the two SP800-155 records at PCR index 0 extend nothing.
    head = events[:3]
    assert [event.event_type for event in head] == [tdx_ccel.EV_NO_ACTION] * 3
    assert [event.mr_index for event in head] == [0, 0, 0]
    assert head[0].data.startswith(b"Spec ID Event03")
    assert all(event.data.startswith(b"SP800-155 Event") for event in head[1:])
    assert all(
        event.event_type != tdx_ccel.EV_NO_ACTION for event in events[3:]
    ), "no EV_NO_ACTION record after the first three"


def _swap_digest(event, digest: bytes):
    return tdx_ccel.Event(
        offset=event.offset,
        mr_index=event.mr_index,
        event_type=event.event_type,
        digests={**event.digests, tdx_ccel.TPM_ALG_SHA256: digest},
        data=event.data,
    )


def test_an_altered_dropped_or_reordered_event_moves_only_its_pcr():
    events = _vtpm_events("gcpred-snp-dbg-sboff")
    quoted = {
        key: value.upper() for key, value in _quoted("gcpred-snp-dbg-sboff").items()
    }

    def moved(changed):
        replayed = tdx_ccel.replay_sha256_pcrs(changed)
        return sorted(index for index in replayed if replayed[index] != quoted[index])

    pcr4 = [index for index, event in enumerate(events) if event.mr_index == 4]
    pcr8 = [index for index, event in enumerate(events) if event.mr_index == 8]
    pcr9 = [index for index, event in enumerate(events) if event.mr_index == 9]
    altered = list(events)
    altered[pcr4[0]] = _swap_digest(events[pcr4[0]], bytes(32))
    assert moved(altered) == ["4"]
    dropped = [event for index, event in enumerate(events) if index != pcr8[5]]
    assert moved(dropped) == ["8"]
    reordered = list(events)
    first, second = pcr9[2], pcr9[3]
    reordered[first], reordered[second] = reordered[second], reordered[first]
    assert events[first].digests != events[second].digests
    assert moved(reordered) == ["9"]
    # An EV_NO_ACTION record carries no digest to replay: removing one changes nothing.
    assert moved([event for index, event in enumerate(events) if index != 1]) == []


def test_a_log_without_a_sha256_bank_is_refused():
    digest = hashlib.sha384(b"measured platform data").digest()
    events = tdx_ccel.parse_event_log(_event_log(digest))
    with pytest.raises(ValueError, match="carries no SHA-256 digest"):
        tdx_ccel.replay_sha256_pcrs(events)


@pytest.mark.parametrize("pcr", [16, 17, 23, 24])
def test_an_event_outside_the_static_pcrs_is_refused(pcr):
    event = tdx_ccel.Event(
        offset=0x40,
        mr_index=pcr,
        event_type=0x0D,
        digests={tdx_ccel.TPM_ALG_SHA256: bytes(32)},
        data=b"",
    )
    with pytest.raises(ValueError, match=f"at 0x40 targets PCR {pcr}, outside 0-15"):
        tdx_ccel.replay_sha256_pcrs([event])


def test_the_installed_cli_never_calls_the_vtpm_replay():
    """The vTPM replay is measured but inert: /usr/local/bin/tdx-ccel (main) never calls it."""
    import inspect

    assert "replay_sha256_pcrs" not in inspect.getsource(tdx_ccel.main)
    assert "replay_sha256_pcrs" not in inspect.getsource(tdx_ccel.event_document)
