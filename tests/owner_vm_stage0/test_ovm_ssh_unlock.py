"""Unlock over SSH in stage 0: the ssh-unlock route and its event, the gateway (the WireGuard peer
the document names in ``gateway_wireguard_key``) as wg0's only peer, the prompt's socket (a new disk's
phrase, a locked disk's unlock), the attempt limits, the commit without an owner signature, the hold
for the host key, and the one-mode-per-boot rule."""

import asyncio
import base64
import json
import os
import shutil
import tempfile
from pathlib import Path

import pytest
from chutes_owner_vm_stage0 import network, protocol, rescue, ssh_unlock
from chutes_guest_common import owner_phrase

from .conftest import BOOT_ID, VM_ID, FakeVolume, a_record, raw
from .test_ovm_service import OWNER_HOST_KEY, SERVER_PUBLIC, Harness, refused

UNLOCK_HOST_KEY = (
    "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIUnlockHostKeyUnlockHostKeyUnlockHost00"
)
ENTROPY = bytes(range(7, 39))
PHRASE = " ".join(owner_phrase.words_of(ENTROPY))
OTHER = " ".join(owner_phrase.words_of(bytes(range(40, 72))))
KEY = bytes(owner_phrase.derive_key(ENTROPY, owner_phrase.owner_vm_label(VM_ID)))


def document(owner, **changes):
    value = {
        "mode": "ssh-phrase/v1",
        "ssh_authorized_keys": [owner.ssh_line],
        "gateway_wireguard_key": owner.wireguard_public,
    }
    value.update(changes)
    return value


def request(owner, **changes):
    body = {
        "schema": ssh_unlock.REQUEST_SCHEMA,
        "vm_id": VM_ID,
        "document": document(owner),
    }
    body.update(changes)
    return body


@pytest.fixture(autouse=True)
def short_hold(monkeypatch):
    monkeypatch.setattr(ssh_unlock, "HANDOVER_HOLD_SECONDS", 0.05)


@pytest.fixture
def sockdir():
    # A unix socket path must stay short (108 bytes): not under pytest's basetemp.
    path = Path(tempfile.mkdtemp(prefix="ovsu-", dir="/tmp"))
    yield path
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def make_phrase(tmp_path, owner, issuer, runner, sockdir, monkeypatch):
    def build(volume=None, gcp=False):
        h = Harness(tmp_path, owner, issuer, runner, volume=volume, gcp=gcp)
        digest = ssh_unlock.document_sha256(document(owner))
        if not gcp:
            h.backend.claim_key_set_sha256 = digest
        h.token = issuer.token(
            aud="7351234567890" if gcp else h.backend.audience,
            key_set_sha256=digest,
            kid=not gcp,
        )
        h.digest = digest

        async def restrict(run):
            h.log.append("restrict")

        async def access(doc, run):
            h.log.append(("access", list(doc.keys)))
            return UNLOCK_HOST_KEY

        h.stage0.hooks.ssh_unlock_restrict = restrict
        h.stage0.hooks.ssh_unlock_access = access
        monkeypatch.setattr(ssh_unlock, "PROMPT_SOCKET", sockdir / "prompt.sock")
        original = ssh_unlock.ssh_unlock_request

        async def routed(stage0, raw_body, payload, prompt_socket=None):
            return await original(
                stage0, raw_body, payload, prompt_socket=sockdir / "prompt.sock"
            )

        monkeypatch.setattr(ssh_unlock, "ssh_unlock_request", routed)
        h.sock = str(sockdir / "prompt.sock")
        return h

    return build


async def converse(path, *requests):
    """One prompt connection: each request's reply (``progress``: every line until done)."""
    reader, writer = await asyncio.open_unix_connection(path)
    replies = []
    try:
        for value in requests:
            writer.write(json.dumps(value).encode() + b"\n")
            await writer.drain()
            if value.get("op") == "progress":
                lines = []
                while True:
                    item = json.loads(await reader.readline())
                    lines.append(item)
                    if item.get("done"):
                        break
                replies.append(lines)
            else:
                replies.append(json.loads(await reader.readline()))
    finally:
        writer.close()
    return replies


async def settle(h):
    phrase = h.stage0.phrase
    if phrase.task is not None:
        await phrase.task
    if phrase.after is not None:
        await phrase.after


# --- a new disk ----------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_new_disk_takes_a_generated_phrase_end_to_end(make_phrase, owner):
    h = make_phrase()
    response = await h.post("/owner-vm/v1/ssh-unlock", request(owner))
    assert response.status_code == 200, response.text
    answer = response.json()
    assert answer == {
        "schema": "chutes-owner-vm/v1/ssh-unlock-answer",
        "vm_id": VM_ID,
        "boot_id": BOOT_ID,
        "state": "new",
        "refusal": None,
        "server_wireguard_key": SERVER_PUBLIC,
        "listen_port": 51820,
        "peer_address": "10.66.0.2/32",
        "unlock_host_key": UNLOCK_HOST_KEY,
        "owner_host_key": None,
    }
    # The event, the gateway as the only peer, the tunnel restriction and the sshd, in that order.
    (event,) = (await h.log_document())["events"]
    assert event["label"] == "chutes-owner-vm/v1/ssh-unlock-event"
    assert json.loads(base64.b64decode(event["body_b64"])) == {
        "vm_id": VM_ID,
        "boot_id": BOOT_ID,
        "document_sha256": h.digest,
    }
    gateway = protocol.unb64(owner.wireguard_public, 32)
    assert h.log == [
        ("wireguard", b"\x05" * 32, [gateway]),
        "restrict",
        ("access", [owner.ssh_line]),
    ]
    assert h.volume.ops == ["inspect"]  # nothing opened or formatted before the phrase

    hello, generated, wrong = await converse(
        h.sock,
        {"op": "hello"},
        {"op": "generate"},
        {"op": "confirm", "words": ["zoo", "zoo", "zoo"]},
    )
    assert hello["state"] == "new" and hello["object"] == "vm"
    assert wrong == {"result": "confirm_mismatch"}
    assert h.stage0.phrase.state == "new"

    # Each session its own phrase until one is confirmed.
    (first,) = await converse(h.sock, {"op": "generate"})
    (second,) = await converse(h.sock, {"op": "generate"})
    assert len(first["words"]) == 24 and first["words"] != second["words"]
    assert len(first["confirm"]) == 3 and first["confirm"] == sorted(
        set(first["confirm"])
    )
    reader, writer = await asyncio.open_unix_connection(h.sock)

    async def ask(value):
        writer.write(json.dumps(value).encode() + b"\n")
        await writer.drain()
        return json.loads(await reader.readline())

    generated = await ask({"op": "generate"})
    words, positions = generated["words"], generated["confirm"]
    assert await ask(
        {"op": "confirm", "words": [words[p - 1][:4] for p in positions]}
    ) == {"result": "ok"}
    writer.write(b'{"op":"progress"}\n')
    await writer.drain()
    lines = []
    while True:
        item = json.loads(await reader.readline())
        lines.append(item)
        if item.get("done"):
            break
    writer.close()
    assert lines[-1] == {"done": True, "ok": True, "refusal": None}

    # The first claim ran with K of this phrase: formatted, the record (1), the seed, the keys.
    entropy = owner_phrase.parse(" ".join(words))
    expected = bytes(
        owner_phrase.derive_key(entropy, owner_phrase.owner_vm_label(VM_ID))
    )
    assert h.volume.key == expected
    assert h.volume.ops[1:8] == [
        "format",
        "inspect",
        "open",
        "map_root",
        "read_record",
        "write_record:1",
        "copy_seed",
    ]
    prepared = [entry for entry in h.log if entry[0] == "prepare_root"]
    assert prepared[0][2] == {"root": [owner.ssh_line]}
    assert ("wireguard", b"\x05" * 32, [gateway]) == h.log[0]
    assert len([e for e in h.log if isinstance(e, tuple) and e[0] == "wireguard"]) == 1
    result = h.stage0.result
    assert result["wireguard"]["server_public_key"] == SERVER_PUBLIC
    assert result["wireguard"]["peers"] == [
        {"public_key": owner.wireguard_public, "address": "10.66.0.2/32"}
    ]
    assert [name for name, _ in h.backend.calls] == ["ready"]
    await h.stage0.phrase.task
    labels = [e["label"] for e in (await h.log_document())["events"]]
    assert labels == [ssh_unlock.EVENT, protocol.HANDOVER_EVENT]

    read = (await h.get("/owner-vm/v1/ssh-unlock")).json()
    assert read["state"] == "handing_over" and read["owner_host_key"] == OWNER_HOST_KEY
    await settle(h)
    assert h.log[-1] == "finish"
    assert (await h.status())["stage"] == "handing_over"
    hello = (await converse(h.sock, {"op": "hello"}))[0]
    assert hello["state"] == "done"


@pytest.mark.asyncio
async def test_the_handover_waits_for_the_host_key_read_only_so_long(
    make_phrase, owner
):
    h = make_phrase()
    await h.post("/owner-vm/v1/ssh-unlock", request(owner))
    phrase = h.stage0.phrase
    entropy, words = owner_phrase.generate()
    assert await phrase.attempt(entropy) == "ok"
    await settle(h)  # nobody read the host key: the hold ends on its own
    assert h.log[-1] == "finish"


# --- a locked disk ---------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_locked_disk_opens_with_its_phrase_after_wrong_and_invalid_ones(
    make_phrase, owner
):
    volume = FakeVolume("luks2", key=KEY, record_=a_record(3))
    h = make_phrase(volume=volume)
    answer = (await h.post("/owner-vm/v1/ssh-unlock", request(owner))).json()
    assert answer["state"] == "locked"
    hello, invalid, wrong, wrong_count = await converse(
        h.sock,
        {"op": "hello"},
        {"op": "unlock", "phrase": "abandon " * 24},
        {"op": "unlock", "phrase": OTHER},
        {"op": "unlock", "phrase": "only three words"},
    )
    assert hello["state"] == "locked"
    assert invalid == {"result": "phrase_invalid", "detail": "checksum"}
    assert wrong == {"result": "phrase_wrong"}
    assert wrong_count == {"result": "phrase_invalid", "detail": "count"}
    assert h.stage0.phrase.state == "locked" and h.stage0.stage == "locked"
    assert h.volume.ops.count("open") == 1 and not h.volume.opened
    assert h.stage0.phrase.wrong == 1

    ok, progress = await converse(
        h.sock, {"op": "unlock", "phrase": PHRASE.upper()}, {"op": "progress"}
    )
    assert ok == {"result": "ok"}
    assert progress[-1] == {"done": True, "ok": True, "refusal": None}
    assert "write_record:4" in h.volume.ops and "format" not in h.volume.ops
    assert h.stage0.result["generation_written"] == 4
    await settle(h)
    assert h.log[-1] == "finish"


@pytest.mark.asyncio
async def test_five_attempts_per_session_and_a_delay_after_ten_wrong(
    make_phrase, owner
):
    h = make_phrase(volume=FakeVolume("luks2", key=KEY, record_=a_record(3)))
    await h.post("/owner-vm/v1/ssh-unlock", request(owner))
    phrase = h.stage0.phrase
    slept = []

    async def sleep(seconds):
        slept.append(seconds)

    phrase.sleep = sleep
    replies = await converse(h.sock, *[{"op": "unlock", "phrase": OTHER}] * 6)
    assert [r["result"] for r in replies] == ["phrase_wrong"] * 5 + [
        "too_many_attempts"
    ]
    replies = await converse(h.sock, *[{"op": "unlock", "phrase": OTHER}] * 5)
    assert [r["result"] for r in replies] == ["phrase_wrong"] * 5
    assert phrase.wrong == 10 and slept == []
    replies = await converse(h.sock, {"op": "unlock", "phrase": PHRASE})
    assert replies == [{"result": "ok"}] and slept == [30.0]
    await settle(h)
    # Nothing was wiped or refused for the wrong phrases.
    assert "format" not in h.volume.ops and h.stage0.phrase.state == "handing_over"


@pytest.mark.asyncio
async def test_a_refusal_after_the_disk_opened_ends_the_boot(make_phrase, owner):
    volume = FakeVolume(
        "luks2",
        key=KEY,
        record_=a_record(3, vm_id="00000000-0000-4000-8000-000000000000"),
    )
    h = make_phrase(volume=volume)
    await h.post("/owner-vm/v1/ssh-unlock", request(owner))
    ok, progress = await converse(
        h.sock, {"op": "unlock", "phrase": PHRASE}, {"op": "progress"}
    )
    assert ok == {"result": "ok"}
    assert progress[-1] == {"done": True, "ok": False, "refusal": "volume_foreign"}
    status = await h.status()
    assert status["stage"] == "refused" and status["refusal"] == "volume_foreign"
    hello, again = await converse(
        h.sock, {"op": "hello"}, {"op": "unlock", "phrase": PHRASE}
    )
    assert hello["state"] == "refused" and again == {"result": "refused"}


@pytest.mark.asyncio
async def test_the_validator_refusing_the_launch_is_final(make_phrase, owner):
    h = make_phrase(volume=FakeVolume("luks2", key=KEY, record_=a_record(3)))
    h.backend.refuse_ready = "vm_mount_generation_stale"
    await h.post("/owner-vm/v1/ssh-unlock", request(owner))
    assert await h.stage0.phrase.attempt(ENTROPY) == "ok"
    await h.stage0.phrase.task
    assert h.stage0.phrase.refusal == "generation_stale"
    assert protocol.HANDOVER_EVENT not in [
        e["label"] for e in (await h.log_document())["events"]
    ]


@pytest.mark.asyncio
async def test_an_unreachable_validator_is_tried_again(make_phrase, owner, monkeypatch):
    h = make_phrase(volume=FakeVolume("luks2", key=KEY, record_=a_record(3)))
    calls = []
    original = h.backend.ready

    async def flaky(entry):
        calls.append(entry)
        if len(calls) < 3:
            raise RuntimeError("Chutes validator unreachable")
        await original(entry)

    h.backend.ready = flaky
    await h.post("/owner-vm/v1/ssh-unlock", request(owner))
    phrase = h.stage0.phrase

    async def sleep(seconds):
        return None

    phrase.sleep = sleep
    assert await phrase.attempt(ENTROPY) == "ok"
    await settle(h)
    assert len(calls) == 3 and phrase.state == "handing_over"


# --- the route's rules ---------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_route_is_idempotent_within_a_boot_and_get_reads_it(
    make_phrase, owner
):
    h = make_phrase()
    refused(await h.get("/owner-vm/v1/ssh-unlock"), "result_not_ready")
    first = (await h.post("/owner-vm/v1/ssh-unlock", request(owner))).json()
    second = (await h.post("/owner-vm/v1/ssh-unlock", request(owner))).json()
    assert first == second
    assert len((await h.log_document())["events"]) == 1
    assert (await h.get("/owner-vm/v1/ssh-unlock")).json() == first


@pytest.mark.asyncio
async def test_the_document_must_hash_to_the_bound_key_set(make_phrase, owner):
    h = make_phrase()
    other = request(owner)
    other["document"] = document(owner, ssh_authorized_keys=[owner.ssh_line + " extra"])
    refused(await h.post("/owner-vm/v1/ssh-unlock", other), "claim_key_unexpected")
    refused(
        await h.post(
            "/owner-vm/v1/ssh-unlock",
            request(owner, vm_id="00000000-0000-4000-8000-000000000000"),
        ),
        "vm_id_mismatch",
    )
    for bad in (
        request(owner, schema="chutes-owner-vm/v1/claim"),
        {**request(owner), "extra": 1},
        request(owner, document={**document(owner), "mode": "other"}),
        request(owner, document=document(owner, ssh_authorized_keys=[])),
        request(owner, document=document(owner, gateway_wireguard_key="AAAA")),
    ):
        refused(await h.post("/owner-vm/v1/ssh-unlock", bad), "claim_key_unexpected")
    refused(
        await h.post("/owner-vm/v1/ssh-unlock", b"not json"), "claim_key_unexpected"
    )
    assert (await h.log_document())["events"] == []
    # A strict key set's token never admits the document either.
    refused(
        await h.post(
            "/owner-vm/v1/ssh-unlock",
            request(owner),
            token=h.issuer.token(key_set_sha256=owner.key_set_sha256),
        ),
        "claim_token_invalid",
        401,
    )


@pytest.mark.asyncio
async def test_one_mode_per_boot(make_phrase, owner, issuer):
    h = make_phrase()
    await h.post("/owner-vm/v1/ssh-unlock", request(owner))
    # A strict claim of this boot: the claim marker (and the register off its baseline).
    message = owner.claim(key_set=owner.key_set)
    refused(await h.post("/owner-vm/v1/claim", message), "claim_already_made")
    refused(
        await h.post("/owner-vm/v1/keys", owner.keys(message)), "claim_key_mismatch"
    )
    refused(
        await h.post("/owner-vm/v1/commit", owner.commit("a" * 64)), "commit_mismatch"
    )


@pytest.mark.asyncio
async def test_a_strict_claim_first_refuses_the_ssh_unlock(
    owner, issuer, runner, tmp_path
):
    # A strict VM: its token binds H(set); the document never hashes to it.
    h = Harness(tmp_path, owner, issuer, runner)
    message, response = await h.claim()
    assert response.status_code == 200
    refused(
        await h.post("/owner-vm/v1/ssh-unlock", request(owner)), "claim_key_unexpected"
    )


@pytest.mark.asyncio
async def test_gcp_binds_the_document_at_the_first_call(make_phrase, owner):
    h = make_phrase(gcp=True)
    answer = (await h.post("/owner-vm/v1/ssh-unlock", request(owner))).json()
    assert (
        answer["state"] == "new" and h.stage0.bound["claim_key_set_sha256"] == h.digest
    )


@pytest.mark.asyncio
async def test_a_register_not_at_baseline_refuses(make_phrase, owner):
    h = make_phrase()
    h.register.value = b"\x01" * 48
    refused(
        await h.post("/owner-vm/v1/ssh-unlock", request(owner)), "register_not_baseline"
    )


@pytest.mark.asyncio
async def test_a_foreign_disk_is_luks_policy(make_phrase, owner):
    h = make_phrase(volume=FakeVolume("other"))
    refused(await h.post("/owner-vm/v1/ssh-unlock", request(owner)), "luks_policy")


# --- the pieces ---------------------------------------------------------------------------------------------


def test_the_unlock_sshd_takes_keys_only_and_runs_only_the_prompt():
    text = ssh_unlock.sshd_config(Path("/run/x"))
    lines = text.splitlines()
    for expected in (
        "ListenAddress 10.66.0.1",
        "Port 22",
        "AllowUsers root",
        "AuthenticationMethods publickey",
        "PasswordAuthentication no",
        "DisableForwarding yes",
        "PermitTunnel no",
        "MaxSessions 1",
        "PermitTTY yes",
        "AuthorizedKeysFile /run/x/authorized_keys/%u",
        "ForceCommand /opt/chutes-guest/venv/bin/python -I "
        "/opt/chutes-guest/src/chutes-guest-common/chutes_guest_common/owner_unlock_prompt.py --socket /run/x/prompt.sock",
    ):
        assert expected in lines
    assert not any(line.startswith("Subsystem") for line in lines)


def test_the_prompt_file_is_where_the_sshd_runs_it():
    repo = Path(__file__).resolve().parents[2]
    assert ssh_unlock.PROMPT_FILE.endswith("chutes_guest_common/owner_unlock_prompt.py")
    assert (repo / "src/chutes-guest-common/chutes_guest_common/owner_unlock_prompt.py").is_file()


def test_the_tunnel_passes_only_the_gateways_tcp_22():
    rules = ssh_unlock.nft_rules()
    assert 'iifname "wg0" ip saddr 10.66.0.2 tcp dport 22 accept' in rules
    assert rules.rstrip().splitlines()[-3].strip() == 'iifname "wg0" drop'
    assert "table inet chutes_owner_unlock" in rules


@pytest.mark.asyncio
async def test_start_access_writes_the_key_config_and_starts_the_unit(
    tmp_path, runner, monkeypatch
):
    shells = []
    monkeypatch.setattr(rescue, "root_shell", lambda: shells.append(True))
    doc = ssh_unlock.Document(
        value={}, sha256="0" * 64, keys=("ssh-ed25519 AAAA one",), gateway_key=bytes(32)
    )
    public = await ssh_unlock.start_access(doc, runner, directory=tmp_path / "unlock")
    assert public.startswith("ssh-ed25519 ")
    assert (
        tmp_path / "unlock/authorized_keys/root"
    ).read_text() == "ssh-ed25519 AAAA one\n"
    assert oct(os.stat(tmp_path / "unlock/sshd_config").st_mode & 0o777) == "0o600"
    assert (
        oct(os.stat(tmp_path / "unlock/ssh_host_ed25519_key").st_mode & 0o777)
        == "0o600"
    )
    assert shells == [True]
    assert runner.calls[-1][0] == ["systemctl", "start", "owner-vm-unlock-sshd.service"]
    await ssh_unlock.restrict_tunnel(runner)
    assert runner.calls[-1] == (["nft", "-f", "-"], ssh_unlock.nft_rules().encode())


def test_the_unit_is_never_enabled():
    repo = Path(__file__).resolve().parents[2]
    text = (
        repo / "ansible/guest/roles/owner-vm-stage0/files/owner-vm-unlock-sshd.service"
    ).read_text()
    assert "[Install]" not in text
    assert "-f /run/chutes-owner-vm-unlock/sshd_config" in text
    assert (
        "owner-vm-unlock-sshd.service"
        in (repo / "ansible/guest/roles/owner-vm-stage0/tasks/main.yml").read_text()
    )


def test_the_document_hash_is_the_claim_key_set_label_over_an_object(owner):
    value = document(owner)
    assert ssh_unlock.document_sha256(value) == protocol.sha256_hex(
        b"chutes-owner-vm/v1/claim-key-set\0" + protocol.canonical(value)
    )
    assert ssh_unlock.document_sha256(value) != owner.key_set_sha256
    assert network.FIRST_PEER_HOST == 2 and raw(value)
