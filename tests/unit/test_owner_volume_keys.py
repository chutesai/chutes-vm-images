"""Owner-held container volume keys on the guest: the signed owner shape, the open's wait for the
owner's key, the hand-off store and ``POST /volume-key``, the SSH prompt and its program, the
unlock container and the runner.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import sys
import threading
from pathlib import Path

import httpx
import pytest
from chutes_agent import member_volume as mv
from chutes_agent import volume_keys as vk
from chutes_agent import volume_unlock
from chutes_guest_common import owner_phrase, owner_unlock_prompt
from chutes_guest_common import volume_keys as handoff
from test_member_volume_agent import (  # noqa: F401 - fixtures
    STORAGE_UUID,
    _Api,
    _flow_context,
    _quote,
    guest,
    owner,
)

_PROVISION_SRC = Path(__file__).resolve().parents[2] / "src" / "chutes-provision"
if str(_PROVISION_SRC) not in sys.path:
    sys.path.insert(0, str(_PROVISION_SRC))

CONFIG_ID = "config-1"
LABEL = owner_phrase.volume_label(STORAGE_UUID)
ENTROPY = bytes(range(32))
WORDS = owner_phrase.words_of(ENTROPY)
KEY = bytes(owner_phrase.derive_key(ENTROPY, LABEL))
CHECK = owner_phrase.key_check(KEY, LABEL)


def _store(tmp_path):
    root = tmp_path / "volume-keys"
    root.mkdir(mode=0o700, exist_ok=True)
    os.chmod(root, 0o700)
    return handoff.VolumeKeyStore(root, require_private=False)


# ------------------------------------------------------------------------- the signed claim


def _payload(member):
    return {
        "storage_mode": "member_volume",
        "member_volume": member,
        "default_volume_id": None,
        "storage_session_exchange_allowed": False,
    }


def _owner_member(**changes):
    member = {
        "storage_uuid": STORAGE_UUID,
        "profile_id": "gcp-container-pd-v1",
        "size_gb": 10,
        "target": "/data",
        "custody": "owner",
        "key_check": CHECK,
    }
    member.update(changes)
    return member


def test_the_owner_shape_is_signed_exactly():
    _mode, signed = mv.signed_storage(_payload(_owner_member()))
    assert signed["custody"] == "owner" and signed["key_check"] == CHECK
    _mode, signed = mv.signed_storage(_payload(_owner_member(key_check=None)))
    assert signed["key_check"] is None
    _mode, escrow = mv.signed_storage(
        _payload(
            {
                k: v
                for k, v in _owner_member().items()
                if k not in ("custody", "key_check")
            }
        )
    )
    assert "custody" not in escrow
    for bad in (
        _owner_member(custody="chutes_escrow"),
        _owner_member(key_check="A" * 64),
        _owner_member(key_check=7),
    ):
        with pytest.raises(RuntimeError, match="owner-held"):
            mv.signed_storage(_payload(bad))
    partial = _owner_member()
    del partial["key_check"]
    with pytest.raises(RuntimeError, match="malformed"):
        mv.signed_storage(_payload(partial))


# ------------------------------------------------------------------------- the open


class _OwnerApi(_Api):
    def __init__(self, context, *, key_check=CHECK, **kwargs):
        super().__init__(context, **kwargs)
        self.key_check = key_check

    async def key(self, body):
        status, answer = await super().key(body)
        if status == 200 and isinstance(answer, dict) and "passphrase" in answer:
            answer = {k: v for k, v in answer.items() if k != "passphrase"}
            answer.update(custody="owner", key_check=self.key_check)
        return status, answer


def _owner_volume(key_check, waited):
    async def key_wait(volume, check):
        waited.append(check)
        if check is None:
            return KEY, CHECK
        return KEY, check

    return mv.MemberVolume(
        storage_uuid=STORAGE_UUID,
        profile_id="gcp-member-pd-v1",
        config_id=CONFIG_ID,
        server_id="gcp-4200000000000000026",
        spki_sha256="5" * 64,
        custody="owner",
        key_check=key_check,
        key_wait=key_wait,
    )


@pytest.mark.asyncio
async def test_an_owner_volume_waits_for_its_key_and_confirms_its_check(
    guest,  # noqa: F811
):
    api = _OwnerApi(_flow_context("uninitialized"), key_check=None)
    waited = []
    volume = _owner_volume(None, waited)
    await volume.open(api, _quote)
    assert waited == [None]
    assert api.routes() == ["nonce", "key", "confirm"]
    confirm = api.calls[-1][1]
    assert confirm["key_check"] == CHECK and confirm["generation"] == 1
    secrets = [secret for verb, secret, _buffer in guest["secrets"]]
    assert secrets and all(s == owner_phrase.passphrase(KEY).encode() for s in secrets)
    # The passphrase buffer is zeroed after the open.
    assert all(not any(buffer) for _verb, _secret, buffer in guest["secrets"])


@pytest.mark.asyncio
async def test_a_release_naming_another_check_opens_nothing(guest):  # noqa: F811
    api = _OwnerApi(_flow_context("uninitialized"), key_check="b" * 64)
    waited = []
    with pytest.raises(RuntimeError, match="malformed"):
        await _owner_volume(CHECK, waited).open(api, _quote)
    assert waited == []
    escrow = _Api(_flow_context("uninitialized"))
    with pytest.raises(RuntimeError, match="malformed"):
        await _owner_volume(CHECK, waited).open(escrow, _quote)
    assert not any(
        verb == ["cryptsetup", "luksFormat"] for verb, _s, _b in guest["secrets"]
    )


@pytest.mark.asyncio
async def test_a_key_that_is_not_the_checks_opens_nothing(guest):  # noqa: F811
    async def key_wait(volume, check):
        return bytes(32), check

    volume = _owner_volume(CHECK, [])
    volume.key_wait = key_wait
    with pytest.raises(RuntimeError, match="does not match"):
        await volume.open(_OwnerApi(_flow_context("uninitialized")), _quote)
    assert guest["secrets"] == []


# ------------------------------------------------------------------------- hand-off and route


def test_offer_key_outcomes(tmp_path):
    store = _store(tmp_path)
    wire = handoff.encode_key(KEY)
    assert (
        handoff.offer_key(store, CONFIG_ID, STORAGE_UUID, wire, now=1)
        == "no_awaiting_launch"
    )
    store.open_wait(CONFIG_ID, STORAGE_UUID, None, 4_000_000_000)
    assert (
        handoff.offer_key(store, CONFIG_ID, STORAGE_UUID, wire, now=1)
        == "volume_key_unset"
    )
    store.open_wait(CONFIG_ID, STORAGE_UUID, CHECK, 4_000_000_000)
    other = "00000000-0000-4000-8000-000000000009"
    assert (
        handoff.offer_key(store, CONFIG_ID, other, wire, now=1) == "no_awaiting_launch"
    )
    assert (
        handoff.offer_key(store, CONFIG_ID, STORAGE_UUID, "x", now=1)
        == "volume_key_invalid"
    )
    wrong = handoff.encode_key(bytes(32))
    assert (
        handoff.offer_key(store, CONFIG_ID, STORAGE_UUID, wrong, now=1)
        == "volume_key_mismatch"
    )
    assert handoff.offer_key(store, CONFIG_ID, STORAGE_UUID, wire, now=1) == "accepted"
    assert handoff.offer_key(store, CONFIG_ID, STORAGE_UUID, wire, now=1) == "accepted"
    key_file = store.key_path(CONFIG_ID)
    assert oct(os.stat(key_file).st_mode & 0o777) == "0o600"
    assert store.take_key(CONFIG_ID) == KEY and not key_file.exists()
    assert (
        handoff.offer_key(store, CONFIG_ID, STORAGE_UUID, wire, now=1)
        == "volume_key_applied"
    )
    assert (
        handoff.offer_key(store, "../x", STORAGE_UUID, wire, now=1)
        == "no_awaiting_launch"
    )
    store.open_wait(CONFIG_ID, STORAGE_UUID, CHECK, 10)
    assert (
        handoff.offer_key(store, CONFIG_ID, STORAGE_UUID, wire, now=11)
        == "no_awaiting_launch"
    )


def test_a_planted_key_file_that_fails_the_check_is_dropped(tmp_path):
    store = _store(tmp_path)
    store.open_wait(CONFIG_ID, STORAGE_UUID, CHECK, 4_000_000_000)
    with store.lock():
        store._write_atomic(store.key_path(CONFIG_ID), bytes(32))
    assert store.take_key(CONFIG_ID) is None
    assert not store.key_path(CONFIG_ID).exists()
    assert store.read_wait(CONFIG_ID)["state"] == "awaiting"


def test_request_parsing():
    good = json.dumps({"config_id": "c", "storage_uuid": "s", "key": "k"}).encode()
    assert handoff.parse_request(good) == ("c", "s", "k")
    for bad in (b"{", b"[]", json.dumps({"config_id": "c"}).encode(), b"x" * 2000):
        assert handoff.parse_request(bad) is None


@pytest.mark.asyncio
async def test_the_provision_route(tmp_path, monkeypatch):
    from chutes_provision import service
    from chutes_provision.config import ProvisionConfig
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    root = tmp_path / "vk"
    root.mkdir(mode=0o700)
    real = handoff.VolumeKeyStore
    monkeypatch.setattr(
        handoff, "VolumeKeyStore", lambda path, **kw: real(path, require_private=False)
    )
    validator = (
        ec.generate_private_key(ec.SECP256R1())
        .public_key()
        .public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        )
        .decode()
    )
    config = ProvisionConfig(
        CHUTES_SERVER_ID="server-1",
        WG_PUBKEY_PATH=str(tmp_path / "wg" / "public"),
        WG_PEER_STATE_PATH=str(tmp_path / "wg" / "peers.json"),
        PROVISION_SENTINEL=str(tmp_path / "sentinel"),
        PROVISION_SECRETS_DIR=str(tmp_path / "secrets"),
        PROVISION_IMAGE_KEY_ROOT=str(tmp_path / "ik"),
        PROVISION_VOLUME_KEY_ROOT=str(root),
    )
    app = service.build_app(config, validator, image_keys=True)
    ticks = [1000.0]

    def clock():
        ticks[0] += 1.0
        return ticks[0]

    app.state.volume_key_limits.clock = clock
    real(root, require_private=False).open_wait(
        CONFIG_ID, STORAGE_UUID, CHECK, 4_000_000_000
    )
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=("198.51.100.7", 40000)),
        base_url="https://test",
    )

    async def post(key, storage=STORAGE_UUID):
        return await client.post(
            "/volume-key",
            content=json.dumps(
                {"config_id": CONFIG_ID, "storage_uuid": storage, "key": key}
            ),
        )

    async with client:
        wrong = await post(handoff.encode_key(bytes(32)))
        assert wrong.status_code == 422 and wrong.json() == {
            "detail": "volume_key_mismatch"
        }
        assert (await client.post("/volume-key", content=b"{}")).status_code == 422
        right = await post(handoff.encode_key(KEY))
        assert right.status_code == 202 and handoff.encode_key(KEY) not in right.text
        assert (root / f"{CONFIG_ID}.key").read_bytes() == KEY
        absent = await post(
            handoff.encode_key(KEY), "00000000-0000-4000-8000-000000000009"
        )
        assert absent.status_code == 404
        # Ten refused keys from one source lock that source for this launch.
        for _ in range(10):
            await post(handoff.encode_key(bytes(32)))
        assert (await post(handoff.encode_key(KEY))).status_code == 429


# ------------------------------------------------------------------------- the waits


class _Clock:
    def __init__(self):
        self.now = 1_000_000.0

    def __call__(self):
        return self.now


@pytest.mark.asyncio
async def test_a_client_key_ends_the_wait(tmp_path):
    store = _store(tmp_path)
    waits = vk.VolumeKeyWaits(store, poll_seconds=0.01)
    task = asyncio.ensure_future(waits.wait(CONFIG_ID, STORAGE_UUID, "", CHECK, 60))
    await asyncio.sleep(0.05)
    beat = waits.heartbeat()
    assert beat[0]["state"] == "awaiting" and beat[0]["storage_uuid"] == STORAGE_UUID
    assert beat[0]["ssh"] is False and set(beat[0]) == {
        "config_id",
        "storage_uuid",
        "state",
        "since",
        "deadline",
        "ssh",
    }
    assert handoff.offer_key(
        store, CONFIG_ID, STORAGE_UUID, handoff.encode_key(KEY), now=1
    )
    assert await asyncio.wait_for(task, 2) == (KEY, CHECK)
    assert waits.heartbeat()[0]["state"] == "applied"
    waits.opened(CONFIG_ID, True, "Volume unlocked.")
    assert store.read_wait(CONFIG_ID)["state"] == "applied"
    await waits.end(CONFIG_ID)
    assert waits.heartbeat() == [] and store.read_wait(CONFIG_ID) is None


@pytest.mark.asyncio
async def test_the_wait_times_out_or_ends_with_a_stop(tmp_path):
    clock = _Clock()
    store = _store(tmp_path)
    waits = vk.VolumeKeyWaits(store, clock=clock, poll_seconds=0.01)
    task = asyncio.ensure_future(waits.wait(CONFIG_ID, STORAGE_UUID, "", CHECK, 60))
    await asyncio.sleep(0.03)
    clock.now += 61
    with pytest.raises(vk.VolumeKeyFailure) as raised:
        await asyncio.wait_for(task, 2)
    assert raised.value.ack_fields == {"failure_reason": "volume_key_timeout"}
    assert str(raised.value).startswith("volume_key_timeout:")
    assert waits.heartbeat()[0]["state"] == "timeout"
    assert store.read_wait(CONFIG_ID) is None
    task = asyncio.ensure_future(waits.wait(CONFIG_ID, STORAGE_UUID, "", CHECK, 60))
    await asyncio.sleep(0.03)
    waits.abort(CONFIG_ID)
    with pytest.raises(RuntimeError, match="ended"):
        await asyncio.wait_for(task, 2)
    assert waits.heartbeat() == []


@pytest.mark.asyncio
async def test_phrases_invalid_wrong_delayed_and_right(tmp_path):
    slept = []

    async def sleep(seconds):
        slept.append(seconds)

    waits = vk.VolumeKeyWaits(_store(tmp_path), poll_seconds=0.01, sleep=sleep)
    task = asyncio.ensure_future(waits.wait(CONFIG_ID, STORAGE_UUID, "", CHECK, 60))
    await asyncio.sleep(0.03)
    wait = waits.current(CONFIG_ID)
    invalid = await waits.offer_phrase(wait, "abandon " * 23)
    assert invalid == {"result": "phrase_invalid", "detail": "count"}
    other = owner_phrase.words_of(bytes(32))
    for _ in range(10):
        assert await waits.offer_phrase(wait, " ".join(other)) == {
            "result": "phrase_wrong"
        }
    assert slept == []
    assert await waits.offer_phrase(wait, " ".join(other)) == {"result": "phrase_wrong"}
    assert slept == [30.0]
    assert await waits.offer_phrase(wait, " ".join(WORDS).upper()) == {"result": "ok"}
    assert await asyncio.wait_for(task, 2) == (KEY, CHECK)


@pytest.mark.asyncio
async def test_a_new_volume_takes_only_its_generated_phrase(tmp_path):
    waits = vk.VolumeKeyWaits(_store(tmp_path), poll_seconds=0.01)
    task = asyncio.ensure_future(waits.wait(CONFIG_ID, STORAGE_UUID, "", None, 60))
    await asyncio.sleep(0.03)
    wait = waits.current()
    assert await waits.offer_phrase(wait, " ".join(WORDS)) == {"result": "phrase_wrong"}
    assert waits.adopt_generated(wait, ENTROPY) == {"result": "ok"}
    assert await asyncio.wait_for(task, 2) == (KEY, CHECK)
    assert waits.adopt_generated(wait, ENTROPY) == {"result": "too_many_attempts"}


# ------------------------------------------------------------------------- the prompt


class _Terminal(owner_unlock_prompt.Terminal):
    """The shared prompt's terminal, scripted: each answer a string or a function of the screen."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.screen = io.StringIO()
        self.secret_asks = 0

    def write(self, text=""):
        self.screen.write(text + "\n")

    def _answer(self, prompt):
        self.screen.write(prompt)
        if not self.answers:
            raise EOFError
        answer = self.answers.pop(0)
        return answer(self.screen.getvalue()) if callable(answer) else answer

    def read(self, prompt):
        return self._answer(prompt)

    def secret(self, prompt):
        self.secret_asks += 1
        return self._answer(prompt)


async def _prompt_session(tmp_path, waits, wait, answers, *, finish=True):
    path = tmp_path / "s" / "socket"
    path.parent.mkdir(parents=True)
    server = vk.PromptServer(waits, wait, path)
    await server.start()
    assert oct(os.stat(path).st_mode & 0o777) == "0o600"
    terminal = _Terminal(answers)
    result = {}

    def client():
        channel = owner_unlock_prompt.Channel(str(path))
        try:
            result["code"] = owner_unlock_prompt.session(channel, terminal)
        except EOFError:
            result["code"] = "eof"
        finally:
            channel.sock.close()

    thread = threading.Thread(target=client)
    thread.start()
    while thread.is_alive():
        await asyncio.sleep(0.01)
        if finish and wait.key.done() and not wait.finished.is_set():
            waits.opened(
                wait.config_id, True, "The volume is open; your container is starting."
            )
    await server.close()
    return result["code"], terminal.screen.getvalue()


@pytest.mark.asyncio
async def test_the_prompt_unlocks_a_locked_volume(tmp_path):
    waits = vk.VolumeKeyWaits(_store(tmp_path), poll_seconds=0.01)
    task = asyncio.ensure_future(waits.wait(CONFIG_ID, STORAGE_UUID, "", CHECK, 60))
    await asyncio.sleep(0.03)
    wait = waits.current()
    wrong = " ".join(owner_phrase.words_of(bytes(32)))
    code, text = await _prompt_session(
        tmp_path, waits, wait, ["one two", wrong, " ".join(WORDS)]
    )
    assert code == 0
    assert text.startswith(owner_unlock_prompt.LABEL_VOLUME.format(name=""))
    assert "That is not a valid recovery phrase (it is not 24 words)" in text
    assert owner_unlock_prompt.WRONG_TEXT in text
    assert owner_unlock_prompt.SUCCESS_TEXT in text
    assert "The volume is open; your container is starting." in text
    assert WORDS[0] not in text
    assert await asyncio.wait_for(task, 2) == (KEY, CHECK)


@pytest.mark.asyncio
async def test_the_prompt_sets_a_new_volumes_phrase(tmp_path):
    waits = vk.VolumeKeyWaits(_store(tmp_path), poll_seconds=0.01)
    task = asyncio.ensure_future(waits.wait(CONFIG_ID, STORAGE_UUID, "", None, 60))
    await asyncio.sleep(0.03)
    wait = waits.current()

    def typed(screen):
        import re

        position = int(re.findall(r"Word (\d+): $", screen)[-1])
        return re.search(rf"(?:^|\s){position} ([a-z]+)", screen, re.M).group(1)

    code, text = await _prompt_session(
        tmp_path, waits, wait, ["zzz", "zzz", "zzz", typed, typed, typed]
    )
    assert code == 0
    assert owner_unlock_prompt.NEW_TEXT in text
    assert "Those words do not match" in text
    key, check = await asyncio.wait_for(task, 2)
    assert handoff.key_matches(LABEL, key, check)


@pytest.mark.asyncio
async def test_a_second_session_is_busy_and_nothing_waiting_is_done(tmp_path):
    waits = vk.VolumeKeyWaits(_store(tmp_path), poll_seconds=0.01)
    task = asyncio.ensure_future(waits.wait(CONFIG_ID, STORAGE_UUID, "", CHECK, 60))
    await asyncio.sleep(0.03)
    wait = waits.current()
    wait.busy = True

    async def other_session():
        await asyncio.sleep(0.1)
        assert await waits.offer_phrase(wait, " ".join(WORDS)) == {"result": "ok"}

    helper = asyncio.ensure_future(other_session())
    code, text = await _prompt_session(tmp_path, waits, wait, [])
    await helper
    assert code == 0 and owner_unlock_prompt.BUSY_TEXT in text
    assert owner_unlock_prompt.SUCCESS_TEXT in text
    assert await asyncio.wait_for(task, 2) == (KEY, CHECK)
    # Nothing is waiting after the open: a new session is told so.
    wait.busy = False
    code, text = await _prompt_session(
        tmp_path / "again", waits, wait, [], finish=False
    )
    assert code == 0 and owner_unlock_prompt.DONE_TEXT in text


# ------------------------------------------------------------------------- the unlock container


def test_the_unlock_directory_and_container(tmp_path):
    bridge = tmp_path / "jobssh" / CONFIG_ID
    bridge.parent.mkdir()
    keys = {
        kind: (
            f"PRIVATE {kind}\n".encode(),
            f"ssh-{kind} AAAA chutes-volume-unlock\n".encode(),
        )
        for kind in volume_unlock.HOST_KEY_KINDS
    }
    base = volume_unlock.prepare(
        CONFIG_ID, str(bridge), root=tmp_path / "unlock", keys=keys
    )
    conf = base / "conf"
    assert (conf / "prompt.py").read_bytes() == Path(
        owner_unlock_prompt.__file__
    ).read_bytes()
    assert oct(os.stat(conf / "ssh_host_ed25519_key").st_mode & 0o777) == "0o600"
    assert sorted(p.name for p in bridge.iterdir()) == [
        f"ssh_host_{k}_key.pub" for k in sorted(volume_unlock.HOST_KEY_KINDS)
    ]
    passwd = (conf / "passwd").read_text()
    assert "root:*:0:0:root:/root:/chutes/libexec/chutes-python" in passwd
    assert "chutes:*:0:0:" in passwd and "nobody:" in passwd
    config = (conf / "sshd_config").read_text()
    for line in (
        "PasswordAuthentication no",
        "DisableForwarding yes",
        "MaxSessions 1",
        "PermitRootLogin prohibit-password",
        "--socket','/run/chutes-volume-unlock-socket/socket'];runpy.run_path("
        "'/run/chutes-volume-unlock/prompt.py'",
        "AuthorizedKeysFile /run/chutes-volume-unlock-keys/authorized_keys",
    ):
        assert line in config
    argv = volume_unlock.container_argv(
        "podman", "img@sha256:" + "a" * 64, base, "/k", "n"
    )
    assert argv[argv.index("--network") + 1] == "none"
    assert "--read-only" in argv and argv[argv.index("--cap-drop") + 1] == "all"
    assert argv[argv.index("--entrypoint") + 1] == "/chutes/sbin/sshd"
    assert argv[argv.index("--log-driver") + 1] == "none"
    assert argv[-4:] == ["-i", "-e", "-f", "/run/chutes-volume-unlock/sshd_config"]
    assert f"{conf}/passwd:/etc/passwd:ro" in argv
    assert "/k:/run/chutes-volume-unlock-keys/authorized_keys:ro" in argv
    assert not any(a.startswith("-p") or "publish" in a for a in argv)
    # Prepared again (a retry): the directory is fresh.
    volume_unlock.prepare(CONFIG_ID, None, root=tmp_path / "unlock", keys=keys)
    volume_unlock.remove(CONFIG_ID, root=tmp_path / "unlock")
    assert not base.exists()


def test_generated_host_keys_are_openssh_keys():
    from cryptography.hazmat.primitives import serialization

    keys = volume_unlock.host_keys()
    assert set(keys) == set(volume_unlock.HOST_KEY_KINDS)
    for private, public in keys.values():
        serialization.load_ssh_private_key(private, password=None)
        serialization.load_ssh_public_key(b" ".join(public.split()[:2]))


@pytest.mark.asyncio
async def test_the_listener_pipes_a_connection_to_its_unlock_container(tmp_path):
    spawned = []

    async def spawn(*argv, **kwargs):
        spawned.append(argv)
        if argv[1] == "rm":
            return await asyncio.create_subprocess_exec("true")
        return await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            "import sys; sys.stdout.write(sys.stdin.read().upper())",
            **kwargs,
        )

    listener = volume_unlock.UnlockListener(
        podman="podman",
        image_ref="img",
        base=tmp_path,
        authorized_keys="/k",
        config_id=CONFIG_ID,
        host="127.0.0.1",
        port=0,
        spawn=spawn,
    )
    await listener.start()
    port = listener._server.sockets[0].getsockname()[1]
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(b"ssh-2.0 hello")
    writer.write_eof()
    assert await asyncio.wait_for(reader.read(), 5) == b"SSH-2.0 HELLO"
    writer.close()
    assert spawned[0][spawned[0].index("--entrypoint") + 1] == "/chutes/sbin/sshd"
    await listener.end()


# ------------------------------------------------------------------------- the runner


@pytest.mark.asyncio
async def test_the_runner_waits_for_an_owner_volume_and_reports_the_open(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from chutes_agent import runner as runner_mod

    runner = object.__new__(runner_mod.ChuteRunner)
    runner.config = SimpleNamespace(
        cert_path=str(tmp_path / "cert"),
        volume_key_wait_seconds=60,
        ingress_overlay_ip="127.0.0.1",
        volume_key_root=str(tmp_path / "vk"),
        wg_peer_state_path=str(tmp_path / "wg" / "peers.json"),
    )
    runner.server_id = "server-1"
    runner._member_volumes = {}
    runner._volume_unlocks = {}
    runner._volume_keys = vk.VolumeKeyWaits(_store(tmp_path), poll_seconds=0.01)
    monkeypatch.setattr(
        "chutes_guest_services.providers.base.compute_cert_pubkey_hash", lambda path: "5" * 64
    )
    started = []

    async def start_unlock(config_id, launch, image_ref, wait):
        started.append((config_id, image_ref, wait.ssh))
        return None

    monkeypatch.setattr(runner, "_start_volume_unlock", start_unlock)
    monkeypatch.setattr(runner_mod.ingress_policy, "enforced", lambda config: True)

    class _Fake:
        def __init__(self, **fields):
            self.fields = fields
            self.storage_uuid = fields["storage_uuid"]

        async def open(self, api, quote):
            key, check = await self.fields["key_wait"](self, self.fields["key_check"])
            assert (key, check) == (KEY, CHECK)

        def custody_record(self):
            return {"storage_uuid": self.storage_uuid, "custody": "owner"}

    recorded = []

    async def record(path, config_id, generation, volume):
        recorded.append((path, config_id, generation, volume))

    monkeypatch.setattr(runner_mod.wg_peers, "record_volume_custody", record)
    monkeypatch.setattr(mv, "MemberVolume", _Fake)
    launch = {
        "storage_mode": "member_volume",
        "member_volume": _owner_member(),
        "container_root": False,
        "owner_ssh_public_key": "ssh-ed25519 AAAA owner",
        "ssh_enabled": True,
    }
    task = asyncio.ensure_future(
        runner._open_member_volume(
            CONFIG_ID, launch, image_ref="img@sha256:" + "a" * 64
        )
    )
    for _ in range(100):
        await asyncio.sleep(0.01)
        if runner._vkey_waits().current(CONFIG_ID) is not None:
            break
    status = runner._vkey_waits().heartbeat()
    assert status[0]["ssh"] is True and status[0]["state"] == "awaiting"
    wait = runner._vkey_waits().current(CONFIG_ID)
    assert await runner._vkey_waits().offer_phrase(wait, " ".join(WORDS)) == {
        "result": "ok"
    }
    volume = await asyncio.wait_for(task, 2)
    assert volume.fields["custody"] == "owner" and volume.fields["key_check"] == CHECK
    assert started == [(CONFIG_ID, "img@sha256:" + "a" * 64, True)]
    assert wait.ok is True and wait.lines == [
        "The volume is open; your container is starting."
    ]
    assert runner._member_volumes[CONFIG_ID] is volume
    # The owner custody is recorded for the placement after the open.
    assert recorded == [
        (
            str(tmp_path / "wg" / "peers.json"),
            CONFIG_ID,
            None,
            {"storage_uuid": STORAGE_UUID, "custody": "owner"},
        )
    ]
