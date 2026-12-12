"""The SSH unlock prompt: terminal only, every decision the guest service's; the screen text; the
attempt limits; the phrase never echoed."""

import json
import socket
import sys
import threading
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src/chutes-guest-common"))

from chutes_guest_common import owner_unlock_prompt as prompt  # noqa: E402

WORDS = [f"word{n}" for n in range(1, 25)]
PHRASE = " ".join(WORDS)


class FakeChannel:
    def __init__(self, answers):
        self.answers = list(answers)
        self.sent = []

    def send(self, value):
        self.sent.append(value)

    def receive(self):
        return self.answers.pop(0)

    def ask(self, value):
        self.send(value)
        return self.receive()


class FakeTerminal:
    def __init__(self, reads=(), secrets=()):
        self.lines = []
        self.reads = list(reads)
        self.secrets = list(secrets)
        self.prompts = []

    def write(self, text=""):
        self.lines.append(text)

    def read(self, text):
        self.prompts.append(text)
        return self.reads.pop(0)

    def secret(self, text):
        self.prompts.append(text)
        return self.secrets.pop(0)


def test_a_locked_vm_takes_the_phrase_without_echo_and_follows_the_work():
    channel = FakeChannel(
        [
            {"state": "locked", "object": "vm"},
            {"result": "ok"},
            {"line": "opening the volume"},
            {"line": "preparing your system"},
            {"done": True, "ok": True},
        ]
    )
    out = FakeTerminal(secrets=[PHRASE])
    assert prompt.session(channel, out) == 0
    assert out.lines[0] == prompt.LABEL_VM
    assert (
        out.lines[-1] == "Unlocked. Starting…; this session continues into your shell."
    )
    assert out.prompts == ["Recovery phrase: "]
    assert channel.sent[1] == {"op": "unlock", "phrase": PHRASE}
    assert channel.sent[2] == {"op": "progress"}
    assert all(PHRASE not in line for line in out.lines)
    assert "  opening the volume" in out.lines


def test_wrong_and_invalid_phrases_are_explained_then_the_session_limit():
    answers = [{"state": "locked", "object": "vm"}]
    answers += [{"result": "phrase_invalid", "detail": "word:7"}]
    answers += [{"result": "phrase_invalid", "detail": "checksum"}]
    answers += [{"result": "phrase_wrong"}] * 3
    channel = FakeChannel(answers)
    out = FakeTerminal(secrets=["x"] * 5)
    assert prompt.session(channel, out) == 1
    assert (
        "That is not a valid recovery phrase (word 7 is not in the word list). Try again."
        in out.lines
    )
    assert any("checksum does not match" in line for line in out.lines)
    assert out.lines.count("This phrase does not open this disk. Try again.") == 3
    assert out.lines[-1] == "Too many attempts; reconnect to try again."
    assert (
        len([m for m in channel.sent if m["op"] == "unlock"]) == prompt.SESSION_ATTEMPTS
    )


def test_the_service_may_end_the_attempts_itself():
    channel = FakeChannel(
        [{"state": "locked", "object": "vm"}, {"result": "too_many_attempts"}]
    )
    out = FakeTerminal(secrets=["x"])
    assert prompt.session(channel, out) == 1
    assert out.lines[-1] == prompt.TOO_MANY_TEXT


def test_a_new_disk_shows_the_phrase_once_and_asks_for_three_words():
    channel = FakeChannel(
        [
            {"state": "new", "object": "vm"},
            {"words": WORDS, "confirm": [3, 11, 20]},
            {"result": "confirm_mismatch"},
            {"result": "ok"},
            {"done": True, "ok": True},
        ]
    )
    out = FakeTerminal(reads=["word3", "word11", "nope", "word3", "word11", "word20"])
    assert prompt.session(channel, out) == 0
    assert prompt.NEW_TEXT in out.lines
    assert out.lines.count("Type word 3 / 11 / 20") == 2
    assert prompt.MISMATCH_TEXT in out.lines
    rows = [line for line in out.lines if line.startswith(" 1 ")]
    assert rows == [" 1 word1         9 word9        17 word17"]
    assert sum(line.count("word") for line in prompt.columns(WORDS)) == 24
    assert channel.sent[-2] == {"op": "confirm", "words": ["word3", "word11", "word20"]}


def test_a_new_disk_gives_up_after_three_mismatches():
    channel = FakeChannel(
        [{"state": "new", "object": "vm"}, {"words": WORDS, "confirm": [1, 2, 3]}]
        + [{"result": "confirm_mismatch"}] * 3
    )
    out = FakeTerminal(reads=["a"] * 9)
    assert prompt.session(channel, out) == 1
    assert out.lines[-1] == prompt.TOO_MANY_TEXT


def test_busy_follows_and_done_and_refused_end():
    busy = FakeChannel(
        [
            {"state": "busy", "object": "vm"},
            {"done": True, "ok": False, "refusal": "luks_policy"},
        ]
    )
    out = FakeTerminal()
    assert prompt.session(busy, out) == 1
    assert out.lines[1] == prompt.BUSY_TEXT
    assert "luks_policy" in out.lines[-1]
    done = FakeChannel([{"state": "done", "object": "vm"}])
    out = FakeTerminal()
    assert prompt.session(done, out) == 0 and out.lines[-1] == prompt.DONE_TEXT
    refused = FakeChannel(
        [{"state": "refused", "object": "vm", "refusal": "fs_counter_regressed"}]
    )
    out = FakeTerminal()
    assert prompt.session(refused, out) == 1 and "fs_counter_regressed" in out.lines[-1]


def test_a_volume_names_itself():
    channel = FakeChannel([{"state": "done", "object": "volume", "name": "data"}])
    out = FakeTerminal()
    prompt.session(channel, out)
    assert out.lines[0] == (
        "Chutes verified this container's volume data; your key passes through an SSH session "
        "Chutes vouches for."
    )


def test_the_real_channel_speaks_json_lines(tmp_path):
    path = tmp_path / "s.sock"
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(path))
    server.listen(1)
    seen = []

    def serve():
        conn, _ = server.accept()
        stream = conn.makefile("rb")
        seen.append(json.loads(stream.readline()))
        conn.sendall(b'{"state":"done","object":"vm"}\n')
        conn.close()

    thread = threading.Thread(target=serve)
    thread.start()
    channel = prompt.Channel(str(path))
    assert channel.ask({"op": "hello"}) == {"state": "done", "object": "vm"}
    thread.join()
    assert seen == [{"op": "hello"}]
    try:
        channel.receive()
        raise AssertionError("expected the closed connection")
    except ConnectionError:
        pass


def test_main_needs_a_terminal_and_a_service(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(prompt.os, "isatty", lambda fd: False)
    assert prompt.main(["--socket", str(tmp_path / "none")]) == 2
    assert prompt.NO_TTY_TEXT in capsys.readouterr().out
    monkeypatch.setattr(prompt.os, "isatty", lambda fd: True)
    assert prompt.main(["--socket", str(tmp_path / "none")]) == 1
    assert prompt.GONE_TEXT in capsys.readouterr().out
