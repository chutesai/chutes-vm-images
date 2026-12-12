"""The SSH unlock prompt: an unlock sshd's ``ForceCommand``.

Standard library only: it runs as ``python -I`` on this file. It does terminal input and output and
nothing else: every decision is the guest service's, which it reaches over a root-only unix socket in
JSON lines (one object per line):

==========================  ===========================================================================
request                      reply
==========================  ===========================================================================
``{"op": "hello"}``          ``{"state": "new"|"locked"|"busy"|"done", "object": "vm"|"volume",
                             "name": ...}``
``{"op": "generate"}``       ``{"words": [24 words], "confirm": [i, j, k]}`` (when ``new``)
``{"op": "confirm",          ``{"result": "ok"}`` or ``{"result": "confirm_mismatch"}``
"words": [3 words]}``
``{"op": "unlock",           ``{"result": "ok"}``, ``{"result": "phrase_invalid", "detail": ...}``,
"phrase": ...}``             ``{"result": "phrase_wrong"}`` or ``{"result": "too_many_attempts"}``
``{"op": "progress"}``       ``{"line": ...}`` lines, then ``{"done": true, "ok": bool, "refusal": ...}``
==========================  ===========================================================================

The phrase is never echoed, logged or written anywhere by this program.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import socket
import sys

MAX_LINE = 64 * 1024
SESSION_ATTEMPTS = 5
CONFIRM_ATTEMPTS = 3

LABEL_VM = "Chutes verified this VM; your key passes through an SSH session Chutes vouches for."
LABEL_VOLUME = (
    "Chutes verified this container's volume {name}; your key passes through an SSH session "
    "Chutes vouches for."
)
NEW_TEXT = (
    "This disk is new. Its key is this recovery phrase. Write it down now: it is shown only this "
    "once, and Chutes does not keep it. Without it nobody can open this disk, including Chutes."
)
DONE_TEXT = "Already unlocked: nothing to do here."
BUSY_TEXT = "Another session is unlocking this disk. Following its progress:"
INVALID_TEXT = "That is not a valid recovery phrase ({detail}). Try again."
WRONG_TEXT = "This phrase does not open this disk. Try again."
TOO_MANY_TEXT = "Too many attempts; reconnect to try again."
MISMATCH_TEXT = "Those words do not match the phrase above. Check what you wrote down and try again."
SUCCESS_TEXT = "Unlocked. Starting…; this session continues into your shell."
REFUSED_TEXT = "The unlock was refused ({code}). See the instance's page."
NO_TTY_TEXT = "This prompt needs a terminal: connect with ssh -t (the instance's ssh config does)."
GONE_TEXT = "The unlock service is not available. Try again in a minute."


def invalid_detail(detail: str) -> str:
    if detail == "checksum":
        return "its checksum does not match: a word is wrong or out of order"
    if detail.startswith("word:"):
        return f"word {detail[5:]} is not in the word list"
    return "it is not 24 words"


class Channel:
    """The JSON-lines connection to the guest service."""

    def __init__(self, path: str):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.connect(path)
        self.stream = self.sock.makefile("rb")

    def send(self, value: dict) -> None:
        self.sock.sendall(json.dumps(value, separators=(",", ":")).encode() + b"\n")

    def receive(self) -> dict:
        line = self.stream.readline(MAX_LINE + 1)
        if not line or len(line) > MAX_LINE or not line.endswith(b"\n"):
            raise ConnectionError("the unlock service closed the connection")
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ConnectionError("the unlock service answered something else")
        return value

    def ask(self, value: dict) -> dict:
        self.send(value)
        return self.receive()


def columns(words: list) -> list:
    """The numbered words in three columns of eight."""
    rows = []
    for row in range(8):
        cells = []
        for column in range(3):
            number = column * 8 + row + 1
            cells.append(f"{number:>2} {words[number - 1]:<10}")
        rows.append("   ".join(cells).rstrip())
    return rows


class Terminal:
    """Where the prompt writes and reads (tests replace it)."""

    def write(self, text: str = "") -> None:
        sys.stdout.write(text + "\n")
        sys.stdout.flush()

    def read(self, prompt: str) -> str:
        sys.stdout.write(prompt)
        sys.stdout.flush()
        line = sys.stdin.readline()
        if not line:
            raise EOFError
        return line.strip()

    def secret(self, prompt: str) -> str:
        return getpass.getpass(prompt)


def follow(channel: Channel, out: Terminal) -> int:
    channel.send({"op": "progress"})
    while True:
        value = channel.receive()
        if value.get("done") is True:
            if value.get("ok") is True:
                out.write(SUCCESS_TEXT)
                return 0
            out.write(
                REFUSED_TEXT.format(code=str(value.get("refusal") or "refused")[:64])
            )
            return 1
        line = value.get("line")
        if isinstance(line, str) and line:
            out.write("  " + line[:200])


def run_new(channel: Channel, out: Terminal) -> int:
    answer = channel.ask({"op": "generate"})
    words, positions = answer.get("words"), answer.get("confirm")
    if (
        not isinstance(words, list)
        or len(words) != 24
        or not isinstance(positions, list)
        or len(positions) != 3
    ):
        out.write(REFUSED_TEXT.format(code=str(answer.get("result") or "busy")[:64]))
        return 1
    out.write(NEW_TEXT)
    out.write()
    for row in columns(words):
        out.write(row)
    out.write()
    for _ in range(CONFIRM_ATTEMPTS):
        out.write("Type word " + " / ".join(str(p) for p in positions))
        typed = [out.read(f"Word {position}: ") for position in positions]
        result = channel.ask({"op": "confirm", "words": typed}).get("result")
        if result == "ok":
            return follow(channel, out)
        if result != "confirm_mismatch":
            out.write(REFUSED_TEXT.format(code=str(result)[:64]))
            return 1
        out.write(MISMATCH_TEXT)
    out.write(TOO_MANY_TEXT)
    return 1


def run_locked(channel: Channel, out: Terminal) -> int:
    for _ in range(SESSION_ATTEMPTS):
        phrase = out.secret("Recovery phrase: ")
        answer = channel.ask({"op": "unlock", "phrase": phrase})
        phrase = ""
        result = answer.get("result")
        if result == "ok":
            return follow(channel, out)
        if result == "phrase_invalid":
            out.write(
                INVALID_TEXT.format(
                    detail=invalid_detail(str(answer.get("detail") or ""))
                )
            )
        elif result == "phrase_wrong":
            out.write(WRONG_TEXT)
        elif result == "too_many_attempts":
            break
        else:
            out.write(REFUSED_TEXT.format(code=str(result)[:64]))
            return 1
    out.write(TOO_MANY_TEXT)
    return 1


def session(channel: Channel, out: Terminal) -> int:
    hello = channel.ask({"op": "hello"})
    if hello.get("object") == "volume":
        out.write(LABEL_VOLUME.format(name=str(hello.get("name") or "")[:63]))
    else:
        out.write(LABEL_VM)
    state = hello.get("state")
    if state == "done":
        out.write(DONE_TEXT)
        return 0
    if state == "busy":
        out.write(BUSY_TEXT)
        return follow(channel, out)
    if state == "new":
        return run_new(channel, out)
    if state == "locked":
        return run_locked(channel, out)
    out.write(REFUSED_TEXT.format(code=str(hello.get("refusal") or state)[:64]))
    return 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="chutes-unlock-prompt")
    parser.add_argument("--socket", required=True)
    args = parser.parse_args(argv)
    out = Terminal()
    if not os.isatty(0):
        out.write(NO_TTY_TEXT)
        return 2
    try:
        channel = Channel(args.socket)
    except OSError:
        out.write(GONE_TEXT)
        return 1
    try:
        return session(channel, out)
    except (ConnectionError, OSError, ValueError):
        out.write(GONE_TEXT)
        return 1
    except (EOFError, KeyboardInterrupt):
        out.write()
        return 130


if __name__ == "__main__":
    sys.exit(main())
