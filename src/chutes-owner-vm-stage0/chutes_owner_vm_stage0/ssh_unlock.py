"""Unlock over SSH: an owner VM unlocked with a phrase typed into an SSH session, without claim keys.

The VM's ``claim_key_set_sha256`` is H(document) instead of H(set), with the document

    {"mode": "ssh-phrase/v1", "ssh_authorized_keys": [the chosen key], "gateway_wireguard_key": <key>}

(an object, so it never equals a strict key set's hash). The claim token binds it, so the mode is
fixed for the VM's life: a strict claim of this VM, or an ssh-unlock of a strict VM, is
``claim_key_unexpected``.

**Before unlock** (``POST /owner-vm/v1/ssh-unlock`` on 8444 with the claim token; ``GET`` reads the
state): the body ``{schema, vm_id, document}`` must hash to the token's ``claim_key_set_sha256``.
The first call of a boot extends ``chutes-owner-vm/v1/ssh-unlock-event`` ``{vm_id, boot_id,
document_sha256}`` (no strict claim is accepted after it), brings ``wg0`` up with only the
document's gateway peer (10.66.0.2/32, TCP 22 only until the handover), and starts
``owner-vm-unlock-sshd.service`` on 10.66.0.1:22 with a per-boot host key, the document's keys and
the prompt (``chutes_guest_common.owner_unlock_prompt``) as its ``ForceCommand``. Every call
answers ``chutes-owner-vm/v1/ssh-unlock-answer``.

**The prompt** reaches this module over ``/run/chutes-owner-vm-unlock/prompt.sock`` (root only). A
blank disk: stage 0 generates E, shows the 24 words once, asks for three, then runs the first claim
with ``K = derive_key(E, "owner-vm-os:<vm_id>")``. A locked disk: the phrase must parse
(``phrase_invalid``), then K must open the header (``phrase_wrong``). 5 attempts per session; after
10 wrong phrases in a boot each attempt waits 30 s; nothing is wiped or powered off. Then, as a
strict commit: ``ready`` (bare metal), the handover event and the soft-reboot, once the gateway has
read the owner OS's host key or after ``HANDOVER_HOLD_SECONDS``. ``wg0`` and the gateway peer
persist into the owner OS.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from chutes_owner_vm_stage0 import events, network, protocol
from chutes_owner_vm_stage0.protocol import Refusal

LOG = logging.getLogger("chutes-owner-vm-stage0")

REQUEST_SCHEMA = protocol.PREFIX + "ssh-unlock"
ANSWER_SCHEMA = protocol.PREFIX + "ssh-unlock-answer"
EVENT = protocol.PREFIX + "ssh-unlock-event"
MODE = "ssh-phrase/v1"
DOCUMENT_KEYS = frozenset({"mode", "ssh_authorized_keys", "gateway_wireguard_key"})
REQUEST_KEYS = frozenset({"schema", "vm_id", "document"})
MAX_DOCUMENT_KEYS = 8
GATEWAY_PEER_ADDRESS = f"10.66.0.{network.FIRST_PEER_HOST}/32"

UNLOCK_DIR = Path("/run/chutes-owner-vm-unlock")
UNLOCK_UNIT = "owner-vm-unlock-sshd.service"
PROMPT_SOCKET = UNLOCK_DIR / "prompt.sock"
PROMPT_PYTHON = "/opt/chutes-guest/venv/bin/python"
PROMPT_FILE = "/opt/chutes-guest/src/chutes-guest-common/chutes_guest_common/owner_unlock_prompt.py"
NFT_TABLE = "chutes_owner_unlock"

SESSION_ATTEMPTS = 5
SLOW_AFTER_WRONG = 10
SLOW_SECONDS = 30.0
HANDOVER_HOLD_SECONDS = 30.0
READY_RETRIES = 30
READY_RETRY_SECONDS = 10.0
MAX_PROMPT_LINE = 8192

STATES = ("new", "locked", "unlocking", "handing_over", "refused")


def nft_rules(table: str = NFT_TABLE) -> str:
    """Until the handover, the tunnel carries only the gateway's TCP to the unlock sshd."""
    return (
        f"table inet {table} {{\n"
        "  chain input {\n"
        "    type filter hook input priority -190; policy accept;\n"
        f'    iifname "{network.WG_INTERFACE}" ct state established,related accept\n'
        f'    iifname "{network.WG_INTERFACE}" ip saddr 10.66.0.{network.FIRST_PEER_HOST} '
        "tcp dport 22 accept\n"
        f'    iifname "{network.WG_INTERFACE}" drop\n'
        "  }\n"
        "}\n"
    )


# --- the document ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Document:
    value: dict
    sha256: str
    keys: tuple
    gateway_key: bytes


def document_sha256(document: dict) -> str:
    """H(document): the claim-key-set label over the canonical document."""
    return protocol.sha256_hex(
        protocol.CLAIM_KEY_SET_LABEL.encode("ascii")
        + b"\0"
        + protocol.canonical(document)
    )


def parse_document(value) -> Document:
    """The document's closed shape, or ValueError."""
    if (
        not isinstance(value, dict)
        or set(value) != DOCUMENT_KEYS
        or value["mode"] != MODE
    ):
        raise ValueError("not an ssh-phrase/v1 document")
    keys = value["ssh_authorized_keys"]
    if (
        not isinstance(keys, list)
        or not 1 <= len(keys) <= MAX_DOCUMENT_KEYS
        or not all(protocol.valid_ssh_line(line) for line in keys)
        or len(set(keys)) != len(keys)
    ):
        raise ValueError("the document's SSH keys are not 1 to 8 distinct key lines")
    gateway = protocol.unb64(value["gateway_wireguard_key"], 32)
    return Document(
        value=value,
        sha256=document_sha256(value),
        keys=tuple(keys),
        gateway_key=gateway,
    )


def parse_request(raw: bytes) -> tuple:
    """``(vm_id, Document)`` of a POST body; any shape failure is ``claim_key_unexpected``."""
    try:
        message = protocol.parse_json(raw)
        if (
            not isinstance(message, dict)
            or set(message) != REQUEST_KEYS
            or message["schema"] != REQUEST_SCHEMA
            or not protocol.canonical_uuid(message["vm_id"])
        ):
            raise ValueError("not an ssh-unlock request")
        return message["vm_id"], parse_document(message["document"])
    except (ValueError, UnicodeDecodeError, TypeError, KeyError):
        raise Refusal("claim_key_unexpected") from None


# --- the unlock sshd -----------------------------------------------------------------------------------


def sshd_config(directory: Path = UNLOCK_DIR) -> str:
    return "\n".join(
        [
            "# chutes-owner-vm unlock sshd (stage 0, unlock over SSH): the prompt only, over the gateway's tunnel.",
            f"ListenAddress {network.OVERLAY_SERVER_IP}",
            "Port 22",
            f"HostKey {directory}/ssh_host_ed25519_key",
            f"AuthorizedKeysFile {directory}/authorized_keys/%u",
            "AllowUsers root",
            "PermitRootLogin prohibit-password",
            "AuthenticationMethods publickey",
            "PubkeyAuthentication yes",
            "PasswordAuthentication no",
            "KbdInteractiveAuthentication no",
            "UsePAM no",
            "StrictModes yes",
            "DisableForwarding yes",
            "AllowTcpForwarding no",
            "AllowAgentForwarding no",
            "AllowStreamLocalForwarding no",
            "X11Forwarding no",
            "PermitTunnel no",
            "PermitTTY yes",
            "PermitUserEnvironment no",
            "PermitUserRC no",
            "MaxSessions 1",
            "MaxAuthTries 3",
            "MaxStartups 4:50:8",
            "LoginGraceTime 30",
            "ClientAliveInterval 30",
            "PrintMotd no",
            "PrintLastLog no",
            f"PidFile {directory}/sshd.pid",
            f"ForceCommand {PROMPT_PYTHON} -I {PROMPT_FILE} --socket {directory}/prompt.sock",
            "",
        ]
    )


async def start_access(
    document: Document, run_command, *, directory: Path = UNLOCK_DIR
) -> str:
    """The unlock sshd's per-boot host key (made here, in the TEE), its configuration, root's keys
    (the document's), root's login shell for this boot only, then the unit. Returns the host key's
    ``ssh-ed25519 <base64>``."""
    from chutes_owner_vm_stage0 import rescue

    public = rescue.prepare_host_key(directory)
    keys = directory / "authorized_keys"
    keys.mkdir(mode=0o755, parents=True, exist_ok=True)
    os.chmod(keys, 0o755)  # nosec B103 - a root-owned directory; the key file is 0600
    rescue._write(
        keys / "root", ("\n".join(document.keys) + "\n").encode("utf-8"), 0o600
    )
    rescue._write(
        directory / "sshd_config", sshd_config(directory).encode("ascii"), 0o600
    )
    rescue.root_shell()
    await run_command(["systemctl", "start", UNLOCK_UNIT])
    return public


async def restrict_tunnel(run_command) -> None:
    await run_command(["nft", "-f", "-"], stdin=nft_rules().encode("ascii"))


# --- the phrase mode -----------------------------------------------------------------------------------


class PhraseMode:
    """One boot's unlock over SSH (created by the boot's first ssh-unlock call)."""

    def __init__(
        self,
        stage0,
        document: Document,
        *,
        view,
        server_public: str,
        unlock_host_key: str,
        sleep: Callable = asyncio.sleep,
    ):
        self.stage0 = stage0
        self.document = document
        self.view = view
        self.new = view.state == "blank"
        self.server_public = server_public
        self.unlock_host_key = unlock_host_key
        self.sleep = sleep
        self.state = "new" if self.new else "locked"
        self.refusal: Optional[str] = None
        self.owner_host_key: Optional[str] = None
        self.wrong = 0
        self.task: Optional[asyncio.Task] = None
        self.after: Optional[asyncio.Task] = None
        self.host_key_read = asyncio.Event()
        self.attempts = asyncio.Lock()
        self.server = None

    # -- documents --

    def answer(self) -> dict:
        return {
            "schema": ANSWER_SCHEMA,
            "vm_id": self.vm_id,
            "boot_id": self.stage0.boot_id,
            "state": self.state,
            "refusal": self.refusal,
            "server_wireguard_key": self.server_public,
            "listen_port": network.WG_PORT,
            "peer_address": GATEWAY_PEER_ADDRESS,
            "unlock_host_key": self.unlock_host_key,
            "owner_host_key": self.owner_host_key,
        }

    def read(self) -> dict:
        """``GET``: the answer; reading the owner's host key lets the handover go on."""
        if self.owner_host_key is not None:
            self.host_key_read.set()
        return self.answer()

    def hello(self) -> dict:
        state = {
            "new": "new",
            "locked": "locked",
            "unlocking": "busy",
            "handing_over": "done",
        }.get(self.state, "refused")
        return {"state": state, "object": "vm", "name": None, "refusal": self.refusal}

    # -- the work --

    def _label(self) -> str:
        from chutes_guest_common import owner_phrase

        return owner_phrase.owner_vm_label(self.vm_id)

    @property
    def vm_id(self) -> str:
        return self.stage0.bound["vm_id"]

    def _claim(self, first: bool) -> protocol.Claim:
        header = None if first else self.view.copy.header_sha256
        body = {
            "mode": MODE,
            "vm_id": self.vm_id,
            "boot_id": self.stage0.boot_id,
            "document_sha256": self.document.sha256,
        }
        return protocol.Claim(
            vm_id=self.vm_id,
            mode="first_claim" if first else "unlock",
            rescue=False,
            resume_first_claim=False,
            stage0_spki_sha256=self.stage0.spki_sha256,
            expected_header_sha256=header,
            source_sha256=None,
            claim_key_set=(),
            claim_key_set_sha256=self.document.sha256,
            claim_key_spki_sha256="",
            public_key=None,
            sha256=protocol.message_sha256(body),
        )

    def _keys(
        self, claim: protocol.Claim, key: bytearray, first: bool
    ) -> protocol.Keys:
        return protocol.Keys(
            vm_id=self.vm_id,
            boot_id=self.stage0.boot_id,
            claim_sha256=claim.sha256,
            generation_floor=0,
            source="seed" if first else None,
            volume_key=key,
            authorized_keys={protocol.ROOT_USER: list(self.document.keys)},
            wireguard_peers=[self.document.gateway_key],
        )

    async def attempt(self, entropy: bytes) -> str:
        """One unlock (or the first claim) with the phrase's entropy: ``ok`` (the work started),
        ``phrase_wrong`` (the key does not open the disk; still locked) or ``refused``.
        """
        async with self.attempts:
            if self.state not in ("new", "locked"):
                return "busy"
            return await self._attempt(entropy)

    async def _attempt(self, entropy: bytes) -> str:
        stage0 = self.stage0
        first = self.new
        key = None
        try:
            from chutes_guest_common import owner_phrase

            key = owner_phrase.derive_key(entropy, self._label())
            if not first:
                # The key must open the header before anything else runs.
                view = await stage0._reinspect(self.view)
                self.view = view
                try:
                    await stage0.volume.open(view.copy, key)
                except Refusal as refusal:
                    if refusal.code == "key_rejected":
                        return "phrase_wrong"
                    raise
                await stage0.volume.close()
            claim = self._claim(first)
            async with stage0.lock:
                stage0.claim, stage0.view = claim, self.view
                stage0.stage, stage0.refusal, stage0.phase = (
                    "claimed",
                    None,
                    "unlocking",
                )
            self.state = "unlocking"
            keys = self._keys(claim, key, first)
            key = None
            self.task = asyncio.create_task(self._process(claim, keys))
            return "ok"
        except Refusal as refusal:
            await self._refuse(refusal.code)
            return "refused"
        finally:
            if key is not None:
                key[:] = b"\0" * len(key)

    async def _refuse(self, code: str) -> None:
        await self.stage0._abandon(code)
        self.state, self.refusal = "refused", code

    async def _process(self, claim, keys) -> None:
        stage0 = self.stage0
        failure = {"code": "luks_policy"}
        try:
            await stage0._unlock(
                claim, keys, failure, wireguard_public=self.server_public
            )
            self.owner_host_key = stage0.result["ssh_host_keys"][0]
            await self._commit()
        except Refusal as refusal:
            await self._refuse(refusal.code)
        except (
            Exception
        ) as exc:  # noqa: BLE001 - every failure after the start is a fixed refusal
            LOG.error("ssh unlock failed in %s: %s", stage0.phase, type(exc).__name__)
            await self._refuse(failure["code"])
        finally:
            keys.zero()

    async def _commit(self) -> None:
        """The strict commit's effects without an owner signature: bare metal ``ready``, the handover
        event, then the handover once the gateway read the host key (or after the hold).
        """
        stage0 = self.stage0
        stage0.phase = "waiting for the platform"
        for attempt in range(READY_RETRIES):
            try:
                await stage0.backend.ready(stage0.mount_entry)
                break
            except protocol.LaunchRefused as refused:
                LOG.warning(
                    "the Chutes validator refused this launch for good: %s",
                    refused.api_code,
                )
                stage0.final_refusal = refused.refusal
                raise Refusal(refused.refusal) from None
            except (
                Exception
            ) as exc:  # noqa: BLE001 - the Chutes validator is out of reach: try again
                LOG.warning("guest authority not sealed: %s", type(exc).__name__)
                if attempt + 1 == READY_RETRIES:
                    raise Refusal("launch_refused") from None
                await self.sleep(READY_RETRY_SECONDS)
        async with stage0.lock:
            stage0.event_log.extend(
                protocol.HANDOVER_EVENT,
                {
                    "vm_id": self.vm_id,
                    "boot_id": stage0.boot_id,
                    "result_sha256": stage0.result_sha256,
                },
            )
            stage0.committed = True
            stage0.stage, stage0.phase = "handing_over", "handing over to your system"
        self.state = "handing_over"
        self.after = asyncio.create_task(self._handover())

    async def _handover(self) -> None:
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self.host_key_read.wait(), HANDOVER_HOLD_SECONDS)
        await self.sleep(self.stage0.hooks.after_commit_delay)
        try:
            await self.stage0.hooks.finish(self.stage0.run)
        except Exception as exc:  # noqa: BLE001 - logged; the owner restarts the VM
            LOG.error("ssh unlock handover failed: %s", type(exc).__name__)

    # -- the prompt's socket --

    async def serve(self, path: Path = PROMPT_SOCKET) -> None:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with contextlib.suppress(FileNotFoundError):
            path.unlink()
        self.server = await asyncio.start_unix_server(
            self.handle, path=str(path), limit=MAX_PROMPT_LINE
        )
        os.chmod(path, 0o600)

    async def handle(self, reader, writer) -> None:
        session = {"attempts": 0, "entropy": None, "confirm": None}
        try:
            while True:
                line = await reader.readline()
                if not line:
                    return
                try:
                    request = json.loads(line)
                except ValueError:
                    return
                if not isinstance(request, dict):
                    return
                op = request.get("op")
                if op == "progress":
                    await self._progress(writer)
                    return
                reply = await self.reply(op, request, session)
                writer.write(json.dumps(reply, separators=(",", ":")).encode() + b"\n")
                await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError, ValueError):
            return
        finally:
            entropy = session.get("entropy")
            if isinstance(entropy, bytearray):
                entropy[:] = b"\0" * len(entropy)
            with contextlib.suppress(Exception):
                writer.close()

    async def reply(self, op, request, session) -> dict:
        from chutes_guest_common import owner_phrase

        if op == "hello":
            return self.hello()
        if op == "generate":
            if self.state != "new":
                return {"result": "busy" if self.state == "unlocking" else self.state}
            entropy, words = owner_phrase.generate()
            session["entropy"] = bytearray(entropy)
            session["words"] = words
            session["confirm"] = sorted(secrets.SystemRandom().sample(range(1, 25), 3))
            return {"words": words, "confirm": session["confirm"]}
        if op == "confirm":
            typed = request.get("words")
            if (
                self.state != "new"
                or session.get("entropy") is None
                or not isinstance(typed, list)
                or len(typed) != 3
            ):
                return {
                    "result": (
                        "busy" if self.state == "unlocking" else "confirm_mismatch"
                    )
                }
            if not owner_phrase.matches(session["words"], session["confirm"], typed):
                return {"result": "confirm_mismatch"}
            result = await self.attempt(bytes(session["entropy"]))
            return {
                "result": result if result != "refused" else (self.refusal or "refused")
            }
        if op == "unlock":
            return await self._unlock_reply(request.get("phrase"), session)
        return {"result": "unknown_request"}

    async def _unlock_reply(self, phrase, session) -> dict:
        from chutes_guest_common import owner_phrase

        if self.state != "locked":
            return {"result": "busy" if self.state == "unlocking" else self.state}
        if session["attempts"] >= SESSION_ATTEMPTS:
            return {"result": "too_many_attempts"}
        session["attempts"] += 1
        try:
            entropy = owner_phrase.parse(phrase if isinstance(phrase, str) else "")
        except owner_phrase.PhraseInvalid as invalid:
            return {"result": "phrase_invalid", "detail": invalid.detail}
        if self.wrong >= SLOW_AFTER_WRONG:
            await self.sleep(SLOW_SECONDS)
        if self.state != "locked":
            return {"result": "busy"}
        result = await self.attempt(entropy)
        if result == "phrase_wrong":
            self.wrong += 1
        if result == "refused":
            return {"result": self.refusal or "refused"}
        if result == "busy":
            return {"result": "busy"}
        return {"result": result}

    async def _progress(self, writer) -> None:
        last = None
        while True:
            if self.state in ("handing_over", "refused"):
                break
            if self.state in ("new", "locked") and self.task is None:
                break
            phase = self.stage0.phase
            if phase != last:
                writer.write(json.dumps({"line": phase}).encode() + b"\n")
                await writer.drain()
                last = phase
            await asyncio.sleep(0.5)
        done = {
            "done": True,
            "ok": self.state == "handing_over",
            "refusal": self.refusal,
        }
        writer.write(json.dumps(done).encode() + b"\n")
        await writer.drain()


# --- the route ---------------------------------------------------------------------------------------


async def ssh_unlock_request(
    stage0, raw: bytes, payload: dict, *, prompt_socket: Path = PROMPT_SOCKET
) -> dict:
    """``POST /owner-vm/v1/ssh-unlock`` (admitted by the claim token)."""
    vm_id, document = parse_request(raw)
    if vm_id != payload["vm_id"] or (
        stage0.backend.vm_id is not None and vm_id != stage0.backend.vm_id
    ):
        raise Refusal("vm_id_mismatch")
    if document.sha256 != payload["claim_key_set_sha256"] or (
        stage0.backend.claim_key_set_sha256 is not None
        and document.sha256 != stage0.backend.claim_key_set_sha256
    ):
        raise Refusal("claim_key_unexpected")
    async with stage0.lock:
        phrase = stage0.phrase
        if phrase is not None:
            if phrase.document.sha256 != document.sha256:
                raise Refusal("claim_key_unexpected")
            return phrase.answer()
        if stage0.claim is not None or stage0.claimed_marker.exists():
            raise Refusal("claim_already_made")
        if stage0.permanent_refusal is not None:
            raise Refusal(stage0.permanent_refusal)
        view = await stage0.volume.inspect()
        if view.state not in ("blank", "luks2"):
            view.close()
            raise Refusal("luks_policy")
        if not stage0.event_log.at_baseline():
            view.close()
            raise Refusal("register_not_baseline")
        stage0.claimed_marker.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        stage0.claimed_marker.write_text(
            "ssh-unlock:" + document.sha256, encoding="ascii"
        )
        stage0.bound = {"vm_id": vm_id, "claim_key_set_sha256": document.sha256}
        try:
            stage0.event_log.extend(
                EVENT,
                {
                    "vm_id": vm_id,
                    "boot_id": stage0.boot_id,
                    "document_sha256": document.sha256,
                },
            )
        except events.RegisterError:
            view.close()
            stage0.stage, stage0.refusal = "refused", "register_not_baseline"
            stage0.permanent_refusal = "register_not_baseline"
            raise Refusal("register_not_baseline") from None
        private, public = stage0.hooks.server_key()
        try:
            await stage0.hooks.configure_wireguard(
                private, [document.gateway_key], stage0.run
            )
        finally:
            private[:] = b"\0" * len(private)
        await stage0.hooks.ssh_unlock_restrict(stage0.run)
        host_key = await stage0.hooks.ssh_unlock_access(document, stage0.run)
        phrase = PhraseMode(
            stage0, document, view=view, server_public=public, unlock_host_key=host_key
        )
        await phrase.serve(prompt_socket)
        stage0.phrase = phrase
        stage0.phase = "waiting for your unlock over SSH"
        return phrase.answer()


async def ssh_unlock_state(stage0) -> dict:
    """``GET /owner-vm/v1/ssh-unlock``: this boot's answer (404-like refusal before the first call)."""
    if stage0.phrase is None:
        raise Refusal("result_not_ready")
    return stage0.phrase.read()
