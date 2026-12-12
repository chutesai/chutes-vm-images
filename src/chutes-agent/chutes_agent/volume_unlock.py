"""The SSH unlock prompt for a container volume.

While a placement with owner SSH access waits for its volume key, the agent listens on the overlay
``:2202`` (admitted from ``wg0`` only). Each connection gets a short-lived unlock container of the
placement's image that runs only Chutes code: the runtime bundle's static ``sshd -i`` with no
network, a read-only root, no volume or secrets and minimal capabilities; the agent's own account
files, with the bundle's Python as shell and ``owner_unlock_prompt`` as the ``ForceCommand``;
``publickey`` only, against the owner key store, with per-placement host keys. The prompt reaches
the agent's ``PromptServer`` over a root-only unix socket. The listener closes when the wait ends.
"""

from __future__ import annotations

import asyncio
import itertools
import os
import shutil
from pathlib import Path
from typing import Optional

from loguru import logger

UNLOCK_ROOT = Path("/run/chutes-volume-unlock")
CONTAINER_CONF = "/run/chutes-volume-unlock"
CONTAINER_SOCKET_DIR = "/run/chutes-volume-unlock-socket"
CONTAINER_KEYS = "/run/chutes-volume-unlock-keys/authorized_keys"
SHELL = "/chutes/libexec/chutes-python"
SSHD = "/chutes/sbin/sshd"
PORT = 2202
MAX_SESSIONS = 4
SESSION_LINGER_SECONDS = 900
FORCE_COMMAND = (
    "import runpy,sys;"
    f"sys.argv=['chutes-unlock-prompt','--socket','{CONTAINER_SOCKET_DIR}/socket'];"
    f"runpy.run_path('{CONTAINER_CONF}/prompt.py',run_name='__main__')"
)
HOST_KEY_KINDS = ("ed25519", "ecdsa", "rsa")
PASSWD = (
    f"root:*:0:0:root:/root:{SHELL}\n"
    f"chutes:*:0:0:chutes:/root:{SHELL}\n"
    "nobody:*:65534:65534:nobody:/nonexistent:/chutes/var/empty/nologin\n"
)
GROUP = "root:x:0:\nnogroup:x:65534:\n"
SHADOW = "root:*:19000::::::\nchutes:*:19000::::::\nnobody:*:19000::::::\n"


def sshd_config() -> str:
    keys = "".join(
        f"HostKey {CONTAINER_CONF}/ssh_host_{kind}_key\n" for kind in HOST_KEY_KINDS
    )
    return (
        keys + f"AuthorizedKeysFile {CONTAINER_KEYS}\n"
        "PubkeyAuthentication yes\n"
        "PasswordAuthentication no\n"
        "KbdInteractiveAuthentication no\n"
        "PermitEmptyPasswords no\n"
        "PermitRootLogin prohibit-password\n"
        f"ForceCommand {FORCE_COMMAND}\n"
        "DisableForwarding yes\n"
        "PermitTunnel no\n"
        "PermitUserEnvironment no\n"
        "PermitUserRC no\n"
        "PermitTTY yes\n"
        "MaxSessions 1\n"
        "MaxAuthTries 4\n"
        "LoginGraceTime 60\n"
        "ClientAliveInterval 30\n"
        "ClientAliveCountMax 4\n"
        "StrictModes no\n"
        "UseDNS no\n"
        "PrintMotd no\n"
        "PrintLastLog no\n"
        "PidFile none\n"
        "LogLevel INFO\n"
    )


def host_keys() -> dict[str, tuple[bytes, bytes]]:
    """Fresh host keys: ``{kind: (private OpenSSH PEM, public line)}``."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec, ed25519, rsa

    generated = {
        "ed25519": ed25519.Ed25519PrivateKey.generate(),
        "ecdsa": ec.generate_private_key(ec.SECP256R1()),
        "rsa": rsa.generate_private_key(public_exponent=65537, key_size=3072),
    }
    keys = {}
    for kind, key in generated.items():
        private = key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.OpenSSH,
            serialization.NoEncryption(),
        )
        public = key.public_key().public_bytes(
            serialization.Encoding.OpenSSH, serialization.PublicFormat.OpenSSH
        )
        keys[kind] = (private, public + b" chutes-volume-unlock\n")
    return keys


def _write(path: Path, data, mode: int) -> None:
    raw = data.encode("ascii") if isinstance(data, str) else data
    fd = os.open(
        path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, mode
    )
    try:
        os.fchmod(fd, mode)
        os.write(fd, raw)
    finally:
        os.close(fd)


def prepare(
    config_id: str, bridge_dir: Optional[str], *, root: Path = UNLOCK_ROOT, keys=None
) -> Path:
    """The placement's unlock directory: ``conf/`` (sshd config, accounts, prompt, host keys)
    and ``sock/``; the host keys' public halves in ``bridge_dir`` (made fresh) when given.
    """
    from chutes_guest_common import owner_unlock_prompt

    root = Path(root)
    os.makedirs(root, mode=0o700, exist_ok=True)
    os.chmod(root, 0o700)
    base = root / config_id
    if base.is_symlink():
        base.unlink()
    elif base.exists():
        shutil.rmtree(base)
    conf, sock = base / "conf", base / "sock"
    os.makedirs(conf, mode=0o755)
    os.makedirs(sock, mode=0o700)
    os.chmod(base, 0o700)
    os.chmod(conf, 0o755)
    _write(conf / "sshd_config", sshd_config(), 0o644)
    _write(conf / "passwd", PASSWD, 0o644)
    _write(conf / "group", GROUP, 0o644)
    _write(conf / "shadow", SHADOW, 0o600)
    _write(conf / "prompt.py", Path(owner_unlock_prompt.__file__).read_bytes(), 0o644)
    keys = keys if keys is not None else host_keys()
    for kind, (private, public) in keys.items():
        _write(conf / f"ssh_host_{kind}_key", private, 0o600)
        _write(conf / f"ssh_host_{kind}_key.pub", public, 0o644)
    if bridge_dir is not None:
        from chutes_agent.runner import _fresh_bridge_dir

        _fresh_bridge_dir(bridge_dir)
        for kind, (_private, public) in keys.items():
            _write(Path(bridge_dir) / f"ssh_host_{kind}_key.pub", public, 0o644)
    return base


def remove(config_id: str, *, root: Path = UNLOCK_ROOT) -> None:
    base = Path(root) / config_id
    if base.is_symlink():
        base.unlink()
    elif base.exists():
        shutil.rmtree(base, ignore_errors=True)


def container_argv(
    podman: str, image_ref: str, base: Path, authorized_keys: str, name: str
) -> list[str]:
    conf = base / "conf"
    return [
        podman,
        "--cgroup-manager=cgroupfs",
        "run",
        "--rm",
        "-i",
        "--name",
        name,
        "--network",
        "none",
        "--read-only",
        "--user",
        "0:0",
        "--workdir",
        "/",
        "--cap-drop",
        "all",
        "--cap-add",
        "CHOWN,DAC_OVERRIDE,FOWNER,KILL,SETGID,SETUID,SYS_CHROOT",
        "--security-opt",
        "no-new-privileges",
        "--pids-limit",
        "64",
        "--memory",
        "256m",
        "--log-driver",
        "none",
        "--pull",
        "never",
        "--image-volume",
        "ignore",
        "--hostname",
        "chutes-unlock",
        "--entrypoint",
        SSHD,
        "-v",
        f"{conf}:{CONTAINER_CONF}:ro",
        "-v",
        f"{base / 'sock'}:{CONTAINER_SOCKET_DIR}",
        "-v",
        f"{conf / 'passwd'}:/etc/passwd:ro",
        "-v",
        f"{conf / 'group'}:/etc/group:ro",
        "-v",
        f"{conf / 'shadow'}:/etc/shadow:ro",
        "-v",
        f"{authorized_keys}:{CONTAINER_KEYS}:ro",
        image_ref,
        "-i",
        "-e",
        "-f",
        f"{CONTAINER_CONF}/sshd_config",
    ]


class UnlockListener:
    """The overlay ``:2202`` listener of one waiting placement (module docstring)."""

    def __init__(
        self,
        *,
        podman: str,
        image_ref: str,
        base: Path,
        authorized_keys: str,
        config_id: str,
        host: str,
        port: int = PORT,
        spawn=None,
    ):
        self.podman = podman
        self.image_ref = image_ref
        self.base = base
        self.authorized_keys = authorized_keys
        self.config_id = config_id
        self.host = host
        self.port = port
        self.spawn = spawn or asyncio.create_subprocess_exec
        self._server: Optional[asyncio.AbstractServer] = None
        self._sessions: set = set()
        self._names: set[str] = set()
        self._counter = itertools.count(1)

    async def start(self) -> None:
        self._server = await asyncio.start_server(
            self._connection, self.host, self.port
        )
        logger.info(
            f"placement {self.config_id}: SSH unlock prompt on {self.host}:{self.port}"
        )

    async def close(self) -> None:
        if self._server is not None:
            self._server.close()
            self._server = None

    async def end(self) -> None:
        """Stop listening and remove every unlock container still running."""
        await self.close()
        for name in list(self._names):
            process = await self.spawn(
                self.podman,
                "rm",
                "-f",
                name,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await process.wait()

    async def _connection(self, reader, writer) -> None:
        if len(self._sessions) >= MAX_SESSIONS:
            writer.close()
            return
        name = f"chutes-unlock-{self.config_id[:40]}-{next(self._counter)}"
        task = asyncio.current_task()
        self._sessions.add(task)
        self._names.add(name)
        process = None
        try:
            process = await self.spawn(
                *container_argv(
                    self.podman, self.image_ref, self.base, self.authorized_keys, name
                ),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            async def upstream():
                try:
                    while True:
                        data = await reader.read(65536)
                        if not data:
                            break
                        process.stdin.write(data)
                        await process.stdin.drain()
                except (ConnectionError, OSError):
                    pass
                finally:
                    try:
                        process.stdin.close()
                    except (ConnectionError, OSError):
                        pass

            async def downstream():
                try:
                    while True:
                        data = await process.stdout.read(65536)
                        if not data:
                            break
                        writer.write(data)
                        await writer.drain()
                except (ConnectionError, OSError):
                    pass

            async def errors():
                kept = b""
                while True:
                    data = await process.stderr.read(4096)
                    if not data:
                        break
                    if len(kept) < 4096:
                        kept += data[: 4096 - len(kept)]
                if kept:
                    text = kept.decode("utf-8", "replace").strip().replace("\n", " | ")
                    logger.info(f"unlock session {name}: {text[:1024]}")

            pumps = [
                asyncio.ensure_future(job()) for job in (upstream, downstream, errors)
            ]
            try:
                await asyncio.wait_for(
                    asyncio.gather(*pumps[1:]), timeout=SESSION_LINGER_SECONDS
                )
            finally:
                for pump in pumps:
                    pump.cancel()
        except (TimeoutError, OSError, ConnectionError) as exc:
            logger.warning(f"unlock session {name} ended: {type(exc).__name__}")
        finally:
            if process is not None and process.returncode is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
                await process.wait()
            try:
                writer.close()
            except Exception:  # noqa: BLE001
                pass
            self._sessions.discard(task)
            self._names.discard(name)
