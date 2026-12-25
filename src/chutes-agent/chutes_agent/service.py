"""chutes-agent entrypoint.

Registers and attests the guest, then holds the validator control channel while re-attesting
every ``reattest_interval_seconds``. A decided rejection, or no successful re-attestation within
the interval plus ``cpu_runtime_outage_grace_seconds``, retires the placement and exits 78, which
powers the guest off. Validator origins come from the measured image. A storage guest only
registers and re-attests.
"""

import asyncio
import json
import math
import os
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Awaitable, Optional, TypeVar

import httpx
from chutes_agent import ingress_policy
from chutes_agent.channel import AgentChannel
from chutes_agent.config import AgentConfig
from chutes_agent.identity import resolve_model_a_server_id, resolve_server_id
from chutes_agent.measured_validator import require_measured_validator
from chutes_agent.registration import (
    ModelBRegistrationRejected,
    register_once,
    runtime_reattest_once,
)
from chutes_agent.runner import (
    ChuteRunner,
    build_command_handler,
    provisioned_boot_reason,
)
from loguru import logger

_T = TypeVar("_T")


class RuntimeAttestationRejected(RuntimeError):
    """The validator decided against this guest's runtime attestation, or no successful
    attestation was obtained in time. ``run()`` exits 78: the unit powers the guest off and
    refuses a restart."""


# Answers that are a decided verdict on this guest and fence at once. Every other failure
# (transport, 400, 422, 429, 5xx, timeout, local quote error) is retried within the outage grace.
CPU_RUNTIME_DECIDED_STATUSES = frozenset({401, 403, 404, 409, 410})
RUNTIME_OUTAGE_BACKOFF_SECONDS = (30.0, 60.0)
# httpx times out per operation, so a slow host could stall a request indefinitely; each attempt
# (lock wait and HTTP exchange) is capped here.
RUNTIME_REATTEST_ATTEMPT_TIMEOUT_SECONDS = 120
REATTEST_WATCHDOG_TICK_SECONDS = 15
# Bound on the placement retirement after a fence; the power-off that follows destroys the guest's
# memory, container included, whatever the retirement left behind.
FENCE_RETIREMENT_TIMEOUT_SECONDS = 100
# A fired fence exits 78 within this many seconds (retirement bound + 20 s) even if a task, the
# executor join or a stalled worker thread holds the process; on expiry it requests the power-off.
FENCE_EXIT_BACKSTOP_SECONDS = 120
# Per-boot watchdog anchor on the agent's tmpfs: kept across agent restarts, cleared by reboot.
REATTEST_CLOCK_PATH = "/run/chutes-agent/reattest-clock.json"
REATTEST_CLOCK_VERSION = 1
_REATTEST_CLOCK_MAX_BYTES = 4096


def _monotonic() -> float:
    """CLOCK_MONOTONIC. On SEV-SNP without Secure TSC the host can influence it, so there the
    validator's maximum attestation age is the effective bound."""
    return time.monotonic()


async def _interval_sleep(delay: float) -> None:
    await asyncio.sleep(delay)


async def _outage_backoff_sleep(delay: float) -> None:
    await asyncio.sleep(delay)


async def _watchdog_sleep(delay: float) -> None:
    await asyncio.sleep(delay)


async def _register_retry_sleep(delay: float) -> None:
    await asyncio.sleep(delay)


def _hard_exit(code: int) -> None:
    """Leave the process at once (the unit's ExecStopPost powers the guest off on 78)."""
    os._exit(code)


def _request_poweroff() -> None:
    """Ask systemd to power the guest off without waiting for this process to exit: a thread
    blocked on host-stalled I/O can keep it alive, and ExecStopPost runs only after exit."""
    subprocess.run(
        ["systemctl", "--no-block", "poweroff"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=10,
        check=False,
    )


class _FenceBackstop:
    """Exit 78 within FENCE_EXIT_BACKSTOP_SECONDS of a decided fence, independent of the event loop.

    Armed when a fence is first seen and kept armed until the process exits; on expiry it
    requests the power-off and exits, covering steps that resist cancellation and thread joins
    at interpreter exit."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._timer: Optional[threading.Timer] = None

    @property
    def armed(self) -> bool:
        return self._timer is not None

    def arm(self, reason: str) -> None:
        with self._lock:
            if self._timer is not None:
                return  # the first deadline stands
            timer = threading.Timer(
                FENCE_EXIT_BACKSTOP_SECONDS,
                _fence_backstop_expired,
                (reason, _hard_exit, _request_poweroff),
            )
            timer.daemon = True
            self._timer = timer
        timer.start()

    def arm_on_fence(self, task: "asyncio.Task[None]") -> None:
        """Done-callback of the watchdog, the re-attestation loop and the storage nonce watch:
        arm when the task ended with the fence."""
        if task.cancelled():
            return
        error = task.exception()
        if isinstance(error, RuntimeAttestationRejected):
            self.arm(str(error))

    def disarm(self) -> None:
        with self._lock:
            timer, self._timer = self._timer, None
        if timer is not None:
            timer.cancel()


def _fence_backstop_expired(reason: str, exit_process, request_poweroff) -> None:
    logger.error(
        f"runtime attestation fence ({reason}) did not end the agent within "
        f"{FENCE_EXIT_BACKSTOP_SECONDS}s; requesting the power-off and exiting 78 now"
    )
    try:
        request_poweroff()
    except Exception as exc:  # noqa: BLE001 - the exit below must still happen
        logger.error(f"fence power-off request failed: {type(exc).__name__}: {exc}")
    exit_process(78)


def _parse_anchor(raw: bytes, now: float) -> Optional[float]:
    """The persisted anchor, or None when malformed (wrong version, not finite, or after ``now``): a
    malformed anchor could hold off the watchdog for the rest of the boot.
    """
    if len(raw) > _REATTEST_CLOCK_MAX_BYTES:
        return None
    try:
        document = json.loads(raw.decode("ascii"))
    except (UnicodeDecodeError, ValueError):
        return None
    if not isinstance(document, dict):
        return None
    version = document.get("version")
    if type(version) is not int or version != REATTEST_CLOCK_VERSION:
        return None
    value = document.get("last_success_monotonic")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    if not math.isfinite(value) or value > now:
        return None
    return value


class _ReattestClock:
    """The watchdog's per-boot anchor: monotonic time of the last success, persisted 0600 so a
    same-boot restart keeps it.

    Only a first-attempt registration (at its start time) or a runtime re-attestation sets it, since a
    registration response can be a replay the host delayed. Failing to persist it is fatal.
    """

    def __init__(self, path: str, last_success: float):
        self.path = path
        self.last_success = float(last_success)

    @classmethod
    def stale(cls, path: str, interval: float) -> "_ReattestClock":
        """An anchor that makes a runtime attestation due now (now minus the interval)."""
        return cls(path, _monotonic() - float(interval))

    @classmethod
    def load(cls, path: str, interval: float) -> Optional["_ReattestClock"]:
        """The anchor persisted on this boot, or None when no file exists (a first start). An
        unreadable or malformed file yields a stale anchor, so the restart re-attests before serving."""
        now = _monotonic()
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
        except FileNotFoundError:
            return None
        except OSError:
            logger.error(
                "runtime attestation anchor is unreadable; re-attesting before serving"
            )
            return cls(path, now - float(interval))
        try:
            raw = os.read(fd, _REATTEST_CLOCK_MAX_BYTES + 1)
        except OSError:
            raw = b""
        finally:
            os.close(fd)
        anchor = _parse_anchor(raw, now)
        if anchor is None:
            logger.error(
                "runtime attestation anchor is malformed; re-attesting before serving"
            )
            return cls(path, now - float(interval))
        return cls(path, anchor)

    def record_success(self, at: Optional[float] = None) -> None:
        """Anchor the watchdog at ``at`` (default: now) and persist it; an OSError is fatal."""
        value = _monotonic() if at is None else float(at)
        try:
            self._persist(value)
        except OSError as exc:
            raise RuntimeAttestationRejected(
                "the runtime attestation anchor could not be persisted; without it the "
                "per-boot freshness bound cannot hold across an agent restart"
            ) from exc
        self.last_success = value

    def _persist(self, value: float) -> None:
        directory = os.path.dirname(self.path) or "."
        if not os.path.isdir(directory):
            # Created only when absent; an existing directory (the private tmpfs) keeps its mode.
            os.makedirs(directory, 0o700, exist_ok=True)
        payload = json.dumps(
            {"version": REATTEST_CLOCK_VERSION, "last_success_monotonic": value},
            separators=(",", ":"),
        ).encode("ascii")
        tmp = self.path + ".tmp"
        fd = os.open(
            tmp,
            os.O_CREAT | os.O_WRONLY | os.O_TRUNC | os.O_NOFOLLOW | os.O_CLOEXEC,
            0o600,
        )
        try:
            os.fchmod(fd, 0o600)
            view = memoryview(payload)
            while view:
                written = os.write(fd, view)
                view = view[written:]
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, self.path)


async def _register_until_success(
    config: AgentConfig, keypair, server_id: str
) -> tuple[dict, float, int]:
    """Register, retrying every failure except a decided one-use refusal.

    Returns the registration, its start time S and the attempt count; only a first-attempt success
    may anchor the watchdog, since a retry can be a replay the host delayed."""
    started = _monotonic()
    attempts = 0
    while True:
        attempts += 1
        try:
            return await register_once(config, keypair, server_id), started, attempts
        except ModelBRegistrationRejected:
            raise
        except Exception as exc:
            logger.error(
                f"CPU server self-registration failed, retrying in "
                f"{config.register_retry_seconds}s: {exc}"
            )
            await _register_retry_sleep(config.register_retry_seconds)


def _reattest_failure_is_decided(exc: BaseException) -> bool:
    """True only for an HTTP answer in CPU_RUNTIME_DECIDED_STATUSES."""
    return (
        isinstance(exc, httpx.HTTPStatusError)
        and exc.response.status_code in CPU_RUNTIME_DECIDED_STATUSES
    )


def _describe_reattest_failure(exc: BaseException) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTP {exc.response.status_code} from {exc.request.url.path}"
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return f"attempt exceeded its {RUNTIME_REATTEST_ATTEMPT_TIMEOUT_SECONDS}s cap"
    return f"{type(exc).__name__}: {exc}"


async def _attempt(config: AgentConfig, server_id: str, lock: asyncio.Lock) -> dict:
    """One runtime re-attestation under the lock the storage nonce watch shares."""
    async with lock:
        return await runtime_reattest_once(config, server_id)


async def _bounded_attempt(
    config: AgentConfig, server_id: str, lock: asyncio.Lock
) -> dict:
    """``_attempt`` under the attempt cap: the lock wait and the HTTP exchange are both bounded."""
    return await asyncio.wait_for(
        _attempt(config, server_id, lock), RUNTIME_REATTEST_ATTEMPT_TIMEOUT_SECONDS
    )


async def runtime_reattest_within_grace(
    config: AgentConfig,
    server_id: str,
    lock: asyncio.Lock,
    clock: _ReattestClock,
) -> dict:
    """Re-attest; a decided verdict is fatal at once, other failures retry (30 s, then 60 s) within
    ``cpu_runtime_outage_grace_seconds``. A success re-anchors the watchdog.
    """
    grace = float(config.cpu_runtime_outage_grace_seconds)
    started = _monotonic()
    attempt = 0
    while True:
        try:
            result = await _bounded_attempt(config, server_id, lock)
        except Exception as exc:
            if _reattest_failure_is_decided(exc):
                raise RuntimeAttestationRejected(
                    "the validator rejected this TD's runtime attestation "
                    f"({_describe_reattest_failure(exc)})"
                ) from exc
            attempt += 1
            delay = RUNTIME_OUTAGE_BACKOFF_SECONDS[
                min(attempt, len(RUNTIME_OUTAGE_BACKOFF_SECONDS)) - 1
            ]
            elapsed = _monotonic() - started
            if elapsed + delay > grace:
                raise RuntimeAttestationRejected(
                    f"no runtime attestation verdict for {elapsed:.0f}s ({attempt} attempts, "
                    f"grace {grace:.0f}s); last error: {_describe_reattest_failure(exc)}"
                ) from exc
            logger.warning(
                "runtime re-attestation gave no verdict "
                f"({_describe_reattest_failure(exc)}); attempt {attempt} failed after "
                f"{elapsed:.0f}s, retrying in {delay:.0f}s within a {grace:.0f}s grace"
            )
            await _outage_backoff_sleep(delay)
            continue
        clock.record_success()
        return result


async def _reattest_watchdog(config: AgentConfig, clock: _ReattestClock) -> None:
    """Fence once no runtime attestation succeeded within interval plus grace. Independent of
    attempts and the network; the first check runs before the first tick, so a stale kept anchor
    fences at start.
    """
    bound = float(
        config.reattest_interval_seconds + config.cpu_runtime_outage_grace_seconds
    )
    while True:
        silent = _monotonic() - clock.last_success
        if silent > bound:
            raise RuntimeAttestationRejected(
                f"no successful runtime attestation for {silent:.0f} s "
                f"(bound {bound:.0f} s)"
            )
        await _watchdog_sleep(REATTEST_WATCHDOG_TICK_SECONDS)


async def _model_b_reattest_loop(
    config: AgentConfig,
    server_id: str,
    lock: asyncio.Lock,
    clock: _ReattestClock,
) -> None:
    """The runtime freshness fence: re-attest every interval; a failure is fatal (no except)."""
    while True:
        await _interval_sleep(config.reattest_interval_seconds)
        await runtime_reattest_within_grace(config, server_id, lock, clock)


async def _storage_nonce_watch_loop(
    config: AgentConfig,
    server_id: str,
    lock: asyncio.Lock,
    clock: _ReattestClock,
) -> None:
    """Re-mint the single-use storage luks_quote_nonce once data-setup consumed it, so its retry need
    not wait for the next re-attestation. A decided verdict is fatal; other failures are logged.
    """
    while True:
        await _interval_sleep(config.storage_nonce_watch_seconds)
        if os.path.exists(config.luks_quote_nonce_file):
            continue
        logger.info(
            "storage luks_quote_nonce missing; re-attesting to mint a fresh one."
        )
        try:
            await _bounded_attempt(config, server_id, lock)
        except Exception as exc:
            if _reattest_failure_is_decided(exc):
                raise RuntimeAttestationRejected(
                    "the validator rejected this storage TD's runtime attestation "
                    f"({_describe_reattest_failure(exc)})"
                ) from exc
            logger.error(
                f"storage nonce re-mint failed: {_describe_reattest_failure(exc)}"
            )
            continue
        clock.record_success()


async def _before_watchdog(phase: Awaitable[_T], watchdog: "asyncio.Task[None]") -> _T:
    """Await ``phase`` raced against the watchdog task: a watchdog fence cancels the phase and is
    raised, so a stale anchor fences even while registration is still retrying."""
    phase_task = asyncio.ensure_future(phase)
    try:
        await asyncio.wait({phase_task, watchdog}, return_when=asyncio.FIRST_COMPLETED)
        if watchdog.done():
            watchdog.result()
            raise RuntimeAttestationRejected("runtime attestation watchdog stopped")
        return phase_task.result()
    finally:
        if not phase_task.done():
            phase_task.cancel()
            await asyncio.gather(phase_task, return_exceptions=True)


async def _before_fence(phase: Awaitable[_T], guards: list) -> _T:
    """Await ``phase`` raced against the running tasks: the first to end with an error (a fence)
    cancels the phase and is raised; a guard that ends normally stops guarding.
    """
    phase_task = asyncio.ensure_future(phase)
    waiting = {phase_task, *guards}
    try:
        while True:
            done, _pending = await asyncio.wait(
                waiting, return_when=asyncio.FIRST_COMPLETED
            )
            for guard in guards:
                if guard in done:
                    guard.result()
                    waiting.discard(guard)
            if phase_task in done:
                return phase_task.result()
    finally:
        if not phase_task.done():
            phase_task.cancel()
            await asyncio.gather(phase_task, return_exceptions=True)


def _start_watchdog(
    config: AgentConfig, clock: _ReattestClock, backstop: _FenceBackstop
) -> "asyncio.Task[None]":
    """The watchdog task; its fence arms the backstop whatever ``_run`` awaits at that moment."""
    watchdog = asyncio.create_task(_reattest_watchdog(config, clock))
    watchdog.add_done_callback(backstop.arm_on_fence)
    return watchdog


async def _registration_then_reattest(
    config: AgentConfig,
    keypair,
    server_id: str,
    prior_registration: Optional[dict],
    lock: asyncio.Lock,
    clock: _ReattestClock,
) -> dict:
    """Same-boot restart: the saved Model-A registration or a re-registration (neither moves the
    anchor), then one bounded re-attestation, whose success is the only anchor write here."""
    if prior_registration is not None:
        registration = prior_registration
    else:
        registration, _started, _attempts = await _register_until_success(
            config, keypair, server_id
        )
    await runtime_reattest_within_grace(config, server_id, lock, clock)
    return registration


async def _retire_after_fence(runner: ChuteRunner) -> None:
    """Placement retirement on the fatal path, bounded: the power-off follows either way."""
    try:
        await asyncio.wait_for(runner.shutdown(), FENCE_RETIREMENT_TIMEOUT_SECONDS)
    except (asyncio.TimeoutError, TimeoutError):
        logger.error(
            "placement retirement after the runtime attestation fence exceeded "
            f"{FENCE_RETIREMENT_TIMEOUT_SECONDS}s; the TD powers off regardless"
        )
    except Exception as exc:  # noqa: BLE001 - the fence must still exit 78
        logger.error(
            "placement retirement after the runtime attestation fence failed: "
            f"{type(exc).__name__}: {exc}"
        )


def _require_pinned_validator(config: AgentConfig, socket_url: Optional[str]) -> None:
    """Fail closed unless the validator endpoints match the build's trust posture.

    With a pinned CA (CHUTES_API_CA) every endpoint must be https/wss; without one, TLS endpoints are
    refused because system trust is spoofable. The CA and the origins are measured, not host input."""
    endpoints = [url for url in (config.api_url, socket_url) if url]
    tls_endpoints = [
        url for url in endpoints if url.lower().startswith(("https://", "wss://"))
    ]
    plain_endpoints = [url for url in endpoints if url not in tls_endpoints]

    if config.ca_path:
        if plain_endpoints:
            raise RuntimeError(
                "Refusing to connect: non-TLS validator endpoint(s) "
                f"{', '.join(plain_endpoints)} are configured but this image pins the validator "
                "CA (CHUTES_API_CA); every validator endpoint must be https/wss."
            )
        return
    if tls_endpoints:
        raise RuntimeError(
            "Refusing to connect: TLS validator endpoint(s) "
            f"{', '.join(tls_endpoints)} are configured but no validator CA is pinned "
            "(CHUTES_API_CA)."
        )


def agent_owns_registration(config: AgentConfig) -> bool:
    return config.compute_type != "gpu"


async def _prepare_workload_ingress(config: AgentConfig, runner: ChuteRunner) -> bool:
    """Re-apply the persisted per-workload ingress rules (or clear a stale file) before any command
    arrives: a restarted agent may sit under a running container. True when rules were re-applied."""
    if not ingress_policy.enforced(config):
        return False
    reason = provisioned_boot_reason(
        config.provision_sentinel_path, config.owner_ssh_user
    )
    if reason is not None:
        # Every deploy on this boot is refused; say so once so the journal explains the failures.
        logger.error(
            f"guest login account was provisioned this boot ({reason}); placements are refused "
            "until the guest is rebooted"
        )
    return await ingress_policy.reapply_workload_rules_if_present(
        state_path=config.ingress_workload_state_path, podman=runner.podman
    )


AGENT_STATE_ROOT = Path("/run/chutes-agent")
AGENT_STATE_TMPFS_BYTES = 64 * 1024 * 1024


def _mount_agent_state_tmpfs() -> None:
    """Mount the agent's private tmpfs at /run/chutes-agent before anything uses it (0750
    root:tdx-attest; ``secrets/`` and ``native-runtime/`` 0700 root). Idempotent.
    """
    import grp
    import os

    from chutes_guest_common.private_tmpfs import ensure_private_tmpfs

    try:
        gid = grp.getgrnam("tdx-attest").gr_gid
    except KeyError:
        gid = 0
    ensure_private_tmpfs(AGENT_STATE_ROOT, AGENT_STATE_TMPFS_BYTES, mode=0o750, gid=gid)
    for name in ("secrets", "native-runtime"):
        directory = AGENT_STATE_ROOT / name
        directory.mkdir(mode=0o700, exist_ok=True)
        os.chown(directory, 0, 0)
        os.chmod(directory, 0o700)


async def _run() -> None:
    await asyncio.to_thread(_mount_agent_state_tmpfs)
    config = AgentConfig()
    config.api_url = config.resolved_managed_control_url()
    # Both validator origins come from the measured image, never from host input.
    require_measured_validator(config)
    socket_url = config.measured_validator_socket_url
    config.socket_url = socket_url
    _require_pinned_validator(config, socket_url)
    model_b = config.launch_reservation is not None
    keypair = None
    if config.miner_seed or Path(config.seed_file).exists():
        raise RuntimeError("Managed CPU guests must not contain reusable miner seeds")
    # The reservation still tells Model A from Model B here; register_once clears it.
    if agent_owns_registration(config) and not model_b:
        server_id = resolve_model_a_server_id(config)
    else:
        server_id = resolve_server_id(config)
    owns_registration = agent_owns_registration(config)
    # Runtime events (an image with the capability): agent-ready enters the runtime register now,
    # before the voucher wait, registration or any placement (the first-boot gate reads the log
    # before the voucher is delivered).
    from chutes_agent import runtime_events_agent

    await runtime_events_agent.start(config, server_id, model_b=model_b)
    # An existing anchor file means a same-boot restart: nothing serves before a fresh attestation.
    clock = (
        _ReattestClock.load(REATTEST_CLOCK_PATH, config.reattest_interval_seconds)
        if owns_registration
        else None
    )
    prior_registration = None
    if owns_registration and not model_b:
        from chutes_guest_services.providers.base import compute_cert_pubkey_hash
        state_path = Path("/run/chutes-agent/model-a-registration.json")
        if state_path.exists():
            saved = json.loads(state_path.read_text("ascii"))
            if saved.get("server_id") != server_id or saved.get("attested_spki_sha256") != compute_cert_pubkey_hash(config.cert_path):
                raise RuntimeError("Saved Model-A identity does not match this guest")
            config.enrollment_generation = saved["enrollment_generation"]
            config.model_a_enrolled = True
            prior_registration = saved["registration_response"]
        elif not config.instance_voucher:
            from chutes_agent.identity import _gcp_metadata
            for _ in range(60):
                config.instance_voucher = await asyncio.to_thread(_gcp_metadata, "instance/attributes/chutes-instance-voucher")
                if config.instance_voucher:
                    break
                await asyncio.sleep(10)
            if not config.instance_voucher:
                raise RuntimeError("No platform enrollment voucher was delivered")
    elif model_b:
        config.enrollment_generation = 1
    identity_label = (
        "attested-reservation"
        if model_b
        else "attested-platform-inventory"
    )
    logger.info(
        f"chutes-agent starting: server_id={server_id} "
        f"identity={identity_label} "
        f"api={config.api_url} socket={socket_url or '(none)'} netuid={config.netuid}"
    )

    tasks = []
    runner = None
    fatal = False
    backstop = _FenceBackstop()
    model_b_reattest_lock = asyncio.Lock()
    try:
        # The measured GPU registrar has already registered this guest; this process only runs the
        # workload.
        if not owns_registration:
            try:
                registration = json.loads(
                    Path(config.gpu_registration_state_path).read_text(encoding="ascii")
                )
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise RuntimeError(
                    "verified GPU registration state is unavailable"
                ) from exc
            if (
                not isinstance(registration, dict)
                or registration.get("server_id") != server_id
                or registration.get("management_mode") != "platform"
                or registration.get("status") != "registered"
            ):
                raise RuntimeError("GPU platform registration state is not current")
            config.launch_reservation = None
            # GPU guests use the same lifecycle journal as Model-B CPU guests.
            config.enrollment_generation = 1
        elif clock is not None or prior_registration is not None:
            # Same-boot restart: the watchdog runs on the kept (or a stale) anchor, and one
            # re-attestation must succeed before anything serves.
            if clock is None:
                clock = _ReattestClock.stale(
                    REATTEST_CLOCK_PATH, config.reattest_interval_seconds
                )
            watchdog = _start_watchdog(config, clock, backstop)
            tasks.append(watchdog)
            registration = await _before_watchdog(
                _registration_then_reattest(
                    config,
                    keypair,
                    server_id,
                    prior_registration,
                    model_b_reattest_lock,
                    clock,
                ),
                watchdog,
            )
        else:
            registration, started, attempts = await _register_until_success(
                config, keypair, server_id
            )
            clock = _ReattestClock.stale(
                REATTEST_CLOCK_PATH, config.reattest_interval_seconds
            )
            if attempts == 1:
                # Anchor at S, the start of the verified first attempt, never the success time.
                clock.record_success(at=started)
            watchdog = _start_watchdog(config, clock, backstop)
            tasks.append(watchdog)
            if attempts != 1:
                # A retried registration may be a delayed replay: re-attest before serving.
                await _before_watchdog(
                    runtime_reattest_within_grace(
                        config, server_id, model_b_reattest_lock, clock
                    ),
                    watchdog,
                )

        # A storage guest serves through its own units and takes no workload commands.
        storage_agent = config.compute_type == "cpu" and config.storage_role
        if storage_agent and registration.get("luks_quote_nonce") is None:
            raise RuntimeError("Storage registration is missing its LUKS capability")
        if owns_registration:
            reattest_loop = asyncio.create_task(
                _model_b_reattest_loop(
                    config,
                    server_id,
                    model_b_reattest_lock,
                    clock,
                )
            )
            reattest_loop.add_done_callback(backstop.arm_on_fence)
            tasks.append(reattest_loop)
        if storage_agent:
            storage_watch = asyncio.create_task(
                _storage_nonce_watch_loop(
                    config,
                    server_id,
                    model_b_reattest_lock,
                    clock,
                )
            )
            storage_watch.add_done_callback(backstop.arm_on_fence)
            tasks.append(storage_watch)
        if storage_agent:
            logger.info("Storage agent maintaining attestation and LUKS nonce renewal")
        elif socket_url:
            runner = ChuteRunner(
                config,
                keypair,
                server_id,
                owner_hotkey=registration.get("owner_hotkey"),
            )
            runner.registration_identity = registration

            async def _prepare_runner() -> None:
                await runner.sweep_delegations()
                await runner.retire_interrupted_placement()
                await _prepare_workload_ingress(config, runner)
                # Prod registers a prod-compat TD before it schedules any chute, so its external
                # surface serves from boot (a no-op unless the signed claims grant prod-compat).
                await runner.start_prod_compat()

            # Raced against the running tasks so a host-stalled step cannot hide a fence that fired.
            await _before_fence(_prepare_runner(), list(tasks))
            if config.sandbox_node:
                # Only sandbox-class images set sandbox_node and carry chutes_sandbox.
                from chutes_sandbox.dispatch import build_sandbox_handler

                command_handler = build_sandbox_handler(runner)
            else:
                command_handler = build_command_handler(runner)
            channel = AgentChannel(
                config,
                keypair,
                server_id,
                socket_url,
                command_handler=command_handler,
                # Heartbeats carry the running-container inventory for validator-side reconcile.
                status_provider=runner.running_status,
                registration_identity=registration,
            )
            tasks.append(asyncio.create_task(channel.run()))
        else:
            logger.warning(
                "No validator socket URL configured; running in register-only mode (no commands)."
            )
        await asyncio.gather(*tasks)
    except RuntimeAttestationRejected as exc:
        fatal = True
        backstop.arm(str(exc))
        raise
    finally:
        # A fired fence's backstop is never disarmed: it stays armed until the process is
        # gone, through run()'s exit and the interpreter teardown after it.
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if runner is not None:
            if fatal:
                await _retire_after_fence(runner)
            else:
                await runner.shutdown()


async def _run_until_stopped() -> None:
    """Let systemd/ACPI shutdown finish bounded guest cleanup before process exit."""
    loop = asyncio.get_running_loop()
    serving = asyncio.create_task(_run())
    loop.add_signal_handler(signal.SIGTERM, serving.cancel)
    try:
        await serving
    except asyncio.CancelledError:
        pass
    finally:
        loop.remove_signal_handler(signal.SIGTERM)


def run() -> None:
    try:
        asyncio.run(_run_until_stopped())
    except ModelBRegistrationRejected as exc:
        logger.error(f"Fatal Model-B registration failure: {exc}")
        raise SystemExit(78)
    except RuntimeAttestationRejected as exc:
        # Exit 78 powers the guest off and blocks a restart (ExecStopPost, RestartPreventExitStatus).
        # Leave at once so no stalled worker thread can delay it.
        logger.error(f"Fatal runtime attestation failure: {exc}")
        _hard_exit(78)
        raise SystemExit(78)  # reached only where _hard_exit is replaced (tests)


if __name__ == "__main__":
    run()
