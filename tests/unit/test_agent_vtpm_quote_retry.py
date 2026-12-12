"""vTPM quote collection is retried and bounded where the evidence is fetched.

A GCP SEV-SNP quote sent without its vTPM quote is a measurement mismatch (403) at the validator,
and at runtime re-attestation a 403 stops the guest serving, so a failing quoter is retried locally
(3 attempts, 2 s apart) and raised before anything is sent. Each attempt and the whole collection
are time-bounded; a quoter or ``openssl`` child still running at a bound or on cancellation is
killed and reaped. The quoter is a fake executable.
"""

import asyncio
import contextlib
import datetime
import hashlib
import json
import os
import shutil
import signal
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import gpu_cc_state_fakes
import httpx
import pytest
from chutes_agent import registration, service
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID
from loguru import logger

from chutes_guest_services.providers.base import vtpm_qualifying_data

QUOTE = {
    "ak_cert": "YQ==",
    "quote_msg": "Yg==",
    "quote_sig": "Yw==",
    "pcrs": {"4": "aa" * 32},
}
NONCE = "a" * 64
REAL_SLEEP = asyncio.sleep  # the vtpm fixture records sleeps instead of sleeping
SAFETY_SECONDS = 15
# A synchronous certificate read blocks the event loop, so no asyncio bound can
# end it; the stalled-certificate fixture kills its own openssl children after this long instead.
CERT_SAFETY_SECONDS = 3
# The event loop's first tick, scheduled 0.05 s ahead, must run by then: nothing blocked the loop.
TICK_SECONDS = 0.05
TICK_BOUND_SECONDS = 0.25


def _certificate(directory: Path) -> tuple[Path, str]:
    """A real self-signed certificate and the sha256 of its public key's DER SPKI (computed here
    with ``cryptography``, independently of ``openssl``)."""
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "f2030-agent")])
    now = datetime.datetime.now(datetime.timezone.utc)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=1))
        .not_valid_after(now + datetime.timedelta(days=1))
        .sign(key, hashes.SHA256())
    )
    path = directory / "server.crt"
    path.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    spki = key.public_key().public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    return path, hashlib.sha256(spki).hexdigest()


def _first_tick() -> list[float]:
    """When the event loop runs a callback scheduled ``TICK_SECONDS`` ahead (seconds from now)."""
    started = time.monotonic()
    ticks = []
    asyncio.get_running_loop().call_later(
        TICK_SECONDS, lambda: ticks.append(time.monotonic() - started)
    )
    return ticks


def _quoter(tmp_path: Path, *, failures: int, output=QUOTE) -> Path:
    """A fake ``chutes-vtpm-quote --nonce <hex>``: fails ``failures`` times, then prints ``output``
    (a quote); each call appends its arguments to ``calls``."""
    calls = tmp_path / "calls"
    count = tmp_path / "count"
    count.write_text("0")
    path = tmp_path / "chutes-vtpm-quote"
    path.write_text(
        "#!/bin/sh\n"
        f'echo "$*" >> "{calls}"\n'
        f'n=$(cat "{count}"); n=$((n + 1)); echo "$n" > "{count}"\n'
        f'if [ "$n" -le {failures} ]; then echo "load GCE AK: tpm busy" >&2; exit 1; fi\n'
        f"echo '{json.dumps(output)}'\n"
    )
    path.chmod(0o755)
    return path


def _calls(tmp_path: Path) -> list[str]:
    calls = tmp_path / "calls"
    return calls.read_text().splitlines() if calls.exists() else []


@pytest.fixture
def vtpm(monkeypatch, tmp_path):
    """A GCP SEV-SNP guest's vTPM: the TPM device, the quoter, recorded sleeps and warnings."""
    device = tmp_path / "tpm0"
    device.write_bytes(b"")
    monkeypatch.setattr(registration, "_VTPM_DEVICE", str(device))
    # The device path as a literal answers like the fake device.
    real_exists = registration.os.path.exists
    monkeypatch.setattr(
        registration.os.path,
        "exists",
        lambda path: device.exists() if path == "/dev/tpm0" else real_exists(path),
    )
    # A real certificate: the binding runs the real helper and openssl.
    cert, spki_sha256 = _certificate(tmp_path)
    seen = SimpleNamespace(
        sleeps=[], warnings=[], device=device, cert=str(cert), spki_sha256=spki_sha256
    )

    async def sleep(seconds):
        seen.sleeps.append(seconds)

    monkeypatch.setattr(registration.asyncio, "sleep", sleep)
    sink = logger.add(
        lambda message: seen.warnings.append(str(message)), level="WARNING"
    )

    def install(*, failures, output=QUOTE):
        quoter = _quoter(tmp_path, failures=failures, output=output)
        monkeypatch.setattr(registration, "_VTPM_QUOTE_BIN", str(quoter))
        return quoter

    seen.install = install
    yield seen
    logger.remove(sink)


@pytest.mark.asyncio
async def test_a_quoter_failing_now_is_retried_locally_and_its_quote_used(
    vtpm, tmp_path
):
    vtpm.install(failures=2)
    quote = await registration._maybe_vtpm_quote("sev-snp", NONCE, vtpm.cert)
    assert quote == QUOTE
    assert len(_calls(tmp_path)) == 3
    assert vtpm.sleeps == [2.0, 2.0]
    failed = [line for line in vtpm.warnings if "GCE vTPM quote failed" in line]
    assert len(failed) == 2 and all("load GCE AK: tpm busy" in line for line in failed)


@pytest.mark.asyncio
async def test_a_quoter_failing_every_attempt_raises_instead_of_dropping_the_quote(
    vtpm, tmp_path
):
    vtpm.install(failures=99)
    with pytest.raises(RuntimeError, match="GCE vTPM quote unavailable.*exit 1"):
        await registration._maybe_vtpm_quote("sev-snp", NONCE, vtpm.cert)
    assert len(_calls(tmp_path)) == registration._VTPM_QUOTE_ATTEMPTS == 3
    assert vtpm.sleeps == [2.0, 2.0]
    assert len([line for line in vtpm.warnings if "GCE vTPM quote failed" in line]) == 3


UNUSABLE = {
    "null-values": {
        "ak_cert": None,
        "quote_msg": None,
        "quote_sig": None,
        "pcrs": None,
    },
    "empty-values": {"ak_cert": "", "quote_msg": "", "quote_sig": "", "pcrs": {}},
    "empty-quote": {**QUOTE, "quote_msg": ""},
    "not-base64-certificate": {**QUOTE, "ak_cert": "not base64!"},
    # Decodes only when invalid characters are discarded.
    "unvalidated-base64-signature": {**QUOTE, "quote_sig": "Y!Q=="},
    "no-pcrs": {**QUOTE, "pcrs": {}},
    "short-pcr-value": {**QUOTE, "pcrs": {"4": "aa"}},
    "bad-pcr-index": {**QUOTE, "pcrs": {"-1": "aa" * 32}},
    "missing-key": {key: QUOTE[key] for key in ("ak_cert", "quote_msg")},
}


@pytest.mark.asyncio
@pytest.mark.parametrize("output", sorted(UNUSABLE))
async def test_zero_exit_output_without_a_usable_quote_is_a_failed_attempt(
    vtpm, tmp_path, output
):
    vtpm.install(failures=0, output=UNUSABLE[output])
    with pytest.raises(
        RuntimeError, match="GCE vTPM quote unavailable.*unusable output"
    ):
        await registration._maybe_vtpm_quote("sev-snp", NONCE, vtpm.cert)
    assert len(_calls(tmp_path)) == registration._VTPM_QUOTE_ATTEMPTS == 3
    failed = [line for line in vtpm.warnings if "GCE vTPM quote failed" in line]
    assert len(failed) == 3 and all("unusable output" in line for line in failed)


@pytest.mark.asyncio
async def test_only_the_quote_fields_leave_the_collector(vtpm):
    """The quoter's other output (the real one echoes its
    ``nonce``) is dropped; only ``VTPM_QUOTE_FIELDS`` are sent."""
    vtpm.install(failures=0, output={**QUOTE, "nonce": "ab" * 32, "extra": "x"})
    assert await registration._maybe_vtpm_quote("sev-snp", NONCE, vtpm.cert) == QUOTE


@pytest.mark.asyncio
@pytest.mark.parametrize("absent", ["tdx", "quoter", "tpm"])
async def test_no_vtpm_on_this_tee_is_none_and_runs_nothing(
    vtpm, monkeypatch, tmp_path, absent
):
    vtpm.install(failures=99)
    tee = "tdx" if absent == "tdx" else "sev-snp"
    if absent == "quoter":
        monkeypatch.setattr(
            registration, "_VTPM_QUOTE_BIN", str(tmp_path / "absent-quoter")
        )
    if absent == "tpm":
        vtpm.device.unlink()
    assert await registration._maybe_vtpm_quote(tee, NONCE, vtpm.cert) is None
    assert _calls(tmp_path) == [] and vtpm.sleeps == []
    if absent == "tpm":
        # A GCP SEV-SNP image whose TPM device is missing: still None, and logged at warning so
        # the record shows which branch answered.
        (line,) = vtpm.warnings
        device = registration._VTPM_DEVICE  # the fixture's stand-in for /dev/tpm0
        assert line.rstrip("\n").endswith(
            f"GCE vTPM quoter is present but {device} is absent; no vTPM quote"
        )
    else:
        assert vtpm.warnings == []


def _config(cert_path: str):
    return SimpleNamespace(
        launch_reservation=None,
        api_url="https://validator.invalid",
        compute_type="cpu",
        cert_path=cert_path,
        key_path="synthetic-key",
        ca_path=None,
        send_client_cert_header=False,
        storage_role=False,
    )


def _pids(tmp_path: Path) -> list[int]:
    pids = tmp_path / "pids"
    return [int(pid) for pid in pids.read_text().split()] if pids.exists() else []


def _gone(pid: int) -> bool:
    """Neither running nor a zombie: the quoter was killed and reaped."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


@pytest.fixture
def hung(vtpm, monkeypatch, tmp_path):
    """Install a quoter that records its pid and never finishes (within any test)."""
    path = tmp_path / "chutes-vtpm-quote"
    path.write_text(f'#!/bin/sh\necho "$$" >> "{tmp_path / "pids"}"\nexec sleep 60\n')
    path.chmod(0o755)
    monkeypatch.setattr(registration, "_VTPM_QUOTE_BIN", str(path))
    yield vtpm
    for pid in _pids(tmp_path):  # only this test's quoters, in case the code left one
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)


def _child_of_this_process(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return False
    return int(stat.rsplit(")", 1)[1].split()[1]) == os.getpid()


@pytest.fixture
def stalled_certificate(vtpm, monkeypatch, tmp_path):
    """A certificate path whose read never completes (a FIFO no one writes), and an ``openssl``
    first on ``PATH`` that records its pid and ``exec``s the real one (the pid stays openssl's).

    Safety for a collector that reads the certificate synchronously: that blocks the event loop,
    so no asyncio bound ends it; a watchdog thread kills this test's openssl children (only
    children of this process that the shim recorded) once they have run ``CERT_SAFETY_SECONDS``.
    """
    real = shutil.which("openssl")
    assert real, "openssl is required (the binding runs the real one)"
    bindir = tmp_path / "bin"
    bindir.mkdir()
    pids = tmp_path / "openssl-pids"
    shim = bindir / "openssl"
    shim.write_text(f'#!/bin/sh\necho "$$" >> "{pids}"\nexec "{real}" "$@"\n')
    shim.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ.get('PATH', '')}")
    fifo = tmp_path / "stalled-server.crt"
    os.mkfifo(fifo)

    def recorded() -> list[int]:
        return [int(pid) for pid in pids.read_text().split()] if pids.exists() else []

    def kill_children(older_than: float, first_seen: dict) -> None:
        now = time.monotonic()
        for pid in recorded():
            if now - first_seen.setdefault(pid, now) >= older_than:
                if _child_of_this_process(pid):
                    with contextlib.suppress(ProcessLookupError):
                        os.kill(pid, signal.SIGKILL)

    stop = threading.Event()
    first_seen: dict = {}

    def watchdog():
        while not stop.wait(0.05):
            kill_children(CERT_SAFETY_SECONDS, first_seen)

    thread = threading.Thread(target=watchdog, daemon=True)
    thread.start()
    yield SimpleNamespace(path=str(fifo), pids=recorded)
    stop.set()
    thread.join(2)
    kill_children(0, {})


@pytest.mark.asyncio
async def test_a_stalled_certificate_read_is_killed_reaped_and_counted_as_a_failed_attempt(
    stalled_certificate, vtpm, monkeypatch, tmp_path
):
    """The binding runs inside the attempt's bound without blocking the event
    loop; at the bound the waiting openssl child is killed and reaped, and the quoter never runs on
    a nonce without its certificate binding."""
    vtpm.install(failures=0)
    monkeypatch.setattr(registration, "_VTPM_QUOTE_ATTEMPT_SECONDS", 0.3)
    ticks = _first_tick()
    started = time.monotonic()
    with pytest.raises(
        RuntimeError, match=r"GCE vTPM quote unavailable.*within 0\.3 s"
    ):
        await asyncio.wait_for(
            registration._maybe_vtpm_quote("sev-snp", NONCE, stalled_certificate.path),
            SAFETY_SECONDS,
        )
    assert time.monotonic() - started < 2.5
    assert ticks and ticks[0] < TICK_BOUND_SECONDS
    pids = (
        stalled_certificate.pids()
    )  # one "openssl x509" per attempt, none reached "pkey"
    assert len(pids) == registration._VTPM_QUOTE_ATTEMPTS == 3
    assert all(_gone(pid) for pid in pids)
    assert _calls(tmp_path) == []
    assert vtpm.sleeps == [2.0, 2.0]
    failed = [line for line in vtpm.warnings if "GCE vTPM quote failed" in line]
    assert len(failed) == 3 and all("killed" in line for line in failed)


@pytest.mark.asyncio
async def test_the_total_bound_ends_a_stalled_certificate_read(
    stalled_certificate, vtpm, monkeypatch, tmp_path
):
    """A total far below the certificate's delay ends the first
    attempt's binding on time, its openssl child is killed and reaped, and nothing else runs.
    """
    vtpm.install(failures=0)
    monkeypatch.setattr(registration, "_VTPM_QUOTE_TOTAL_SECONDS", 0.1)
    ticks = _first_tick()
    started = time.monotonic()
    with pytest.raises(
        RuntimeError,
        match=r"no quote within 0\.1 s \(last failure: attempt 1 did not finish\)",
    ):
        await asyncio.wait_for(
            registration._maybe_vtpm_quote("sev-snp", NONCE, stalled_certificate.path),
            SAFETY_SECONDS,
        )
    assert time.monotonic() - started < 1
    assert ticks and ticks[0] < TICK_BOUND_SECONDS
    (pid,) = stalled_certificate.pids()
    assert _gone(pid)
    assert _calls(tmp_path) == [] and vtpm.sleeps == []


@pytest.mark.asyncio
async def test_a_slow_certificate_read_leaves_the_event_loop_running_and_binds_the_real_key(
    vtpm, tmp_path
):
    """A certificate that arrives after 0.4 s, inside the bounds: the event loop keeps running
    meanwhile, and the quote is bound to the real key (openssl's hash equals the SPKI hash computed
    independently)."""
    vtpm.install(failures=0)
    fifo = tmp_path / "slow-server.crt"
    os.mkfifo(fifo)
    pem = Path(vtpm.cert).read_bytes()
    errors = []

    def deliver():
        try:
            time.sleep(0.4)
            with open(fifo, "wb") as out:
                out.write(pem)
        except Exception as exc:  # noqa: BLE001 - reported by the assertion below
            errors.append(exc)

    thread = threading.Thread(target=deliver, daemon=True)
    thread.start()
    ticks = _first_tick()
    try:
        quote = await asyncio.wait_for(
            registration._maybe_vtpm_quote("sev-snp", NONCE, str(fifo)), SAFETY_SECONDS
        )
    finally:
        thread.join(5)
    assert not thread.is_alive() and errors == []
    assert quote == QUOTE
    assert ticks and ticks[0] < TICK_BOUND_SECONDS
    assert _calls(tmp_path) == [
        f"--nonce {vtpm_qualifying_data(NONCE, vtpm.spki_sha256)}"
    ]


@pytest.mark.asyncio
async def test_a_cancelled_certificate_read_kills_and_reaps_its_openssl_child(
    stalled_certificate, vtpm, tmp_path
):
    vtpm.install(failures=0)
    task = asyncio.create_task(
        registration._maybe_vtpm_quote("sev-snp", NONCE, stalled_certificate.path)
    )
    for _ in range(500):
        await REAL_SLEEP(0.01)
        if stalled_certificate.pids():
            break
    await REAL_SLEEP(0.1)  # the shim has exec'd openssl, which waits on the certificate
    (pid,) = stalled_certificate.pids()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, SAFETY_SECONDS)
    assert _gone(pid)
    assert _calls(tmp_path) == []


@pytest.mark.asyncio
async def test_a_hung_quoter_is_killed_reaped_and_counted_as_a_failed_attempt(
    hung, monkeypatch, tmp_path
):
    monkeypatch.setattr(registration, "_VTPM_QUOTE_ATTEMPT_SECONDS", 0.3, raising=False)
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="GCE vTPM quote unavailable.*within 0.3 s"):
        await asyncio.wait_for(
            registration._maybe_vtpm_quote("sev-snp", NONCE, hung.cert),
            SAFETY_SECONDS,
        )
    assert time.monotonic() - started < 5
    pids = _pids(tmp_path)
    assert len(pids) == registration._VTPM_QUOTE_ATTEMPTS == 3
    assert all(_gone(pid) for pid in pids)
    assert hung.sleeps == [2.0, 2.0]
    failed = [line for line in hung.warnings if "GCE vTPM quote failed" in line]
    assert len(failed) == 3 and all("killed" in line for line in failed)


@pytest.mark.asyncio
async def test_the_whole_collection_ends_within_its_total_bound(
    hung, monkeypatch, tmp_path
):
    """Attempts of the default 10 s, a total of 0.5 s: the total ends the first attempt."""
    monkeypatch.setattr(registration, "_VTPM_QUOTE_TOTAL_SECONDS", 0.5, raising=False)
    started = time.monotonic()
    with pytest.raises(
        RuntimeError,
        match=r"no quote within 0.5 s \(last failure: attempt 1 did not finish\)",
    ):
        await asyncio.wait_for(
            registration._maybe_vtpm_quote("sev-snp", NONCE, hung.cert),
            SAFETY_SECONDS,
        )
    assert time.monotonic() - started < 3
    (pid,) = _pids(tmp_path)
    assert _gone(pid)


@pytest.mark.asyncio
async def test_the_total_bound_counts_the_waits_between_attempts(
    vtpm, monkeypatch, tmp_path
):
    """Real waits of 1 s and a total of 1.5 s: the second wait is cut short, no third attempt."""
    vtpm.install(failures=99)
    monkeypatch.setattr(registration.asyncio, "sleep", REAL_SLEEP)
    monkeypatch.setattr(registration, "_VTPM_QUOTE_RETRY_SECONDS", 1.0)
    monkeypatch.setattr(registration, "_VTPM_QUOTE_TOTAL_SECONDS", 1.5, raising=False)
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="no quote within 1.5 s.*exit 1"):
        await asyncio.wait_for(
            registration._maybe_vtpm_quote("sev-snp", NONCE, vtpm.cert),
            SAFETY_SECONDS,
        )
    assert time.monotonic() - started < 3
    assert len(_calls(tmp_path)) == 2


@pytest.mark.asyncio
async def test_a_cancelled_collection_kills_and_reaps_its_quoter(hung, tmp_path):
    task = asyncio.create_task(
        registration._maybe_vtpm_quote("sev-snp", NONCE, hung.cert)
    )
    for _ in range(500):
        await REAL_SLEEP(0.01)
        if _pids(tmp_path):
            break
    (pid,) = _pids(tmp_path)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, SAFETY_SECONDS)
    assert _gone(pid)


@pytest.mark.asyncio
@pytest.mark.parametrize("quoter", ["failing", "hung", "stalled-certificate"])
async def test_runtime_reattest_with_a_failing_quoter_sends_nothing_and_stays_undecided(
    vtpm, monkeypatch, tmp_path, request, quoter
):
    """A GCP SEV-SNP re-attestation whose quoter fails (or hangs), or whose certificate binding
    stalls: no POST without the vTPM quote (the validator answers that 403, a decided
    rejection), only a local error the re-attest loop retries.
    """
    cert_path = vtpm.cert
    if quoter == "hung":
        request.getfixturevalue("hung")
        monkeypatch.setattr(
            registration, "_VTPM_QUOTE_ATTEMPT_SECONDS", 0.2, raising=False
        )
    elif quoter == "stalled-certificate":
        cert_path = request.getfixturevalue("stalled_certificate").path
        vtpm.install(failures=0)
        monkeypatch.setattr(registration, "_VTPM_QUOTE_ATTEMPT_SECONDS", 0.2)
    else:
        vtpm.install(failures=99)
    posts = []
    monkeypatch.setattr(registration, "detect_tee_type", lambda: "sev-snp")
    monkeypatch.setattr(registration, "_build_verify", lambda _config: True)
    gpu_cc_state_fakes.install(monkeypatch)

    async def quote(nonce, *, cert_path):
        return b"synthetic-report"

    monkeypatch.setattr(
        registration,
        "get_quote_provider",
        lambda _tee: SimpleNamespace(get_quote=quote, last_cert_chain=b"chain"),
    )

    async def http(request):
        if request.method == "GET":
            return httpx.Response(200, json={"nonce": NONCE})
        body = json.loads(request.read())
        posts.append(body)
        if "vtpm_quote" not in body:
            # The validator's answer: a measurement mismatch.
            return httpx.Response(
                403,
                json={
                    "detail": "SNP config requires a GCE vTPM quote for image identity, "
                    "but none was provided."
                },
            )
        return httpx.Response(200, json={"status": "verified"})

    client = httpx.AsyncClient
    transport = httpx.MockTransport(http)
    monkeypatch.setattr(
        registration.httpx,
        "AsyncClient",
        lambda **kwargs: client(
            **{key: value for key, value in kwargs.items() if key != "verify"},
            transport=transport,
        ),
    )
    started = time.monotonic()
    with pytest.raises(Exception) as raised:
        await asyncio.wait_for(
            registration.runtime_reattest_once(_config(cert_path), "td-1"),
            SAFETY_SECONDS,
        )
    elapsed = time.monotonic() - started
    assert posts == []
    assert isinstance(raised.value, RuntimeError)
    assert not service._reattest_failure_is_decided(raised.value)
    if quoter == "hung":
        assert len(_pids(tmp_path)) == 3 and all(_gone(p) for p in _pids(tmp_path))
    elif quoter == "stalled-certificate":
        openssl = request.getfixturevalue("stalled_certificate").pids()
        assert len(openssl) == 3 and all(_gone(p) for p in openssl)
        assert elapsed < 3  # three 0.2 s attempts, not three blocked reads
        assert _calls(tmp_path) == []
    else:
        assert len(_calls(tmp_path)) == 3


@pytest.mark.asyncio
async def test_a_hung_ak_certificate_read_is_killed_reaped_and_counted_as_a_failed_attempt(
    hung, monkeypatch, tmp_path
):
    """``--print-ak-cert`` runs under the quote's bounds; a quoter
    that has not exited within an attempt's bound is killed and reaped, and after the attempts the
    read raises before any request."""
    monkeypatch.setattr(registration, "_VTPM_QUOTE_ATTEMPT_SECONDS", 0.3)
    started = time.monotonic()
    with pytest.raises(
        RuntimeError, match=r"GCE AK certificate unavailable.*within 0\.3 s"
    ):
        await asyncio.wait_for(
            registration._maybe_ak_cert_sha256("sev-snp"), SAFETY_SECONDS
        )
    assert time.monotonic() - started < 5
    pids = _pids(tmp_path)
    assert len(pids) == registration._AK_CERT_ATTEMPTS == 3
    assert all(_gone(pid) for pid in pids)
    assert hung.sleeps == [2.0, 2.0]
    failed = [
        line for line in hung.warnings if "GCE AK certificate read failed" in line
    ]
    assert len(failed) == 3 and all("killed" in line for line in failed)


@pytest.mark.asyncio
async def test_the_ak_certificate_read_ends_within_its_total_bound(
    hung, monkeypatch, tmp_path
):
    monkeypatch.setattr(registration, "_VTPM_QUOTE_TOTAL_SECONDS", 0.5)
    started = time.monotonic()
    with pytest.raises(
        RuntimeError,
        match=r"no AK certificate within 0\.5 s \(last failure: attempt 1 did not finish\)",
    ):
        await asyncio.wait_for(
            registration._maybe_ak_cert_sha256("sev-snp"), SAFETY_SECONDS
        )
    assert time.monotonic() - started < 3
    (pid,) = _pids(tmp_path)
    assert _gone(pid)


@pytest.mark.asyncio
async def test_a_cancelled_ak_certificate_read_kills_and_reaps_its_quoter(
    hung, tmp_path
):
    task = asyncio.create_task(registration._maybe_ak_cert_sha256("sev-snp"))
    for _ in range(500):
        await REAL_SLEEP(0.01)
        if _pids(tmp_path):
            break
    (pid,) = _pids(tmp_path)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, SAFETY_SECONDS)
    assert _gone(pid)
