"""Adversarial storage-volume generation and cleanup state-machine tests."""

import hashlib
import secrets
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from chutes_guest_common import luks_policy

from chutes_guest_services.exceptions import TdxQuoteException
from chutes_storage_node import store, volume_setup

VOLUME_KEY = "volume-key"
LUKS_UUID = "6f3e8d2a-1b4c-4d5e-8f90-0a1b2c3d4e5f"


def test_validator_ssl_context_presents_attested_client_certificate(monkeypatch):
    loaded = []
    context = SimpleNamespace(
        load_cert_chain=lambda *, certfile, keyfile: loaded.append((certfile, keyfile))
    )
    monkeypatch.setattr(
        volume_setup.ssl,
        "create_default_context",
        lambda *, cafile: context if cafile == "/run/chutes/validator-ca.pem" else None,
    )
    config = SimpleNamespace(
        ca_path="/run/chutes/validator-ca.pem",
        cert_path="/run/chutes/client.crt",
        key_path="/run/chutes/client.key",
    )

    assert volume_setup._validator_ssl_context(config) is context
    assert loaded == [("/run/chutes/client.crt", "/run/chutes/client.key")]


def test_validator_tls_verification_has_no_off_switch(monkeypatch):
    """The storage node always verifies the validator: the pinned CA, else the system trust store.
    No setting turns verification off, and no code builds an unverified context."""
    from chutes_storage_node.config import StorageNodeConfig

    monkeypatch.setenv("CHUTES_SERVER_ID", "chute-stor")
    monkeypatch.setenv("CHUTES_API_VERIFY_TLS", "false")
    config = StorageNodeConfig(_env_file=None)
    assert "verify_tls" not in StorageNodeConfig.model_fields
    assert not hasattr(config, "verify_tls")
    defaults = []
    monkeypatch.setattr(
        volume_setup.ssl,
        "create_default_context",
        lambda *, cafile: defaults.append(cafile)
        or SimpleNamespace(load_cert_chain=lambda **_kwargs: None),
    )
    volume_setup._validator_ssl_context(
        SimpleNamespace(ca_path=None, cert_path="/c", key_path="/k")
    )
    assert defaults == [None]
    root = Path(__file__).resolve().parents[2] / "src" / "chutes-storage-node"
    for path in root.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "_create_unverified_context" not in text, path
        assert "verify=False" not in text, path
        assert "VERIFY_TLS" not in text, path


class VolumeState:
    def __init__(
        self,
        *,
        luks: bool,
        disk_key: str,
        disk_generation: int,
    ):
        self.luks = luks
        self.disk_key = disk_key
        self.disk_generation = disk_generation
        self.mapper_open = False
        self.mounted = False
        self.mount_fails = False
        self.filesystem_fails = False
        self.generation_write_fails = False
        self.confirm_error = None
        self.formatted_keys = []
        self.opened_keys = []
        self.opened_copies = []
        self.confirmations = []
        self.unmounts = 0
        self.closes = 0
        # Header-policy simulation: the header bytes the host serves are modelled by
        # ``header_serial``; ``inspect_error`` is raised by the next _inspect_header call,
        # ``inspect_error_after_format`` by the inspect that follows a luksFormat,
        # ``status_error`` by _assert_active, ``luks_after_probe`` flips isLuks after the
        # pre-attest observation (planted header), ``reprobe_changed`` fails the re-probe.
        self.header_serial = 0
        self.inspect_error = None
        self.inspect_error_after_format = None
        self.status_error = None
        self.luks_after_probe = None
        self.reprobe_changed = False
        self.attest_calls = []
        self.inspections = 0
        self.copies_closed = 0
        self.events = []
        # The nonces each /luks/attest carried, per-call confirm outcomes
        # (``confirm_script``: None = acknowledged, an exception = raised), the confirm bodies,
        # the nonce-file state seen inside the format/open/confirm stubs, the fake clock's
        # minting policy (``mint``: "absent" = the agent writes a fresh nonce on the first poll
        # after the run deleted the file; None = never; a list = the successive file contents
        # written by successive polls) and hooks run after a format.
        self.attest_nonces = []
        self.confirm_script = []
        self.confirm_bodies = []
        self.nonce_seen = []
        self.mint = "absent"
        self.after_format = []
        # Refusal posts (never recorded into ``events``).
        self.refusals = []
        self.refusal_error = None


def header_facts(state: VolumeState):
    digest = hashlib.sha256(
        f"header:{state.disk_key}:{state.header_serial}".encode()
    ).hexdigest()
    return luks_policy.HeaderFacts(
        luks_uuid=LUKS_UUID,
        header_bytes=16777216,
        sector_size=512,
        keyslot_ids=(0,),
        header_sha256=digest,
        integrity="hmac(sha256)",
    )


class FakeHeaderCopy:
    """The in-memory header copy as the harness sees it (no memfd, no cryptsetup)."""

    def __init__(self, state: VolumeState):
        self.state = state
        self.facts = header_facts(state)
        self.region = b"LUKS\xba\xbe" + self.facts.header_sha256.encode()
        self.memfd = -1
        self.path = "/proc/self/fd/-1"
        self.closed = False

    def close(self):
        if not self.closed:
            self.closed = True
            self.state.copies_closed += 1


def _lease(
    *,
    current: str | None,
    next_key: str,
    generation: int,
    confirmed: int,
    reused: bool,
    confirm_nonce: str = "confirm-generation",
):
    return volume_setup.LuksGenerationLease(
        current_key=current,
        next_key=next_key,
        confirm_nonce=confirm_nonce,
        generation=generation,
        confirmed_generation=confirmed,
        lease_reused=reused,
    )


def _refresh_of(lease, confirm_nonce="confirm-generation"):
    """The lease an in-run refresh reissues: same generation, next and current, reused."""
    return _lease(
        current=lease.current_key,
        next_key=lease.next_key,
        generation=lease.generation,
        confirmed=lease.confirmed_generation,
        reused=True,
        confirm_nonce=confirm_nonce,
    )


def _status_error(status, path="/luks/confirm"):
    request = httpx.Request("POST", "https://validator.test" + path)
    return httpx.HTTPStatusError(
        f"HTTP {status}",
        request=request,
        response=httpx.Response(status, request=request),
    )


class FakeClock:
    """``volume_setup.time``: a fake monotonic clock whose sleep may stand for the agent."""

    def __init__(self, state, nonce_file, mint_nonce):
        self.state = state
        self.nonce_file = nonce_file
        self.mint_nonce = mint_nonce
        self.now = 1000.0
        self.sleeps = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds
        policy = self.state.mint
        if policy == "absent" and not self.nonce_file.exists():
            self.mint_nonce()
        elif isinstance(policy, list) and policy:
            self.nonce_file.write_text(policy.pop(0))


def _install_state(monkeypatch, tmp_path, state: VolumeState, leases):
    device = tmp_path / "device"
    device.write_bytes(b"disk")
    nonce_file = tmp_path / "luks-quote-nonce"
    data_dir = tmp_path / "data"
    config = SimpleNamespace(
        data_dir=str(data_dir),
        models_dir=str(data_dir / "models"),
        luks_confirm_refresh_attempts=5,
    )
    lease_iter = iter(leases)

    monkeypatch.setattr(volume_setup, "DEVICE", str(device))
    monkeypatch.setattr(volume_setup, "NONCE_FILE", str(nonce_file))
    monkeypatch.setattr(volume_setup, "StorageNodeConfig", lambda: config)

    def attest(_config, nonce, observation, identity=None):
        state.attest_calls.append((observation, identity))
        state.attest_nonces.append(nonce)
        state.events.append("attest")
        if state.luks_after_probe is not None:
            state.luks = state.luks_after_probe
        outcome = next(lease_iter)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr(volume_setup, "_attest_for_key", attest)
    monkeypatch.setattr(volume_setup, "_mapper_exists", lambda: state.mapper_open)
    monkeypatch.setattr(volume_setup, "_is_mounted", lambda _path: state.mounted)
    monkeypatch.setattr(volume_setup, "_is_luks", lambda _device: state.luks)

    def device_observation(_device):
        state.events.append("observe")
        return {
            "is_luks": state.luks,
            "size_bytes": 2147483648,
            "head_zero": not state.luks,
        }

    def inspect_header(_device):
        state.inspections += 1
        state.events.append("inspect")
        if state.inspect_error is not None:
            error, state.inspect_error = state.inspect_error, None
            raise error
        if state.formatted_keys and state.events[-2:-1] == ["format"]:
            if state.inspect_error_after_format is not None:
                error = state.inspect_error_after_format
                state.inspect_error_after_format = None
                raise error
        return FakeHeaderCopy(state)

    def reprobe_header(_device, copy):
        state.events.append("reprobe")
        return (
            state.luks
            and not state.reprobe_changed
            and copy.facts == header_facts(state)
        )

    def luks_format(_device, key):
        state.events.append("format")
        state.nonce_seen.append(("format", nonce_file.exists()))
        state.formatted_keys.append(key)
        state.luks = True
        state.disk_key = key
        state.header_serial += 1
        for hook in state.after_format:
            hook()
        return True

    def luks_open(_device, key, copy):
        state.events.append("open")
        state.nonce_seen.append(("open", nonce_file.exists()))
        state.opened_keys.append(key)
        state.opened_copies.append(copy)
        if (
            state.mapper_open
            or key != state.disk_key
            or copy.facts != header_facts(state)
        ):
            return False
        state.mapper_open = True
        return True

    def assert_active(copy):
        state.events.append("status")
        if state.status_error is not None:
            raise state.status_error

    def make_filesystem():
        state.events.append("mkfs")
        return not state.filesystem_fails

    def mount(_path):
        state.events.append("mount")
        if state.mount_fails:
            return False
        Path(_path).mkdir(parents=True, exist_ok=True)
        state.mounted = True
        return True

    def unmount(_path):
        state.unmounts += 1
        state.mounted = False
        return True

    def close():
        state.closes += 1
        state.mapper_open = False
        return True

    def write_generation(_path, generation):
        if state.generation_write_fails:
            raise OSError("injected generation fsync failure")
        state.disk_generation = generation

    def confirm(
        _config,
        nonce,
        rotated,
        generation,
        identity=None,
        *,
        disk_generation=None,
        luks_integrity=None,
    ):
        state.events.append("confirm")
        state.nonce_seen.append(("confirm", nonce_file.exists()))
        state.confirmations.append((nonce, rotated, generation))
        state.confirmed_identities.append(identity)
        state.confirm_bodies.append(
            {
                "generation": generation,
                "rotated": rotated,
                "disk_generation": disk_generation,
                "luks_integrity": luks_integrity,
                "disk_now": state.disk_generation,
            }
        )
        if state.confirm_script:
            outcome = state.confirm_script.pop(0)
            if outcome is not None:
                raise outcome
            return
        if state.confirm_error is not None:
            raise state.confirm_error

    def report_refusal(_config, nonce, reason, generation, disk_generation=None):
        state.refusals.append(
            {
                "nonce": nonce,
                "reason": reason,
                "generation": generation,
                "disk_generation": disk_generation,
            }
        )
        if state.refusal_error is not None:
            raise state.refusal_error
        return True

    state.confirmed_identities = []
    monkeypatch.setattr(volume_setup, "_report_refusal", report_refusal)
    monkeypatch.setattr(volume_setup, "_device_observation", device_observation)
    monkeypatch.setattr(volume_setup, "_inspect_header", inspect_header)
    monkeypatch.setattr(volume_setup, "_reprobe_header", reprobe_header)
    monkeypatch.setattr(volume_setup, "_assert_active", assert_active)
    monkeypatch.setattr(volume_setup, "_luks_format", luks_format)
    monkeypatch.setattr(volume_setup, "_luks_open", luks_open)
    monkeypatch.setattr(volume_setup, "_make_filesystem", make_filesystem)
    monkeypatch.setattr(volume_setup, "_mount", mount)
    monkeypatch.setattr(volume_setup, "_unmount", unmount)
    monkeypatch.setattr(volume_setup, "_luks_close", close)
    monkeypatch.setattr(
        volume_setup,
        "_read_disk_generation",
        lambda _path: state.disk_generation,
    )
    monkeypatch.setattr(volume_setup, "_write_disk_generation", write_generation)
    monkeypatch.setattr(volume_setup, "_confirm", confirm)

    def mint_nonce():
        # A fresh validator quote nonce (secrets.token_hex(32)) as the agent writes it.
        nonce_file.write_text(secrets.token_hex(32))

    clock = FakeClock(state, nonce_file, mint_nonce)
    monkeypatch.setattr(volume_setup, "time", clock)
    state.clock = clock
    state.nonce_file = nonce_file
    state.config = config
    mint_nonce()
    return mint_nonce


def test_lost_first_format_confirm_reformats_with_same_key_and_generation(
    monkeypatch, tmp_path
):
    state = VolumeState(luks=False, disk_key="", disk_generation=0)
    first = _lease(
        current=None,
        next_key=VOLUME_KEY,
        generation=1,
        confirmed=0,
        reused=False,
    )
    retry = _lease(
        current=None,
        next_key=VOLUME_KEY,
        generation=1,
        confirmed=0,
        reused=True,
    )
    # Each formatting run re-attests the same lease once, right after its format.
    mint_nonce = _install_state(
        monkeypatch,
        tmp_path,
        state,
        [first, _refresh_of(first), retry, _refresh_of(retry)],
    )
    state.confirm_error = RuntimeError("dropped confirmation response")

    assert volume_setup.run() == 1
    assert state.luks is True
    assert state.disk_key == VOLUME_KEY
    assert state.disk_generation == 1
    assert state.mounted is False
    assert state.mapper_open is False

    state.confirm_error = None
    mint_nonce()
    assert volume_setup.run() == 0
    # The retry reformats with the reused pending key instead of opening the existing header.
    assert state.formatted_keys == [VOLUME_KEY, VOLUME_KEY]
    assert state.opened_keys == [VOLUME_KEY, VOLUME_KEY]
    assert state.confirmations[-1] == ("confirm-generation", True, 1)
    assert state.mounted is True
    assert state.mapper_open is True
    # One header read per attempt on the open path (the planted/pre-existing header of the
    # retry is inspected once before attest and once after its reformat); no second device read.
    assert state.inspections == 1 + 2
    assert not hasattr(volume_setup, "_luks_identity")


def test_first_format_filesystem_fault_cleans_up_and_retries_same_lease(
    monkeypatch, tmp_path
):
    state = VolumeState(luks=False, disk_key="", disk_generation=0)
    state.filesystem_fails = True
    first = _lease(
        current=None,
        next_key=VOLUME_KEY,
        generation=1,
        confirmed=0,
        reused=False,
    )
    retry = _lease(
        current=None,
        next_key=VOLUME_KEY,
        generation=1,
        confirmed=0,
        reused=True,
    )
    # Each formatting run re-attests the same lease once, right after its format.
    mint_nonce = _install_state(
        monkeypatch,
        tmp_path,
        state,
        [first, _refresh_of(first), retry, _refresh_of(retry)],
    )

    assert volume_setup.run() == 1
    assert state.luks is True
    assert state.mapper_open is False
    assert state.closes == 1
    assert state.confirmations == []

    state.filesystem_fails = False
    mint_nonce()
    assert volume_setup.run() == 0
    assert state.formatted_keys == [VOLUME_KEY, VOLUME_KEY]
    assert state.opened_keys == [VOLUME_KEY, VOLUME_KEY]
    assert state.confirmations == [("confirm-generation", True, 1)]


def test_mount_failure_closes_mapper_owned_by_attempt(monkeypatch, tmp_path):
    state = VolumeState(luks=True, disk_key=VOLUME_KEY, disk_generation=3)
    state.mount_fails = True
    _install_state(
        monkeypatch,
        tmp_path,
        state,
        [
            _lease(
                current=VOLUME_KEY,
                next_key="unused-pending",
                generation=4,
                confirmed=3,
                reused=False,
            )
        ],
    )

    assert volume_setup.run() == 1
    assert state.mapper_open is False
    assert state.closes == 1
    assert state.confirmations == []


def test_generation_write_failure_unmounts_and_closes(monkeypatch, tmp_path):
    state = VolumeState(luks=True, disk_key=VOLUME_KEY, disk_generation=3)
    state.generation_write_fails = True
    _install_state(
        monkeypatch,
        tmp_path,
        state,
        [
            _lease(
                current=VOLUME_KEY,
                next_key="unused-pending",
                generation=4,
                confirmed=3,
                reused=False,
            )
        ],
    )

    assert volume_setup.run() == 1
    assert state.unmounts == 1
    assert state.closes == 1
    assert state.mounted is False
    assert state.mapper_open is False
    assert state.confirmations == []


@pytest.mark.parametrize("disk_generation, opened", [(3, True), (2, False)])
def test_a_cut_off_image_upload_goes_before_the_volume_is_written(
    monkeypatch, tmp_path, disk_generation, opened
):
    """It can have filled the volume. A stored image and every object stay, and a volume that is
    refused is left as it is."""
    state = VolumeState(
        luks=True, disk_key=VOLUME_KEY, disk_generation=disk_generation
    )
    lease = _lease(
        current=VOLUME_KEY,
        next_key="unused-pending",
        generation=4,
        confirmed=3,
        reused=False,
    )
    _install_state(monkeypatch, tmp_path, state, [lease])
    data = tmp_path / "data"
    images = data / "models" / store.MODEL_IMAGES_DIRNAME
    cut_off = images / store.MODEL_IMAGE_STAGING / "upload" / "image.erofs"
    kept = [
        images / ("7" * 64) / "image.erofs",
        data / "objects" / "volume" / "object",
        data / "objects" / ".staging" / "volume" / "object.part",
    ]
    for path in (cut_off, *kept):
        path.parent.mkdir(parents=True)
        path.write_bytes(b"x")
    seen = []
    real = volume_setup._ensure_storage_incarnation
    monkeypatch.setattr(
        volume_setup,
        "_ensure_storage_incarnation",
        lambda directory: seen.append(cut_off.exists()) or real(directory),
    )

    assert volume_setup.run() == (0 if opened else 1)
    assert seen == ([False] if opened else [])
    assert cut_off.exists() is not opened
    assert all(path.exists() for path in kept)


def test_confirm_failure_is_fatal_and_prevents_serving(monkeypatch, tmp_path):
    state = VolumeState(luks=True, disk_key=VOLUME_KEY, disk_generation=3)
    state.confirm_error = RuntimeError("HTTP 503")
    _install_state(
        monkeypatch,
        tmp_path,
        state,
        [
            _lease(
                current=VOLUME_KEY,
                next_key="unused-pending",
                generation=4,
                confirmed=3,
                reused=False,
            )
        ],
    )

    assert volume_setup.run() == 1
    assert state.disk_generation == 4
    assert state.confirmations == [("confirm-generation", False, 4)]
    assert state.mounted is False
    assert state.mapper_open is False
    assert state.unmounts == 1
    assert state.closes == 1


@pytest.mark.parametrize(
    ("disk_generation", "reused"),
    [
        (4, False),  # stale snapshot
        (6, False),  # same issued generation without an unresolved-lease retry
        (7, True),  # future generation
    ],
)
def test_stale_future_and_same_generation_misuse_fail_closed(
    monkeypatch, tmp_path, disk_generation, reused
):
    state = VolumeState(
        luks=True,
        disk_key=VOLUME_KEY,
        disk_generation=disk_generation,
    )
    _install_state(
        monkeypatch,
        tmp_path,
        state,
        [
            _lease(
                current=VOLUME_KEY,
                next_key="unused-pending",
                generation=6,
                confirmed=5,
                reused=reused,
            )
        ],
    )

    assert volume_setup.run() == 1
    assert state.confirmations == []
    assert state.mounted is False
    assert state.mapper_open is False


def test_same_unresolved_generation_retry_can_confirm(monkeypatch, tmp_path):
    state = VolumeState(luks=True, disk_key=VOLUME_KEY, disk_generation=6)
    _install_state(
        monkeypatch,
        tmp_path,
        state,
        [
            _lease(
                current=VOLUME_KEY,
                next_key="same-pending",
                generation=6,
                confirmed=5,
                reused=True,
            )
        ],
    )

    assert volume_setup.run() == 0
    assert state.confirmations == [("confirm-generation", False, 6)]
    assert state.mounted is True
    assert state.mapper_open is True
    # Exactly one header read for an existing volume; the confirmed identity is that copy's.
    assert state.inspections == 1
    assert state.confirmed_identities == [luks_policy.identity(header_facts(state))]


def test_preexisting_mapper_is_not_closed_by_attempt(monkeypatch, tmp_path):
    state = VolumeState(luks=True, disk_key=VOLUME_KEY, disk_generation=3)
    state.mapper_open = True
    _install_state(
        monkeypatch,
        tmp_path,
        state,
        [
            _lease(
                current=VOLUME_KEY,
                next_key="unused-pending",
                generation=4,
                confirmed=3,
                reused=False,
            )
        ],
    )

    assert volume_setup.run() == 1
    assert state.mapper_open is True
    assert state.closes == 0
    assert state.unmounts == 0


def test_storage_service_requires_successful_volume_setup():
    unit = (
        Path(__file__).resolve().parents[2]
        / "ansible/guest/roles/storage-node/files/chutes-storage-node.service"
    ).read_text()
    assert "Requires=chutes-storage-data-setup.service" not in unit
    assert "Wants=chutes-storage-data-setup.service" in unit
    assert "After=network-online.target chutes-storage-data-setup.service" in unit
    assert "ExecStartPre=/bin/mountpoint -q /var/lib/chutefs" in unit
    assert "Restart=always" in unit


def test_only_the_storage_role_installs_the_storage_node_package():
    """The storage-node role stages ``src/chutes-storage-node`` at ``/opt/chutes-storage-node``
    and both storage units run it from the guest venv with that directory on PYTHONPATH; the
    guest-services package, which every image class copies whole, neither holds nor imports it."""
    import yaml

    root = Path(__file__).resolve().parents[2]
    files = root / "ansible/guest/roles/storage-node/files"
    for unit, module in (
        ("chutes-storage-data-setup.service", "volume_setup"),
        ("chutes-storage-node.service", "service"),
    ):
        text = (files / unit).read_text()
        assert 'Environment="PYTHONPATH=/opt/chutes-storage-node"\n' in text, unit
        assert (
            f"ExecStart=/opt/chutes-guest/venv/bin/python -m chutes_storage_node.{module}\n"
            in text
        ), unit
    tasks = yaml.safe_load(
        (root / "ansible/guest/roles/storage-node/tasks/main.yml").read_text()
    )
    (validate,) = [
        task
        for task in tasks
        if task["name"] == "Validate the storage-node package imports against the guest venv"
    ]
    assert validate["environment"] == {"PYTHONPATH": "/opt/chutes-storage-node"}
    assert "import chutes_storage_node.service," in validate["ansible.builtin.command"]["cmd"]
    services = root / "src/chutes-guest-services/chutes_guest_services"
    assert not (services / "storage_node").exists()
    assert not (services / "integrity.py").exists()
    for path in services.rglob("*.py"):
        assert "chutes_storage_node" not in path.read_text(encoding="utf-8"), path


def test_storage_incarnation_persists_across_mounts_and_changes_after_wipe(tmp_path):
    data_dir = tmp_path / "encrypted-volume"
    data_dir.mkdir()
    first = volume_setup._ensure_storage_incarnation(str(data_dir))
    assert volume_setup.load_storage_incarnation(str(data_dir)) == first
    assert volume_setup._ensure_storage_incarnation(str(data_dir)) == first

    for path in data_dir.iterdir():
        path.unlink()
    second = volume_setup._ensure_storage_incarnation(str(data_dir))
    assert second != first
    assert volume_setup.load_storage_incarnation(str(data_dir)) == second


def test_storage_incarnation_rejects_noncanonical_or_corrupt_identity(tmp_path):
    data_dir = tmp_path / "encrypted-volume"
    data_dir.mkdir()
    (data_dir / volume_setup.INCARNATION_FILE).write_text("not-a-uuid")
    with pytest.raises(RuntimeError):
        volume_setup.load_storage_incarnation(str(data_dir))


# --- the confirm body, in-run capability refresh and nonce custody ------


def _format_lease(**changes):
    values = dict(
        current=None,
        next_key=VOLUME_KEY,
        generation=1,
        confirmed=0,
        reused=False,
        confirm_nonce="confirm-1",
    )
    values.update(changes)
    return _lease(**values)


def _open_lease(**changes):
    values = dict(
        current=VOLUME_KEY,
        next_key="unused-pending",
        generation=4,
        confirmed=3,
        reused=False,
        confirm_nonce="confirm-1",
    )
    values.update(changes)
    return _lease(**values)


def test_confirm_carries_the_disk_generation_read_before_the_write_and_the_integrity_shape(
    monkeypatch, tmp_path
):
    state = VolumeState(luks=True, disk_key=VOLUME_KEY, disk_generation=3)
    _install_state(monkeypatch, tmp_path, state, [_open_lease()])

    assert volume_setup.run() == 0
    assert state.confirm_bodies == [
        {
            "generation": 4,
            "rotated": False,
            "disk_generation": 3,
            "luks_integrity": "hmac-sha256",
            "disk_now": 4,
        }
    ]
    assert state.confirmed_identities == [luks_policy.identity(header_facts(state))]


def test_first_format_refreshes_once_before_open(monkeypatch, tmp_path):
    state = VolumeState(luks=False, disk_key="", disk_generation=0)
    first = _format_lease()
    refreshed = _refresh_of(first, confirm_nonce="confirm-2")
    _install_state(monkeypatch, tmp_path, state, [first, refreshed])
    first_nonce = state.nonce_file.read_text()

    assert volume_setup.run() == 0
    assert state.formatted_keys == [VOLUME_KEY]
    assert state.events.count("mkfs") == 1
    # The second /luks/attest carries a nonce the agent wrote after the run deleted the first,
    # and the identity of the post-format copy.
    assert len(state.attest_nonces) == 2
    assert state.attest_nonces[0] == first_nonce
    assert state.attest_nonces[1] != first_nonce
    assert state.attest_calls[1][1] == luks_policy.identity(header_facts(state))
    events = state.events
    assert (
        events.index("format")
        < events.index("inspect")
        < len(events) - 1 - events[::-1].index("attest")
        < events.index("open")
    )
    # The confirm runs under the refreshed capability.
    assert state.confirmations == [("confirm-2", True, 1)]


@pytest.mark.parametrize("status", [403, 401])
@pytest.mark.parametrize("path", ["format", "existing"])
def test_confirm_superseded_or_expired_refreshes_without_reformat(
    monkeypatch, tmp_path, status, path
):
    if path == "format":
        state = VolumeState(luks=False, disk_key="", disk_generation=0)
        held = _format_lease()
        leases = [held, _refresh_of(held), _refresh_of(held, confirm_nonce="confirm-3")]
    else:
        state = VolumeState(luks=True, disk_key=VOLUME_KEY, disk_generation=3)
        held = _open_lease()
        leases = [held, _refresh_of(held, confirm_nonce="confirm-3")]
    _install_state(monkeypatch, tmp_path, state, leases)
    state.confirm_script = [_status_error(status), None]

    assert volume_setup.run() == 0
    assert len(state.attest_nonces) == len(leases)
    assert [nonce for nonce, _rotated, _generation in state.confirmations] == [
        "confirm-1" if path == "existing" else "confirm-generation",
        "confirm-3",
    ]
    assert state.unmounts == 0 and state.closes == 0
    assert len(state.formatted_keys) == (1 if path == "format" else 0)
    assert state.mounted is True and state.mapper_open is True


def test_refresh_never_sends_a_preexisting_or_consumed_nonce(monkeypatch, tmp_path):
    # (a) A periodic re-attestation wrote an (expired) nonce during the format: the refresh
    # deletes it and waits for one written after its own deletion.
    state = VolumeState(luks=False, disk_key="", disk_generation=0)
    first = _format_lease()
    _install_state(monkeypatch, tmp_path, state, [first, _refresh_of(first)])
    periodic = "c" * 64
    state.after_format.append(lambda: state.nonce_file.write_text(periodic))

    assert volume_setup.run() == 0
    assert periodic not in state.attest_nonces
    assert len(set(state.attest_nonces)) == 2

    # (b) The unlink fails and the consumed N1 stays in the file: it is never re-sent; only a
    # nonce written after the deletion attempt is used.
    state = VolumeState(luks=False, disk_key="", disk_generation=0)
    tmp_b = tmp_path / "b"
    tmp_b.mkdir()
    first = _format_lease()
    _install_state(monkeypatch, tmp_b, state, [first, _refresh_of(first)])
    n1 = state.nonce_file.read_text()
    n2 = "d" * 64
    state.mint = [n1, n2]

    def refuse_unlink(_path):
        raise OSError("read-only /run")

    monkeypatch.setattr(volume_setup.os, "unlink", refuse_unlink)
    assert volume_setup.run() == 0
    assert state.attest_nonces == [n1, n2]
    assert len(state.clock.sleeps) == 2  # N1 was polled and refused once


@pytest.mark.parametrize("variant", ["refresh_attest_403", "confirm_403", "no_nonce"])
def test_refresh_budget_is_bounded(monkeypatch, tmp_path, variant):
    state = VolumeState(luks=False, disk_key="", disk_generation=0)
    first = _format_lease()
    budget = 5
    if variant == "refresh_attest_403":
        leases = [first] + [_status_error(403, "/luks/attest") for _ in range(budget)]
    elif variant == "confirm_403":
        leases = [first] + [_refresh_of(first) for _ in range(budget)]
    else:
        leases = [first]
    _install_state(monkeypatch, tmp_path, state, leases)
    if variant == "confirm_403":
        state.confirm_script = [_status_error(403) for _ in range(budget + 1)]
    if variant == "no_nonce":
        state.mint = None

    assert volume_setup.run() == 1
    assert state.formatted_keys == [VOLUME_KEY]
    if variant == "no_nonce":
        # Each attempt waited the full 180 s for a nonce that never came.
        assert state.attest_nonces == state.attest_nonces[:1]
        assert sum(state.clock.sleeps) >= budget * volume_setup.NONCE_WAIT_SECONDS
    else:
        assert len(state.attest_nonces) == 1 + budget
    if variant == "confirm_403":
        # Exactly the budget of refreshes (the post-format one included), then the run ends
        # with its volume unmounted and closed.
        assert len(state.confirmations) == budget
        assert state.unmounts == 1 and state.closes == 1
    else:
        assert state.confirmations == []
    assert state.mounted is False and state.mapper_open is False
    # One refusal, confirm_failed, under the newest capability the run holds.
    assert [(r["reason"], r["nonce"]) for r in state.refusals] == [
        (
            "confirm_failed",
            "confirm-generation" if variant == "confirm_403" else "confirm-1",
        )
    ]


@pytest.mark.parametrize(
    "change",
    [
        {"generation": 2, "confirmed": 1},
        {"next_key": "other-pending"},
        {"current": "unexpected-current"},
        {"reused": False},
    ],
)
def test_changed_lease_on_refresh_is_refused(monkeypatch, tmp_path, change):
    # The post-format refresh, before any confirm.
    state = VolumeState(luks=False, disk_key="", disk_generation=0)
    first = _format_lease()
    changed = {
        "current": first.current_key,
        "next_key": first.next_key,
        "generation": first.generation,
        "confirmed": first.confirmed_generation,
        "reused": True,
    }
    changed.update(change)
    _install_state(monkeypatch, tmp_path, state, [first, _lease(**changed)])
    assert volume_setup.run() == 1
    assert state.confirmations == []
    assert "open" not in state.events and state.formatted_keys == [VOLUME_KEY]
    assert [r["reason"] for r in state.refusals] == ["lease_changed"]

    # A confirm-time refresh whose confirmed generation is still below the held generation.
    state = VolumeState(luks=True, disk_key=VOLUME_KEY, disk_generation=3)
    tmp_b = tmp_path / "confirm-time"
    tmp_b.mkdir()
    held = _open_lease()
    changed = {
        "current": held.current_key,
        "next_key": held.next_key,
        "generation": held.generation,
        "confirmed": held.confirmed_generation,
        "reused": True,
    }
    changed.update(
        {"generation": 5, "confirmed": 4, "current": "unexpected-current"}
        if "confirmed" in change
        else change
    )
    _install_state(monkeypatch, tmp_b, state, [held, _lease(**changed)])
    state.confirm_script = [_status_error(403)]
    assert volume_setup.run() == 1
    assert len(state.confirmations) == 1
    assert state.unmounts == 1 and state.closes == 1
    assert [r["reason"] for r in state.refusals] == ["lease_changed"]


def test_confirm_conflict_is_not_refreshed(monkeypatch, tmp_path):
    state = VolumeState(luks=True, disk_key=VOLUME_KEY, disk_generation=3)
    _install_state(monkeypatch, tmp_path, state, [_open_lease()])
    state.confirm_script = [_status_error(409)]

    assert volume_setup.run() == 1
    assert len(state.attest_nonces) == 1
    assert len(state.confirmations) == 1
    assert state.clock.sleeps == []
    assert [(r["reason"], r["nonce"]) for r in state.refusals] == [
        ("confirm_failed", "confirm-1")
    ]


def test_confirm_transport_error_retries_the_same_capability(monkeypatch, tmp_path):
    state = VolumeState(luks=True, disk_key=VOLUME_KEY, disk_generation=3)
    _install_state(monkeypatch, tmp_path, state, [_open_lease()])
    request = httpx.Request("POST", "https://validator.test/luks/confirm")
    state.confirm_script = [httpx.ReadTimeout("lost", request=request), None]

    assert volume_setup.run() == 0
    assert len(state.attest_nonces) == 1
    assert [nonce for nonce, _r, _g in state.confirmations] == [
        "confirm-1",
        "confirm-1",
    ]
    assert state.clock.sleeps == [volume_setup.CONFIRM_RETRY_DELAY_SECONDS]


@pytest.mark.parametrize("outcome", ["success", "failure", "exception"])
def test_consumed_nonce_file_is_held_until_the_run_exits(
    monkeypatch, tmp_path, outcome
):
    state = VolumeState(luks=False, disk_key="", disk_generation=0)
    first = _format_lease()
    _install_state(monkeypatch, tmp_path, state, [first, _refresh_of(first)])
    if outcome == "failure":
        state.confirm_script = [_status_error(409)]
    elif outcome == "exception":
        state.generation_write_fails = True

    assert volume_setup.run() == (0 if outcome == "success" else 1)
    seen = dict(state.nonce_seen)
    assert seen["format"] is True and seen["open"] is True
    if outcome != "exception":
        assert seen["confirm"] is True
    assert not state.nonce_file.exists()


def test_failed_attest_deletes_and_pre_attest_refusal_keeps_the_nonce(
    monkeypatch, tmp_path
):
    state = VolumeState(luks=True, disk_key=VOLUME_KEY, disk_generation=3)
    _install_state(monkeypatch, tmp_path, state, [_status_error(503, "/luks/attest")])
    assert volume_setup.run() == 1
    assert not state.nonce_file.exists()

    state = VolumeState(luks=True, disk_key="foreign", disk_generation=0)
    tmp_b = tmp_path / "policy"
    tmp_b.mkdir()
    _install_state(monkeypatch, tmp_b, state, [])
    state.inspect_error = luks_policy.LuksPolicyError("segment_integrity", "missing")
    assert volume_setup.run() == 1
    assert state.nonce_file.exists()


def test_confirm_refresh_attempts_setting(monkeypatch):
    from pydantic import ValidationError

    from chutes_storage_node.config import StorageNodeConfig

    monkeypatch.setenv("CHUTES_SERVER_ID", "chute-stor")
    monkeypatch.delenv("CHUTEFS_LUKS_CONFIRM_REFRESH_ATTEMPTS", raising=False)
    assert StorageNodeConfig(_env_file=None).luks_confirm_refresh_attempts == 5
    for value in ("0", "21"):
        monkeypatch.setenv("CHUTEFS_LUKS_CONFIRM_REFRESH_ATTEMPTS", value)
        with pytest.raises(ValidationError):
            StorageNodeConfig(_env_file=None)
    root = Path(__file__).resolve().parents[2] / "src" / "chutes-storage-node"
    for path in root.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "CHUTEFS_LUKS_CONFIRM_REFRESH_AFTER_SECONDS" not in text
        assert "luks_confirm_refresh_after_seconds" not in text


def test_refresh_reobserves_a_luks_device(monkeypatch, tmp_path):
    state = VolumeState(luks=False, disk_key="", disk_generation=0)
    first = _format_lease()
    _install_state(monkeypatch, tmp_path, state, [first, _refresh_of(first)])
    assert volume_setup.run() == 0
    assert state.attest_calls[0][0]["is_luks"] is False
    assert state.attest_calls[1][0] == {
        "is_luks": True,
        "size_bytes": 2147483648,
        "head_zero": False,
    }

    # A re-observation that no longer sees the header this run wrote: no second attest.
    state = VolumeState(luks=False, disk_key="", disk_generation=0)
    tmp_b = tmp_path / "removed"
    tmp_b.mkdir()
    _install_state(monkeypatch, tmp_b, state, [first, _refresh_of(first)])
    state.after_format.append(lambda: setattr(state, "luks", False))
    assert volume_setup.run() == 1
    assert len(state.attest_nonces) == 1
    assert "open" not in state.events
    assert [r["reason"] for r in state.refusals] == ["header_removed"]


def test_refresh_ignores_an_empty_or_partial_nonce_file(monkeypatch, tmp_path):
    state = VolumeState(luks=False, disk_key="", disk_generation=0)
    first = _format_lease()
    _install_state(monkeypatch, tmp_path, state, [first, _refresh_of(first)])
    fresh = "e" * 64
    state.mint = ["", "abc", fresh]
    # A budget of one: the two partial reads must not consume the only refresh attempt.
    state.config.luks_confirm_refresh_attempts = 1

    assert volume_setup.run() == 0
    assert state.attest_nonces[1] == fresh
    assert len(state.attest_nonces) == 2


@pytest.mark.parametrize("path", ["existing", "format"])
def test_refresh_after_a_committed_confirm_whose_responses_were_lost_is_ready(
    monkeypatch, tmp_path, path
):
    request = httpx.Request("POST", "https://validator.test/luks/confirm")
    if path == "existing":
        state = VolumeState(luks=True, disk_key=VOLUME_KEY, disk_generation=3)
        held = _open_lease()
        leases = [held]
    else:
        state = VolumeState(luks=False, disk_key="", disk_generation=0)
        held = _format_lease()
        leases = [held, _refresh_of(held)]
    # The validator committed the confirm; both responses were lost. The refresh answers the
    # next lease: floor = the held generation, current = the key this run opened.
    adopted = _lease(
        current=VOLUME_KEY,
        next_key="next-pending",
        generation=held.generation + 1,
        confirmed=held.generation,
        reused=False,
        confirm_nonce="confirm-adopt",
    )
    _install_state(monkeypatch, tmp_path, state, leases + [adopted])
    state.confirm_script = [
        httpx.ReadTimeout("lost", request=request),
        httpx.ReadTimeout("lost again", request=request),
        None,
    ]

    assert volume_setup.run() == 0
    assert state.refusals == []
    assert len(state.confirmations) == 3
    final = state.confirm_bodies[-1]
    assert state.confirmations[-1] == ("confirm-adopt", False, held.generation + 1)
    assert final["rotated"] is False
    assert final["disk_generation"] == held.generation
    assert final["luks_integrity"] == "hmac-sha256"
    # The marker was advanced to the adopted generation before that confirm.
    assert final["disk_now"] == held.generation + 1
    assert state.confirmed_identities[-1] == luks_policy.identity(header_facts(state))
    assert state.unmounts == 0 and state.closes == 0
    assert len(state.formatted_keys) == (1 if path == "format" else 0)

    # Variant: the adoption confirm is refused (409) => the run ends.
    state = VolumeState(luks=True, disk_key=VOLUME_KEY, disk_generation=3)
    tmp_b = tmp_path / "refused"
    tmp_b.mkdir()
    held = _open_lease()
    adopted = _lease(
        current=VOLUME_KEY,
        next_key="next-pending",
        generation=5,
        confirmed=4,
        reused=False,
        confirm_nonce="confirm-adopt",
    )
    _install_state(monkeypatch, tmp_b, state, [held, adopted])
    state.confirm_script = [
        httpx.ReadTimeout("lost", request=request),
        httpx.ReadTimeout("lost again", request=request),
        _status_error(409),
    ]
    assert volume_setup.run() == 1
    assert state.confirmations[-1] == ("confirm-adopt", False, 5)
    assert state.unmounts == 1 and state.closes == 1
    # Reported under the refreshed (adopted) capability.
    assert [(r["reason"], r["nonce"], r["generation"]) for r in state.refusals] == [
        ("confirm_failed", "confirm-adopt", 5)
    ]


@pytest.mark.parametrize(
    ("error", "confirms", "attests", "sleeps"),
    [
        (RuntimeError("Storage LUKS confirm response is malformed."), 1, 1, []),
        ("409", 1, 1, []),
        ("503", 2, 1, [10]),
        ("transport", 2, 1, [10]),
        ("401", 2, 2, "refresh"),
        ("403", 2, 2, "refresh"),
    ],
)
def test_confirm_errors_are_classified_by_type(
    monkeypatch, tmp_path, error, confirms, attests, sleeps
):
    request = httpx.Request("POST", "https://validator.test/luks/confirm")
    state = VolumeState(luks=True, disk_key=VOLUME_KEY, disk_generation=3)
    held = _open_lease()
    _install_state(
        monkeypatch, tmp_path, state, [held, _refresh_of(held, confirm_nonce="c2")]
    )
    if error == "transport":
        first = httpx.ConnectError("reset", request=request)
    elif isinstance(error, str):
        first = _status_error(int(error))
    else:
        first = error
    state.confirm_script = [first, None]

    expected = 0 if confirms == 2 else 1
    assert volume_setup.run() == expected
    assert len(state.confirmations) == confirms
    assert len(state.attest_nonces) == attests
    if sleeps != "refresh":
        assert state.clock.sleeps == sleeps
        if confirms == 2:
            assert {n for n, _r, _g in state.confirmations} == {"confirm-1"}
    else:
        assert state.confirmations[-1][0] == "c2"


@pytest.mark.parametrize(
    ("attest_error", "ok"),
    [
        (TdxQuoteException("quote provider unavailable"), True),
        ("transport", True),
        ("503", True),
        ("409", False),
        (RuntimeError("Storage LUKS response is missing the confirm nonce."), False),
    ],
)
def test_refresh_attest_errors_are_classified_by_type(
    monkeypatch, tmp_path, attest_error, ok
):
    state = VolumeState(luks=False, disk_key="", disk_generation=0)
    first = _format_lease()
    if attest_error == "transport":
        attest_error = httpx.ConnectError(
            "reset", request=httpx.Request("POST", "https://validator.test/luks/attest")
        )
    elif isinstance(attest_error, str):
        attest_error = _status_error(int(attest_error), "/luks/attest")
    _install_state(
        monkeypatch, tmp_path, state, [first, attest_error, _refresh_of(first)]
    )

    assert volume_setup.run() == (0 if ok else 1)
    if ok:
        # One counted failed attempt, then the next attempt under a new nonce succeeds.
        assert len(state.attest_nonces) == 3
        assert len(set(state.attest_nonces)) == 3
        assert state.confirmations == [("confirm-generation", True, 1)]
    else:
        assert len(state.attest_nonces) == 2
        assert state.confirmations == []
        assert "open" not in state.events


# --- classified refusals reported to the validator --------------------


def test_stale_generation_refusal_is_reported_to_the_validator(monkeypatch, tmp_path):
    state = VolumeState(luks=True, disk_key=VOLUME_KEY, disk_generation=2)
    _install_state(monkeypatch, tmp_path, state, [_open_lease()])

    assert volume_setup.run() == 1
    assert state.refusals == [
        {
            "nonce": "confirm-1",
            "reason": "generation_stale",
            "generation": 4,
            "disk_generation": 2,
        }
    ]
    assert state.confirmations == []
    assert state.mounted is False and state.mapper_open is False
    # The refusal post is not an event of the setup sequence.
    assert "refusal" not in state.events


@pytest.mark.parametrize(
    ("disk", "reused", "reason"),
    [
        (4, False, "generation_fork"),
        (5, False, "generation_future"),
        (9, True, "generation_future"),
        (0, True, "generation_stale"),
    ],
)
def test_future_and_fork_are_classified_from_values(
    monkeypatch, tmp_path, disk, reused, reason
):
    lease = _open_lease(reused=reused)
    assert volume_setup.classify_disk_generation(disk, lease) == reason
    assert volume_setup.classify_disk_generation(3, lease) is None
    assert volume_setup.classify_disk_generation(4, _open_lease(reused=True)) is None
    state = VolumeState(luks=True, disk_key=VOLUME_KEY, disk_generation=disk)
    _install_state(monkeypatch, tmp_path, state, [lease])
    assert volume_setup.run() == 1
    assert [(r["reason"], r["disk_generation"]) for r in state.refusals] == [
        (reason, disk)
    ]


@pytest.mark.parametrize(
    ("setup", "reason"),
    [
        ("unreadable", "generation_unreadable"),
        ("header_removed", "header_removed"),
        ("header_changed", "header_changed_after_attest"),
        ("active_table", "active_table"),
        ("open", "open_failed"),
        ("mount", "mount_failed"),
        ("filesystem", "filesystem_failed"),
        ("format", "format_failed"),
        ("preexisting_mapper", "other"),
    ],
)
def test_every_post_lease_failure_posts_exactly_one_classified_refusal(
    monkeypatch, tmp_path, setup, reason
):
    formatting = setup in ("filesystem", "format")
    state = VolumeState(
        luks=not formatting,
        disk_key="" if formatting else VOLUME_KEY,
        disk_generation=0 if formatting else 3,
    )
    held = _format_lease() if formatting else _open_lease()
    leases = [held, _refresh_of(held)] if formatting else [held]
    _install_state(monkeypatch, tmp_path, state, leases)
    if setup == "unreadable":
        monkeypatch.setattr(
            volume_setup,
            "_read_disk_generation",
            lambda _path: (_ for _ in ()).throw(RuntimeError("marker unreadable")),
        )
    elif setup == "header_removed":
        state.luks_after_probe = False
        monkeypatch.setattr(volume_setup, "_inspect_header", lambda _d: None)
        state.luks = False
    elif setup == "header_changed":
        state.reprobe_changed = True
    elif setup == "active_table":
        state.status_error = luks_policy.LuksPolicyError("active_table", "device")
    elif setup == "open":
        state.disk_key = "another-key"
    elif setup == "mount":
        state.mount_fails = True
    elif setup == "filesystem":
        state.filesystem_fails = True
    elif setup == "format":
        monkeypatch.setattr(volume_setup, "_luks_format", lambda _d, _k: False)
    elif setup == "preexisting_mapper":
        state.mapper_open = True

    assert volume_setup.run() == 1
    assert len(state.refusals) == 1
    refusal = state.refusals[0]
    assert refusal["reason"] == reason
    assert refusal["generation"] == held.generation
    # The newest capability: the post-format refresh's once it ran, else the attest's.
    newest = "confirm-generation" if setup == "filesystem" else "confirm-1"
    assert refusal["nonce"] == newest


def test_refusal_report_failure_never_masks_the_exit_code(monkeypatch, tmp_path):
    state = VolumeState(luks=True, disk_key=VOLUME_KEY, disk_generation=2)
    _install_state(monkeypatch, tmp_path, state, [_open_lease()])
    state.refusal_error = RuntimeError("the stub itself raised")
    # Even a raising reporter (the real one never raises) cannot turn the failure into 0 or
    # skip the cleanup.
    with pytest.raises(RuntimeError, match="stub itself"):
        volume_setup.run()
    assert state.mounted is False and state.mapper_open is False
    assert not state.nonce_file.exists()


def test_no_lease_no_report(monkeypatch, tmp_path):
    # A failed attest (no lease, no confirm capability) and a pre-attest policy refusal never
    # post a refusal.
    state = VolumeState(luks=True, disk_key=VOLUME_KEY, disk_generation=3)
    _install_state(monkeypatch, tmp_path, state, [_status_error(409, "/luks/attest")])
    assert volume_setup.run() == 1
    assert state.refusals == []
    state = VolumeState(luks=True, disk_key="foreign", disk_generation=0)
    tmp_b = tmp_path / "policy"
    tmp_b.mkdir()
    _install_state(monkeypatch, tmp_b, state, [])
    state.inspect_error = luks_policy.LuksPolicyError("segment_integrity", "missing")
    assert volume_setup.run() == 1
    assert state.refusals == []


def test_refusal_uses_the_newest_capability_and_never_refreshes(monkeypatch, tmp_path):
    # A failure after the post-format refresh is reported under the refreshed capability, and
    # a 403 on the post adds no /luks/attest.
    state = VolumeState(luks=False, disk_key="", disk_generation=0)
    state.filesystem_fails = True
    first = _format_lease()
    _install_state(
        monkeypatch,
        tmp_path,
        state,
        [first, _refresh_of(first, confirm_nonce="confirm-2")],
    )
    state.refusal_error = None
    assert volume_setup.run() == 1
    assert [(r["reason"], r["nonce"]) for r in state.refusals] == [
        ("filesystem_failed", "confirm-2")
    ]
    assert (
        len(state.attest_nonces) == 2
    )  # the initial attest and the post-format refresh only


def _refusal_client(monkeypatch, response_status=200, raise_error=None):
    requests = []

    class _Response:
        status_code = response_status

        def raise_for_status(self):
            if response_status >= 400:
                request = httpx.Request("POST", "https://validator.test/luks/refusal")
                raise httpx.HTTPStatusError(
                    "refused",
                    request=request,
                    response=httpx.Response(response_status, request=request),
                )

    class _Client:
        def __init__(self, **kwargs):
            requests.append(("client", kwargs))

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def post(self, path, json, headers):
            if raise_error is not None:
                raise raise_error
            requests.append(("post", path, json, headers))
            return _Response()

    monkeypatch.setattr(volume_setup.httpx, "Client", _Client)
    monkeypatch.setattr(volume_setup, "_validator_ssl_context", lambda _config: "ssl")
    return requests


def test_real_refusal_post_carries_fixed_codes_and_numbers_only(monkeypatch):
    config = SimpleNamespace(
        server_id="chute-stor1",
        send_client_cert_header=False,
        api_base=lambda: "https://validator.test",
    )
    requests = _refusal_client(monkeypatch)
    assert (
        volume_setup._report_refusal(config, "confirm-9", "generation_stale", 6, 4)
        is True
    )
    client, post = requests
    assert client[1]["timeout"] == volume_setup.REFUSAL_POST_TIMEOUT_SECONDS == 10
    assert post[1] == "/servers/chute-stor1/luks/refusal"
    assert post[2] == {
        "volumes": {
            "chutefs-data": {
                "reason": "generation_stale",
                "generation": 6,
                "disk_generation": 4,
            }
        }
    }
    assert post[3] == {"X-Confirm-Nonce": "confirm-9"}
    # An unknown code is never sent as text, and a missing disk generation is omitted.
    requests.clear()
    volume_setup._report_refusal(config, "confirm-9", "free text /mnt key", 6)
    assert requests[1][2] == {
        "volumes": {"chutefs-data": {"reason": "other", "generation": 6}}
    }


@pytest.mark.parametrize(
    ("status", "error"),
    [(403, None), (401, None), (503, None), (200, httpx.ConnectError("reset"))],
)
def test_real_refusal_post_never_raises(monkeypatch, status, error):
    config = SimpleNamespace(
        server_id="chute-stor1",
        send_client_cert_header=False,
        api_base=lambda: "https://validator.test",
    )
    _refusal_client(monkeypatch, response_status=status, raise_error=error)
    assert (
        volume_setup._report_refusal(config, "confirm-9", "confirm_failed", 2) is False
    )
