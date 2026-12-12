import asyncio
import heapq
import json
import os
import stat
import sys
from pathlib import Path
from types import SimpleNamespace

import gpu_cc_state_fakes
import pytest
from chutes_agent import gpu_cc_state, gpu_registrar, gpu_registration_v2
from chutes_agent import registration as registration_client
from chutes_agent.gpu_registrar import (
    GpuRegistrarError,
    persist_registration,
    require_single_validator,
)
from chutes_agent.registration import (
    GPU_MINER_RUNTIME_PURPOSES_V1,
    GPU_MINER_RUNTIME_PURPOSES_V2,
    GPU_RUNTIME_SESSION_VERSION_HEADER,
)
from chutes_agent.service import agent_owns_registration

_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


class _ReadyStateNvml:
    """A fake ``pynvml`` for the GPUs-ready set (records every set) and the
    visible GPU inventory the local guard reads (``devices`` returns the
    ``(guest BDF, UUID)`` list, snapshotted at each ``nvmlInit``)."""

    NVML_CC_ACCEPTING_CLIENT_REQUESTS_FALSE = 0
    NVML_CC_ACCEPTING_CLIENT_REQUESTS_TRUE = 1

    def __init__(self):
        self.events = []
        self.fail = False
        self.state = 0
        self.devices = list
        self._visible = []

    def nvmlInit(self):
        self._visible = list(self.devices())

    def nvmlDeviceGetCount(self):
        return len(self._visible)

    def nvmlDeviceGetHandleByIndex(self, index):
        return index

    def nvmlDeviceGetUUID(self, handle):
        return self._visible[handle][1]

    def nvmlDeviceGetPciInfo(self, handle):
        return SimpleNamespace(busId=self._visible[handle][0])

    def nvmlShutdown(self):
        return None

    def nvmlSystemSetConfComputeGpusReadyState(self, state):
        self.events.append(("nvmlSystemSetConfComputeGpusReadyState", state))
        if self.fail:
            raise RuntimeError("NVML_ERROR_NO_PERMISSION")
        self.state = state

    def nvmlSystemGetConfComputeGpusReadyState(self):
        return self.state


@pytest.fixture(autouse=True)
def ready_nvml(monkeypatch):
    """Every registrar run sets the GPUs ready state through this fake, never the host's NVML."""

    fake = _ReadyStateNvml()
    monkeypatch.setitem(sys.modules, "pynvml", fake)
    return fake


def _registrar_config(tmp_path):
    cert = tmp_path / "server.crt"
    key = tmp_path / "server.key"
    cert.write_text("certificate")
    key.write_text("private-key")
    return SimpleNamespace(
        gpu_registration_state_path=str(tmp_path / "registration.json"),
        gpu_runtime_session_env_path=str(tmp_path / "credentials/runtime-session.env"),
        gpu_runtime_session_json_path=str(
            tmp_path / "credentials/runtime-session.json"
        ),
        validator_ss58="5Validator",
        validator_registry="registry.validator.example",
        api_url="https://validator.example",
        socket_url="wss://validator.example/socket",
        socket_url_metadata_key="unused",
        cert_path=str(cert),
        key_path=str(key),
        gpu_registry_tls_dir=str(tmp_path / "registry-tls"),
    )


def _completed_miner_registration():
    return {
        "schema": "chutes.gpu-registration-response.v2",
        "version": 2,
        "attempt_id": "attempt-1",
        "state": "completed",
        "status_url": "/servers/gpu/registration/attempts/attempt-1",
        "server_id": "gpu-server",
        "owner_hotkey": "5Owner",
        "reservation_id": "reservation",
        "claims_sha256": "c" * 64,
        "allocation_group_id": "group",
        "allocation_group_generation": 1,
        "process_incarnation": "gpu-process",
        "gpu_uuids": ["GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"],
        "gpu_identifiers": ["h100_sxm"],
        "management_mode": "miner",
        "measurement_version": "1.11.0",
        "measurement_name": "gpu-measurement",
        "measurement_config_fingerprint": "a" * 64,
        "trust_set_fingerprint": "b" * 64,
        "registration_id": "registration",
        "attestation_id": "attestation",
        "verified_at": "2026-07-24T00:00:00Z",
        "runtime_session": "scoped-token",
        "runtime_session_expires_at": "2026-07-24T00:15:00Z",
        "status": "registered",
        "registration_replay_until": "2026-07-24T00:15:00Z",
    }


def _workload_flow_fixture():
    return json.loads(
        (_FIXTURES / "gpu_workload_registration_v3_flow.json").read_text(
            encoding="ascii"
        )
    )


def _completed_workload_registration():
    return _workload_flow_fixture()["completed_response"]


def _workload_registrar_config(tmp_path):
    bundle = _workload_flow_fixture()
    commitment = bundle["request"]["quote_commitment"]
    completed = bundle["completed_response"]
    config = _registrar_config(tmp_path)
    config.gpu_reservation_claims = commitment["claims"]
    config.reservation_sha256 = commitment["reservation_sha256"]
    config.assigned_gpu_uuids = list(completed["gpu_uuids"])
    config.assigned_gpu_identifiers = list(completed["gpu_identifiers"])
    return config


def test_public_field_sets_mirror_the_committed_completed_response_shapes():
    from chutes_agent.gpu_registration_v2 import (
        _COMPLETED_RESPONSE_FIELDS,
        _COMPLETED_RESPONSE_FIELDS_V3,
    )

    credentials = {"runtime_session", "runtime_session_expires_at"}
    assert gpu_registrar._PUBLIC_REGISTRATION_FIELDS == (
        set(_COMPLETED_RESPONSE_FIELDS) - credentials
    )
    assert gpu_registrar._PUBLIC_WORKLOAD_REGISTRATION_FIELDS == (
        set(_COMPLETED_RESPONSE_FIELDS_V3) - credentials
    )
    # The lineage fields are mutually exclusive, so a mixed document can
    # never match either exact public shape.
    group_lineage = {
        "reservation_id",
        "allocation_group_id",
        "allocation_group_generation",
    }
    lease_lineage = {"lease_id", "lease_generation", "isolation_unit_ids"}
    assert group_lineage <= gpu_registrar._PUBLIC_REGISTRATION_FIELDS
    assert not group_lineage & gpu_registrar._PUBLIC_WORKLOAD_REGISTRATION_FIELDS
    assert lease_lineage <= gpu_registrar._PUBLIC_WORKLOAD_REGISTRATION_FIELDS
    assert not lease_lineage & gpu_registrar._PUBLIC_REGISTRATION_FIELDS


def test_workload_registrar_persists_v3_document_and_reloads_lease_lineage(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(gpu_registrar, "GPU_CREDENTIAL_GID", os.getgid())
    config = _workload_registrar_config(tmp_path)
    registration = _completed_workload_registration()

    # The per-workload completed document persists although its shape has no
    # allocation-group field (no KeyError).
    persist_registration(config, registration)

    public_registration = json.loads((tmp_path / "registration.json").read_text())
    assert public_registration == {
        key: value
        for key, value in registration.items()
        if key not in {"runtime_session", "runtime_session_expires_at"}
    }
    assert set(public_registration) == (
        gpu_registrar._PUBLIC_WORKLOAD_REGISTRATION_FIELDS
    )
    assert "workload-runtime-token" not in (tmp_path / "registration.json").read_text()
    assert (tmp_path / "registration.json").stat().st_mode & 0o777 == 0o644
    # A platform-mode per-workload guest receives none of the miner-mode credential files (the
    # session env file and the registry TLS copy).
    assert not (tmp_path / "credentials/runtime-session.env").exists()
    assert not (tmp_path / "registry-tls").exists()
    session_json = tmp_path / "credentials/runtime-session.json"
    document = json.loads(session_json.read_text())
    assert document["allowed_purposes"] == ["registry"]
    assert document["server_id"] == registration["server_id"]
    assert document["runtime_session"] == "workload-runtime-token"
    assert session_json.stat().st_mode & 0o777 == 0o640
    assert session_json.parent.stat().st_mode & 0o777 == 0o750

    reloaded = gpu_registrar.load_persisted_registration(
        config,
        registration["server_id"],
    )
    assert reloaded is not None
    assert reloaded["lease_id"] == registration["lease_id"]
    assert reloaded["lease_generation"] == registration["lease_generation"]
    assert reloaded["isolation_unit_ids"] == registration["isolation_unit_ids"]
    assert reloaded["runtime_session"] == registration["runtime_session"]
    assert reloaded == registration


def test_workload_reload_validates_the_exact_lease_lineage(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_registrar, "GPU_CREDENTIAL_GID", os.getgid())
    config = _workload_registrar_config(tmp_path)
    registration = _completed_workload_registration()
    persist_registration(config, registration)
    config.gpu_reservation_claims = {
        **config.gpu_reservation_claims,
        "lease_generation": registration["lease_generation"] + 1,
    }

    with pytest.raises(GpuRegistrarError, match="exact launch lineage"):
        gpu_registrar.load_persisted_registration(config, registration["server_id"])


@pytest.mark.parametrize(
    ("removed", "added"),
    [
        # A group-lineage field smuggled beside the lease lineage.
        (None, ("allocation_group_id", "group")),
        # Lease identity swapped for the V1 reservation identity.
        ("lease_id", ("reservation_id", "reservation")),
        # A lease-lineage field missing entirely.
        ("lease_generation", None),
    ],
)
def test_workload_reload_rejects_mixed_or_mismatched_document_shapes(
    tmp_path,
    monkeypatch,
    removed,
    added,
):
    monkeypatch.setattr(gpu_registrar, "GPU_CREDENTIAL_GID", os.getgid())
    config = _workload_registrar_config(tmp_path)
    registration = _completed_workload_registration()
    persist_registration(config, registration)
    document = json.loads((tmp_path / "registration.json").read_text())
    if removed is not None:
        del document[removed]
    if added is not None:
        document[added[0]] = added[1]
    (tmp_path / "registration.json").write_text(
        json.dumps(document, sort_keys=True),
        encoding="ascii",
    )

    with pytest.raises(
        GpuRegistrarError,
        match="persisted public registration and private runtime session differ",
    ):
        gpu_registrar.load_persisted_registration(config, registration["server_id"])


@pytest.mark.parametrize(
    "mutate",
    [
        # A V3-schema document smuggling an allocation-group field.
        lambda registration: {**registration, "allocation_group_id": "group"},
        # A V1-lineage document claiming the V3 schema.
        lambda registration: {
            **_completed_miner_registration(),
            "schema": registration["schema"],
            "version": registration["version"],
        },
        # A schema matching neither committed response contract.
        lambda registration: {
            **registration,
            "schema": "chutes.gpu-registration-response.v4",
        },
    ],
)
def test_workload_persist_rejects_mixed_or_unknown_shapes_fail_closed(
    tmp_path,
    monkeypatch,
    mutate,
):
    monkeypatch.setattr(gpu_registrar, "GPU_CREDENTIAL_GID", os.getgid())
    config = _workload_registrar_config(tmp_path)
    registration = mutate(_completed_workload_registration())

    with pytest.raises(GpuRegistrarError, match="non-canonical GPU registration"):
        persist_registration(config, registration)

    assert not (tmp_path / "registration.json").exists()
    assert not (tmp_path / "credentials/runtime-session.json").exists()


def test_miner_registrar_persists_scoped_session_without_wallet(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_registrar, "GPU_CREDENTIAL_GID", os.getgid())
    config = _registrar_config(tmp_path)
    registration = _completed_miner_registration()

    persist_registration(config, registration)

    public_registration = json.loads((tmp_path / "registration.json").read_text())
    assert public_registration == {
        key: value
        for key, value in registration.items()
        if key not in {"runtime_session", "runtime_session_expires_at"}
    }
    assert "scoped-token" not in (tmp_path / "registration.json").read_text()
    assert (tmp_path / "registration.json").stat().st_mode & 0o777 == 0o644
    assert (tmp_path / "registry-tls/server.key").read_text() == "private-key"
    registry_tls = tmp_path / "registry-tls"
    registry_key = registry_tls / "server.key"
    registry_cert = registry_tls / "server.crt"
    assert registry_tls.stat().st_mode & 0o777 == 0o750
    assert registry_tls.stat().st_gid == os.getgid()
    assert registry_key.stat().st_mode & 0o777 == 0o440
    assert registry_cert.stat().st_mode & 0o777 == 0o440
    assert registry_key.stat().st_gid == os.getgid()
    assert registry_cert.stat().st_gid == os.getgid()
    session_env = tmp_path / "credentials/runtime-session.env"
    session_json = tmp_path / "credentials/runtime-session.json"
    session = session_env.read_text()
    assert "MINER_OWNER_SS58=5Owner" in session
    assert "CHUTES_ATTESTED_SESSION=scoped-token" in session
    assert "SEED" not in session
    document = json.loads(session_json.read_text())
    assert document["version"] == 1
    assert document["allowed_purposes"] == GPU_MINER_RUNTIME_PURPOSES_V1
    assert "gpu-decommission" not in document["allowed_purposes"]
    assert document["validator"] == {
        "hotkey": "5Validator",
        "registry": "registry.validator.example",
        "api": "https://validator.example",
        "socket": "wss://validator.example/socket",
    }
    assert "validators" not in document
    assert session_env.stat().st_mode & 0o777 == 0o640
    assert session_json.stat().st_mode & 0o777 == 0o640
    assert session_env.parent.stat().st_mode & 0o777 == 0o750
    # Supplemental GID 2000 can read; an unrelated UID/GID receives no other bits.
    assert session_env.stat().st_mode & stat.S_IRGRP
    assert not session_env.stat().st_mode & (stat.S_IROTH | stat.S_IWOTH)


def test_miner_registrar_persists_negotiated_version_two_session(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_registrar, "GPU_CREDENTIAL_GID", os.getgid())
    config = _registrar_config(tmp_path)
    registration = {
        **_completed_miner_registration(),
        "_runtime_session_version": 2,
    }

    persist_registration(config, registration)

    document = json.loads(
        Path(config.gpu_runtime_session_json_path).read_text(encoding="ascii")
    )
    public = json.loads(
        Path(config.gpu_registration_state_path).read_text(encoding="ascii")
    )
    assert document["version"] == 2
    assert document["allowed_purposes"] == GPU_MINER_RUNTIME_PURPOSES_V2
    assert "gpu-decommission" in document["allowed_purposes"]
    assert "_runtime_session_version" not in public


@pytest.mark.asyncio
async def test_a_persisted_v2_session_takes_a_v1_session_answer_and_reloads(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(gpu_registrar, "GPU_CREDENTIAL_GID", os.getgid())
    config = _registrar_config(tmp_path)
    registration = _completed_miner_registration()
    config.compute_type = "gpu"
    config.management_mode = "miner"
    config.send_client_cert_header = False
    config.gpu_reservation_claims = {
        "reservation_id": registration["reservation_id"],
        "owner_hotkey": registration["owner_hotkey"],
        "allocation_group_id": registration["allocation_group_id"],
        "allocation_group_generation": registration["allocation_group_generation"],
        "process_incarnation": registration["process_incarnation"],
        "management_mode": registration["management_mode"],
    }
    config.reservation_sha256 = registration["claims_sha256"]
    config.assigned_gpu_uuids = registration["gpu_uuids"]
    config.assigned_gpu_identifiers = registration["gpu_identifiers"]
    persist_registration(
        config,
        {
            **registration,
            "_runtime_session_version": 2,
        },
    )

    persisted_v2 = gpu_registrar.load_persisted_registration(config, "gpu-server")
    assert persisted_v2 is not None
    assert (
        json.loads(
            Path(config.gpu_runtime_session_json_path).read_text(encoding="ascii")
        )["version"]
        == 2
    )

    class V1SessionResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "server_id": "gpu-server",
                "owner_hotkey": "5Owner",
                "runtime_session": "v1-session",
                "runtime_session_expires_at": "2099-07-24T14:00:00Z",
                "allowed_purposes": GPU_MINER_RUNTIME_PURPOSES_V1,
            }

    class V1SessionClient:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def post(self, path, headers):
            assert path == "/servers/gpu/gpu-server/session"
            # An endpoint that does not know this request header ignores it.
            assert headers == {GPU_RUNTIME_SESSION_VERSION_HEADER: "2"}
            return V1SessionResponse()

    monkeypatch.setattr(registration_client.httpx, "AsyncClient", V1SessionClient)
    monkeypatch.setattr(registration_client, "_build_verify", lambda _config: True)
    v1_session = await registration_client.refresh_gpu_runtime_session(
        config,
        "gpu-server",
    )
    downgraded = gpu_registrar._apply_runtime_session(
        persisted_v2,
        v1_session,
    )
    assert downgraded["_runtime_session_version"] == 1

    persist_registration(config, downgraded)

    session_document = json.loads(
        Path(config.gpu_runtime_session_json_path).read_text(encoding="ascii")
    )
    assert session_document["version"] == 1
    assert session_document["allowed_purposes"] == GPU_MINER_RUNTIME_PURPOSES_V1
    assert "gpu-decommission" not in session_document["allowed_purposes"]
    reloaded_v1 = gpu_registrar.load_persisted_registration(config, "gpu-server")
    assert reloaded_v1 is not None
    assert reloaded_v1["runtime_session"] == "v1-session"
    assert reloaded_v1["runtime_session_expires_at"] == "2099-07-24T14:00:00Z"


def _permission_allows(file_stat, uid, gids, permission):
    if uid == file_stat.st_uid:
        selected = permission
    elif file_stat.st_gid in gids:
        selected = permission >> 3
    else:
        selected = permission >> 6
    return bool(stat.S_IMODE(file_stat.st_mode) & selected)


def test_registry_tls_permissions_allow_only_credential_group_workloads():
    directory = SimpleNamespace(st_uid=0, st_gid=2000, st_mode=stat.S_IFDIR | 0o750)
    credential = SimpleNamespace(st_uid=0, st_gid=2000, st_mode=stat.S_IFREG | 0o440)

    assert gpu_registrar.GPU_CREDENTIAL_GID == 2000
    assert _permission_allows(directory, 65532, {2000}, stat.S_IXUSR)
    assert _permission_allows(credential, 65532, {2000}, stat.S_IRUSR)
    assert not _permission_allows(directory, 65532, {3000}, stat.S_IXUSR)
    assert not _permission_allows(credential, 65532, {3000}, stat.S_IRUSR)


def test_public_registration_is_published_after_every_private_credential(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(gpu_registrar, "GPU_CREDENTIAL_GID", os.getgid())
    config = _registrar_config(tmp_path)
    registration = _completed_miner_registration()
    writes = []
    atomic_write = gpu_registrar._atomic_write

    def record_write(path, payload, mode, *, credential_group=False):
        writes.append((Path(path), mode, credential_group))
        return atomic_write(
            path,
            payload,
            mode,
            credential_group=credential_group,
        )

    monkeypatch.setattr(gpu_registrar, "_atomic_write", record_write)

    persist_registration(config, registration)

    public_path = Path(config.gpu_registration_state_path)
    assert writes[-1] == (public_path, 0o644, False)
    assert [item[0] for item in writes[:-1]] == [
        Path(config.gpu_runtime_session_json_path),
        Path(config.gpu_registry_tls_dir) / "server.crt",
        Path(config.gpu_registry_tls_dir) / "server.key",
        Path(config.gpu_runtime_session_env_path),
    ]
    assert all(item[2] for item in writes[:-1])


def test_private_credential_failure_never_publishes_registration_commit_marker(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(gpu_registrar, "GPU_CREDENTIAL_GID", os.getgid())
    config = _registrar_config(tmp_path)
    registration = _completed_miner_registration()
    public_path = Path(config.gpu_registration_state_path)
    env_path = Path(config.gpu_runtime_session_env_path)
    atomic_write = gpu_registrar._atomic_write

    def fail_environment(path, payload, mode, *, credential_group=False):
        if Path(path) == env_path:
            raise OSError("injected private credential crash")
        return atomic_write(
            path,
            payload,
            mode,
            credential_group=credential_group,
        )

    monkeypatch.setattr(gpu_registrar, "_atomic_write", fail_environment)

    with pytest.raises(OSError, match="injected private credential crash"):
        persist_registration(config, registration)

    assert not public_path.exists()
    assert Path(config.gpu_runtime_session_json_path).is_file()


@pytest.mark.asyncio
async def test_v2_replay_state_is_retained_until_registration_commit_is_durable(
    monkeypatch,
):
    config = SimpleNamespace(
        compute_type="gpu",
        management_mode="miner",
        api_url="https://validator.example",
        measured_validator_api_url="https://validator.example",
        measured_validator_socket_url="wss://validator.example",
    )
    cleared = []

    async def register(*_args):
        return _completed_miner_registration()

    monkeypatch.setattr(gpu_registrar, "AgentConfig", lambda: config)
    # run() assigns config.api_url/socket_url from the measured fields; the guard is stubbed
    # like require_single_validator (this SimpleNamespace carries no ss58/registry).
    monkeypatch.setattr(
        gpu_registrar, "require_measured_validator", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(
        gpu_registrar,
        "resolve_socket_url",
        lambda _config: "wss://validator.example/socket",
    )
    monkeypatch.setattr(gpu_registrar, "require_single_validator", lambda *_args: None)
    monkeypatch.setattr(gpu_registrar, "_require_pinned_validator", lambda *_args: None)
    monkeypatch.setattr(
        gpu_registrar, "resolve_server_id", lambda _config: "gpu-server"
    )
    monkeypatch.setattr(
        gpu_registrar,
        "load_persisted_registration",
        lambda *_args: None,
    )
    monkeypatch.setattr(gpu_registrar, "register_once", register)
    monkeypatch.setattr(
        gpu_registrar,
        "persist_registration",
        lambda *_args: (_ for _ in ()).throw(OSError("commit failed")),
    )
    monkeypatch.setattr(
        gpu_registration_v2,
        "clear_client_state",
        lambda _config: cleared.append(True),
    )

    with pytest.raises(OSError, match="commit failed"):
        await gpu_registrar.run()

    assert cleared == []


def test_private_session_write_targets_dedicated_credential_gid(tmp_path, monkeypatch):
    assert gpu_registrar.GPU_CREDENTIAL_GID == 2000
    test_gid = os.getgid()
    original_fchown = gpu_registrar.os.fchown
    observed = []

    def record_fchown(descriptor, owner, group):
        observed.append((owner, group))
        original_fchown(descriptor, owner, group)

    monkeypatch.setattr(gpu_registrar, "GPU_CREDENTIAL_GID", test_gid)
    monkeypatch.setattr(
        gpu_registrar.os,
        "fchown",
        record_fchown,
    )
    path = tmp_path / "runtime-session.json"
    gpu_registrar._atomic_write(
        path,
        b"secret\n",
        0o640,
        credential_group=True,
    )
    assert observed == [(-1, test_gid)]
    assert path.stat().st_mode & 0o777 == 0o640
    assert path.stat().st_gid == test_gid


def test_private_session_write_fails_closed_when_group_assignment_fails(
    tmp_path, monkeypatch
):
    path = tmp_path / "runtime-session.json"

    def reject_fchown(*_args):
        raise PermissionError("group assignment rejected")

    monkeypatch.setattr(gpu_registrar.os, "fchown", reject_fchown)

    with pytest.raises(PermissionError, match="group assignment rejected"):
        gpu_registrar._atomic_write(
            path,
            b"secret\n",
            0o640,
            credential_group=True,
        )

    assert not path.exists()


def test_native_target_requires_registration_and_has_no_guest_kubernetes_roles():
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    target = (root / "ansible/guest/roles/gpu-artifact/files/chutes-gpu-platform.target").read_text()
    assert "Requires=chutes-gpu-prerequisites.target chutes-gpu-online-registration.service" in target
    assert "Requires=chutes-agent.service" in target
    for role in ("k3s", "chutes-gpu", "system-manager"):
        assert not (root / "ansible/guest/roles" / role / "tasks/main.yml").exists()


def test_registrar_rejects_runtime_endpoint_outside_measured_validator():
    config = SimpleNamespace(
        api_url="https://other.example",
        measured_validator_api_url="https://validator.example",
        measured_validator_socket_url="wss://validator.example/socket",
        validator_ss58="5Validator",
        validator_registry="registry.validator.example",
    )
    with pytest.raises(GpuRegistrarError, match="single-validator"):
        require_single_validator(config, "wss://validator.example/socket")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "session_version", "allowed"),
    [
        ("platform", 1, ["registry"]),
        ("miner", 1, GPU_MINER_RUNTIME_PURPOSES_V1),
        (
            "miner",
            2,
            GPU_MINER_RUNTIME_PURPOSES_V2,
        ),
    ],
)
async def test_the_agent_accepts_v1_and_v2_runtime_session_responses(
    monkeypatch,
    mode,
    session_version,
    allowed,
):
    captured = {}

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            result = {
                "server_id": "gpu-server",
                "owner_hotkey": "5Owner",
                "runtime_session": "refreshed",
                "runtime_session_expires_at": "2099-07-24T14:00:00Z",
                "allowed_purposes": allowed,
            }
            if session_version == 2:
                result["session_version"] = 2
            return result

    class Client:
        def __init__(self, **kwargs):
            captured["client"] = kwargs

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def post(self, path, headers):
            captured["post"] = (path, headers)
            return Response()

    config = SimpleNamespace(
        compute_type="gpu",
        management_mode=mode,
        api_url="https://validator.example",
        send_client_cert_header=False,
        cert_path="/run/cert",
        key_path="/run/key",
    )
    monkeypatch.setattr(registration_client.httpx, "AsyncClient", Client)
    monkeypatch.setattr(registration_client, "_build_verify", lambda _config: True)
    result = await registration_client.refresh_gpu_runtime_session(
        config,
        "gpu-server",
    )
    assert result["runtime_session"] == "refreshed"
    assert captured["post"][0] == "/servers/gpu/gpu-server/session"
    assert captured["post"][1] == (
        {GPU_RUNTIME_SESSION_VERSION_HEADER: "2"} if mode == "miner" else {}
    )
    assert captured["client"]["verify"] is True
    assert "cert" not in captured["client"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "document",
    [
        {
            "server_id": "gpu-server",
            "owner_hotkey": "5Owner",
            "runtime_session": "refreshed",
            "runtime_session_expires_at": "2099-07-24T14:00:00Z",
            "allowed_purposes": GPU_MINER_RUNTIME_PURPOSES_V2,
        },
        {
            "server_id": "gpu-server",
            "owner_hotkey": "5Owner",
            "runtime_session": "refreshed",
            "runtime_session_expires_at": "2099-07-24T14:00:00Z",
            "allowed_purposes": GPU_MINER_RUNTIME_PURPOSES_V1,
            "session_version": 2,
        },
        {
            "server_id": "gpu-server",
            "owner_hotkey": "5Owner",
            "runtime_session": "refreshed",
            "runtime_session_expires_at": "2099-07-24T14:00:00Z",
            "allowed_purposes": [],
            "session_version": 3,
        },
    ],
)
async def test_the_agent_rejects_mixed_or_unknown_runtime_contracts(
    monkeypatch,
    document,
):
    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return document

    class Client:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def post(self, _path, headers):
            assert headers == {GPU_RUNTIME_SESSION_VERSION_HEADER: "2"}
            return Response()

    config = SimpleNamespace(
        compute_type="gpu",
        management_mode="miner",
        api_url="https://validator.example",
        send_client_cert_header=False,
        cert_path="/run/cert",
        key_path="/run/key",
    )
    monkeypatch.setattr(registration_client.httpx, "AsyncClient", Client)
    monkeypatch.setattr(registration_client, "_build_verify", lambda _config: True)

    with pytest.raises(RuntimeError, match="malformed GPU runtime session"):
        await registration_client.refresh_gpu_runtime_session(config, "gpu-server")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("owner_hotkey", ""),
        ("runtime_session", ""),
        ("runtime_session", "   "),
        ("runtime_session_expires_at", ""),
        ("runtime_session_expires_at", "not-a-timestamp"),
        ("runtime_session_expires_at", "2099-07-24T14:00:00"),
        ("runtime_session_expires_at", "2000-01-01T00:00:00Z"),
    ],
)
async def test_gpu_runtime_session_rejects_malformed_authority(
    monkeypatch,
    field,
    value,
):
    document = {
        "server_id": "gpu-server",
        "owner_hotkey": "5Owner",
        "runtime_session": "refreshed",
        "runtime_session_expires_at": "2099-07-24T14:00:00Z",
        "allowed_purposes": ["registry"],
    }
    document[field] = value

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return document

    class Client:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def post(self, _path, headers):
            assert headers == {}
            return Response()

    config = SimpleNamespace(
        compute_type="gpu",
        management_mode="platform",
        api_url="https://validator.example",
        send_client_cert_header=False,
        cert_path="/run/cert",
        key_path="/run/key",
    )
    monkeypatch.setattr(registration_client.httpx, "AsyncClient", Client)
    monkeypatch.setattr(registration_client, "_build_verify", lambda _config: True)

    with pytest.raises(RuntimeError, match="malformed GPU runtime session"):
        await registration_client.refresh_gpu_runtime_session(config, "gpu-server")


def test_platform_agent_never_replays_shared_gpu_registration():
    assert agent_owns_registration(SimpleNamespace(compute_type="gpu")) is False
    assert agent_owns_registration(SimpleNamespace(compute_type="cpu")) is True


@pytest.mark.asyncio
async def test_registrar_reuses_same_boot_registration_and_reattests_before_ready(
    tmp_path,
    monkeypatch,
    ready_nvml,
):
    registration = {
        "schema": "chutes.gpu-registration-response.v2",
        "version": 2,
        "attempt_id": "attempt-1",
        "state": "completed",
        "status_url": "/servers/gpu/registration/attempts/attempt-1",
        "server_id": "gpu-server",
        "owner_hotkey": "5Owner",
        "reservation_id": "reservation",
        "claims_sha256": "c" * 64,
        "allocation_group_id": "group",
        "allocation_group_generation": 1,
        "process_incarnation": "gpu-process",
        "gpu_uuids": ["GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"],
        "gpu_identifiers": ["h100_sxm"],
        "management_mode": "miner",
        "measurement_version": "1.11.0",
        "measurement_name": "gpu-measurement",
        "measurement_config_fingerprint": "a" * 64,
        "trust_set_fingerprint": "b" * 64,
        "registration_id": "registration",
        "attestation_id": "attestation",
        "verified_at": "2026-07-24T00:00:00Z",
        "runtime_session": "old-session",
        "runtime_session_expires_at": "2026-07-24T00:15:00Z",
        "status": "registered",
        "registration_replay_until": "2026-07-24T00:15:00Z",
    }
    state_path = tmp_path / "registration.json"
    state_path.write_text(
        json.dumps(
            {
                key: value
                for key, value in registration.items()
                if key not in {"runtime_session", "runtime_session_expires_at"}
            }
        ),
        encoding="ascii",
    )
    session_path = tmp_path / "credentials/runtime-session.json"
    session_path.parent.mkdir()
    session_path.write_text(
        json.dumps(
            {
                "schema": "chutes.gpu-miner-session",
                "version": 1,
                "server_id": "gpu-server",
                "owner_hotkey": "5Owner",
                "gpu_uuids": registration["gpu_uuids"],
                "gpu_identifiers": registration["gpu_identifiers"],
                "runtime_session": registration["runtime_session"],
                "runtime_session_expires_at": registration[
                    "runtime_session_expires_at"
                ],
                "allowed_purposes": GPU_MINER_RUNTIME_PURPOSES_V1,
                "validator": {
                    "hotkey": "5Validator",
                    "registry": "registry.validator.example",
                    "api": "https://validator.example",
                    "socket": "wss://validator.example/socket",
                },
            }
        ),
        encoding="ascii",
    )
    attempt_path = tmp_path / "registration-attempt.json"
    attempt_path.write_text("stale", encoding="ascii")
    config = SimpleNamespace(
        compute_type="gpu",
        management_mode="miner",
        api_url="https://validator.example",
        measured_validator_api_url="https://validator.example",
        measured_validator_socket_url="wss://validator.example/socket",
        validator_ss58="5Validator",
        validator_registry="registry.validator.example",
        gpu_registration_state_path=str(state_path),
        gpu_runtime_session_json_path=str(session_path),
        gpu_registration_attempt_path=str(attempt_path),
        gpu_reservation_claims={
            "reservation_id": "reservation",
            "owner_hotkey": "5Owner",
            "allocation_group_id": "group",
            "allocation_group_generation": 1,
            "process_incarnation": "gpu-process",
            "gpu_uuids": ["GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"],
            "gpu_identifiers": ["h100_sxm"],
            "management_mode": "miner",
        },
        reservation_sha256="c" * 64,
        assigned_gpu_uuids=["GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"],
        assigned_gpu_identifiers=["h100_sxm"],
        launch_reservation="reservation." + "s" * 80,
        reattest_interval_seconds=600,
        gpu_runtime_outage_grace_seconds=900,
        gpu_local_guard_interval_seconds=60,
    )
    calls: list[str] = []
    persisted: list[dict] = []

    class StopLoop(RuntimeError):
        pass

    async def reattest(_config, server_id):
        assert server_id == "gpu-server"
        assert _config.launch_reservation is None
        calls.append("reattest")
        return {"status": "verified"}

    async def refresh(_config, server_id):
        assert calls == ["reattest"]
        assert server_id == "gpu-server"
        calls.append("session")
        return {
            "server_id": server_id,
            "owner_hotkey": "5Owner",
            "runtime_session": "fresh-session",
            "runtime_session_expires_at": "2099-07-24T01:00:00Z",
            "allowed_purposes": GPU_MINER_RUNTIME_PURPOSES_V2,
            "session_version": 2,
        }

    async def stop_after_ready(_delay):
        raise StopLoop

    async def reject_registration(*_args, **_kwargs):
        pytest.fail("same-boot recovery must not replay registration")

    monkeypatch.setattr(gpu_registrar, "AgentConfig", lambda: config)
    # The measured socket value above carries a path, which the bare-origin grammar of
    # require_measured_validator refuses; stub it as require_single_validator is stubbed.
    monkeypatch.setattr(
        gpu_registrar, "require_measured_validator", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(
        gpu_registrar,
        "resolve_socket_url",
        lambda _config: config.measured_validator_socket_url,
    )
    monkeypatch.setattr(gpu_registrar, "require_single_validator", lambda *_args: None)
    monkeypatch.setattr(gpu_registrar, "_require_pinned_validator", lambda *_args: None)
    monkeypatch.setattr(
        gpu_registrar, "resolve_server_id", lambda _config: "gpu-server"
    )
    monkeypatch.setattr(gpu_registrar, "register_once", reject_registration)
    monkeypatch.setattr(gpu_registrar, "runtime_reattest_once", reattest)
    monkeypatch.setattr(gpu_registrar, "refresh_gpu_runtime_session", refresh)
    monkeypatch.setattr(
        gpu_registrar,
        "persist_registration",
        lambda _config, document: persisted.append(document),
    )
    monkeypatch.setattr(gpu_registrar.asyncio, "sleep", stop_after_ready)
    monkeypatch.setattr(
        gpu_registrar.subprocess,
        "run",
        lambda *_args, **_kwargs: calls.append("notify"),
    )
    ready_nvml.events = calls

    with pytest.raises(StopLoop):
        await gpu_registrar.run()

    # The recovered registration re-attests, then the GPUs are
    # marked ready exactly once, then systemd is notified.
    assert calls == [
        "reattest",
        "session",
        ("nvmlSystemSetConfComputeGpusReadyState", 1),
        "notify",
    ]
    assert len(persisted) == 1
    assert persisted[0]["runtime_session"] == "fresh-session"
    assert persisted[0]["runtime_session_expires_at"] == "2099-07-24T01:00:00Z"
    assert persisted[0]["_runtime_session_version"] == 2
    assert not attempt_path.exists()


# --- Bounded no-verdict tolerance ---

_UNIT = (
    Path(__file__).resolve().parents[2]
    / "ansible/guest/roles/gpu-artifact/files/chutes-gpu-online-registration.service"
)


def _status_error(status: int, path: str = "/servers/gpu-server/attestation"):
    """The exact exception raise_for_status() produces for a validator answer of ``status``."""
    import httpx

    transport = httpx.MockTransport(lambda request: httpx.Response(status, text="x"))
    with httpx.Client(base_url="https://validator.example", transport=transport) as c:
        response = c.post(path)
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        return exc
    raise AssertionError(f"status {status} raised nothing")


def _transport_error(path: str = "/servers/gpu-server/nonce"):
    import httpx

    def handler(_request):
        raise httpx.ConnectError("connection refused")

    transport = httpx.MockTransport(handler)
    with httpx.Client(base_url="https://validator.example", transport=transport) as c:
        try:
            c.get(path)
        except httpx.TransportError as exc:
            return exc
    raise AssertionError("no transport error")


class _Outage:
    """Scripted reattest/refresh outcomes plus a fake clock the backoff sleeps advance."""

    def __init__(self, monkeypatch, reattest, refresh=None, grace=900):
        self.reattest_script = list(reattest)
        self.refresh_script = list(refresh or [])
        self.calls: list[str] = []
        self.sleeps: list[float] = []
        self.now = 1000.0
        self.config = SimpleNamespace(gpu_runtime_outage_grace_seconds=grace)

        async def fake_reattest(_config, server_id):
            assert server_id == "gpu-server"
            self.calls.append("reattest")
            outcome = self.reattest_script.pop(0) if self.reattest_script else None
            if isinstance(outcome, BaseException):
                raise outcome
            return {"status": "verified"}

        async def fake_refresh(_config, server_id):
            assert self.calls[-1] == "reattest"
            self.calls.append("session")
            outcome = self.refresh_script.pop(0) if self.refresh_script else None
            if isinstance(outcome, BaseException):
                raise outcome
            return {"runtime_session": "fresh", "session_version": 2}

        async def fake_sleep(delay):
            self.sleeps.append(delay)
            self.now += delay

        monkeypatch.setattr(gpu_registrar, "runtime_reattest_once", fake_reattest)
        monkeypatch.setattr(gpu_registrar, "refresh_gpu_runtime_session", fake_refresh)
        monkeypatch.setattr(gpu_registrar, "_outage_backoff_sleep", fake_sleep)
        monkeypatch.setattr(gpu_registrar, "_monotonic", lambda: self.now)


@pytest.mark.asyncio
async def test_no_verdict_answers_are_retried_then_the_refresh_continues(monkeypatch):
    outage = _Outage(monkeypatch, [_status_error(503), _status_error(504), None])
    session = await gpu_registrar.runtime_refresh_within_grace(
        outage.config, "gpu-server"
    )
    assert session == {"runtime_session": "fresh", "session_version": 2}
    assert outage.calls == ["reattest", "reattest", "reattest", "session"]
    # 30 s after the first failure, 60 s after every later one.
    assert outage.sleeps == [30.0, 60.0]


@pytest.mark.asyncio
async def test_transport_failure_is_treated_like_a_no_verdict_answer(monkeypatch):
    outage = _Outage(monkeypatch, [_transport_error(), None])
    await gpu_registrar.runtime_refresh_within_grace(outage.config, "gpu-server")
    assert outage.calls == ["reattest", "reattest", "session"]
    assert outage.sleeps == [30.0]


@pytest.mark.asyncio
async def test_a_failing_session_refresh_is_retried_from_the_reattestation(monkeypatch):
    """The session refresh is the second half of one refresh: a 503 there re-runs the
    re-attestation too, so a fresh nonce/quote backs every session request."""
    outage = _Outage(
        monkeypatch, [None, None], [_status_error(503, "/servers/gpu/x"), None]
    )
    await gpu_registrar.runtime_refresh_within_grace(outage.config, "gpu-server")
    assert outage.calls == ["reattest", "session", "reattest", "session"]
    assert outage.sleeps == [30.0]


@pytest.mark.parametrize("status", [400, 401, 403, 409, 422, 500, 501])
@pytest.mark.asyncio
async def test_a_verdict_status_is_fatal_on_first_occurrence(monkeypatch, status):
    import httpx

    outage = _Outage(monkeypatch, [_status_error(status), None])
    with pytest.raises(httpx.HTTPStatusError) as raised:
        await gpu_registrar.runtime_refresh_within_grace(outage.config, "gpu-server")
    assert raised.value.response.status_code == status
    assert outage.calls == ["reattest"]
    assert outage.sleeps == []


@pytest.mark.asyncio
async def test_a_non_http_failure_is_never_retried(monkeypatch):
    outage = _Outage(monkeypatch, [RuntimeError("runtime GPU UUID inventory differs")])
    with pytest.raises(RuntimeError, match="inventory differs"):
        await gpu_registrar.runtime_refresh_within_grace(outage.config, "gpu-server")
    assert outage.calls == ["reattest"]
    assert outage.sleeps == []


@pytest.mark.asyncio
async def test_grace_exhaustion_reraises_the_last_no_verdict_failure(monkeypatch):
    import httpx

    outage = _Outage(monkeypatch, [_status_error(503)] * 40, grace=900)
    with pytest.raises(httpx.HTTPStatusError) as raised:
        await gpu_registrar.runtime_refresh_within_grace(outage.config, "gpu-server")
    assert raised.value.response.status_code == 503
    # 30 + 60 * 14 = 870 s of backoff fits the 900 s grace; the next 60 s would not.
    assert outage.sleeps == [30.0] + [60.0] * 14
    assert sum(outage.sleeps) <= 900 < sum(outage.sleeps) + 60
    assert outage.calls == ["reattest"] * 16
    assert outage.reattest_script  # the script was not exhausted: the bound stopped it


@pytest.mark.asyncio
async def test_a_zero_grace_fails_at_once(monkeypatch):
    import httpx

    outage = _Outage(monkeypatch, [_status_error(503), None], grace=0)
    with pytest.raises(httpx.HTTPStatusError):
        await gpu_registrar.runtime_refresh_within_grace(outage.config, "gpu-server")
    assert outage.calls == ["reattest"]
    assert outage.sleeps == []


def test_no_verdict_classification_is_exactly_transport_or_502_503_504():
    import httpx

    assert gpu_registrar.RUNTIME_NO_VERDICT_STATUSES == frozenset({502, 503, 504})
    for status in (502, 503, 504):
        assert gpu_registrar.runtime_refresh_is_no_verdict(_status_error(status))
    for status in (400, 401, 403, 404, 409, 422, 429, 500, 501):
        assert not gpu_registrar.runtime_refresh_is_no_verdict(_status_error(status))
    assert gpu_registrar.runtime_refresh_is_no_verdict(_transport_error())
    assert not gpu_registrar.runtime_refresh_is_no_verdict(RuntimeError("x"))
    assert not gpu_registrar.runtime_refresh_is_no_verdict(httpx.InvalidURL("x"))


def test_outage_grace_is_bounded_and_defaults_to_three_registrar_intervals(tmp_path):
    from chutes_agent.config import AgentConfig

    cert = tmp_path / "server.crt"
    key = tmp_path / "server.key"
    cert.write_text("certificate")
    key.write_text("private-key")
    base = {"TLS_CERT_PATH": str(cert), "TLS_KEY_PATH": str(key)}
    assert AgentConfig(**base).gpu_runtime_outage_grace_seconds == 900
    assert (
        AgentConfig(
            **base, CHUTES_GPU_RUNTIME_OUTAGE_GRACE_SECONDS="0"
        ).gpu_runtime_outage_grace_seconds
        == 0
    )
    with pytest.raises(ValueError):
        AgentConfig(**base, CHUTES_GPU_RUNTIME_OUTAGE_GRACE_SECONDS="3601")
    with pytest.raises(ValueError):
        AgentConfig(**base, CHUTES_GPU_RUNTIME_OUTAGE_GRACE_SECONDS="-1")


def test_online_registration_unit_halts_the_guest_when_the_registrar_fails():
    """The tolerance lives in the registrar, not the unit: a real rejection (or an
    exhausted grace) ends the unit and poweroff-force halts the guest."""
    unit = _UNIT.read_text(encoding="utf-8")
    assert "FailureAction=poweroff-force" in unit
    assert "OnFailure=poweroff.target" in unit
    assert "Restart=no" in unit


@pytest.mark.asyncio
async def test_registrar_loop_survives_a_no_verdict_tick_and_ends_on_a_rejection(
    tmp_path, monkeypatch
):
    """run(): one loop tick sees a 503 then a verdict and persists the fresh session; the
    next tick's 403 leaves run() (the unit fails, the guest halts)."""
    import httpx

    registration = _completed_miner_registration()
    config = SimpleNamespace(
        compute_type="gpu",
        management_mode="miner",
        api_url="https://validator.example",
        measured_validator_api_url="https://validator.example",
        measured_validator_socket_url="wss://validator.example/socket",
        launch_reservation="reservation." + "s" * 80,
        reattest_interval_seconds=600,
        gpu_runtime_outage_grace_seconds=900,
        gpu_local_guard_interval_seconds=60,
    )
    persisted: list[dict] = []
    sleeps: list[float] = []
    ticks = 0
    reattest_outcomes = [None, _status_error(503), None, _status_error(403)]
    calls: list[str] = []

    async def fake_reattest(_config, server_id):
        assert server_id == "gpu-server"
        calls.append("reattest")
        outcome = reattest_outcomes.pop(0)
        if outcome is not None:
            raise outcome
        return {"status": "verified"}

    async def fake_refresh(_config, server_id):
        calls.append("session")
        return {
            "server_id": server_id,
            "owner_hotkey": "5Owner",
            "runtime_session": f"session-{len(calls)}",
            "runtime_session_expires_at": "2099-07-24T01:00:00Z",
            "allowed_purposes": GPU_MINER_RUNTIME_PURPOSES_V2,
            "session_version": 2,
        }

    async def loop_sleep(delay):
        nonlocal ticks
        assert delay == 300
        ticks += 1
        if ticks > 2:
            pytest.fail("the 403 tick must have ended the loop")

    async def backoff_sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr(gpu_registrar, "AgentConfig", lambda: config)
    # Stubbed like require_single_validator (the measured socket value carries a path).
    monkeypatch.setattr(
        gpu_registrar, "require_measured_validator", lambda *_a, **_k: None
    )
    monkeypatch.setattr(
        gpu_registrar,
        "resolve_socket_url",
        lambda _c: config.measured_validator_socket_url,
    )
    monkeypatch.setattr(gpu_registrar, "require_single_validator", lambda *_a: None)
    monkeypatch.setattr(gpu_registrar, "_require_pinned_validator", lambda *_a: None)
    monkeypatch.setattr(gpu_registrar, "resolve_server_id", lambda _c: "gpu-server")
    monkeypatch.setattr(
        gpu_registrar,
        "load_persisted_registration",
        lambda _c, _s: dict(registration),
    )
    monkeypatch.setattr(gpu_registrar, "runtime_reattest_once", fake_reattest)
    monkeypatch.setattr(gpu_registrar, "refresh_gpu_runtime_session", fake_refresh)
    monkeypatch.setattr(gpu_registrar, "_outage_backoff_sleep", backoff_sleep)
    monkeypatch.setattr(
        gpu_registrar,
        "persist_registration",
        lambda _c, document: persisted.append(dict(document)),
    )
    monkeypatch.setattr(gpu_registration_v2, "clear_client_state", lambda _c: None)
    monkeypatch.setattr(gpu_registrar.asyncio, "sleep", loop_sleep)
    monkeypatch.setattr(gpu_registrar.subprocess, "run", lambda *_a, **_k: None)
    # This case pins the re-attestation loop alone; the local guard idles.
    monkeypatch.setattr(gpu_registrar, "local_guard_loop", _idle_guard)

    with pytest.raises(httpx.HTTPStatusError) as raised:
        await gpu_registrar.run()

    assert raised.value.response.status_code == 403
    assert calls == [
        "reattest",  # pre-ready same-boot recovery
        "session",
        "reattest",  # tick 1: 503, no verdict
        "reattest",  # tick 1: retried after the backoff
        "session",
        "reattest",  # tick 2: 403, a verdict -> run() ends
    ]
    assert sleeps == [30.0]
    assert ticks == 2
    assert [doc["runtime_session"] for doc in persisted] == ["session-2", "session-5"]
    assert config.launch_reservation is None


async def _idle_guard(_config, _registration):
    await asyncio.Event().wait()


# --- The registrar takes both origins from the measured image ---


def _measured_gpu_config(**overrides):
    config = SimpleNamespace(
        compute_type="gpu",
        management_mode="miner",
        # Host-supplied values (CHUTES_API_URL / CHUTES_SOCKET_URL): never the origin.
        api_url="https://h.example",
        socket_url="wss://h.example",
        measured_validator_api_url="https://validator.example",
        measured_validator_socket_url="wss://validator.example",
        validator_ss58="5Dt7HZ7Zpw4DppPxFM7Ke3Cm7sDAWhsZXmM5ZAmE7dSVJbcQ",
        validator_registry="registry.validator.example",
        launch_reservation="reservation." + "s" * 80,
        reattest_interval_seconds=600,
        gpu_runtime_outage_grace_seconds=900,
        gpu_local_guard_interval_seconds=60,
    )
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


@pytest.mark.parametrize(
    "overrides",
    [
        {"measured_validator_api_url": None},
        {"measured_validator_api_url": "https://validator.example/path"},
        {"measured_validator_api_url": "http://validator.example"},
        {"measured_validator_socket_url": "wss://validator.example/socket"},
        {"validator_ss58": "5Validator"},
        {"validator_registry": "registry.validator.example/v2"},
    ],
)
def test_registrar_measured_identity_guard_refuses_absent_or_ill_formed_values(
    overrides,
):
    """require_measured_validator(config, gpu=True) raises before register_once is reached."""
    from chutes_agent.measured_validator import (
        MeasuredValidatorError,
        require_measured_validator,
    )

    config = _measured_gpu_config(**overrides)
    with pytest.raises(MeasuredValidatorError, match="measured validator identity"):
        require_measured_validator(config, gpu=True)


def test_registrar_measured_identity_guard_accepts_the_baked_grammar():
    from chutes_agent.measured_validator import require_measured_validator

    require_measured_validator(_measured_gpu_config(), gpu=True)
    require_measured_validator(
        _measured_gpu_config(
            measured_validator_api_url="https://validator-host",
            measured_validator_socket_url="wss://validator-host",
            validator_registry="validator-host:5000",
            validator_ss58="5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY",
        ),
        gpu=True,
    )


@pytest.mark.asyncio
async def test_registrar_run_uses_the_measured_origins_not_the_host_values(
    tmp_path, monkeypatch
):
    """run() with the real guard: the session document's validator.api/socket are the measured
    origins although the config carries host values (host-injected keys)."""
    registration = _completed_miner_registration()
    config = _measured_gpu_config()
    persisted: list[dict] = []
    session_documents: list[dict] = []

    class StopLoop(RuntimeError):
        pass

    async def fake_reattest(_config, server_id):
        assert server_id == "gpu-server"
        return {"status": "verified"}

    async def fake_refresh(_config, server_id):
        return {
            "server_id": server_id,
            "owner_hotkey": "5Owner",
            "runtime_session": "fresh-session",
            "runtime_session_expires_at": "2099-07-24T01:00:00Z",
            "allowed_purposes": GPU_MINER_RUNTIME_PURPOSES_V2,
            "session_version": 2,
        }

    async def stop_after_ready(_delay):
        raise StopLoop

    def capture(_config, document):
        persisted.append(dict(document))
        session_documents.append(
            json.loads(gpu_registrar._session_document(_config, document))
        )

    monkeypatch.setattr(gpu_registrar, "AgentConfig", lambda: config)
    monkeypatch.setattr(gpu_registrar, "_require_pinned_validator", lambda *_a: None)
    monkeypatch.setattr(gpu_registrar, "resolve_server_id", lambda _c: "gpu-server")
    monkeypatch.setattr(
        gpu_registrar, "load_persisted_registration", lambda _c, _s: dict(registration)
    )
    monkeypatch.setattr(gpu_registrar, "runtime_reattest_once", fake_reattest)
    monkeypatch.setattr(gpu_registrar, "refresh_gpu_runtime_session", fake_refresh)
    monkeypatch.setattr(gpu_registrar, "persist_registration", capture)
    monkeypatch.setattr(gpu_registration_v2, "clear_client_state", lambda _c: None)
    monkeypatch.setattr(gpu_registrar.asyncio, "sleep", stop_after_ready)
    monkeypatch.setattr(gpu_registrar.subprocess, "run", lambda *_a, **_k: None)

    with pytest.raises(StopLoop):
        await gpu_registrar.run()

    assert config.api_url == "https://validator.example"
    assert config.socket_url == "wss://validator.example"
    assert len(session_documents) == 1
    assert session_documents[0]["validator"] == {
        "hotkey": "5Dt7HZ7Zpw4DppPxFM7Ke3Cm7sDAWhsZXmM5ZAmE7dSVJbcQ",
        "registry": "registry.validator.example",
        "api": "https://validator.example",
        "socket": "wss://validator.example",
    }


@pytest.mark.asyncio
async def test_registrar_run_refuses_to_start_without_the_measured_api_origin(
    monkeypatch,
):
    """A host CHUTES_API_URL never substitutes for the missing measured origin."""
    from chutes_agent.measured_validator import MeasuredValidatorError

    config = _measured_gpu_config(measured_validator_api_url=None)
    monkeypatch.setattr(gpu_registrar, "AgentConfig", lambda: config)
    monkeypatch.setattr(
        gpu_registrar,
        "register_once",
        lambda *_a, **_k: pytest.fail("register_once must not be reached"),
    )
    monkeypatch.setattr(
        gpu_registrar,
        "load_persisted_registration",
        lambda *_a: pytest.fail("no state may be read before the measured guard"),
    )
    with pytest.raises(
        MeasuredValidatorError, match="CHUTES_MEASURED_VALIDATOR_API_URL"
    ):
        await gpu_registrar.run()
    assert config.api_url == "https://h.example"


# --- The GPUs are marked ready only after a completed registration ---

_REAL_SET_GPUS_READY_STATE = gpu_cc_state.set_gpus_ready_state


class _StopLoop(RuntimeError):
    pass


def _stub_registrar_run(monkeypatch, config, server_id, events, sleep=None):
    """Stub the registrar's identity checks and record persist/notify. By default the
    loops stop at their first sleep after notify; ``sleep`` replaces that."""

    config.compute_type = "gpu"
    config.measured_validator_api_url = "https://validator.example"
    config.measured_validator_socket_url = "wss://validator.example/socket"
    config.reattest_interval_seconds = 600
    config.gpu_runtime_outage_grace_seconds = 900
    config.gpu_local_guard_interval_seconds = 60

    async def stop_after_notify(_delay):
        if "notify" in events:
            raise _StopLoop

    sleep = sleep or stop_after_notify

    monkeypatch.setattr(gpu_registrar, "AgentConfig", lambda: config)
    # Stubbed like require_single_validator (the measured socket value carries a path).
    monkeypatch.setattr(
        gpu_registrar, "require_measured_validator", lambda *_a, **_k: None
    )
    monkeypatch.setattr(
        gpu_registrar,
        "resolve_socket_url",
        lambda _c: config.measured_validator_socket_url,
    )
    monkeypatch.setattr(gpu_registrar, "require_single_validator", lambda *_a: None)
    monkeypatch.setattr(gpu_registrar, "_require_pinned_validator", lambda *_a: None)
    monkeypatch.setattr(gpu_registrar, "resolve_server_id", lambda _c: server_id)
    monkeypatch.setattr(
        gpu_registrar,
        "persist_registration",
        lambda _c, _document: events.append("persist"),
    )
    monkeypatch.setattr(
        gpu_registrar.subprocess, "run", lambda *_a, **_k: events.append("notify")
    )
    monkeypatch.setattr(gpu_registrar.asyncio, "sleep", sleep)


def _v1_first_registration(tmp_path, monkeypatch, events):
    """The real V1-lineage register_gpu_v2 resumes a signed request (validator faked)."""

    from test_gpu_registration_v2 import (
        _completed,
        _config,
        _persist_request_ready_state,
    )

    config = _config(tmp_path)
    config.management_mode = "miner"
    spki_sha256 = "e" * 64
    _persist_request_ready_state(config, spki_sha256)

    class Response:
        def __init__(self, status_code, document):
            self.status_code = status_code
            self._document = document

        def raise_for_status(self):
            return None

        def json(self):
            return self._document

    class Client:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def post(self, path, json, headers):
            events.append("post")
            return Response(
                202,
                {
                    "schema": "chutes.gpu-registration-response.v2",
                    "version": 2,
                    "attempt_id": "attempt-1",
                    "state": "processing",
                    "status_url": "/servers/gpu/registration/attempts/attempt-1",
                    "retry_after_seconds": 1,
                },
            )

        async def get(self, path, headers):
            events.append("completed")
            return Response(200, _completed())

    monkeypatch.setattr(gpu_registration_v2.httpx, "AsyncClient", Client)
    monkeypatch.setattr(
        gpu_registration_v2, "compute_cert_pubkey_hash", lambda _path: spki_sha256
    )
    monkeypatch.setattr(registration_client, "_build_verify", lambda _config: True)
    gpu_cc_state_fakes.install(monkeypatch)
    return config, "gpu-server"


def _workload_first_registration(tmp_path, monkeypatch, events):
    """The real per-workload register_gpu_v2 drive over the committed V3 flow fixture."""

    import base64

    import test_gpu_workload_registration_v3 as drive

    bundle = drive._flow_fixture()
    request = bundle["request"]
    config = drive._driver_config(tmp_path)
    config.management_mode = request["quote_commitment"]["claims"]["management_mode"]

    def post(path, _document):
        events.append("post")
        if path == "/servers/gpu/registration/nonces":
            return drive._DriverResponse(200, bundle["nonce_issued"])
        return drive._DriverResponse(202, bundle["processing_response"])

    def get(_path):
        events.append("completed")
        return drive._DriverResponse(200, bundle["completed_response"])

    drive._install_driver_client(
        monkeypatch, post, get, quote=base64.b64decode(request["quote"])
    )
    # The workload lineage resolves its TEE from the measured source manifest and the
    # guest's device node (a TDX guest here).
    monkeypatch.setattr(
        "chutes_agent.gpu_boot_gate.measured_gpu_tee_type", lambda *a, **k: "tdx"
    )
    return config, request["server_id"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "lineage", [_v1_first_registration, _workload_first_registration]
)
async def test_a_first_registration_marks_the_gpus_ready_once_before_persist_and_notify(
    tmp_path, monkeypatch, ready_nvml, lineage
):
    """The real register_once -> register_gpu_v2 completes (validator faked) in both
    lineages; only then is NVML's GPUs-ready state set (once, to 1), before the registrar
    persists the registration and notifies systemd."""

    events = ready_nvml.events
    config, server_id = lineage(tmp_path, monkeypatch, events)
    # The shared fakes stub the set; here the real set runs against the fake NVML module.
    monkeypatch.setattr(
        gpu_cc_state, "set_gpus_ready_state", _REAL_SET_GPUS_READY_STATE
    )
    monkeypatch.setattr(registration_client, "detect_tee_type", lambda: "tdx")
    monkeypatch.setattr(
        gpu_registrar, "load_persisted_registration", lambda _c, _s: None
    )
    _stub_registrar_run(monkeypatch, config, server_id, events)

    with pytest.raises(_StopLoop):
        await gpu_registrar.run()

    ready = ("nvmlSystemSetConfComputeGpusReadyState", 1)
    assert events.count(ready) == 1
    assert events[events.index(ready) - 1] == "completed"
    assert events[events.index(ready) :] == [ready, "persist", "notify"]
    assert ready_nvml.state == 1


@pytest.mark.asyncio
async def test_a_failed_registration_never_marks_the_gpus_ready(
    tmp_path, monkeypatch, ready_nvml
):
    events = ready_nvml.events

    async def refused(*_args, **_kwargs):
        raise gpu_registration_v2.GpuRegistrationV2Error("validator refused the TD")

    config = SimpleNamespace(management_mode="miner")
    _stub_registrar_run(monkeypatch, config, "gpu-server", events)
    monkeypatch.setattr(
        gpu_registrar, "load_persisted_registration", lambda _c, _s: None
    )
    monkeypatch.setattr(gpu_registrar, "register_once", refused)

    with pytest.raises(gpu_registration_v2.GpuRegistrationV2Error, match="refused"):
        await gpu_registrar.run()

    assert events == [] and ready_nvml.state == 0


@pytest.mark.asyncio
async def test_a_ready_state_failure_after_a_first_registration_is_fatal(
    tmp_path, monkeypatch, ready_nvml
):
    events = ready_nvml.events
    config, server_id = _v1_first_registration(tmp_path, monkeypatch, events)
    monkeypatch.setattr(
        gpu_cc_state, "set_gpus_ready_state", _REAL_SET_GPUS_READY_STATE
    )
    monkeypatch.setattr(registration_client, "detect_tee_type", lambda: "tdx")
    monkeypatch.setattr(
        gpu_registrar, "load_persisted_registration", lambda _c, _s: None
    )
    _stub_registrar_run(monkeypatch, config, server_id, events)
    ready_nvml.fail = True

    with pytest.raises(
        gpu_registration_v2.GpuRegistrationV2Error, match="GPUs ready state"
    ):
        await gpu_registrar.run()

    assert events == [
        "post",
        "completed",
        ("nvmlSystemSetConfComputeGpusReadyState", 1),
    ]


def _recovery(monkeypatch, events, reattest_outcome=None):
    config = SimpleNamespace(management_mode="miner", launch_reservation="reservation")
    _stub_registrar_run(monkeypatch, config, "gpu-server", events)

    async def reattest(_config, server_id):
        events.append("reattest")
        if reattest_outcome is not None:
            raise reattest_outcome
        return {"status": "verified"}

    async def refresh(_config, server_id):
        events.append("session")
        return {
            "server_id": server_id,
            "owner_hotkey": "5Owner",
            "runtime_session": "fresh-session",
            "runtime_session_expires_at": "2099-07-24T01:00:00Z",
            "allowed_purposes": GPU_MINER_RUNTIME_PURPOSES_V2,
            "session_version": 2,
        }

    monkeypatch.setattr(
        gpu_registrar,
        "load_persisted_registration",
        lambda _c, _s: _completed_miner_registration(),
    )
    monkeypatch.setattr(
        gpu_registrar,
        "register_once",
        lambda *_a, **_k: pytest.fail(
            "same-boot recovery must not replay registration"
        ),
    )
    monkeypatch.setattr(gpu_registrar, "runtime_reattest_once", reattest)
    monkeypatch.setattr(gpu_registrar, "refresh_gpu_runtime_session", refresh)
    monkeypatch.setattr(gpu_registration_v2, "clear_client_state", lambda _c: None)


@pytest.mark.asyncio
async def test_a_refused_recovery_reattestation_never_marks_the_gpus_ready(
    monkeypatch, ready_nvml
):
    import httpx

    events = ready_nvml.events
    _recovery(monkeypatch, events, reattest_outcome=_status_error(403))

    with pytest.raises(httpx.HTTPStatusError) as raised:
        await gpu_registrar.run()

    assert raised.value.response.status_code == 403
    assert events == ["reattest"] and ready_nvml.state == 0


@pytest.mark.asyncio
async def test_a_ready_state_failure_after_recovery_is_fatal_before_persist_and_notify(
    monkeypatch, ready_nvml
):
    events = ready_nvml.events
    _recovery(monkeypatch, events)
    ready_nvml.fail = True

    with pytest.raises(GpuRegistrarError, match="GPUs ready state"):
        await gpu_registrar.run()

    assert events == [
        "reattest",
        "session",
        ("nvmlSystemSetConfComputeGpusReadyState", 1),
    ]


# --- The local guard runs beside re-attestation, off the network ---

_REAL_SLEEP = asyncio.sleep
_CLAIMED_GPU = "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
_FOREIGN_GPU = "GPU-ffffffff-0000-0000-0000-000000000001"


class _VirtualClock:
    """Virtual time for the registrar's two loops: it jumps to the earliest wake-up only
    while both loops are asleep, so a guard tick's NVML thread completes first."""

    def __init__(self, loops: int = 2):
        self.now = 0.0
        self.loops = loops
        self._sleepers: list = []
        self._seq = 0

    async def sleep(self, delay):
        future = asyncio.get_running_loop().create_future()
        self._seq += 1
        heapq.heappush(self._sleepers, (self.now + delay, self._seq, future))
        await future

    async def drive(self):
        while True:
            await _REAL_SLEEP(0.001)
            self._sleepers = [item for item in self._sleepers if not item[2].done()]
            heapq.heapify(self._sleepers)
            if len(self._sleepers) >= self.loops:
                wake, _, future = heapq.heappop(self._sleepers)
                self.now = wake
                future.set_result(None)


def _workload_claims():
    return _workload_flow_fixture()["request"]["quote_commitment"]["claims"]


def _workload_inventory():
    """The per-workload lease guest's signed (guest slot, UUID) view, from the claim fields."""

    claims = _workload_claims()
    return list(
        zip(claims["expected_guest_pci_slots"], claims["gpu_uuids"], strict=True)
    )


# Every run() guard vector below runs in both lineages: the V1 reservation config (UUID-only
# inventory) and the per-workload lease (version-1 workload claims: the ``(guest slot, UUID)`` view).
_LINEAGES = ("v1", "workload")
_INVENTORY_REFUSAL = {
    "v1": "local GPU guard: visible GPU UUID",
    "workload": "local GPU guard: visible GPU guest-slot/UUID inventory differs",
}


def _claimed_inventory(lineage):
    return (
        [("0000:01:00.0", _CLAIMED_GPU)]
        if lineage == "v1"
        else _workload_inventory()
    )


def _foreign_inventory(lineage):
    """The claimed inventory with its last GPU replaced by one the claims do not name."""

    inventory = _claimed_inventory(lineage)
    return inventory[:-1] + [(inventory[-1][0], _FOREIGN_GPU)]


def _claimed_uuids(lineage):
    return sorted(uuid for _slot, uuid in _claimed_inventory(lineage))


def _guarded_run(
    monkeypatch,
    ready_nvml,
    clock,
    *,
    visible,
    mode="none",
    states=None,
    lineage="v1",
):
    """A registered registrar whose loops run on ``clock`` behind a blackholed validator (every
    HTTP call raises ``httpx.ConnectError`` and is recorded); the CC state reads go through the
    shared fakes, the visible inventory through the fake NVML. ``lineage`` selects the V1
    reservation config or the per-workload lease config (the committed V3 flow fixture's signed
    version-1 workload claims and completed response)."""

    import httpx

    if lineage == "workload":
        registration = dict(_completed_workload_registration())
        config = SimpleNamespace(
            management_mode="platform",
            api_url="https://validator.example",
            send_client_cert_header=False,
            cert_path="/run/chutes/cert.pem",
            launch_reservation="reservation." + "s" * 80,
            gpu_reservation_claims=_workload_claims(),
        )
    else:
        registration = _completed_miner_registration()
        config = SimpleNamespace(
            management_mode="miner",
            api_url="https://validator.example",
            send_client_cert_header=False,
            cert_path="/run/chutes/cert.pem",
            launch_reservation="reservation." + "s" * 80,
            gpu_reservation_claims={
                "reservation_id": registration["reservation_id"],
                "owner_hotkey": registration["owner_hotkey"],
                "allocation_group_id": registration["allocation_group_id"],
                "allocation_group_generation": registration[
                    "allocation_group_generation"
                ],
                "process_incarnation": registration["process_incarnation"],
                "gpu_uuids": registration["gpu_uuids"],
                "gpu_identifiers": registration["gpu_identifiers"],
                "management_mode": "miner",
            },
        )
    _stub_registrar_run(
        monkeypatch, config, "gpu-server", ready_nvml.events, sleep=clock.sleep
    )
    http: list[str] = []

    async def register(registered_config, _keypair, _server_id):
        # As a completed register_gpu_v2 leaves it.
        registered_config.launch_reservation = None
        return dict(registration)

    class BlackholedClient:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def get(self, path, headers=None):
            http.append(f"GET {path}")
            raise httpx.ConnectError("blackholed")

        async def post(self, path, json=None, headers=None):
            http.append(f"POST {path}")
            raise httpx.ConnectError("blackholed")

    monkeypatch.setattr(
        gpu_registrar, "load_persisted_registration", lambda _c, _s: None
    )
    monkeypatch.setattr(gpu_registrar, "register_once", register)
    monkeypatch.setattr(gpu_registration_v2, "clear_client_state", lambda _c: None)
    monkeypatch.setattr(gpu_registrar, "_monotonic", lambda: clock.now)
    monkeypatch.setattr(registration_client.httpx, "AsyncClient", BlackholedClient)
    monkeypatch.setattr(registration_client, "_build_verify", lambda _config: True)
    monkeypatch.setattr(registration_client, "detect_tee_type", lambda: "tdx")
    reads = gpu_cc_state_fakes.install(monkeypatch, mode=mode, states=states)
    ready_nvml.devices = visible
    return http, reads


async def _run_on(clock):
    """run() with the virtual clock driven; a stalled clock (a loop that never sleeps again)
    fails the case after 10 s of real time instead of hanging it."""

    driver = asyncio.create_task(clock.drive())
    try:
        await asyncio.wait_for(gpu_registrar.run(), timeout=10)
    finally:
        driver.cancel()


@pytest.mark.asyncio
@pytest.mark.parametrize("lineage", _LINEAGES)
async def test_a_foreign_gpu_ends_run_within_one_guard_tick_behind_a_blackholed_validator(
    monkeypatch, ready_nvml, lineage
):
    """The validator is blackholed and NVML shows a GPU the claims do not name: the local guard
    ends run() at its first tick (60 s of virtual time), before the 300 s re-attestation
    tick, so the HTTP client is never called for a nonce."""

    clock = _VirtualClock()
    foreign = _foreign_inventory(lineage)
    http, reads = _guarded_run(
        monkeypatch,
        ready_nvml,
        clock,
        visible=lambda: list(foreign),
        lineage=lineage,
    )

    with pytest.raises(GpuRegistrarError, match=_INVENTORY_REFUSAL[lineage]):
        await _run_on(clock)

    assert clock.now == 60
    assert http == []
    assert reads == []  # the inventory compare failed before any CC-state read
    assert ready_nvml.events == ["persist", "notify"]  # the guard starts after notify


@pytest.mark.asyncio
async def test_a_lease_td_whose_gpus_changed_guest_slots_ends_run_at_the_first_guard_tick(
    monkeypatch, ready_nvml
):
    """(Per-workload lineage) The same GPUs at swapped guest slots (the UUID set is the same, the
    signed (slot, UUID) view is not): the guard ends run() at 60 s behind the blackholed
    validator, with no HTTP call and no CC-state read."""

    clock = _VirtualClock()
    claimed = _workload_inventory()
    assert len(claimed) == 2
    swapped = [(claimed[0][0], claimed[1][1]), (claimed[1][0], claimed[0][1])]
    assert sorted(uuid for _slot, uuid in swapped) == _claimed_uuids("workload")
    http, reads = _guarded_run(
        monkeypatch,
        ready_nvml,
        clock,
        visible=lambda: list(swapped),
        lineage="workload",
    )

    with pytest.raises(GpuRegistrarError, match=_INVENTORY_REFUSAL["workload"]):
        await _run_on(clock)

    assert clock.now == 60
    assert http == []
    assert reads == []
    assert ready_nvml.events == ["persist", "notify"]


@pytest.mark.asyncio
@pytest.mark.parametrize("lineage", _LINEAGES)
async def test_a_device_change_during_a_validator_outage_ends_run_at_the_next_guard_tick(
    monkeypatch, ready_nvml, lineage
):
    """The validator goes dark: the 300 s re-attestation retries inside its 900 s no-verdict grace
    (330 s, 390 s, next 450 s) while the guard keeps ticking; a GPU swapped at 400 s ends run()
    at the 420 s guard tick, not after the grace."""

    clock = _VirtualClock()
    claimed, foreign = _claimed_inventory(lineage), _foreign_inventory(lineage)
    http, reads = _guarded_run(
        monkeypatch,
        ready_nvml,
        clock,
        visible=lambda: list(claimed if clock.now < 400 else foreign),
        lineage=lineage,
    )

    with pytest.raises(GpuRegistrarError, match=_INVENTORY_REFUSAL[lineage]):
        await _run_on(clock)

    assert clock.now == 420
    assert http == ["GET /servers/gpu-server/nonce"] * 3
    # six compliant guard ticks (60..360 s) + the three local-first re-attestation checks
    assert len(reads) == 9


def _deviating_state(mode, gpu_uuids=(_CLAIMED_GPU,)):
    document = gpu_cc_state_fakes.compliant_document(mode)
    if mode == "none":
        return gpu_cc_state_fakes.state_from_document(
            {**document, "dev_tools_mode": "on"}
        )
    if mode == "protected-pcie":
        document["nvswitches"][0]["tnvl_status"] = 1
        return gpu_cc_state_fakes.state_from_document(document)
    nvle = {uuid: 1 for uuid in gpu_uuids}
    nvle[gpu_uuids[-1]] = 0
    return gpu_cc_state_fakes.state_from_document(document, nvle=nvle)


@pytest.mark.asyncio
@pytest.mark.parametrize("lineage", _LINEAGES)
@pytest.mark.parametrize(
    ("mode", "nvswitch_count"), [("none", 0), ("protected-pcie", 4), ("nvle", 0)]
)
async def test_the_local_guard_reads_the_measured_posture_and_ends_run_on_a_deviation(
    monkeypatch, ready_nvml, mode, nvswitch_count, lineage
):
    """Each guard tick reads the CC state for the measured record's mode with the claimed GPU
    UUIDs; a deviation at the second tick (DevTools on, a switch TNVL 1, NVLE 0) ends run() at
    120 s with no HTTP call."""

    clock = _VirtualClock()
    claimed, gpu_uuids = _claimed_inventory(lineage), _claimed_uuids(lineage)
    http, reads = _guarded_run(
        monkeypatch,
        ready_nvml,
        clock,
        visible=lambda: list(claimed),
        mode=mode,
        states=[
            gpu_cc_state_fakes.compliant_state(mode, gpu_uuids),
            _deviating_state(mode, tuple(gpu_uuids)),
        ],
        lineage=lineage,
    )

    with pytest.raises(GpuRegistrarError, match="local GPU guard"):
        await _run_on(clock)

    assert clock.now == 120
    assert http == []
    read = {
        "multi_gpu_mode": mode,
        "nvswitch_count": nvswitch_count,
        "gpu_uuids": gpu_uuids,
    }
    assert reads == [read, read]


def test_the_local_guard_interval_is_bounded_and_defaults_to_one_minute(tmp_path):
    from chutes_agent.config import AgentConfig

    cert = tmp_path / "server.crt"
    key = tmp_path / "server.key"
    cert.write_text("certificate")
    key.write_text("private-key")
    base = {"TLS_CERT_PATH": str(cert), "TLS_KEY_PATH": str(key)}
    assert AgentConfig(**base).gpu_local_guard_interval_seconds == 60
    for accepted in ("10", "300"):
        assert AgentConfig(
            **base, CHUTES_GPU_LOCAL_GUARD_INTERVAL_SECONDS=accepted
        ).gpu_local_guard_interval_seconds == int(accepted)
    for refused in ("9", "301", "0", "-1"):
        with pytest.raises(ValueError):
            AgentConfig(**base, CHUTES_GPU_LOCAL_GUARD_INTERVAL_SECONDS=refused)
