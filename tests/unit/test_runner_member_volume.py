"""The member volume in the placement lifecycle (``runner.py``): the signed claim, the deploy (the
volume opened and confirmed before any leaf or ``podman create``, which gets exactly the profile's
binds), the deploy ACK, claim-sized volumes, and the stop, inventory and retirement.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest
from chutes_agent import member_volume as mv
from chutes_agent import workload_credentials as wc
from chutes_agent.runner import ChuteRunner

from tests.unit.test_chute_runner_peer_env import SERVER_ID, _cpu_config
from tests.unit.test_chute_runner_signed_body import Harness, _body, _token

STORAGE_UUID = "5b0b6c47-0d0c-4e0a-9d6a-3a2b2e4c1f00"
# The real class: the tests patch ``mv.MemberVolume`` with the stand-in below.
REAL_MEMBER_VOLUME = mv.MemberVolume
MEMBER = {"storage_uuid": STORAGE_UUID, "profile_id": "gcp-member-pd-v1"}
MEMBER_CLAIMS = {
    "storage_mode": "member_volume",
    "member_volume": MEMBER,
    "default_volume_id": None,
    "storage_session_exchange_allowed": False,
}
EVIDENCE = {
    "storage_uuid": STORAGE_UUID,
    "lease_id": "lease-1",
    "luks_uuid": "6b0c5c38-6c2f-4ad5-9fa8-4f5c1c1e3a10",
    "luks_header_sha256": "a" * 64,
    "generation": 4,
    "quota_bytes": 10737418240,
    "mounted": True,
}
# The custody the guest attests for an escrow volume it reopened (``MemberVolume.custody_record``).
CUSTODY = {
    "storage_uuid": STORAGE_UUID,
    "custody": "chutes_escrow",
    "initialized": False,
    "kid": None,
    "approval_sha256": None,
    "approval_sequence": None,
    "approval_key": None,
}


def _peer_map(tmp_path):
    """The harness config's peer map path, with the file present (the harness's ``IngressPlane``
    fake replaces both writes to it: the custody record and its clear)."""
    path = tmp_path / "wg" / "peers.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{}")
    return {"WG_PEER_STATE_PATH": str(path)}


def _member_body(launch_signer, **overrides):
    return _body(
        launch_signer, token=_token(launch_signer, **MEMBER_CLAIMS), **overrides
    )


class _Volume:
    """Stands in for ``MemberVolume``: records when it opened and closed."""

    instances: list = []

    def __init__(self, harness, *, fail=None, **fields):
        self.harness = harness
        self.fields = fields
        self.fail = fail
        self.opened_after = None
        self.closed = 0
        _Volume.instances.append(self)

    async def open(self, api, quote):
        assert isinstance(api, mv.MemberVolumeApi) and callable(quote)
        self.opened_after = list(self.harness.calls)
        if self.fail is not None:
            raise self.fail

    def container_args(self):
        # The real binds of the profile (``MemberVolume.container_args``).
        geometry = self.fields.get("geometry")
        profile = (
            mv.load_profile(self.fields["profile_id"])
            if geometry is None
            else mv.load_claim_profile(
                self.fields["profile_id"], geometry["size_gb"], geometry["target"]
            )
        )
        return REAL_MEMBER_VOLUME(**self.fields, profile=profile).container_args()

    def evidence(self):
        return dict(EVIDENCE)

    def custody_record(self):
        return dict(CUSTODY)

    async def close(self):
        self.closed += 1


@pytest.fixture
def member_env(monkeypatch, tmp_path):
    """``test_chute_runner_signed_body``'s ``harness_env``: the agent's host paths in tmp_path."""
    from chutes_agent import runner as runner_mod
    from chutes_agent import runtime_resources

    monkeypatch.setattr(runner_mod, "_scratch_is_mounted", lambda _path: True)
    monkeypatch.setattr(runner_mod, "_owner_authorized_keys", lambda _user: None)
    monkeypatch.setattr(runner_mod, "JOBSSH_BRIDGE_ROOT", str(tmp_path / "jobssh"))
    monkeypatch.setattr(
        runtime_resources, "NATIVE_RUNTIME_STATE_ROOT", tmp_path / "run-native-runtime"
    )


@pytest.fixture
def volumes(monkeypatch):
    _Volume.instances = []
    monkeypatch.setattr(
        "chutes_guest_services.providers.base.compute_cert_pubkey_hash", lambda path: "5" * 64
    )
    return _Volume.instances


def _patch_volume(harness, monkeypatch, **kwargs):
    monkeypatch.setattr(
        mv, "MemberVolume", lambda **fields: _Volume(harness, **kwargs, **fields)
    )


# ------------------------------------------------------------------------- the signed claim


def test_the_launch_identity_carries_the_signed_storage_mode(
    tmp_path, attested_identity, launch_signer
):
    runner = ChuteRunner(
        _cpu_config(tmp_path, attested_identity, launch_signer), None, SERVER_ID
    )
    default = runner._verified_launch_identity(_body(launch_signer))
    assert (default["storage_mode"], default["member_volume"]) == (
        "chutefs_default",
        None,
    )
    member = runner._verified_launch_identity(_member_body(launch_signer))
    assert (member["storage_mode"], member["member_volume"]) == (
        "member_volume",
        MEMBER,
    )
    for claims in (
        {"storage_mode": None},
        {"storage_mode": "member_volume", "member_volume": None},
        {**MEMBER_CLAIMS, "storage_session_exchange_allowed": True},
        {
            **MEMBER_CLAIMS,
            "member_volume": {**MEMBER, "profile_id": "gcp-member-pd-v9"},
        },
    ):
        with pytest.raises(RuntimeError):
            runner._verified_launch_identity(
                _body(launch_signer, token=_token(launch_signer, **claims))
            )


# ------------------------------------------------------------------------- deploy


@pytest.mark.asyncio
async def test_a_member_deploy_opens_the_volume_before_issuance_and_binds_it(
    member_env, tmp_path, attested_identity, launch_signer, volumes, monkeypatch
):
    harness = Harness(tmp_path, attested_identity, launch_signer)
    _patch_volume(harness, monkeypatch)
    issued = []
    real_issue = harness.runner._issue_workload_credential

    def issue(*args, **kwargs):
        issued.append(len(volumes))
        return real_issue(*args, **kwargs)

    monkeypatch.setattr(harness.runner, "_issue_workload_credential", issue)
    result = await harness.deploy(_member_body(launch_signer))
    (volume,) = volumes
    # Runtime events: the hook that records a validator- or vault-released key before its use.
    assert callable(volume.fields.pop("on_release"))
    assert volume.fields == {
        "storage_uuid": STORAGE_UUID,
        "profile_id": "gcp-member-pd-v1",
        "config_id": "config-1",
        "server_id": SERVER_ID,
        "spki_sha256": "5" * 64,
        # A locked-down placement's binds are not idmapped.
        "idmap": False,
        # A fixed profile carries no claim geometry.
        "geometry": None,
        # Chutes holds this volume's key: no owner custody, check or key wait.
        "custody": None,
        "key_check": None,
        "key_wait": None,
    }
    # Opened after the pull and before any leaf and any podman create.
    assert any(call[1:2] == ["pull"] for call in volume.opened_after)
    assert not any(call[2:3] == ["create"] for call in volume.opened_after)
    assert issued == [1]
    podman_run = harness.podman_run()
    root = f"{mv.VOLUME_ROOT}/{STORAGE_UUID}"
    binds = [
        f"{root}/data/hermes:/app/hermes:rw,nosuid,nodev,rprivate",
        f"{root}/data/workspace:/app/workspace:rw,nosuid,nodev,rprivate",
        f"{root}/data/report-state:/app/.chutes-agent:rw,nosuid,nodev,rprivate",
    ]
    # Exactly the three binds, each after its -v; nothing else of the volume enters the container.
    assert [arg for arg in podman_run if root in arg] == binds
    assert all(podman_run[podman_run.index(bind) - 1] == "-v" for bind in binds)
    assert not any(arg.startswith("--device") for arg in podman_run)
    assert not any(
        ":U" in arg or ",U" in arg or ":z" in arg or ",z" in arg or ":Z" in arg
        for arg in binds
    )
    assert result["member_volume"] == EVIDENCE
    # The custody the guest attests is recorded for this placement once, after the open's
    # confirm (the stand-in's open returned) and before any leaf was issued.
    generation = harness.runner._statement_launches["config-1"]["placement_generation"]
    assert [
        call for call in harness.ingress.calls if call[0] == "record_volume_custody"
    ] == [("record_volume_custody", "config-1", generation, CUSTODY)]
    # A replayed deploy ACK carries the same evidence; without the volume it is refused.
    ack = await harness.runner._deployment_ack("config-1")
    assert ack["member_volume"] == EVIDENCE
    harness.runner._member_volumes.clear()
    with pytest.raises(RuntimeError, match="lost the member volume"):
        await harness.runner._deployment_ack("config-1")


@pytest.mark.asyncio
async def test_a_default_deploy_has_no_member_volume(
    member_env, tmp_path, attested_identity, launch_signer, volumes, monkeypatch
):
    harness = Harness(tmp_path, attested_identity, launch_signer)
    _patch_volume(harness, monkeypatch)
    result = await harness.deploy(_body(launch_signer))
    assert volumes == [] and "member_volume" not in result
    assert not any(
        "/run/chutes-agent/member-volumes" in arg for arg in harness.podman_run()
    )


@pytest.mark.asyncio
async def test_a_member_launch_with_private_mounts_is_refused_before_any_pull(
    member_env, tmp_path, attested_identity, launch_signer, volumes, monkeypatch
):
    harness = Harness(tmp_path, attested_identity, launch_signer)
    _patch_volume(harness, monkeypatch)
    declaration = [{"name": "data", "mount_point": "/mnt/data"}]
    token = _token(launch_signer, **MEMBER_CLAIMS, mount_declarations=declaration)
    body = _body(launch_signer, token=token, mounts=declaration)
    with pytest.raises(RuntimeError, match="no private mounts"):
        await harness.deploy(body)
    assert harness.pulls() == [] and volumes == []


@pytest.mark.asyncio
async def test_a_refused_open_starts_nothing_and_an_issuance_failure_closes_the_volume(
    member_env, tmp_path, attested_identity, launch_signer, volumes, monkeypatch
):
    harness = Harness(tmp_path, attested_identity, launch_signer)
    _patch_volume(
        harness,
        monkeypatch,
        fail=mv.MemberVolumeRefusal("member_volume_generation_stale"),
    )
    with pytest.raises(mv.MemberVolumeRefusal):
        await harness.deploy(_member_body(launch_signer))
    assert not any(call[2:3] == ["create"] for call in harness.calls)
    assert wc is not None and harness.delegation_records() == []
    second = tmp_path / "second"
    harness = Harness(second, attested_identity, launch_signer, **_peer_map(second))
    _patch_volume(harness, monkeypatch)
    monkeypatch.setattr(
        harness.runner,
        "_issue_workload_credential",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("issuance")),
    )
    with pytest.raises(RuntimeError, match="issuance"):
        await harness.deploy(_member_body(launch_signer))
    assert volumes[-1].closed == 1 and harness.runner._member_volumes == {}
    # The closed volume's custody record goes with it.
    assert ("clear_volume_custody", "config-1") in harness.ingress.calls


@pytest.mark.asyncio
async def test_a_custody_record_that_cannot_be_written_fails_the_deploy_closed(
    member_env, tmp_path, attested_identity, launch_signer, volumes, monkeypatch
):
    """chutes-provision serves a volume's custody to its owner from the guest's attested record
    (``/provision/status``): a volume whose record the peer map does not take is closed again and
    the deploy fails before any leaf.
    """
    harness = Harness(tmp_path, attested_identity, launch_signer)
    _patch_volume(harness, monkeypatch)

    async def refused(_path, config_id, generation, volume):
        harness.ingress.calls.append(("record_volume_custody", config_id))
        raise RuntimeError("member volume custody not recorded: another placement")

    monkeypatch.setattr(harness.ingress, "record_volume_custody", refused)
    issued = []
    monkeypatch.setattr(
        harness.runner,
        "_issue_workload_credential",
        lambda *a, **k: issued.append(1),
    )
    with pytest.raises(RuntimeError, match="custody not recorded"):
        await harness.deploy(_member_body(launch_signer))
    (volume,) = volumes
    assert volume.closed == 1 and harness.runner._member_volumes == {}
    assert issued == [] and not any(call[2:3] == ["create"] for call in harness.calls)


@pytest.mark.asyncio
async def test_a_deploy_over_a_missing_disk_with_the_real_volume_creates_no_container(
    member_env, tmp_path, attested_identity, launch_signer, volumes, monkeypatch
):
    """The missing-disk negative with the real ``MemberVolume`` (not the stand-in): its own
    discovery over namespaces with no member disk refuses ``member_volume_device_absent`` before any
    validator call but the refusal report; nothing is mounted, no leaf is issued, no
    ``podman create`` runs."""
    import functools

    sys_block, dev_root, mapper_root = (
        tmp_path / name for name in ("sys-block", "dev", "mapper")
    )
    for path in (sys_block, dev_root, mapper_root):
        path.mkdir()
    monkeypatch.setattr(mv, "VOLUME_ROOT", tmp_path / "member-volumes")
    monkeypatch.setattr(
        mv,
        "discover",
        functools.partial(
            mv.discover, sys_block=sys_block, dev_root=dev_root, mapper_root=mapper_root
        ),
    )
    calls = []

    class Api:
        async def nonce(self, body):
            calls.append(("nonce", body))
            return 500, None

        key = confirm = nonce

        async def refusal(self, body):
            calls.append(("refusal", body))
            return 200, {"held": True}

    async def quote(*_args):
        raise AssertionError("no quote without a device")

    monkeypatch.setattr(mv, "MemberVolumeApi", lambda config, server_id: Api())
    monkeypatch.setattr(mv, "luks_quote", quote)
    harness = Harness(tmp_path, attested_identity, launch_signer)
    with pytest.raises(mv.MemberVolumeRefusal) as refused:
        await harness.deploy(_member_body(launch_signer))
    assert refused.value.code == "member_volume_device_absent"
    assert calls == [
        (
            "refusal",
            {
                "lease_id": None,
                "storage_uuid": STORAGE_UUID,
                "code": "member_volume_device_absent",
            },
        )
    ]
    assert not any(call[2:3] == ["create"] for call in harness.calls)
    assert harness.delegation_records() == [] and harness.runner._member_volumes == {}
    assert not mv.mounted_under_root(tmp_path / "member-volumes")
    assert volumes == []  # the real class ran, not the stand-in


# ------------------------------------------------------------------------- stop and inventory


@pytest.mark.asyncio
async def test_stop_closes_the_volume_after_the_container_is_gone(
    member_env, tmp_path, attested_identity, launch_signer, volumes, monkeypatch
):
    harness = Harness(tmp_path, attested_identity, launch_signer, **_peer_map(tmp_path))
    _patch_volume(harness, monkeypatch)
    await harness.deploy(_member_body(launch_signer))
    (volume,) = volumes
    order = []
    real_close = volume.close

    async def close():
        order.append(
            ("close", [call[1] for call in harness.calls if call[1] in ("stop", "rm")])
        )
        await real_close()

    volume.close = close
    exists = iter([(0, "", ""), (1, "", "")])

    async def run(cmd, *args, **kwargs):
        harness.calls.append(list(cmd))
        if cmd[1:3] == ["container", "exists"]:
            return next(exists)
        return 0, "", ""

    monkeypatch.setattr(mv, "no_volume_open", lambda: True)
    harness.ingress.install(monkeypatch)
    # The deploy harness's runtime stand-ins have no teardown; this test's subject is the order.
    for collaborators in (
        harness.runner._native_telemetry,
        harness.runner._native_logs,
        harness.runner._runtime,
        harness.runner._egress,
        harness.runner._private_mounts,
    ):
        collaborators.clear()
    with patch("chutes_agent.runner._run", run), patch.object(
        harness.runner, "_prove_no_residue", AsyncMock(return_value=True)
    ), patch("chutes_agent.mounts.cleanup_abandoned", AsyncMock()), patch(
        "chutes_agent.egress.cleanup_abandoned", AsyncMock()
    ):
        await harness.runner.stop({"config_id": "config-1", "server_id": SERVER_ID})
    assert order == [("close", ["stop", "rm"])]
    assert volume.closed == 1 and harness.runner._member_volumes == {}
    # The closed volume's custody record goes with it.
    assert ("clear_volume_custody", "config-1") in harness.ingress.calls


@pytest.mark.asyncio
async def test_an_open_member_volume_is_residue(
    tmp_path, attested_identity, launch_signer, monkeypatch
):
    runner = ChuteRunner(
        _cpu_config(tmp_path, attested_identity, launch_signer), None, SERVER_ID
    )
    monkeypatch.setattr(mv, "no_volume_open", lambda: False)
    listed = AsyncMock(return_value=[])
    monkeypatch.setattr(runner, "_list_volumes", listed)
    assert await runner._prove_no_residue() is False
    listed.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_inventory_reports_member_volumes_or_omits_an_unreadable_list(
    tmp_path, attested_identity, launch_signer, monkeypatch
):
    runner = ChuteRunner(
        _cpu_config(tmp_path, attested_identity, launch_signer), None, SERVER_ID
    )

    async def run(cmd, *args, **kwargs):
        return 0, "", ""

    monkeypatch.setattr("chutes_agent.runner._run", run)
    monkeypatch.setattr(
        mv, "inventory", lambda: [{"storage_uuid": STORAGE_UUID, "open": True}]
    )
    status = await runner.running_status()
    assert status["member_volumes"] == [{"storage_uuid": STORAGE_UUID, "open": True}]

    def unreadable():
        raise OSError("mapper")

    monkeypatch.setattr(mv, "inventory", unreadable)
    assert "member_volumes" not in await runner.running_status()


@pytest.mark.asyncio
async def test_agent_start_closes_an_abandoned_volume(
    tmp_path, attested_identity, launch_signer, monkeypatch
):
    runner = ChuteRunner(
        _cpu_config(tmp_path, attested_identity, launch_signer), None, SERVER_ID
    )
    monkeypatch.setattr(runner, "sweep_ingress_gates", AsyncMock())
    closed = AsyncMock()
    monkeypatch.setattr(mv, "close_abandoned", closed)
    await runner.retire_interrupted_placement()
    closed.assert_awaited_once()
    closed.side_effect = RuntimeError("still open")
    await runner.retire_interrupted_placement()  # logged, never raised: the inventory reports it


# ------------------------------------------------------------------------- claim-sized

CLAIM_MEMBER = {
    "storage_uuid": STORAGE_UUID,
    "profile_id": "gcp-container-pd-v1",
    "size_gb": 50,
    "target": "/srv/data",
}
CLAIM_CLAIMS = {**MEMBER_CLAIMS, "member_volume": CLAIM_MEMBER}


def test_the_launch_identity_carries_a_claim_sized_member_volume(
    tmp_path, attested_identity, launch_signer
):
    runner = ChuteRunner(
        _cpu_config(tmp_path, attested_identity, launch_signer), None, SERVER_ID
    )
    member = runner._verified_launch_identity(
        _body(launch_signer, token=_token(launch_signer, **CLAIM_CLAIMS))
    )
    assert (member["storage_mode"], member["member_volume"]) == (
        "member_volume",
        CLAIM_MEMBER,
    )
    for claims in (
        {**CLAIM_CLAIMS, "member_volume": {**CLAIM_MEMBER, "target": "/app/workspace"}},
        {**CLAIM_CLAIMS, "member_volume": {**CLAIM_MEMBER, "size_gb": 2048}},
        {**CLAIM_CLAIMS, "member_volume": {**MEMBER, "size_gb": 50, "target": "/d"}},
    ):
        with pytest.raises(RuntimeError):
            runner._verified_launch_identity(
                _body(launch_signer, token=_token(launch_signer, **claims))
            )


@pytest.mark.asyncio
async def test_a_root_claim_launch_opens_with_its_geometry_and_binds_idmapped(
    member_env, tmp_path, attested_identity, launch_signer, volumes, monkeypatch
):
    harness = Harness(tmp_path, attested_identity, launch_signer)
    # The root placement's extra masks need the harness's /sys stand-in.
    (harness.mask_sys_root / "devices" / "pci0000:00").mkdir(parents=True)
    _patch_volume(harness, monkeypatch)
    token = _token(launch_signer, **CLAIM_CLAIMS, container_root=True, job_id="job-1")
    await harness.deploy(_body(launch_signer, token=token))
    (volume,) = volumes
    assert volume.fields["geometry"] == {"size_gb": 50, "target": "/srv/data"}
    assert volume.fields["idmap"] is True
    assert volume.fields["profile_id"] == "gcp-container-pd-v1"
    root = f"{mv.VOLUME_ROOT}/{STORAGE_UUID}"
    bind = f"{root}/data/data:/srv/data:rw,nosuid,nodev,rprivate,idmap"
    podman_run = harness.podman_run()
    assert [arg for arg in podman_run if root in arg] == [bind]
    assert podman_run[podman_run.index(bind) - 1] == "-v"
