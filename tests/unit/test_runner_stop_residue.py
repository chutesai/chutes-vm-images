"""``security_cleanup_complete`` is proven, never asserted.

The stop reports True only once no podman volume is listed and the managed-image ledger is empty
after the GC; any unproven step reports False without aborting the stop. The tests drive the real
``_stop_locked`` with a fake podman that records every argv; every root is redirected into
``tmp_path``.
"""

import asyncio
import errno
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from chutes_agent import (
    custody_recipient,
    egress,
    ingress_policy,
    member_volume,
    mounts,
)
from chutes_agent import runner as runner_module
from chutes_agent import runtime_resources
from chutes_agent.lifecycle import LifecycleJournal
from chutes_agent.runner import ChuteRunner

CONFIG = "5b3c2e9e-2c39-4f36-9f8b-1a0a8f6c2d11"
SERVER = "server-1"
IMAGE_A = "a" * 64
IMAGE_B = "b" * 64


def operation():
    return {
        "server_id": SERVER,
        "config_id": CONFIG,
        "enrollment_generation": 2,
        "placement_generation": 1,
        "operation_id": "op-1",
    }


class FakePodman:
    """A podman that records argv; knobs decide what each command answers."""

    def __init__(self):
        self.calls = []
        self.container_present = True
        self.volumes = ["anon1"]
        self.volume_ls_rc = 0
        self.volume_ls_output = None
        self.volume_rm_fails = False
        self.ps_rc = 0
        self.containers_using = []
        self.image_rm_fails = set()

    async def run(self, command, **_kwargs):
        self.calls.append(list(command))
        verb = command[1:3]
        if verb == ["container", "exists"]:
            return (0 if self.container_present else 1), "", ""
        if command[1] == "stop":
            return 0, "", ""
        if command[1] == "rm":
            self.container_present = False
            return 0, "", ""
        if verb == ["volume", "ls"]:
            if self.volume_ls_output is not None:
                return self.volume_ls_rc, self.volume_ls_output, ""
            return self.volume_ls_rc, "".join(f"{name}\n" for name in self.volumes), ""
        if verb == ["volume", "rm"]:
            if self.volume_rm_fails:
                return 125, "", "volume is in use"
            self.volumes = [name for name in self.volumes if name != command[-1]]
            return 0, "", ""
        if verb == ["ps", "-a"]:
            return (
                self.ps_rc,
                json.dumps([{"ImageID": image} for image in self.containers_using]),
                "",
            )
        if verb == ["image", "rm"]:
            if command[-1] in self.image_rm_fails:
                return 2, "", "image is in use"
            return 0, "", ""
        raise AssertionError(f"unexpected command {command}")


@pytest.fixture
def stop_harness(monkeypatch, tmp_path):
    podman = FakePodman()
    monkeypatch.setattr(runner_module, "_run", podman.run)
    monkeypatch.setattr(runner_module, "JOBSSH_BRIDGE_ROOT", str(tmp_path / "jobssh"))
    state_root = tmp_path / "native-runtime"
    monkeypatch.setattr(runtime_resources, "NATIVE_RUNTIME_STATE_ROOT", state_root)

    async def nothing(*_args, **_kwargs):
        return None

    monkeypatch.setattr(mounts, "cleanup_abandoned", nothing)
    monkeypatch.setattr(egress, "cleanup_abandoned", nothing)
    monkeypatch.setattr(ingress_policy, "enforced", lambda _config: False)
    monkeypatch.setattr(custody_recipient, "remove", lambda _config_id: None)
    monkeypatch.setattr(custody_recipient, "retire_requester_capability", nothing)

    runner = ChuteRunner.__new__(ChuteRunner)
    runner.podman = "podman"
    runner.server_id = SERVER
    runner.config = SimpleNamespace(
        chute_scratch_mount_path=str(tmp_path / "scratch"),
        chute_cache_root=str(tmp_path / "cache"),
        workload_delegation_dir=str(tmp_path / "delegations"),
        owner_store_root=str(tmp_path / "owners"),
    )
    runner._containers = {}
    runner._native_telemetry = {}
    runner._native_logs = {}
    runner._private_mounts = {}
    runner._runtime = {}
    runner._egress = {}
    runner._member_volumes = {}
    runner._statement_launches = {}
    runner._lifecycle = LifecycleJournal(tmp_path / "lifecycle.json", 2)
    runner._lifecycle.begin(operation())

    def ledger(images):
        state_root.mkdir(parents=True, exist_ok=True)
        (state_root / "images.json").write_text(json.dumps(images))

    def recorded_ledger():
        path = state_root / "images.json"
        return json.loads(path.read_text()) if path.exists() else []

    ledger([IMAGE_A, IMAGE_B])
    return SimpleNamespace(
        runner=runner, podman=podman, ledger=ledger, recorded_ledger=recorded_ledger
    )


async def _stop(harness):
    return await ChuteRunner._stop_locked(harness.runner, operation())


@pytest.mark.asyncio
async def test_a_clean_stop_proves_volumes_and_images_gone_in_order(stop_harness):
    result = await _stop(stop_harness)
    assert result["security_cleanup_complete"] is True
    assert result["container_absent"] is True and result["status"] == "stopped"
    calls = stop_harness.podman.calls
    rm = calls.index(["podman", "rm", "-f", "--volumes", f"chute-{CONFIG}"])
    first_ls = calls.index(["podman", "volume", "ls", "--quiet"])
    volume_rm = calls.index(["podman", "volume", "rm", "--force", "anon1"])
    second_ls = (
        len(calls) - 1 - calls[::-1].index(["podman", "volume", "ls", "--quiet"])
    )
    images = [
        calls.index(["podman", "image", "rm", image]) for image in (IMAGE_A, IMAGE_B)
    ]
    assert rm < first_ls < volume_rm < second_ls < min(images)
    assert stop_harness.recorded_ledger() == []
    journal = stop_harness.runner._lifecycle.state
    assert journal["last_stop"]["security_cleanup_complete"] is True
    assert journal["active"] is None


@pytest.mark.asyncio
async def test_the_agents_own_stop_is_never_reported_as_a_job_exit(
    stop_harness, monkeypatch
):
    """The placement's telemetry is marked stopping before ``podman stop`` runs, so the
    container the agent stops is not reported as a job that exited on its own."""
    telemetry = SimpleNamespace(stopping=False, close=AsyncMock())
    stop_harness.runner._native_telemetry[CONFIG] = telemetry
    seen = []
    run = stop_harness.podman.run

    async def recording(command, **kwargs):
        if command[1] == "stop":
            seen.append(telemetry.stopping)
        return await run(command, **kwargs)

    monkeypatch.setattr(runner_module, "_run", recording)
    result = await _stop(stop_harness)
    assert result["status"] == "stopped"
    assert seen == [True]
    telemetry.close.assert_awaited_once()
    assert CONFIG not in stop_harness.runner._native_telemetry


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fault",
    [
        "volume-rm-fails",
        "volume-ls-fails",
        "volume-ls-unparseable-remains",
        "image-rm-fails",
        "podman-ps-fails",
        "invalid-ledger",
    ],
)
async def test_any_unproven_step_reports_false_without_aborting_the_stop(
    stop_harness, fault
):
    podman = stop_harness.podman
    if fault == "volume-rm-fails":
        podman.volume_rm_fails = True
    elif fault == "volume-ls-fails":
        podman.volume_ls_rc = 125
    elif fault == "volume-ls-unparseable-remains":
        podman.volume_ls_output = "  \nstray-volume\n"
        podman.volume_rm_fails = True
    elif fault == "image-rm-fails":
        podman.image_rm_fails = {IMAGE_B}
    elif fault == "podman-ps-fails":
        podman.ps_rc = 125
    else:
        stop_harness.ledger(["not-an-image-id"])
    result = await _stop(stop_harness)  # never raises
    assert result["security_cleanup_complete"] is False
    assert result["container_absent"] is True and result["status"] == "stopped"
    journal = stop_harness.runner._lifecycle.state
    assert journal["active"] is None  # the placement is retired either way
    assert journal["last_stop"]["security_cleanup_complete"] is False
    if fault == "image-rm-fails":
        assert stop_harness.recorded_ledger() == [IMAGE_B]


@pytest.mark.asyncio
async def test_an_image_still_used_by_a_container_is_not_proven_gone(stop_harness):
    stop_harness.podman.containers_using = [f"sha256:{IMAGE_A}"]
    result = await _stop(stop_harness)
    assert result["security_cleanup_complete"] is False
    assert stop_harness.recorded_ledger() == [IMAGE_A]


@pytest.mark.asyncio
async def test_a_replayed_stop_heals_a_recorded_false_once_the_residue_is_gone(
    stop_harness,
):
    stop_harness.podman.image_rm_fails = {IMAGE_B}
    first = await _stop(stop_harness)
    assert first["security_cleanup_complete"] is False
    revision = first["lifecycle_revision"]
    # The fault persists: every replay returns the recorded False, nothing is rewritten.
    again = await _stop(stop_harness)
    assert again["security_cleanup_complete"] is False
    assert again["lifecycle_revision"] == revision
    # The fault clears: the next replay re-proves and records True under a bumped revision.
    stop_harness.podman.image_rm_fails = set()
    healed = await _stop(stop_harness)
    assert healed["security_cleanup_complete"] is True
    assert healed["lifecycle_revision"] == revision + 1
    journal = stop_harness.runner._lifecycle
    assert journal.state["last_stop"]["security_cleanup_complete"] is True
    assert journal.state["last_stop"]["lifecycle_revision"] == revision + 1
    # The journal's own revision moved with the healed record, so the inventory the Chutes
    # validator compares (running_status' lifecycle_revision) is at least the healed stop's
    # revision.
    assert journal.state["revision"] >= healed["lifecycle_revision"]
    reloaded = LifecycleJournal(journal.path, 2)
    assert reloaded.state["last_stop"] == journal.state["last_stop"]
    # A recorded True replays without running any proof.
    stop_harness.podman.calls.clear()
    replay = await _stop(stop_harness)
    assert replay["security_cleanup_complete"] is True
    assert not any(call[1] in ("volume", "image") for call in stop_harness.podman.calls)


@pytest.mark.asyncio
async def test_the_inventory_revision_covers_the_healed_stop(stop_harness, monkeypatch):
    stop_harness.podman.image_rm_fails = {IMAGE_B}
    await _stop(stop_harness)
    stop_harness.podman.image_rm_fails = set()
    healed = await _stop(stop_harness)
    runner = stop_harness.runner
    monkeypatch.setattr(runner_module, "_run", _inventory_runner)
    monkeypatch.setattr(
        runtime_resources, "observed_native_resources", lambda _path: {"cpu": 1}
    )
    monkeypatch.setattr(
        "chutes_guest_services.providers.base.compute_cert_pubkey_hash", lambda _path: "f" * 64
    )
    runner.config.enrollment_generation = 2
    runner.config.cert_path = "/nonexistent"
    status = await ChuteRunner._running_status_locked(runner)
    assert status["lifecycle_revision"] >= healed["lifecycle_revision"]
    assert status["last_stop"]["security_cleanup_complete"] is True


async def _inventory_runner(command, **_kwargs):
    return 0, "", ""


def test_containers_are_created_without_anonymous_image_volumes():
    import inspect

    source = inspect.getsource(ChuteRunner._deploy_fenced)
    restart = source.index('"--restart",\n            "no",')
    image_volume = source.index('"--image-volume=ignore",')
    # The user, capability and seccomp arguments come from the workload identity.
    assert restart < image_volume < source.index("cmd += identity.podman_args(")


def test_the_journal_records_the_stated_value_and_requires_it(tmp_path):
    journal = LifecycleJournal(tmp_path / "lifecycle.json", 2)
    journal.begin(operation())
    with pytest.raises(TypeError):
        journal.stopped(operation())
    with pytest.raises(TypeError):
        journal.stopped(operation(), security_cleanup_complete="yes")
    result = journal.stopped(operation(), security_cleanup_complete=False)
    assert result["security_cleanup_complete"] is False
    assert journal.state["last_stop"]["security_cleanup_complete"] is False
    healed = journal.record_cleanup_proof(operation())
    assert healed["security_cleanup_complete"] is True
    assert (
        healed["lifecycle_revision"]
        == result["lifecycle_revision"] + 1
        == journal.state["revision"]
    )
    with pytest.raises(RuntimeError, match="No recorded stop"):
        journal.record_cleanup_proof({**operation(), "config_id": "other"})


# --- no pulled image escapes the ledger ------------


@pytest.fixture
def deploy_env(monkeypatch, tmp_path):
    """test_chute_runner_signed_body's harness environment: every root the deploy touches is in
    tmp_path."""

    monkeypatch.setattr(runner_module, "_scratch_is_mounted", lambda _path: True)
    monkeypatch.setattr(runner_module, "_owner_authorized_keys", lambda _user: None)
    monkeypatch.setattr(runner_module, "JOBSSH_BRIDGE_ROOT", str(tmp_path / "jobssh"))
    monkeypatch.setattr(
        runtime_resources, "NATIVE_RUNTIME_STATE_ROOT", tmp_path / "run-native-runtime"
    )


@pytest.mark.asyncio
async def test_an_image_pulled_before_a_failing_digest_resolution_is_in_the_ledger(
    deploy_env, tmp_path, attested_identity, launch_signer
):
    """The deploy records the pulled image by its exact pinned reference before it resolves the
    digest, so a pull whose digest resolution (or any later check) fails leaves the image in the
    managed-image ledger the stop's residue proof GCs and requires empty."""

    from test_chute_runner_signed_body import IMAGE_ID, Harness, _body

    harness = Harness(tmp_path, attested_identity, launch_signer)
    harness.resolve_digest.side_effect = RuntimeError("could not resolve image digest")
    with pytest.raises(RuntimeError, match="could not resolve image digest"):
        await harness.deploy(_body(launch_signer))
    (pull,) = harness.pulls()
    inspected = [
        call[1:]
        for call in harness.calls
        if call[1:4] == ["image", "inspect", "--format"]
    ]
    assert inspected == [["image", "inspect", "--format", "{{.Id}}", pull[-1]]]
    ledger = tmp_path / "run-native-runtime" / "images.json"
    assert json.loads(ledger.read_text()) == [IMAGE_ID]


# --- an image whose identity cannot be recorded stays in custody ----

PINNED = "sha256:" + "c" * 64
REPOSITORY = "docker.io/private/image"
REFERENCE = f"{REPOSITORY}@{PINNED}"


def _launch(repository=REPOSITORY, registry="", registry_insecure=False):
    return {
        "registry": registry,
        "registry_insecure": registry_insecure,
        "container_manifest_digest": PINNED,
        "container_repository": repository,
    }


@pytest.fixture
def image_store(stop_harness, monkeypatch):
    """stop harness with a podman image store in front of its fake podman.

    ``podman pull <reference>`` makes ``IMAGE_A`` resident under that reference; the ``{{.Id}}``
    inspection answers ``store.inspect`` (rc, stdout); ``podman image rm <reference or ID>`` removes
    every name of the image it names (exit 0), exits 125 and keeps the image for a target in
    ``store.rm_fails``, and exits 1 for an image the store does not hold. ``store.ledger_at_inspect``
    is the managed-image ledger as the inspection saw it. Every other command (container, volume,
    ``ps``) goes to the stop harness's fake podman, which records every argv."""

    harness = stop_harness
    harness.ledger([])
    harness.podman.container_present = False
    harness.podman.volumes = []
    store = SimpleNamespace(
        resident={}, inspect=(0, IMAGE_A), rm_fails=set(), ledger_at_inspect=None
    )
    ordinary = harness.podman.run

    async def run(command, **kwargs):
        if command[1] == "pull":
            harness.podman.calls.append(list(command))
            store.resident[command[-1]] = IMAGE_A
            return 0, "", ""
        if command[1:4] == ["image", "inspect", "--format"]:
            harness.podman.calls.append(list(command))
            store.ledger_at_inspect = harness.recorded_ledger()
            return store.inspect[0], store.inspect[1], ""
        if command[1:3] == ["image", "rm"]:
            harness.podman.calls.append(list(command))
            target = command[-1]
            if target in store.rm_fails:
                return 125, "", "image store is unavailable"
            names = [
                name
                for name, image in store.resident.items()
                if target in (name, image)
            ]
            if not names:
                return 1, "", "image not known"
            for name in names:
                del store.resident[name]
            return 0, "", ""
        return await ordinary(command, **kwargs)

    monkeypatch.setattr(runner_module, "_run", run)
    harness.runner._ensure_login = AsyncMock()
    harness.runner._resolve_digest = AsyncMock(
        side_effect=RuntimeError("later digest failure")
    )
    harness.store = store
    return harness


def _image_removals(harness):
    return [call[3:] for call in harness.podman.calls if call[1:3] == ["image", "rm"]]


async def _failed_deploy(harness, match, launch=None):
    with pytest.raises(RuntimeError, match=match):
        await harness.runner._deploy_fenced(
            {"config_id": CONFIG}, [], launch or _launch()
        )


UNRESOLVED_IDENTITY = pytest.mark.parametrize(
    "inspection",
    [(125, ""), (0, "<no value>"), (0, ""), (0, "a" * 63)],
    ids=["inspect-fails", "not-an-id", "empty-id", "short-id"],
)


@pytest.mark.asyncio
@UNRESOLVED_IDENTITY
async def test_an_image_whose_identity_cannot_be_recorded_keeps_the_stop_from_acking_cleanup(
    image_store, inspection
):
    """The pull succeeds, the ``{{.Id}}`` inspection fails or yields no 64-hex ID. The deploy
    fails (nothing after the record runs) and the exact pinned reference stays recorded. While
    the image store refuses its removal the image is resident and the stop acknowledges
    ``security_cleanup_complete: False``."""

    harness = image_store
    harness.store.inspect = inspection
    harness.store.rm_fails = {REFERENCE}
    await _failed_deploy(harness, "Managed image identity cannot be recorded")
    harness.runner._resolve_digest.assert_not_awaited()
    assert not any(call[1] in ("create", "start") for call in harness.podman.calls)
    assert harness.store.resident == {REFERENCE: IMAGE_A}
    result = await _stop(harness)
    assert result["security_cleanup_complete"] is False
    assert result["container_absent"] is True and result["status"] == "stopped"
    assert harness.store.resident == {REFERENCE: IMAGE_A}
    assert _image_removals(harness) == [[REFERENCE]]
    assert harness.recorded_ledger() == [REFERENCE]
    journal = harness.runner._lifecycle.state
    assert journal["active"] is None
    assert journal["last_stop"]["security_cleanup_complete"] is False


@pytest.mark.asyncio
@UNRESOLVED_IDENTITY
async def test_the_stop_removes_an_unresolved_image_by_its_pinned_reference(
    image_store, inspection
):
    harness = image_store
    harness.store.inspect = inspection
    await _failed_deploy(harness, "Managed image identity cannot be recorded")
    result = await _stop(harness)
    assert _image_removals(harness) == [[REFERENCE]]
    assert harness.store.resident == {}
    assert harness.recorded_ledger() == []
    assert result["security_cleanup_complete"] is True


@pytest.mark.asyncio
async def test_a_replayed_stop_heals_once_the_reference_is_removed(image_store):
    """The heal path (``_stop_locked``'s replay branch) re-proves a recorded False;
    once ``podman image rm <reference>`` succeeds the replay records True under a new revision.
    """

    harness = image_store
    harness.store.inspect = (125, "")
    harness.store.rm_fails = {REFERENCE}
    await _failed_deploy(harness, "Managed image identity cannot be recorded")
    first = await _stop(harness)
    assert first["security_cleanup_complete"] is False
    again = await _stop(harness)  # the fault persists: the recorded False, no rewrite
    assert again["security_cleanup_complete"] is False
    assert again["lifecycle_revision"] == first["lifecycle_revision"]
    assert harness.store.resident == {REFERENCE: IMAGE_A}
    harness.store.rm_fails = set()
    healed = await _stop(harness)
    assert healed["security_cleanup_complete"] is True
    assert healed["lifecycle_revision"] == first["lifecycle_revision"] + 1
    assert harness.store.resident == {}
    assert harness.recorded_ledger() == []
    assert _image_removals(harness) == [[REFERENCE]] * 3
    last_stop = harness.runner._lifecycle.state["last_stop"]
    assert last_stop["security_cleanup_complete"] is True


@pytest.mark.asyncio
async def test_a_recorded_identifier_replaces_the_reference_and_is_removed_by_id(
    image_store,
):
    """The control: the inspection yields the ID, which is all the ledger holds afterwards; the
    stop removes the image by that ID, never by reference.
    """

    harness = image_store
    await _failed_deploy(harness, "later digest failure")
    assert harness.recorded_ledger() == [IMAGE_A]
    result = await _stop(harness)
    assert result["security_cleanup_complete"] is True
    assert _image_removals(harness) == [[IMAGE_A]]
    assert harness.store.resident == {}
    assert harness.recorded_ledger() == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "inspection, ledger_after",
    [((0, IMAGE_A), [IMAGE_A]), ((125, ""), [REFERENCE])],
    ids=["resolved", "unresolved"],
)
async def test_the_reference_is_recorded_before_the_identity_is_inspected(
    image_store, inspection, ledger_after
):
    harness = image_store
    harness.store.inspect = inspection
    with pytest.raises(RuntimeError):
        await harness.runner._deploy_fenced({"config_id": CONFIG}, [], _launch())
    (pull,) = [call for call in harness.podman.calls if call[1] == "pull"]
    assert pull[-1] == REFERENCE
    assert harness.store.ledger_at_inspect == [REFERENCE]
    assert harness.recorded_ledger() == ledger_after


@pytest.mark.asyncio
@pytest.mark.parametrize("inspect_ok", [True, False], ids=["resolved", "unresolved"])
async def test_the_record_keeps_every_other_entry(image_store, inspect_ok):
    """The record touches only its own reference: an earlier entry stays; an earlier unresolved
    copy of the same reference is resolved by a later successful inspection, never duplicated.
    """

    harness = image_store
    harness.ledger([IMAGE_B, REFERENCE])
    if not inspect_ok:
        harness.store.inspect = (125, "")
        with pytest.raises(
            RuntimeError, match="Managed image identity cannot be recorded"
        ):
            await harness.runner._record_managed_image(REFERENCE)
        assert harness.recorded_ledger() == sorted([IMAGE_B, REFERENCE])
    else:
        await harness.runner._record_managed_image(REFERENCE)
        assert harness.recorded_ledger() == sorted([IMAGE_A, IMAGE_B])


MALFORMED_ENTRIES = {
    "tag-not-pin": f"{REPOSITORY}:latest",
    "short-digest": f"{REPOSITORY}@sha256:abc",
    "uppercase-digest": f"{REPOSITORY}@sha256:{'C' * 64}",
    "other-algorithm": f"{REPOSITORY}@sha512:{'c' * 128}",
    "tag-and-digest": f"{REPOSITORY}:latest@{PINNED}",
    "option-like": f"--force@{PINNED}",
    "leading-space": f" {REFERENCE}",
    "trailing-newline": f"{REFERENCE}\n",
    "uppercase-path": f"docker.io/Private/image@{PINNED}",
    "url-scheme": f"https://{REFERENCE}",
    "empty-path-component": f"docker.io//image@{PINNED}",
    "name-over-255": f"docker.io/{'a' * 246}@{PINNED}",
    "digest-only": PINNED + "x",
    "not-a-string": 7,
    "null": None,
    "object": {"reference": REFERENCE},
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "entry", MALFORMED_ENTRIES.values(), ids=MALFORMED_ENTRIES.keys()
)
async def test_a_malformed_unresolved_entry_invalidates_the_ledger(stop_harness, entry):
    """An entry that is neither a 64-hex ID nor a well-formed pinned reference makes the
    whole ledger invalid: the proof is False and the GC removes nothing, not even the valid
    entries beside it."""

    stop_harness.ledger([IMAGE_A, REFERENCE, entry])
    result = await _stop(stop_harness)
    assert result["security_cleanup_complete"] is False
    assert not any(call[1:3] == ["image", "rm"] for call in stop_harness.podman.calls)
    assert stop_harness.recorded_ledger() == [IMAGE_A, REFERENCE, entry]


def test_the_name_bound_is_the_distribution_grammar_bound():
    assert runner_module._is_managed_image_entry(f"docker.io/{'a' * 245}@{PINNED}")
    assert not runner_module._is_managed_image_entry(f"docker.io/{'a' * 246}@{PINNED}")


@pytest.mark.asyncio
async def test_every_reference_form_the_agent_pulls_is_a_ledger_entry(stop_harness):
    """The forms ``_deploy_fenced`` builds (the localhost signing proxy's, a registry host with or
    without a port, an already-qualified repository, an unqualified one) are valid entries the GC
    removes by reference."""

    references = sorted(
        [
            f"127.0.0.1:41234/chutes/foo@{PINNED}",
            f"registry.chutes.ai/org/img@{PINNED}",
            f"registry.test:5000/prefix/a__b/c-d.e@{PINNED}",
            f"localhost:5000/x@{PINNED}",
            REFERENCE,
            f"org/img@{PINNED}",
        ]
    )
    stop_harness.ledger(references)
    result = await _stop(stop_harness)
    assert result["security_cleanup_complete"] is True
    assert [
        call[3] for call in stop_harness.podman.calls if call[1:3] == ["image", "rm"]
    ] == references
    assert stop_harness.recorded_ledger() == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "launch",
    [
        _launch(
            repository="org/img",
            registry="https://registry.test",
            registry_insecure=True,
        ),
        _launch(repository=f"docker.io/{'a' * 300}"),
    ],
    ids=["url-scheme-registry", "name-over-255"],
)
async def test_a_reference_the_ledger_cannot_hold_is_never_pulled(image_store, launch):
    harness = image_store
    await _failed_deploy(
        harness, "image reference cannot be held in managed-image custody", launch
    )
    assert not any(call[1] == "pull" for call in harness.podman.calls)
    assert harness.store.resident == {}
    assert harness.recorded_ledger() == []


# --- the pull-to-record window: the reference is recorded before the pull ---


class AgentDied(BaseException):
    """The agent process ending mid-deploy: nothing after the raise point runs in that process."""


@pytest.fixture
def pull_window(image_store, monkeypatch):
    """image store with a ``podman pull`` that can fail, die, or outlive its awaiting deploy.

    ``store.pull`` decides what the pull does: ``"ok"`` stores ``IMAGE_A`` under the reference and
    exits 0; ``"fails"`` stores nothing and exits 125; ``"dies-after-store"`` stores the image, then
    the agent dies (``AgentDied``) before the pull returns; ``"dies-before-store"``: the agent and
    its pull die before podman stored anything; ``"cancelled-after-store"`` stores the image, then
    the awaiting deploy is cancelled; ``"slow"`` runs as a separate podman process (a task) that
    stores the image (or, with ``store.slow_fails``, fails) only once ``store.pull_release`` is set;
    cancelling the awaiting deploy leaves it running, as asyncio leaves a child whose
    ``communicate()`` is cancelled. ``store.ledger_at_pull`` is the ledger as the pull saw it;
    ``store.rm_answers`` maps an ``image rm`` target to the (rc, stderr) it answers, leaving the
    store untouched."""

    harness = image_store
    store = harness.store
    store.pull = "ok"
    store.ledger_at_pull = None
    store.rm_answers = {}
    store.pull_started = asyncio.Event()
    store.pull_release = asyncio.Event()
    store.slow_fails = False
    inner = runner_module._run

    async def podman_pull(reference):
        store.pull_started.set()
        await store.pull_release.wait()
        if store.slow_fails:
            return 125, "", "manifest unknown"
        store.resident[reference] = IMAGE_A
        return 0, "", ""

    async def run(command, **kwargs):
        if command[1] == "pull":
            harness.podman.calls.append(list(command))
            store.ledger_at_pull = harness.recorded_ledger()
            reference = command[-1]
            if store.pull == "fails":
                return 125, "", "manifest unknown"
            if store.pull == "dies-before-store":
                raise AgentDied()
            if store.pull == "slow":
                return await asyncio.shield(
                    asyncio.ensure_future(podman_pull(reference))
                )
            store.resident[reference] = IMAGE_A
            if store.pull == "dies-after-store":
                raise AgentDied()
            if store.pull == "cancelled-after-store":
                raise asyncio.CancelledError()
            return 0, "", ""
        if command[1:3] == ["image", "rm"] and command[-1] in store.rm_answers:
            harness.podman.calls.append(list(command))
            rc, err = store.rm_answers[command[-1]]
            return rc, "", err
        return await inner(command, **kwargs)

    monkeypatch.setattr(runner_module, "_run", run)
    return harness


def _pulls(harness):
    return [call for call in harness.podman.calls if call[1] == "pull"]


def _deploy_call(harness):
    return harness.runner._deploy_fenced({"config_id": CONFIG}, [], _launch())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ledger_exists", [False, True], ids=["missing-ledger", "empty-ledger"]
)
@pytest.mark.parametrize("fault", ["open-enospc", "replace-eio", "save-json-enospc"])
async def test_a_failed_custody_write_fails_the_deploy_before_anything_is_pulled(
    pull_window, monkeypatch, ledger_exists, fault
):
    """The first ledger write fails (ENOSPC opening ``images.json.tmp``, EIO on its atomic
    replace, or every ``save_json`` failing): the deploy fails before ``podman pull`` runs, and the
    stop's True acknowledgement stands beside an empty image store."""

    harness = pull_window
    ledger = runtime_resources.native_runtime_state_root() / "images.json"
    temporary = ledger.with_name("images.json.tmp")
    if not ledger_exists:
        ledger.unlink()
    faulted = []
    real_open, real_replace = os.open, os.replace

    def failing_open(path, flags, *args, **kwargs):
        if Path(path) == temporary:
            faulted.append(sorted(harness.store.resident))
            raise OSError(errno.ENOSPC, "simulated tmpfs allocation failure")
        return real_open(path, flags, *args, **kwargs)

    def failing_replace(source, target, *args, **kwargs):
        if Path(target) == ledger:
            faulted.append(sorted(harness.store.resident))
            raise OSError(errno.EIO, "simulated failure before custody publication")
        return real_replace(source, target, *args, **kwargs)

    def failing_save(_path, _value):
        faulted.append(sorted(harness.store.resident))
        raise OSError(errno.ENOSPC, "simulated: no space left on the tmpfs")

    with monkeypatch.context() as patch:
        if fault == "open-enospc":
            patch.setattr(os, "open", failing_open)
        elif fault == "replace-eio":
            patch.setattr(os, "replace", failing_replace)
        else:
            patch.setattr(runtime_resources, "save_json", failing_save)
        with pytest.raises(OSError, match="simulated"):
            await _deploy_call(harness)
    assert faulted == [[]]  # the one write attempted, with nothing resident
    assert _pulls(harness) == []
    assert harness.store.resident == {}
    assert ledger.exists() is ledger_exists
    assert harness.recorded_ledger() == []
    harness.runner._resolve_digest.assert_not_awaited()
    assert not any(call[1] in ("create", "start") for call in harness.podman.calls)
    result = await _stop(harness)
    assert result["security_cleanup_complete"] is True
    assert harness.store.resident == {}
    assert _image_removals(harness) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "earlier, at_pull, after",
    [
        ([], [REFERENCE], [IMAGE_A]),
        ([IMAGE_B], [IMAGE_B, REFERENCE], [IMAGE_A, IMAGE_B]),
    ],
    ids=["empty-ledger", "other-entry"],
)
async def test_the_reference_is_durably_recorded_before_the_pull_starts(
    pull_window, monkeypatch, earlier, at_pull, after
):
    """The pull sees its reference in the ledger; the inspection replaces it by the ID
    without any other write: one write before the pull, one after the inspection."""

    harness = pull_window
    harness.ledger(earlier)
    writes = []
    real_save = runtime_resources.save_json

    def recording_save(path, value):
        writes.append(list(value))
        real_save(path, value)

    monkeypatch.setattr(runtime_resources, "save_json", recording_save)
    await _failed_deploy(harness, "later digest failure")
    assert harness.store.ledger_at_pull == at_pull
    assert harness.store.ledger_at_inspect == at_pull
    assert writes == [at_pull, after]
    assert harness.recorded_ledger() == after


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pull, resident",
    [
        ("dies-after-store", {REFERENCE: IMAGE_A}),
        ("cancelled-after-store", {REFERENCE: IMAGE_A}),
        ("dies-before-store", {}),
    ],
)
async def test_a_pull_the_agent_never_saw_finish_is_removed_before_the_ack(
    pull_window, pull, resident
):
    """A deploy cancelled during the pull, or the agent dying after podman stored the image or
    while it was pulling: the reference was recorded before the pull, so after the agent restarts
    the stop removes the image by that reference (or podman proves nothing was stored under it) and
    acks True only then."""

    harness = pull_window
    harness.store.pull = pull
    with pytest.raises((AgentDied, asyncio.CancelledError)):
        await _deploy_call(harness)
    assert harness.store.resident == resident
    assert harness.recorded_ledger() == [REFERENCE]
    harness.runner._resolve_digest.assert_not_awaited()
    assert not any(call[1] in ("create", "start") for call in harness.podman.calls)
    # The restarted agent: only the tmpfs state (ledger, journal) survives the process.
    harness.runner._lifecycle = LifecycleJournal(harness.runner._lifecycle.path, 2)
    result = await _stop(harness)
    assert _image_removals(harness) == [[REFERENCE]]
    assert harness.store.resident == {}
    assert harness.recorded_ledger() == []
    assert result["security_cleanup_complete"] is True
    assert (
        harness.runner._lifecycle.state["last_stop"]["security_cleanup_complete"]
        is True
    )


@pytest.mark.asyncio
async def test_a_reference_left_by_a_dead_pull_keeps_the_ack_false_until_its_image_is_removed(
    pull_window,
):
    """The stop acks True only after the image is gone: while ``podman image rm <reference>``
    fails the ack is False with the image resident; a replayed stop heals once it succeeds (the
    heal path)."""

    harness = pull_window
    harness.store.pull = "dies-after-store"
    with pytest.raises(AgentDied):
        await _deploy_call(harness)
    harness.store.rm_fails = {REFERENCE}
    first = await _stop(harness)
    assert first["security_cleanup_complete"] is False
    assert harness.store.resident == {REFERENCE: IMAGE_A}
    assert harness.recorded_ledger() == [REFERENCE]
    harness.store.rm_fails = set()
    healed = await _stop(harness)
    assert healed["security_cleanup_complete"] is True
    assert healed["lifecycle_revision"] == first["lifecycle_revision"] + 1
    assert harness.store.resident == {}
    assert harness.recorded_ledger() == []
    assert _image_removals(harness) == [[REFERENCE]] * 2


@pytest.mark.asyncio
async def test_a_failed_pull_leaves_the_reference_which_podman_proves_absent(
    pull_window,
):
    """A failed pull fails the deploy with its reference recorded and nothing resident; the
    stop's ``podman image rm <reference>`` answers "image not known" (exit 1), the entry is dropped
    and the stop acks True."""

    harness = pull_window
    harness.store.pull = "fails"
    await _failed_deploy(harness, "podman pull .* failed: manifest unknown")
    harness.runner._resolve_digest.assert_not_awaited()
    assert harness.store.resident == {}
    assert harness.recorded_ledger() == [REFERENCE]
    result = await _stop(harness)
    assert _image_removals(harness) == [[REFERENCE]]
    assert harness.recorded_ledger() == []
    assert result["security_cleanup_complete"] is True


REMOVAL_FAILURES = {
    "in-use": (2, "Error: image used by 0123abcd: image is in use by a container"),
    "other": (125, "Error: image store is unavailable"),
    "layer-not-known": (1, "Error: layer not known"),
    "exit-1-without-message": (1, ""),
    "not-known-with-exit-125": (125, f"Error: {REFERENCE}: image not known"),
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer", REMOVAL_FAILURES.values(), ids=REMOVAL_FAILURES.keys()
)
async def test_any_other_removal_failure_keeps_the_reference_and_the_ack_false(
    pull_window, answer
):
    """Only exit 1 with "image not known" proves absence. "Image in use", any other exit,
    exit 1 for another cause (an unknown layer) or without podman's message keep the entry: the
    image stays resident, the ack is False."""

    harness = pull_window
    harness.store.pull = "dies-after-store"
    with pytest.raises(AgentDied):
        await _deploy_call(harness)
    harness.store.rm_answers = {REFERENCE: answer}
    result = await _stop(harness)
    assert _image_removals(harness) == [[REFERENCE]]
    assert result["security_cleanup_complete"] is False
    assert harness.store.resident == {REFERENCE: IMAGE_A}
    assert harness.recorded_ledger() == [REFERENCE]


@pytest.mark.asyncio
async def test_an_image_id_is_never_read_as_absent(stop_harness, monkeypatch):
    """The control: the "image not known" reading applies to pinned references only; an image ID
    whose removal exits 1 stays recorded.
    """

    stop_harness.ledger([IMAGE_A])
    ordinary = runner_module._run

    async def run(command, **kwargs):
        if command[1:3] == ["image", "rm"]:
            stop_harness.podman.calls.append(list(command))
            return 1, "", f"Error: {command[-1]}: image not known"
        return await ordinary(command, **kwargs)

    monkeypatch.setattr(runner_module, "_run", run)
    result = await _stop(stop_harness)
    assert result["security_cleanup_complete"] is False
    assert stop_harness.recorded_ledger() == [IMAGE_A]


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["stores", "fails"])
async def test_a_deploy_cancelled_mid_pull_holds_the_lifecycle_lock_until_podman_exits(
    pull_window, outcome
):
    """Asyncio leaves podman running when the awaiting deploy is cancelled, so the cancelled
    deploy keeps the lifecycle lock until the pull has ended; the stop waiting on that lock then
    removes whatever the pull stored and acks True with the store empty."""

    harness = pull_window
    store = harness.store
    store.pull = "slow"
    store.slow_fails = outcome == "fails"
    runner = harness.runner
    runner._lifecycle_lock = asyncio.Lock()

    async def locked_deploy():
        async with runner._lifecycle_lock:  # deploy()'s _deploy_lock is this lock
            await _deploy_call(harness)

    deploy = asyncio.create_task(locked_deploy())
    stop = None
    try:
        await asyncio.wait_for(store.pull_started.wait(), 5)
        deploy.cancel()
        stop = asyncio.create_task(runner.stop(operation()))
        for _ in range(50):
            await asyncio.sleep(0)
        assert not deploy.done()  # still waiting for podman, under the lock
        assert not stop.done()  # the stop waits for the lock
        assert _image_removals(harness) == []
        store.pull_release.set()  # podman finishes and exits
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(deploy, 5)
        result = await asyncio.wait_for(stop, 5)
    finally:
        store.pull_release.set()
        for task in (deploy, stop):
            if task is not None and not task.done():
                task.cancel()
    assert result["security_cleanup_complete"] is True
    assert _image_removals(harness) == [[REFERENCE]]
    assert store.resident == {}
    assert harness.recorded_ledger() == []
    assert not any(call[1] in ("create", "start") for call in harness.podman.calls)


INVALID_LEDGERS = {
    "invalid-entry": ["not-an-image-id"],
    "unhashable-entry": [["corrupt"]],
    "not-a-list": {"images": []},
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content", INVALID_LEDGERS.values(), ids=INVALID_LEDGERS.keys()
)
async def test_an_invalid_ledger_takes_no_new_custody_and_nothing_is_pulled(
    pull_window, content
):
    """With the strict ledger: the pre-pull record refuses an invalid ledger (the GC's own check
    and message) before anything is pulled, and leaves it untouched; every later proof is False.
    """

    harness = pull_window
    harness.ledger(content)
    await _failed_deploy(harness, "Managed image custody ledger is invalid")
    assert _pulls(harness) == []
    assert harness.store.resident == {}
    assert harness.recorded_ledger() == content
    result = await _stop(harness)
    assert result["security_cleanup_complete"] is False


# The stop unmounts and closes the placement's member volume
# once its container is gone and before it proves cleanup; one that stays open is residue.


def _member_volume(harness, monkeypatch, *, closes=True):
    """Registers a member volume for the placement; ``no_volume_open`` is true once it closed."""
    state = {"open": True, "calls_at_close": None}

    async def close():
        state["calls_at_close"] = list(harness.podman.calls)
        if not closes:
            raise RuntimeError("target is busy")
        state["open"] = False

    harness.runner._member_volumes[CONFIG] = SimpleNamespace(close=close)
    monkeypatch.setattr(member_volume, "no_volume_open", lambda: not state["open"])
    return state


@pytest.mark.asyncio
async def test_the_stop_closes_the_member_volume_before_it_proves_cleanup(
    stop_harness, monkeypatch
):
    state = _member_volume(stop_harness, monkeypatch)
    result = await _stop(stop_harness)
    assert result["security_cleanup_complete"] is True
    # Closed after the container's removal was proven, before any residue listing.
    before = state["calls_at_close"]
    assert ["podman", "rm", "-f", "--volumes", f"chute-{CONFIG}"] in before
    assert before[-1] == ["podman", "container", "exists", f"chute-{CONFIG}"]
    assert ["podman", "volume", "ls", "--quiet"] not in before
    assert ["podman", "volume", "ls", "--quiet"] in stop_harness.podman.calls
    assert stop_harness.runner._member_volumes == {}


@pytest.mark.asyncio
async def test_a_member_volume_that_stays_open_reports_cleanup_false(
    stop_harness, monkeypatch
):
    _member_volume(stop_harness, monkeypatch, closes=False)
    result = await _stop(stop_harness)  # never raises
    assert result["security_cleanup_complete"] is False
    assert result["container_absent"] is True and result["status"] == "stopped"
    assert CONFIG in stop_harness.runner._member_volumes
    journal = stop_harness.runner._lifecycle.state
    assert journal["active"] is None
    assert journal["last_stop"]["security_cleanup_complete"] is False


@pytest.mark.asyncio
async def test_the_stop_closes_an_abandoned_member_mapping(stop_harness, monkeypatch):
    """Any member mapping left (a crypt target, or only its ``_dif`` target after an
    interrupted open or close) is closed at the stop."""
    closed = AsyncMock()
    monkeypatch.setattr(
        member_volume,
        "member_mappings",
        lambda: ["5b0b6c47-0d0c-4e0a-9d6a-3a2b2e4c1f00"],
    )
    monkeypatch.setattr(member_volume, "close_abandoned", closed)
    monkeypatch.setattr(member_volume, "no_volume_open", lambda: True)
    result = await _stop(stop_harness)
    closed.assert_awaited_once()
    assert result["security_cleanup_complete"] is True


# Podman stages a pull's blobs in container_images_* under the scratch's tmp (outside
# the graph root) and removes them when the pull ends; a pull killed with the agent leaves them. The
# GC (deploy and stop, under the lifecycle lock, no pull running) removes them without following
# symlinks, and the stop's proof is False while any remains.
def _staging(harness):
    staging = Path(harness.runner.config.chute_scratch_mount_path) / "tmp"
    staging.mkdir(parents=True)
    killed = staging / "container_images_storage1335557493"
    killed.mkdir()
    (killed / "10").write_bytes(b"blob")
    return staging


@pytest.mark.asyncio
async def test_a_killed_pulls_staging_is_removed_before_the_stop_proves_cleanup(
    stop_harness, tmp_path
):
    staging = _staging(stop_harness)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep").write_text("x")
    (staging / "container_images_link").symlink_to(outside, target_is_directory=True)
    (staging / "container_images_file").write_text("x")
    (staging / "unrelated").write_text("x")
    # Podman's intermediate root mount point of a container-root container is not staging.
    (staging / "intermediate-mountpoint-0.0").mkdir()
    result = await _stop(stop_harness)
    assert result["security_cleanup_complete"] is True
    assert sorted(path.name for path in staging.iterdir()) == [
        "intermediate-mountpoint-0.0",
        "unrelated",
    ]
    # The symlink was removed, never followed.
    assert (outside / "keep").read_text() == "x"


@pytest.mark.asyncio
async def test_staging_that_cannot_be_removed_keeps_the_proof_false(
    stop_harness, monkeypatch
):
    _staging(stop_harness)
    monkeypatch.setattr(runner_module.shutil, "rmtree", lambda _path: None)
    result = await _stop(stop_harness)  # never raises
    assert result["security_cleanup_complete"] is False
    assert result["container_absent"] is True and result["status"] == "stopped"


@pytest.mark.asyncio
async def test_the_gc_clears_staging_even_without_a_ledger(stop_harness):
    staging = _staging(stop_harness)
    (runtime_resources.NATIVE_RUNTIME_STATE_ROOT / "images.json").unlink()
    await ChuteRunner._garbage_collect_managed_images(stop_harness.runner)
    assert list(staging.iterdir()) == []
    assert not stop_harness.podman.calls  # no ledger: no podman call


@pytest.mark.asyncio
async def test_the_pre_pull_image_gc_fails_while_staging_remains(
    stop_harness, monkeypatch
):
    """The image GC a deploy runs before any pull refuses while image-copy staging remains."""
    _staging(stop_harness)
    monkeypatch.setattr(runner_module.shutil, "rmtree", lambda _path: None)
    with pytest.raises(RuntimeError, match="image-copy staging entries remain"):
        await ChuteRunner._garbage_collect_managed_images(stop_harness.runner)


@pytest.mark.asyncio
async def test_a_cancelled_gc_keeps_the_lock_until_its_cleanup_thread_returns(
    stop_harness, monkeypatch
):
    """A cancelled ``to_thread`` await would release the lifecycle lock while the
    cleanup thread still scans, beside the next holder's staging pull."""
    import threading

    started, release, order = threading.Event(), threading.Event(), []

    def slow_cleanup(_directory):
        started.set()
        release.wait(5)
        order.append("cleanup-returned")

    monkeypatch.setattr(runner_module, "_clear_image_copy_staging", slow_cleanup)
    gc = asyncio.ensure_future(
        ChuteRunner._garbage_collect_managed_images(stop_harness.runner)
    )
    await asyncio.to_thread(started.wait, 5)
    gc.cancel()
    await asyncio.sleep(0.05)
    assert (
        not gc.done()
    )  # still holding the caller (and its lock) while the thread runs
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await gc
    assert order == ["cleanup-returned"]
    assert not stop_harness.podman.calls  # the cancelled GC went no further


@pytest.mark.asyncio
@pytest.mark.parametrize("linked", ["scratch", "tmp"])
async def test_a_symlinked_staging_path_is_refused_not_followed(
    stop_harness, tmp_path, linked
):
    scratch = Path(stop_harness.runner.config.chute_scratch_mount_path)
    elsewhere = tmp_path / "elsewhere"
    (elsewhere / "tmp" / "container_images_x").mkdir(parents=True)
    if linked == "scratch":
        scratch.parent.mkdir(parents=True, exist_ok=True)
        scratch.symlink_to(elsewhere, target_is_directory=True)
    else:
        scratch.mkdir(parents=True)
        (scratch / "tmp").symlink_to(elsewhere / "tmp", target_is_directory=True)
    with pytest.raises(RuntimeError, match="is a symlink"):
        await ChuteRunner._garbage_collect_managed_images(stop_harness.runner)
    assert (elsewhere / "tmp" / "container_images_x").is_dir()
    result = await _stop(stop_harness)
    assert result["security_cleanup_complete"] is False


@pytest.mark.asyncio
async def test_staging_that_remains_fails_the_deploy_before_resources_or_the_pull(
    stop_harness, monkeypatch
):
    _staging(stop_harness)
    monkeypatch.setattr(runner_module.shutil, "rmtree", lambda _path: None)
    runner = stop_harness.runner
    runner._chute_cache_dir = lambda _config_id: None
    runner._verified_launch_identity = lambda _data: dict(operation())

    def never(*_args, **_kwargs):
        raise AssertionError("reached past the GC")

    monkeypatch.setattr(runtime_resources, "RuntimeResources", never)
    monkeypatch.setattr(runner_module, "_pull_to_completion", never)
    with pytest.raises(RuntimeError, match="image-copy staging entries remain"):
        await ChuteRunner._deploy_one(runner, {"config_id": CONFIG})
