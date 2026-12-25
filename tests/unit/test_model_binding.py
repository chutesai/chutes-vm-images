"""Model binding on the guest: chutes-model-manifest/v1 (the shared module), the ``model`` runtime
event and its rules, and the agent's load-time check that extends it."""

import asyncio
import hashlib
import os
from pathlib import Path

import pytest
from chutes_agent import model_check, runtime_events_agent
from chutes_guest_common import model_manifest as mm
from chutes_guest_common import runtime_event_log as log
from chutes_guest_common import runtime_events as rt
from test_runtime_event_log import BOOT_RTMR3, launch, make_store, ready, verified

ROOT = Path(__file__).resolve().parents[2]
REPO = "chutes-test/tiny"
REVISION = "0123456789abcdef0123456789abcdef01234567"
# The golden vector every copy of the module must reproduce (sha256sum of the canonical bytes).
GOLDEN_DIGEST = "7e82cbf906c8d5a89293d48b8104c68c4d4e1b6cafe89647daa6f56d37528e3f"
FILES = {"config.json": b'{"a":1}\n', "model.safetensors": b"\x00" * 16}


def write_local_dir(root: Path, files=FILES) -> Path:
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return root


def write_hf_cache(hub: Path, files=FILES, repo=REPO, revision=REVISION) -> tuple[Path, Path]:
    """The Hugging Face hub cache layout: snapshot links into the repository's blobs."""
    snapshot, blobs = mm.hf_cache_snapshot(hub, repo, revision)
    blobs.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        etag = hashlib.sha256(data).hexdigest()
        (blobs / etag).write_bytes(data)
        link = snapshot / name
        link.parent.mkdir(parents=True, exist_ok=True)
        depth = len(Path(name).parts) + 1
        os.symlink("/".join([".."] * depth + ["blobs", etag]), link)
    return snapshot, blobs


def declared(digest=GOLDEN_DIGEST, repo=REPO, revision=REVISION):
    return {"repo_id": repo, "revision": revision, "manifest_sha256": digest}


# --- chutes-model-manifest/v1 ---------------------------------------------------------------------


def test_the_golden_vector(tmp_path):
    document = mm.compute_manifest(write_local_dir(tmp_path), REPO, REVISION)
    assert document == {
        "schema": "chutes-model-manifest/v1",
        "repo_id": REPO,
        "revision": REVISION,
        "files": [
            {
                "path": "config.json",
                "size": 8,
                "sha256": "e346432021b04179518d9614f3560ccd71354a4ee101ddcb893d6959a9d6301c",
            },
            {
                "path": "model.safetensors",
                "size": 16,
                "sha256": "374708fff7719dd5979ec875d56cd2286f6d3cf7ec317a3b25632aab28ec37bb",
            },
        ],
    }
    assert mm.manifest_digest(document) == GOLDEN_DIGEST
    assert mm.manifest_digest(document) == hashlib.sha256(
        b"chutes-model-manifest/v1\0" + mm.canonical(document)
    ).hexdigest()
    assert mm.totals(document) == {"files": 2, "bytes": 24}


def test_the_hf_cache_layout_hashes_the_blobs_the_links_name(tmp_path):
    snapshot, blobs = write_hf_cache(tmp_path / "hub", {**FILES, "sub/dir/tok.json": b"t"})
    document = mm.compute_manifest(snapshot, REPO, REVISION, blobs_root=blobs)
    assert [item["path"] for item in document["files"]] == [
        "config.json",
        "model.safetensors",
        "sub/dir/tok.json",
    ]
    two = mm.compute_manifest(snapshot, REPO, REVISION, blobs_root=blobs, max_workers=1)
    assert two == document


def test_a_link_is_refused_without_a_blob_directory(tmp_path):
    snapshot, _blobs = write_hf_cache(tmp_path / "hub")
    with pytest.raises(mm.ModelManifestError) as refused:
        mm.compute_manifest(snapshot, REPO, REVISION)
    assert refused.value.code == "model_unreadable"


@pytest.mark.parametrize("target", ["/etc/passwd", "../../../../outside", "../../blobs/x/y"])
def test_a_link_outside_the_blobs_is_refused(tmp_path, target):
    snapshot, blobs = write_hf_cache(tmp_path / "hub")
    (tmp_path / "outside").write_bytes(b"x")
    os.symlink(target, snapshot / "outside.bin")
    with pytest.raises(mm.ModelManifestError) as refused:
        mm.compute_manifest(snapshot, REPO, REVISION, blobs_root=blobs)
    assert refused.value.code == "model_unreadable"


def test_a_linked_directory_is_refused(tmp_path):
    root = write_local_dir(tmp_path / "snap")
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "elsewhere" / "w.bin").write_bytes(b"w")
    os.symlink(tmp_path / "elsewhere", root / "linked")
    with pytest.raises(mm.ModelManifestError) as refused:
        mm.compute_manifest(root, REPO, REVISION)
    assert refused.value.code == "model_unreadable"


def test_local_dir_metadata_is_left_out_only_when_asked(tmp_path):
    root = write_local_dir(tmp_path)
    write_local_dir(tmp_path / ".cache" / "huggingface", {"download/x.metadata": b"m"})
    with_metadata = mm.compute_manifest(root, REPO, REVISION)
    without = mm.compute_manifest(root, REPO, REVISION, skip_local_dir_metadata=True)
    assert len(with_metadata["files"]) == 3
    assert mm.manifest_digest(without) == GOLDEN_DIGEST


@pytest.mark.parametrize(
    "change, kind",
    [
        ({"model.safetensors": b"\x01" * 16}, "changed"),
        ({"extra.bin": b"e"}, "extra"),
    ],
)
def test_verify_refuses_files_that_differ(tmp_path, change, kind):
    expected = mm.compute_manifest(write_local_dir(tmp_path / "a"), REPO, REVISION)
    root = write_local_dir(tmp_path / "b", {**FILES, **change})
    with pytest.raises(mm.ModelManifestError) as refused:
        mm.verify_snapshot(
            root, REPO, REVISION, expected_sha256=GOLDEN_DIGEST, expected_document=expected
        )
    assert refused.value.code == "model_mismatch"
    assert list(refused.value.differences) == [kind]


def test_verify_refuses_a_missing_file_and_another_commit(tmp_path):
    expected = mm.compute_manifest(write_local_dir(tmp_path / "a"), REPO, REVISION)
    root = write_local_dir(tmp_path / "b", {"config.json": FILES["config.json"]})
    with pytest.raises(mm.ModelManifestError) as refused:
        mm.verify_snapshot(
            root, REPO, REVISION, expected_sha256=GOLDEN_DIGEST, expected_document=expected
        )
    assert refused.value.differences == {"missing": ["model.safetensors"]}
    with pytest.raises(mm.ModelManifestError) as other:
        mm.verify_snapshot(write_local_dir(tmp_path / "a"), REPO, "f" * 40, expected_sha256=GOLDEN_DIGEST)
    assert other.value.code == "model_mismatch"


def test_verify_passes_and_refuses_an_expected_document_of_another_digest(tmp_path):
    root = write_local_dir(tmp_path)
    document = mm.verify_snapshot(root, REPO, REVISION, expected_sha256=GOLDEN_DIGEST)
    assert mm.manifest_digest(document) == GOLDEN_DIGEST
    with pytest.raises(mm.ModelManifestError) as refused:
        mm.verify_snapshot(
            root, REPO, REVISION, expected_sha256="00" * 32, expected_document=document
        )
    assert refused.value.code == "manifest_invalid"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.update(schema="chutes-model-manifest/v2"),
        lambda d: d.update(revision="main"),
        lambda d: d.update(repo_id="a/b/c"),
        lambda d: d.update(repo_id="a/../b"),
        lambda d: d.update(files=[]),
        lambda d: d.update(files=list(reversed(d["files"]))),
        lambda d: d.update(files=[d["files"][0], d["files"][0]]),
        lambda d: d["files"][0].update(path="../config.json"),
        lambda d: d["files"][0].update(path="/config.json"),
        lambda d: d["files"][0].update(path="a//b"),
        lambda d: d["files"][0].update(size=-1),
        lambda d: d["files"][0].update(size=True),
        lambda d: d["files"][0].update(sha256="AB" * 32),
        lambda d: d["files"][0].update(extra=1),
        lambda d: d.update(extra=1),
    ],
)
def test_validate_refuses_every_malformed_manifest(tmp_path, mutate):
    document = mm.compute_manifest(write_local_dir(tmp_path), REPO, REVISION)
    mutate(document)
    with pytest.raises(mm.ModelManifestError) as refused:
        mm.manifest_digest(document)
    assert refused.value.code == "manifest_invalid"


def test_a_namespace_less_repository_id_is_a_repository_id():
    assert mm.validate_repo_id("gpt2") == "gpt2"
    snapshot, blobs = mm.hf_cache_snapshot("/c/hub", "gpt2", REVISION)
    assert snapshot == Path("/c/hub/models--gpt2/snapshots") / REVISION
    assert blobs == Path("/c/hub/models--gpt2/blobs")


def test_the_manifest_module_is_a_standard_library_byte_copy():
    ours = ROOT / "src/chutes-guest-common/chutes_guest_common/model_manifest.py"
    theirs = ROOT / "external/chutes-attest/chutes_attest/model_manifest.py"
    if theirs.is_file():
        assert ours.read_bytes() == theirs.read_bytes()
    text = ours.read_text(encoding="utf-8")
    assert "import chutes" not in text and "from chutes" not in text


# --- the model runtime event ----------------------------------------------------------------------


def model_event(config_id="cfg-1", **changes):
    return {"config_id": config_id, **declared(), **changes}


def placed(tmp_path):
    store, backend = make_store(tmp_path)
    store.extend(rt.AGENT_READY, ready())
    store.extend(rt.PLACEMENT, runtime_events_agent.placement_body(launch(), "srv"))
    return store, backend


def test_a_model_of_the_open_placement_replays_and_matches(tmp_path):
    store, backend = placed(tmp_path)
    store.extend(rt.MODEL, model_event())
    state = verified(store, backend)
    assert state.models == [model_event()]
    assert state.summary()["models"] == [model_event()]
    assert rt.check_models(state, [declared()]) == [model_event()]
    assert backend.value != BOOT_RTMR3


@pytest.mark.parametrize(
    "expected, code",
    [
        ([declared(digest="00" * 32)], "model_mismatch"),
        ([declared(), declared(repo="chutes-test/draft")], "model_mismatch"),
        ([], "model_mismatch"),
    ],
)
def test_check_models_requires_exactly_the_expected_set(tmp_path, expected, code):
    store, backend = placed(tmp_path)
    store.extend(rt.MODEL, model_event())
    with pytest.raises(rt.RuntimeEventsRefused) as refused:
        rt.check_models(verified(store, backend), expected)
    assert refused.value.code == code


def test_check_models_refuses_a_placement_that_checked_none(tmp_path):
    store, backend = placed(tmp_path)
    with pytest.raises(rt.RuntimeEventsRefused) as refused:
        rt.check_models(verified(store, backend), [declared()])
    assert refused.value.code == "model_missing"
    assert rt.check_models(verified(store, backend), []) == []


def test_check_models_refuses_without_an_open_placement(tmp_path):
    store, backend = placed(tmp_path)
    store.extend(rt.MODEL, model_event())
    store.close_placement("cfg-1", "stop")
    state = verified(store, backend)
    assert state.models == []
    with pytest.raises(rt.RuntimeEventsRefused) as refused:
        rt.check_models(state, [declared()])
    assert refused.value.code == "placement_missing"


def test_check_models_refuses_its_expectation_malformed(tmp_path):
    store, backend = placed(tmp_path)
    state = verified(store, backend)
    with pytest.raises(ValueError):
        rt.check_models(state, [{**declared(), "extra": 1}])
    with pytest.raises(ValueError):
        rt.check_models(state, [declared(), declared()])


def test_a_model_without_or_beside_the_open_placement_is_refused(tmp_path):
    store, backend = make_store(tmp_path)
    store.extend(rt.AGENT_READY, ready())
    store.extend(rt.MODEL, model_event())
    with pytest.raises(rt.RuntimeEventsRefused) as refused:
        verified(store, backend)
    assert refused.value.code == "model_foreign"

    other, other_backend = placed(tmp_path / "other")
    other.extend(rt.MODEL, model_event(config_id="cfg-2"))
    with pytest.raises(rt.RuntimeEventsRefused) as foreign:
        verified(other, other_backend)
    assert foreign.value.code == "model_foreign"


def test_one_model_is_recorded_once_per_placement(tmp_path):
    store, backend = placed(tmp_path)
    store.extend(rt.MODEL, model_event())
    store.extend(rt.MODEL, model_event(manifest_sha256="11" * 32))
    with pytest.raises(rt.RuntimeEventsRefused) as refused:
        verified(store, backend)
    assert refused.value.code == "model_duplicate"


def test_an_agent_restart_drops_the_interrupted_placements_models(tmp_path):
    store, backend = placed(tmp_path)
    store.extend(rt.MODEL, model_event())
    store.extend(rt.AGENT_READY, ready())
    state = verified(store, backend)
    assert state.current is None and state.interrupted is not None and state.models == []


@pytest.mark.parametrize(
    "changes",
    [
        {"revision": "main"},
        {"repo_id": "a/b/c"},
        {"repo_id": "a/../b"},
        {"repo_id": "a--b/c"},
        {"manifest_sha256": "AB" * 32},
        {"config_id": "/bad"},
        {"extra": 1},
    ],
)
def test_a_malformed_model_body_is_refused(changes):
    with pytest.raises(rt.RuntimeEventsRefused) as refused:
        rt.validate_body(rt.MODEL, model_event(**changes))
    assert refused.value.code == "event_log_invalid"


def test_a_log_with_a_model_parses_only_with_its_exact_digest(tmp_path):
    store, backend = placed(tmp_path)
    store.extend(rt.MODEL, model_event())
    document = store.document()
    document["events"][-1]["digest"] = "00" * 48
    with pytest.raises(rt.RuntimeEventsRefused) as refused:
        rt.parse_log(document, register="rtmr3", baseline=BOOT_RTMR3.hex())
    assert refused.value.code == "event_log_invalid"


# --- the agent's load-time check ------------------------------------------------------------------


def test_signed_models_reads_the_exact_claim():
    assert model_check.signed_models({}) == []
    assert model_check.signed_models({"models": [declared()]}) == [declared()]


@pytest.mark.parametrize(
    "claim",
    [
        [],
        "x",
        [declared()] * 2,
        [declared(repo=f"o/m{i}") for i in range(5)],
        [{**declared(), "extra": 1}],
        [declared(revision="main")],
        [declared(repo="a/b/c")],
        [declared(digest="AB" * 32)],
        # Signed in the validator's order: by repository, then commit.
        [declared(repo="o/b"), declared(repo="o/a")],
        [declared(revision="f" * 40), declared(revision="0" * 40)],
        # One repository once: two commits of it would share its cache directory.
        [declared(revision="0" * 40), declared(revision="f" * 40, digest="1" * 64)],
    ],
)
def test_signed_models_refuses_a_malformed_claim(claim):
    with pytest.raises(model_check.ModelCheckRefused):
        model_check.signed_models({"models": claim})


def test_check_and_record_extends_a_model_after_the_files_pass(tmp_path):
    store, backend = placed(tmp_path / "events")
    write_hf_cache(tmp_path / "cache" / "hub")
    documents = asyncio.run(
        model_check.check_and_record("cfg-1", [declared()], tmp_path / "cache", store=store)
    )
    assert [mm.manifest_digest(document) for document in documents] == [GOLDEN_DIGEST]
    state = verified(store, backend)
    assert rt.check_models(state, [declared()]) == [model_event()]


def test_check_and_record_refuses_other_files_and_records_nothing(tmp_path):
    store, backend = placed(tmp_path / "events")
    write_hf_cache(tmp_path / "cache" / "hub", {**FILES, "model.safetensors": b"\x02" * 16})
    before = backend.value
    with pytest.raises(model_check.ModelCheckRefused) as refused:
        asyncio.run(
            model_check.check_and_record("cfg-1", [declared()], tmp_path / "cache", store=store)
        )
    assert "model_mismatch" in str(refused.value)
    assert backend.value == before
    assert verified(store, backend).models == []


def test_check_and_record_refuses_a_missing_snapshot(tmp_path):
    store, backend = placed(tmp_path / "events")
    with pytest.raises(model_check.ModelCheckRefused) as refused:
        asyncio.run(
            model_check.check_and_record("cfg-1", [declared()], tmp_path / "cache", store=store)
        )
    assert "model_unreadable" in str(refused.value)
    assert verified(store, backend).models == []


def test_check_and_record_without_the_capability_checks_and_records_nothing(tmp_path):
    write_hf_cache(tmp_path / "cache" / "hub")
    log.activate(None)
    documents = asyncio.run(model_check.check_and_record("cfg-1", [declared()], tmp_path / "cache"))
    assert len(documents) == 1
    write_hf_cache(tmp_path / "bad" / "hub", {"config.json": b"other"})
    with pytest.raises(model_check.ModelCheckRefused):
        asyncio.run(model_check.check_and_record("cfg-1", [declared()], tmp_path / "bad"))


def test_signed_models_keep_the_signed_order_and_nothing_else():
    two = [declared(repo="o/a"), declared(repo="o/b", digest="1" * 64)]
    assert model_check.signed_models({"models": two}) == two
    assert model_check.validate_models(two) == two
    assert model_check.models_json(two) == (
        '[{"manifest_sha256":"' + GOLDEN_DIGEST + '","repo_id":"o/a","revision":"' + REVISION
        + '"},{"manifest_sha256":"' + "1" * 64 + '","repo_id":"o/b","revision":"' + REVISION + '"}]'
    )
    # A copy: the caller's list is never handed on.
    assert model_check.validate_models(two) is not two


def test_check_and_record_checks_every_model_before_it_records_any(tmp_path):
    """A refusal of the second model leaves the first unrecorded too."""
    store, backend = placed(tmp_path / "events")
    write_hf_cache(tmp_path / "cache" / "hub")
    write_hf_cache(tmp_path / "cache" / "hub", {"config.json": b"other"}, repo="chutes-test/zz")
    models = [declared(), declared(repo="chutes-test/zz")]
    before = backend.value
    with pytest.raises(model_check.ModelCheckRefused) as refused:
        asyncio.run(model_check.check_and_record("cfg-1", models, tmp_path / "cache", store=store))
    assert refused.value.model == models[1]
    assert backend.value == before
    assert verified(store, backend).models == []


def test_check_and_record_reads_each_model_from_its_own_view(tmp_path):
    store, backend = placed(tmp_path / "events")
    other_files = {"config.json": b"other"}
    write_hf_cache(tmp_path / "one" / "hub")
    write_hf_cache(tmp_path / "two" / "hub", other_files, repo="chutes-test/zz")
    other = declared(
        digest=mm.manifest_digest(
            mm.compute_manifest(write_local_dir(tmp_path / "plain", other_files), "chutes-test/zz", REVISION)
        ),
        repo="chutes-test/zz",
    )
    models = [declared(), other]
    views = {GOLDEN_DIGEST: tmp_path / "one", other["manifest_sha256"]: tmp_path / "two"}
    asyncio.run(model_check.check_and_record("cfg-1", models, views, store=store))
    assert rt.check_models(verified(store, backend), models) == [
        model_event(),
        {**model_event(), "repo_id": "chutes-test/zz", "manifest_sha256": other["manifest_sha256"]},
    ]
    # A model without a view refuses, and names no model to drop.
    with pytest.raises(model_check.ModelCheckRefused) as refused:
        asyncio.run(model_check.check_and_record("cfg-2", models, {GOLDEN_DIGEST: tmp_path / "one"}))
    assert refused.value.model is None


def test_a_repository_declared_twice_is_refused_as_such():
    """Two commits of one repository, even in the signed order, are refused for the repeat itself
    (not only by the order check)."""
    with pytest.raises(model_check.ModelCheckRefused, match="declared twice"):
        model_check.validate_models(
            [declared(revision="0" * 40), declared(revision="f" * 40, digest="1" * 64)]
        )
