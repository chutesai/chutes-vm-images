"""The model check of a placement: the files of each model the signed launch declares, against
their ``chutes-model-manifest/v1`` digest, before the workload starts.

The signed launch names the models its chute loads: the claim ``models`` of a native GPU launch
(``signed_models``) or, for a prod-compat placement, the boot claims' ``prod_compat.models`` (which
the signed dispatch must repeat exactly). Either is 1 to ``MAX_MODELS`` mappings of exactly
``repo_id``, ``revision`` (the 40-hex commit) and ``manifest_sha256``
(``chutes_guest_common.model_manifest``), each repository once (two commits of one repository
would share its Hugging Face cache directory), sorted by repository and commit
(``validate_models``). For each one, ``check_and_record`` recomputes the manifest of the
snapshot the workload will read (the Hugging Face cache layout under ``<cache_dir>/hub``) and
refuses unless its digest is the declared one; once every model passed, it extends one ``model``
runtime event per model (``runtime_events_agent.record_model``) naming the placement and the model.
A refusal records nothing and fails the deploy, so a workload never starts on files other than the
declared ones, and every quote taken after it shows the models it checked.

The cache is never trusted for integrity: the check runs on every load, whatever the cache holds,
and it reads files only through ``model_manifest``'s walk (no link followed out of the repository's
``blobs``, each file's identity checked before and after it is hashed). The runner checks the
read-only, dm-verity-backed view of each model image (``model_images``), so every block read is
checked against the image's root hash as well.
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Any, Mapping, Optional, Union

from chutes_guest_common import model_manifest as mm

MODELS_CLAIM = "models"
MAX_MODELS = 4
MODEL_KEYS = frozenset({"repo_id", "revision", "manifest_sha256"})
_HEX64 = re.compile(r"[0-9a-f]{64}")


class ModelCheckRefused(RuntimeError):
    """A declared model the deploy refuses: a malformed claim or files that differ. ``model`` is
    the refused model when one model's files were refused."""

    model: Optional[dict] = None


def _refused(message: str, model: dict) -> ModelCheckRefused:
    exc = ModelCheckRefused(message)
    exc.model = dict(model)
    return exc


def validate_models(value: Any) -> list[dict]:
    """Declared models exactly as signed: 1 to ``MAX_MODELS`` mappings of exactly ``repo_id``,
    ``revision`` and ``manifest_sha256``, each repository once, already sorted by repository and
    commit (the validator's order). Copies; raises ``ModelCheckRefused``."""
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_MODELS:
        raise ModelCheckRefused(
            f"the signed models claim is not a list of 1 to {MAX_MODELS} models"
        )
    seen = set()
    models = []
    for item in value:
        if not isinstance(item, dict) or set(item) != MODEL_KEYS:
            raise ModelCheckRefused("a signed model is not repo_id, revision and manifest_sha256")
        try:
            mm.validate_repo_id(item["repo_id"])
            mm.validate_revision(item["revision"])
        except mm.ModelManifestError as exc:
            raise ModelCheckRefused(f"a signed model is malformed: {exc.detail}") from None
        if not isinstance(item["manifest_sha256"], str) or not _HEX64.fullmatch(
            item["manifest_sha256"]
        ):
            raise ModelCheckRefused("a signed model's manifest_sha256 is malformed")
        if item["repo_id"] in seen:
            raise ModelCheckRefused("a signed model repository is declared twice")
        seen.add(item["repo_id"])
        models.append(
            {
                "repo_id": item["repo_id"],
                "revision": item["revision"],
                "manifest_sha256": item["manifest_sha256"],
            }
        )
    if [model["repo_id"] for model in models] != sorted(seen):
        raise ModelCheckRefused("the signed models are not sorted by repo_id and revision")
    return models


def signed_models(payload: dict) -> list[dict]:
    """The signed ``models`` claim of a verified launch: [] when absent, else
    ``validate_models``. Anything else raises before any pull."""
    value = payload.get(MODELS_CLAIM)
    if value is None:
        return []
    return validate_models(value)


def models_json(models: list[dict]) -> str:
    """``CHUTES_MODEL_MANIFESTS``: the canonical JSON (sorted keys, no spaces, ASCII) of the
    signed models, in their signed order."""
    return mm.canonical(validate_models(models)).decode("ascii")


def check_model(cache_dir: Union[str, Path], model: dict, *, max_workers=None) -> dict:
    """The snapshot of ``model`` under ``<cache_dir>/hub``, checked: its manifest document, or
    ``ModelCheckRefused`` when the files are unreadable or differ from the declared digest."""
    snapshot, blobs = mm.hf_cache_snapshot(Path(cache_dir) / "hub", model["repo_id"], model["revision"])
    try:
        return mm.verify_snapshot(
            snapshot,
            model["repo_id"],
            model["revision"],
            expected_sha256=model["manifest_sha256"],
            blobs_root=blobs,
            max_workers=max_workers,
        )
    except mm.ModelManifestError as exc:
        raise _refused(
            f"model {model['repo_id']}@{model['revision']} refused: {exc.code}", model
        ) from exc


def _cache_dir_of(
    cache_dir: Union[str, Path, Mapping[str, Union[str, Path]]], model: dict
) -> Union[str, Path]:
    if isinstance(cache_dir, Mapping):
        try:
            return cache_dir[model["manifest_sha256"]]
        except KeyError:
            raise ModelCheckRefused(
                f"model {model['repo_id']}@{model['revision']} has no view to check"
            ) from None
    return cache_dir


async def check_and_record(
    config_id: str,
    models: list[dict],
    cache_dir: Union[str, Path, Mapping[str, Union[str, Path]]],
    *,
    store=None,
    max_workers: Optional[int] = None,
) -> list[dict]:
    """Check every declared model of the placement, then extend one ``model`` event per model;
    the manifest documents in order. ``cache_dir`` is one directory holding every model under
    ``hub``, or a mapping from each model's ``manifest_sha256`` to its own such directory. Any
    refusal raises before anything is recorded."""
    from chutes_agent import runtime_events_agent

    models = validate_models(models)
    documents = []
    for model in models:
        documents.append(
            await asyncio.to_thread(
                check_model, _cache_dir_of(cache_dir, model), model, max_workers=max_workers
            )
        )
    for model in models:
        await runtime_events_agent.record_model(config_id, model, store)
    return documents
