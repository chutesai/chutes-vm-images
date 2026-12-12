"""Hugging Face snapshot download with retries for transient download-layer failures.

The ChuteFS storage node's direct Hugging Face fallback
(``chutes_storage_node.models``) calls ``snapshot_download_with_retry``.
"""

from __future__ import annotations

import re
import sys
import time
from typing import Optional

from huggingface_hub import snapshot_download
from huggingface_hub.errors import (
    GatedRepoError,
    HfHubHTTPError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
    XetDownloadError,
)

_DOWNLOAD_MAX_RETRIES = 5
_DOWNLOAD_RETRY_BASE_DELAY = 10

# Errors that are NEVER transient: a gated/private repo or bad token, or a missing
# repo/revision. Retrying these just wastes minutes and can never succeed.
_NON_TRANSIENT_ERRORS = (
    GatedRepoError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)
# XET transport hiccups (token refresh, chunk fetch) ARE transient.
_XET_TRANSIENT_ERRORS = XetDownloadError

# HF/CDN URLs embed short-lived credentials in the query string (e.g.
# ?X-Amz-Signature=...); strip them before logging so they never hit the journal.
_URL_QUERY_RE = re.compile(r"(https?://[^\s'\"]+?)\?[^\s'\"]*")


def _redact_urls(text: str) -> str:
    """Replace any URL query string with `?<redacted>` (drops presigned-URL creds)."""
    return _URL_QUERY_RE.sub(r"\1?<redacted>", text)


def _is_transient_download_error(exc: BaseException) -> bool:
    """True only for transient download-layer failures: a CDN presigned-URL expiry (HTTP 403 on the
    file GET) or a XET transport error. Authorization and availability errors (401, 404, XET auth)
    are not retried; the check uses exception types and status codes, never message text.
    """
    if isinstance(exc, _NON_TRANSIENT_ERRORS):
        return False
    if isinstance(exc, HfHubHTTPError):
        status = getattr(getattr(exc, "response", None), "status_code", None)
        return status == 403
    return isinstance(exc, _XET_TRANSIENT_ERRORS)


def snapshot_download_with_retry(
    repo_id: str,
    revision: str,
    cache_dir: Optional[str] = None,
    *,
    force_download: bool = False,
    local_dir: Optional[str] = None,
) -> None:
    """Call snapshot_download with retries for transient download failures.

    A large download can outlast HuggingFace's presigned URLs (about 60 minutes, then 403);
    snapshot_download resumes from the cache, so a retry is safe.
    """
    if cache_dir is None and local_dir is None:
        raise ValueError("cache_dir or local_dir is required")
    for attempt in range(1, _DOWNLOAD_MAX_RETRIES + 1):
        try:
            snapshot_download(
                repo_id=repo_id,
                revision=revision,
                cache_dir=cache_dir,
                local_dir=local_dir,
                force_download=force_download,
            )
            return
        except Exception as exc:
            if (
                not _is_transient_download_error(exc)
                or attempt == _DOWNLOAD_MAX_RETRIES
            ):
                raise
            delay = _DOWNLOAD_RETRY_BASE_DELAY * (2 ** (attempt - 1))
            print(
                f"[download] Transient download failure (attempt {attempt}/"
                f"{_DOWNLOAD_MAX_RETRIES}), retrying in {delay}s: "
                f"{_redact_urls(str(exc))}",
                file=sys.stderr,
            )
            time.sleep(delay)
