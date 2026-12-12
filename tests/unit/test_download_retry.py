"""The model-download retry classifier and log redaction.

Only transient download-layer failures (CDN presigned-URL expiry as HTTP 403, XET transport errors)
are retried, never auth or not-found errors; logged exception text has its URL query strings
(presigned-URL credentials) redacted.
"""

import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

from huggingface_hub.errors import (
    GatedRepoError,
    HfHubHTTPError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)

from chutes_storage_node.hf_download import _is_transient_download_error, _redact_urls
from chutes_storage_node.models import _hf_snapshot_download


def _fake_response(status: int) -> SimpleNamespace:
    # huggingface_hub 1.x reads .headers/.request when constructing HfHubHTTPError.
    return SimpleNamespace(headers={}, request=None, status_code=status)


def _http_error(status: int) -> HfHubHTTPError:
    return HfHubHTTPError("http error", response=_fake_response(status))


def test_cdn_403_is_transient():
    assert _is_transient_download_error(_http_error(403)) is True


def test_401_unauthorized_is_not_transient():
    assert _is_transient_download_error(_http_error(401)) is False


def test_404_not_found_is_not_transient():
    assert _is_transient_download_error(_http_error(404)) is False


def test_gated_repo_is_not_transient():
    # GatedRepoError is an HfHubHTTPError subclass (often 403) but a hard auth failure.
    assert (
        _is_transient_download_error(
            GatedRepoError("gated", response=_fake_response(403))
        )
        is False
    )


def test_repo_not_found_is_not_transient():
    assert (
        _is_transient_download_error(
            RepositoryNotFoundError("missing", response=_fake_response(404))
        )
        is False
    )


def test_revision_not_found_is_not_transient():
    assert (
        _is_transient_download_error(
            RevisionNotFoundError("bad-rev", response=_fake_response(404))
        )
        is False
    )


def test_plain_exception_mentioning_403_is_not_transient():
    assert (
        _is_transient_download_error(ValueError("computed 403 bytes remaining"))
        is False
    )


def test_redact_strips_presigned_signature():
    msg = (
        "403 Forbidden for url: "
        "https://cdn-lfs.hf.co/repos/ab/model.bin?X-Amz-Signature=deadbeef&Expires=99"
    )
    out = _redact_urls(msg)
    assert "X-Amz-Signature" not in out
    assert "deadbeef" not in out
    assert "https://cdn-lfs.hf.co/repos/ab/model.bin?<redacted>" in out


def test_redact_leaves_url_without_query_untouched():
    msg = "fetching https://huggingface.co/org/model"
    assert _redact_urls(msg) == msg


def test_storage_hf_fallback_uses_typed_retry_path(tmp_path):
    with patch("chutes_storage_node.models.snapshot_download_with_retry") as download:
        _hf_snapshot_download("org/model", "a" * 40, str(tmp_path))

    download.assert_called_once_with(
        "org/model",
        "a" * 40,
        force_download=True,
        local_dir=str(tmp_path),
    )


def test_the_storage_node_loads_no_system_manager_module():
    """The storage node's model distribution takes its retry helper from
    ``chutes_storage_node.hf_download``, and importing it loads no
    ``chutes_guest_services.system_manager`` module (the miner-mode system manager, which no image
    this repository builds carries).
    """
    probe = (
        "import sys, chutes_storage_node.models as m, chutes_storage_node.hf_download as h\n"
        "assert m.snapshot_download_with_retry is h.snapshot_download_with_retry\n"
        "print(sorted(k for k in sys.modules if k.startswith('chutes_guest_services.system_manager')))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"
