"""The decrypting pull of an encrypted image.

Podman refuses ``--decryption-key`` when the pull names a digest, so the registry proxy serves a
synthetic tag for the signed digest (fetched upstream by that digest and served only when
``sha256(bytes) == pinned``) and the agent pulls the tag::

    podman pull --tls-verify=false --decryption-key <tmpfs key> 127.0.0.1:<port>/<repo>:<tag>

containers/image refuses a layer whose decrypted DiffID differs from the config. After the pull the
stored image ID must equal the signed ``config_digest`` and ``RepoDigests`` must contain
``@<pinned>`` (any entry: their order varies between pulls); cosign then verifies
``<proxy>/<repo>@<pinned>``.
"""

from __future__ import annotations

import json
import re

from chutes_agent.image_keys import IMAGE_KEY_REJECTED, ImageKeyFailure

# What podman / containers/image report when a layer cannot be decrypted with the key, or when
# the decrypted bytes are not the plaintext the config's DiffIDs name.
_DECRYPTION_FAILURE = re.compile(
    r"decrypt|key unwrapper|private keys? could be used|DiffID", re.IGNORECASE
)
_DETAIL_LIMIT = 1024


def synthetic_tag(pinned: str) -> str:
    """The tag the verifying proxy maps to ``pinned`` (``sha256:<64 hex>``)."""
    return "pinned-" + pinned.removeprefix("sha256:")


def pull_command(
    podman: str, proxy_host: str, repository: str, pinned: str, key_path
) -> list:
    return [
        podman,
        "pull",
        "--tls-verify=false",
        "--decryption-key",
        str(key_path),
        f"{proxy_host}/{repository}:{synthetic_tag(pinned)}",
    ]


def _bounded(text: str) -> str:
    """Printable, one line, the LAST ``_DETAIL_LIMIT`` characters: podman prints its progress
    first and the error last."""
    text = " ".join("".join(c if c.isprintable() else " " for c in text).split())
    return text[-_DETAIL_LIMIT:] or "no diagnostic output"


def pull_failure(reference: str, returncode: int, stderr: str) -> RuntimeError:
    """A failed decrypting pull: ``image_key_rejected`` when podman could not decrypt a layer to
    the plaintext the config names, else the ordinary pull failure."""
    if _DECRYPTION_FAILURE.search(stderr or ""):
        return ImageKeyFailure(
            IMAGE_KEY_REJECTED,
            f"podman could not decrypt {reference} to the signed image "
            f"(exit {returncode}): {_bounded(stderr)}",
        )
    return RuntimeError(f"podman pull {reference} failed: {(stderr or '').strip()}")


async def verify_decrypted_image(
    run, podman: str, pulled: str, pinned_reference: str, config_digest: str
) -> str:
    """Require the image stored under ``pulled`` (the synthetic tag) to have the signed config
    digest as its ID and ``@<pinned>`` among its RepoDigests; return ``pinned_reference``
    (``<proxy>/<repo>@<pinned>``), which cosign verifies and the container runs."""
    pinned = pinned_reference.rsplit("@", 1)[-1]
    rc, out, err = await run([podman, "image", "inspect", pulled])
    try:
        rows = json.loads(out) if rc == 0 else None
    except json.JSONDecodeError:
        rows = None
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
        raise RuntimeError(
            f"could not inspect the decrypted image {pulled}: {_bounded(err or out)}"
        )
    image_id = rows[0].get("Id")
    if not isinstance(image_id, str) or image_id.removeprefix(
        "sha256:"
    ) != config_digest.removeprefix("sha256:"):
        raise ImageKeyFailure(
            IMAGE_KEY_REJECTED,
            f"the decrypted image ID {image_id!r} differs from the signed config digest "
            f"{config_digest}",
        )
    digests = rows[0].get("RepoDigests")
    if not isinstance(digests, list) or not any(
        isinstance(entry, str) and entry.rsplit("@", 1)[-1] == pinned
        for entry in digests
    ):
        raise RuntimeError(
            f"pulled digests of {pulled} do not include validator-pinned {pinned} "
            "(the signed launch digest)"
        )
    return pinned_reference
