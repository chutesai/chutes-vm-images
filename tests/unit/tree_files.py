"""Files under a directory of this checkout with the links into the submodules followed.

``firmware``, ``guest-tools/kernel``, ``guest-tools/tdx-measure``, ``src/chutes-attest/chutes_attest``,
``src/chutes-key-vault/chutes_key_vault`` and ``tests/fixtures/key-vault-guest-common`` are links into
the submodules under ``external/``. ``Path.rglob`` does not descend into a directory link (before
Python 3.13), so a scan of ``src`` or ``guest-tools`` with it would leave those trees out.
"""

from __future__ import annotations

import fnmatch
import os
from pathlib import Path


def rglob_following_links(root: Path, pattern: str = "*") -> list[Path]:
    """``root.rglob(pattern)`` (a name pattern) that also descends into directory links; each path
    is named under ``root`` by the path a build reads it at."""

    found = []
    for directory, subdirectories, names in os.walk(root, followlinks=True):
        for name in subdirectories + names:
            if fnmatch.fnmatchcase(name, pattern):
                found.append(Path(directory) / name)
    return sorted(found)
