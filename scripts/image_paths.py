#!/usr/bin/env python3
"""The repository paths whose change reaches a guest image: its bytes or its measurements.

CI's version gate (.github/workflows/ci.yml) requires an ansible/guest/VERSION bump in any pull
request that changes one of them. Reads paths (one per line, as ``git diff --name-only`` prints
them) on stdin and prints those that reach an image.

What reaches an image:

- the recipe, ``ansible/guest/`` (playbooks, roles, inventories, vars, VERSION);
- the in-guest Python package directories ``src/<package>/chutes_*/``, the guest virtualenv's lock
  ``src/pyproject.toml`` and ``src/poetry.lock``, and the sandbox packages' links
  ``src/chutes-sandbox*``;
- the GPU evidence command's package and lock (``nvevidence/chutes_nvevidence/``,
  ``nvevidence/poetry.lock``);
- the committed build inputs and trust files (``guest-tools/build-inputs/``,
  ``guest-tools/site-trust/``, ``guest-tools/sbx-site-trust/``), the SEV-SNP platform tables and
  the six scripts the recipe runs on or copies into the image;
- the boot chain, the TDX predictor and the sandbox runtime: the ``firmware``,
  ``guest-tools/kernel`` and ``guest-tools/tdx-measure`` links and the ``chutes-guest-boot``,
  ``chutes-tdx-measure`` and ``chutes-sandbox-runtime`` submodules;
- the launch contract ``host-tools/scripts/chutes/guest/``, which the measurements depend on.

What does not: documentation (any ``*.md``), the packages' own ``README.md``, ``VERSION`` and
``pyproject.toml``, the development lock (the root ``pyproject.toml`` and ``poetry.lock``), the L0
host setup ``host-tools/scripts/chutes/host/``, the verifier and key service submodules
(``chutes-attest``, ``chutes-key-vault``) and their links, tests and the other tools.
"""

from __future__ import annotations

import re
import sys

REACHES_IMAGE = re.compile(
    r"^(?:"
    r"ansible/guest/"
    r"|src/(?:pyproject\.toml|poetry\.lock)$"
    r"|src/chutes-[a-z0-9-]+/chutes_[a-z0-9_]+/"
    r"|src/chutes-sandbox[a-z-]*$"
    r"|nvevidence/(?:chutes_nvevidence/|poetry\.lock$)"
    r"|guest-tools/(?:build-inputs|site-trust|sbx-site-trust)/"
    r"|guest-tools/snp-platform-tables\.[0-9.]+\.json$"
    r"|guest-tools/scripts/(?:tdx-ccel|reconstruct-rootfs|normalize-shadow-dates"
    r"|poetry-lock-requirements|reassemble-disk|apt-fetch-split)\.py$"
    r"|(?:firmware|guest-tools/kernel|guest-tools/tdx-measure)$"
    r"|external/chutes-(?:guest-boot|tdx-measure|sandbox-runtime)$"
    r"|host-tools/scripts/chutes/guest/"
    r")"
)
NEVER = re.compile(r"(?:\.md$|^src/chutes-(?:attest|key-vault)/)")


def reaches_image(path: str) -> bool:
    return bool(REACHES_IMAGE.match(path)) and not NEVER.search(path)


def main() -> int:
    for line in sys.stdin:
        path = line.rstrip("\n")
        if path and reaches_image(path):
            print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
