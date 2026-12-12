"""chutesai/chutes-key-vault's copies of the shared guest modules are this repository's bytes.

The key service image carries its own copies of ``custody_contracts``, ``custody_crypto``,
``report_data_tags`` and ``__init__`` (its tests also use ``owner_phrase`` and the BIP-39 wordlist).
``tests/fixtures/key-vault-guest-common`` holds them at the commit this tree pins. Each is
byte-identical to the guest's module.
"""

from __future__ import annotations

from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
COPIES = REPO / "tests" / "fixtures" / "key-vault-guest-common"
PRODUCER = REPO / "src" / "chutes-guest-common" / "chutes_guest_common"
MODULES = (
    "__init__.py",
    "custody_contracts.py",
    "custody_crypto.py",
    "owner_phrase.py",
    "report_data_tags.py",
)


def test_the_copies_are_exactly_these_files():
    assert sorted(p.name for p in COPIES.iterdir()) == sorted(
        [*MODULES, "bip39_english.txt"]
    )


@pytest.mark.parametrize("name", MODULES)
def test_each_copy_is_the_guest_modules_bytes(name):
    assert (COPIES / name).read_bytes() == (PRODUCER / name).read_bytes()


def test_the_wordlist_is_the_guests():
    assert (COPIES / "bip39_english.txt").read_bytes() == (
        PRODUCER / "bip39_english.txt"
    ).read_bytes()
