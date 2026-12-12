"""The owner-held key format: BIP-39 words, HKDF key, key check.

The vectors fixture (``tests/fixtures/owner_phrase_vectors_v1.json``) is shared with the SDK's copy of
``owner_phrase``; the published BIP-39 vectors check the word encoding independently."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src/chutes-guest-common"))

from chutes_guest_common import owner_phrase as op  # noqa: E402

VECTORS = json.loads((REPO / "tests/fixtures/owner_phrase_vectors_v1.json").read_text())
LEGAL = "legal winner thank year wave sausage worth useful"


def test_the_vendored_word_list_is_the_published_one():
    data = op.WORDLIST_FILE.read_bytes()
    assert (
        hashlib.sha256(data).hexdigest()
        == op.WORDLIST_SHA256
        == VECTORS["wordlist_sha256"]
    )
    words = op.wordlist()
    assert (len(words), words[0], words[-1]) == (2048, "abandon", "zoo")
    # every word longer than 4 letters is unique by its first 4 (the shortening rule relies on it)
    prefixes = [w[:4] for w in words]
    assert len(set(prefixes)) == 2048


def test_the_published_bip39_vectors_encode():
    assert op.words_of(bytes(32)) == ["abandon"] * 23 + ["art"]
    assert op.words_of(b"\xff" * 32) == ["zoo"] * 23 + ["vote"]
    assert (
        " ".join(op.words_of(b"\x7f" * 32))
        == " ".join([LEGAL] * 3)[: -len("useful")] + "title"
    )


@pytest.mark.parametrize("vector", VECTORS["vectors"], ids=lambda v: v["entropy"][:8])
def test_the_shared_vectors(vector):
    entropy = bytes.fromhex(vector["entropy"])
    assert " ".join(op.words_of(entropy)) == vector["phrase"]
    assert op.parse(vector["phrase"]) == entropy
    key = op.derive_key(entropy, vector["label"])
    assert bytes(key).hex() == vector["key"]
    assert op.key_check(key, vector["label"]) == vector["key_check"]
    assert op.check_matches(key, vector["label"], vector["key_check"])
    assert op.passphrase(key) == vector["passphrase"]
    assert len(op.passphrase(key)) == len("ccv1:") + 44


def test_input_is_case_insensitive_any_whitespace_and_four_letter_prefixes():
    entropy = bytes(range(32))
    words = op.words_of(entropy)
    shortened = [w[:4] if len(w) > 4 else w for w in words]
    text = (
        "\n  ".join(w.upper() for w in shortened[:12])
        + "\t"
        + "  ".join(shortened[12:])
    )
    assert op.parse(text) == entropy


@pytest.mark.parametrize(
    ("change", "detail"),
    [
        (lambda w: w[:23], "count"),
        (lambda w: w + ["abandon"], "count"),
        (lambda w: w[:4] + ["notaword"] + w[5:], "word:5"),
        (
            lambda w: w[:2] + ["aban"[:3]] + w[3:],
            "word:3",
        ),  # a 3-letter prefix is no word
        (lambda w: w[:1] + ["abandonx"] + w[2:], "word:2"),
        (lambda w: [w[1], w[0]] + w[2:], "checksum"),
    ],
)
def test_invalid_phrases_say_why_without_the_words(change, detail):
    words = op.words_of(bytes(range(1, 33)))
    with pytest.raises(op.PhraseInvalid) as caught:
        op.parse(" ".join(change(list(words))))
    assert caught.value.detail == detail
    assert all(word not in str(caught.value) for word in words if len(word) > 3)


def test_non_text_and_oversized_input_is_invalid():
    for value in (None, b"abandon", "x" * (op.MAX_INPUT + 1), "abandon ä" * 12):
        with pytest.raises(op.PhraseInvalid):
            op.parse(value)


def test_generate_gives_fresh_entropy_and_its_words():
    first, words = op.generate()
    second, _ = op.generate()
    assert first != second and len(first) == 32
    assert op.parse(" ".join(words)) == first


def test_labels_separate_keys_and_checks():
    entropy = b"\x11" * 32
    vm = op.owner_vm_label("6f1c8f0e-4b8b-5f0e-9a1d-2b3c4d5e6f70")
    volume = op.volume_label("6f1c8f0e-4b8b-5f0e-9a1d-2b3c4d5e6f70")
    assert vm.startswith("owner-vm-os:") and volume.startswith("container-volume:")
    assert op.derive_key(entropy, vm) != op.derive_key(entropy, volume)
    key = op.derive_key(entropy, vm)
    assert not op.check_matches(key, volume, op.key_check(key, vm))
    assert not op.check_matches(key, vm, None)


def test_confirmation_matches_full_words_or_prefixes_at_the_positions():
    words = op.words_of(bytes(range(32)))
    assert op.matches(words, [3, 11, 20], [words[2], words[10][:4], words[19].upper()])
    assert not op.matches(words, [3, 11, 20], [words[2], words[10], words[18]])
    assert not op.matches(words, [3, 11], [words[2], words[10], words[19]])
    assert not op.matches(words, [0, 11, 20], [words[0], words[10], words[19]])


def test_bad_arguments_are_refused():
    with pytest.raises(ValueError):
        op.words_of(b"short")
    with pytest.raises(ValueError):
        op.derive_key(b"short", "owner-vm-os:x")
    with pytest.raises(ValueError):
        op.derive_key(bytes(32), "")
    with pytest.raises(ValueError):
        op.key_check(b"short", "x")
    with pytest.raises(ValueError):
        op.passphrase(b"short")


def test_a_changed_word_list_is_refused(tmp_path, monkeypatch):
    changed = tmp_path / "bip39_english.txt"
    changed.write_bytes(op.WORDLIST_FILE.read_bytes().replace(b"zoo", b"zop"))
    op.wordlist.cache_clear()
    op._index.cache_clear()
    monkeypatch.setattr(op, "WORDLIST_FILE", changed)
    try:
        with pytest.raises(RuntimeError):
            op.wordlist()
    finally:
        op.wordlist.cache_clear()
        op._index.cache_clear()
