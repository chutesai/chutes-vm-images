"""The measured network docstrings state the seal's semantics, and overreaching phrasings stay out.

The docstrings of ``native_network.py``, ``egress.py`` (module and ``PlacementEgress.seal``),
``ingress_gate.py`` and ``ingress_policy.py`` carry the sentences below. None may carry "no network
party but the validator" or "not even the operator of its host": neither holds against a host
operator who colludes with the workload.
"""

from __future__ import annotations

import ast
from pathlib import Path

AGENT = Path(__file__).resolve().parents[2] / "src" / "chutes-agent" / "chutes_agent"

# module -> needles its docstring must carry (whitespace-normalised).
NEEDLES = {
    "native_network.py": (
        "forwards nothing into or out of its bridge except a job's declared ports",
        "the swap drops both legs of every pre-seal flow",
    ),
    "egress.py": (
        "The relay is the placement's only party toward the validator and the storage guests",
        "serves a fixed operation allowlist before and after the seal",
    ),
    "ingress_policy.py": (
        "alone serves TLS with the key the validator pins",
        "forwards no validator port to a container",
    ),
    "ingress_gate.py": (
        "serves TLS with the placement's measured leaf G",
        "only after verifying the validator's instance-bound v3 signature",
    ),
}
ABSENT = (
    "no network party but the validator",
    "not even the operator of its host",
)
SCOPE = ("native_network.py", "egress.py", "ingress_gate.py", "ingress_policy.py")


def _normalise(text: str | None) -> str:
    return " ".join((text or "").split())


def _module_docstring(name: str) -> str:
    return _normalise(
        ast.get_docstring(ast.parse((AGENT / name).read_text(encoding="utf-8")))
    )


def _seal_docstring() -> str:
    tree = ast.parse((AGENT / "egress.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "PlacementEgress":
            for item in node.body:
                if isinstance(item, ast.AsyncFunctionDef) and item.name == "seal":
                    return _normalise(ast.get_docstring(item))
    raise AssertionError("PlacementEgress.seal not found")


def test_the_docstrings_carry_their_sentences():
    for name, needles in NEEDLES.items():
        text = _module_docstring(name)
        for needle in needles:
            assert needle in text, (name, needle)


def test_ingress_policy_does_not_exempt_the_gpu_per_workload_images():
    text = _module_docstring("ingress_policy.py")
    assert "carries no owner-connect stack" not in text


def test_the_seal_docstring_states_the_cut():
    assert (
        "every connection the workload opened before activation is cut"
        in _seal_docstring()
    )


def test_overreaching_phrasings_stay_out_of_every_docstring():
    texts = {name: _module_docstring(name) for name in SCOPE}
    texts["egress.PlacementEgress.seal"] = _seal_docstring()
    for label, text in texts.items():
        for phrase in ABSENT:
            assert phrase not in text, (label, phrase)
