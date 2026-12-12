"""A host-supplied CHUTES_SERVER_ID is one server-id path segment before it names a validator
request, and the agent quotes it as one segment in every request path it builds."""

import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from chutes_agent import identity, registration
from chutes_guest_common.config_volume import SERVER_ID

ROOT = Path(__file__).resolve().parents[2]

MINTED = [
    "chute-0123456789abcdef0123456789abcdef",
    "chute-stor0123abcd",
    "vm-9f0c6b3c-2f4c-4b8e-9d55-0a6f3c1e7b21",
    "gpu-miner-9f0c6b3c-2f4c-4b8e-9d55-0a6f3c1e7b21",
    "gcp-4200000000000000026",
    "9f0c6b3c-2f4c-4b8e-9d55-0a6f3c1e7b21",
    "server-1",
    "a" * 128,
]
HOSTILE = [
    "../nonce",
    "a/b",
    "a?b",
    "a#b",
    "a%2fb",
    "a b",
    "-lead",
    ".hidden",
    "..",
    "a" * 129,
    "café",
    "a\nb",
]


@pytest.mark.parametrize("value", MINTED)
def test_minted_server_ids_are_admitted(value):
    assert SERVER_ID.fullmatch(value)
    config = SimpleNamespace(server_id=f" {value}\n")
    assert identity.resolve_server_id(config) == value


@pytest.mark.parametrize("value", HOSTILE)
def test_any_other_explicit_server_id_refuses_the_start(value):
    assert not SERVER_ID.fullmatch(value)
    with pytest.raises(RuntimeError, match="not a server id"):
        identity.resolve_server_id(SimpleNamespace(server_id=value))


@pytest.mark.parametrize("value", HOSTILE)
def test_the_storage_node_refuses_any_other_server_id(monkeypatch, value):
    from pydantic import ValidationError

    from chutes_storage_node.config import StorageNodeConfig

    monkeypatch.setenv("CHUTES_SERVER_ID", value)
    with pytest.raises(ValidationError):
        StorageNodeConfig(_env_file=None)


def test_request_paths_quote_the_server_id_as_one_segment():
    assert registration._segment("chute-stor0123abcd") == "chute-stor0123abcd"
    assert registration._segment("a/../b?c#d e") == "a%2F..%2Fb%3Fc%23d%20e"
    text = (ROOT / "src/chutes-agent/chutes_agent/registration.py").read_text()
    paths = re.findall(r'f"(/servers/[^"]*)"', text)
    assert paths, "registration builds validator request paths"
    for path in paths:
        assert "{server_id}" not in path, path
    assert sum("{_segment(server_id)}" in path for path in paths) == 4
