"""nvevidence unit tests run without NVIDIA's SDK: a recording stub stands in.

The stub reproduces the surface of the SDK ``poetry.lock`` pins (2.7.0) that the collector and the
NSCQ state reader use -- the ``Attestation`` singleton (name, nonce, claims version, verifiers, ``get_evidence(options=...)``)
with ``Devices``/``Environment``, and the switch verifier's ``NSCQHandler`` (class-level
``uuid``/``tnvl_status``/``return_code``, the two callbacks and a session whose ``path_observe``
answers a script). No test touches a GPU, an NVSwitch, NSCQ, NRAS or the network.
"""

from __future__ import annotations

import enum
import sys
import types
from collections import defaultdict

import pytest


class Devices(enum.IntFlag):
    CPU = 1
    GPU = 2
    SWITCH = 4


class Environment(enum.IntEnum):
    TEST = 1
    LOCAL = 2
    REMOTE = 5


class Attestation:
    """Class-level singleton like the SDK's; ``script`` answers, ``calls`` records."""

    calls: list = []
    script: dict = {}
    _verifiers: list = []

    def __new__(cls, name=None):
        return super().__new__(cls)

    @classmethod
    def reset(cls):
        cls.calls = []
        cls.script = {"gpu": [{"certificate": "Y2VydA==", "evidence": "ZXZp"}]}
        cls._verifiers = []

    @classmethod
    def set_name(cls, name):
        cls.calls.append(("set_name", name))

    @classmethod
    def set_nonce(cls, nonce):
        cls.calls.append(("set_nonce", nonce))

    @classmethod
    def set_claims_version(cls, version):
        cls.calls.append(("set_claims_version", version))

    @classmethod
    def add_verifier(cls, device, environment, url, evidence):
        cls.calls.append(("add_verifier", device, environment, url, evidence))
        cls._verifiers.append(device)

    @classmethod
    def clear_verifiers(cls):
        cls.calls.append(("clear_verifiers",))
        cls._verifiers = []

    @classmethod
    def get_evidence(cls, options=None):
        cls.calls.append(("get_evidence", options, tuple(cls._verifiers)))
        device = cls._verifiers[0]
        answer = cls.script["gpu" if device == Devices.GPU else "switch"]
        if isinstance(answer, BaseException):
            raise answer
        if callable(answer):
            return answer()
        return answer


class NscqSession:
    """``path_observe(path, callback)`` fires the scripted callbacks, returns the session code."""

    def __init__(self, handler_class):
        self.handler_class = handler_class

    def path_observe(self, path, callback):
        handler = self.handler_class
        handler.observed.append(path)
        answer = handler.script[path]
        for fire in answer.get("callbacks", ()):
            fire(handler)
        return answer.get("session_rc", 0)


class NSCQHandler:
    """The SDK's class-level state and callbacks (``sw/nscq/__init__.py``)."""

    TNVL_STATUS_PATH = b"/config/pcie_mode"
    UUID_PATH = b"/{nvswitch}/id/uuid"

    uuid: list = []
    tnvl_status = defaultdict(lambda: "NOT PRESENT")
    return_code = None
    script: dict = {}
    observed: list = []

    def __init__(self):
        self.nscq_session = NscqSession(type(self))

    def _build_path(self, device):
        if device is None:
            return b"/{nvswitch}"
        return b"/" + device.encode("UTF-8")

    @staticmethod
    def _device_uuid_callback():  # never called directly: the script fires it
        raise AssertionError("the stub session fires scripted callbacks")

    @staticmethod
    def _device_tnvl_status_callback():
        raise AssertionError("the stub session fires scripted callbacks")

    @staticmethod
    def is_switch_tnvl_mode(*_args):
        raise AssertionError("the reader must never call the SDK's TNVL bit helper")

    @staticmethod
    def is_switch_lock_mode(*_args):
        raise AssertionError("the reader must never call the SDK's lock bit helper")


def _install_stub_sdk():
    package = types.ModuleType("nv_attestation_sdk")
    package.__path__ = []
    attestation = types.ModuleType("nv_attestation_sdk.attestation")
    attestation.Attestation = Attestation
    attestation.Devices = Devices
    attestation.Environment = Environment
    package.attestation = attestation
    verifiers = types.ModuleType("nv_attestation_sdk.verifiers")
    verifiers.__path__ = []
    switch_verifier = types.ModuleType(
        "nv_attestation_sdk.verifiers.nv_switch_verifier"
    )
    switch_verifier.__path__ = []
    nscq = types.ModuleType("nv_attestation_sdk.verifiers.nv_switch_verifier.nscq")
    nscq.NSCQHandler = NSCQHandler
    for name, module in (
        ("nv_attestation_sdk", package),
        ("nv_attestation_sdk.attestation", attestation),
        ("nv_attestation_sdk.verifiers", verifiers),
        ("nv_attestation_sdk.verifiers.nv_switch_verifier", switch_verifier),
        ("nv_attestation_sdk.verifiers.nv_switch_verifier.nscq", nscq),
    ):
        sys.modules.setdefault(name, module)


_install_stub_sdk()


@pytest.fixture(autouse=True)
def _fresh_stub_sdk(tmp_path, monkeypatch):
    from chutes_nvevidence import nvswitch_state

    Attestation.reset()
    NSCQHandler.uuid = []
    NSCQHandler.tnvl_status.clear()
    NSCQHandler.return_code = None
    NSCQHandler.script = {}
    NSCQHandler.observed = []
    # The NSCQ lock file lives in the test's own directory, never /run/lock.
    monkeypatch.setattr(nvswitch_state, "NSCQ_LOCK_PATH", tmp_path / "nscq.lock")
    # So does the guest-wide evidence lock.
    monkeypatch.setattr(nvswitch_state, "EVIDENCE_LOCK_PATH", tmp_path / "evidence.lock")
    yield


@pytest.fixture
def stub_attestation():
    return Attestation


@pytest.fixture
def stub_nscq():
    return NSCQHandler
