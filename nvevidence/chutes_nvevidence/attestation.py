"""NVIDIA evidence collection through the pinned attestation SDK.

``none`` (the default): GPU-only collection with the SDK's default ``ppcie_mode`` (True), so
NVIDIA's local verifier refuses a Protected-PCIe fabric at collection instead of collecting GPU-only evidence from it. ``ppcie_mode_off``
(``--ppcie-mode-off``, the prod-compat path only): the same GPU-only collection with
``ppcie_mode=False``, as prod's sek8s guest collects it.
``protected-pcie``: one fabric run under ONE static nonce on the SDK singleton --
the GPU round with ``ppcie_mode=False``, then ``clear_verifiers()``, the SWITCH verifier and the
switch round with ``ppcie_mode=False`` inside the guest-local NSCQ lock.
"""

from nv_attestation_sdk import attestation

from chutes_nvevidence.nvswitch_state import nscq_lock


class NvClient:
    def _client(self, name: str, nonce: str):
        client = attestation.Attestation()
        client.set_name(name)
        client.set_nonce(nonce)
        client.set_claims_version("3.0")
        return client

    def gather_evidence(self, name: str, nonce: str, *, ppcie_mode_off: bool = False):
        client = self._client(name, nonce)
        client.add_verifier(
            attestation.Devices.GPU, attestation.Environment.REMOTE, "", ""
        )
        if ppcie_mode_off:
            # Prod's mode (sek8s nvevidence): the prod-compat path collects as prod verifies.
            return client.get_evidence(options={"ppcie_mode": False})
        # No options: the SDK default ppcie_mode=True keeps NVIDIA's own PPCIe refusal.
        return client.get_evidence()

    def gather_fabric_evidence(self, name: str, nonce: str):
        """(GPU items, NVSwitch items) of one Protected-PCIe fabric under one nonce."""

        client = self._client(name, nonce)
        client.add_verifier(
            attestation.Devices.GPU, attestation.Environment.REMOTE, "", ""
        )
        gpus = client.get_evidence(options={"ppcie_mode": False})
        client.clear_verifiers()
        client.add_verifier(
            attestation.Devices.SWITCH, attestation.Environment.REMOTE, "", ""
        )
        with nscq_lock():
            nvswitches = client.get_evidence(options={"ppcie_mode": False})
        return gpus, nvswitches
