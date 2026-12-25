import asyncio
import json
import uuid
from typing import Optional

import pynvml
from loguru import logger

from chutes_guest_services.exceptions import NvTrustException

# ``none``/``nvle`` run the GPU-only collector (90 s); ``protected-pcie`` one fabric collection
# under one nonce (180 s); the NSCQ state reader 90 s. Consumers admit TNVL 3 (LOCKED) only.
MULTI_GPU_MODES = ("none", "protected-pcie", "nvle")
EVIDENCE_TIMEOUT_S = 90
FABRIC_EVIDENCE_TIMEOUT_S = 180
NVSWITCH_STATE_TIMEOUT_S = 90
FABRIC_EVIDENCE_SCHEMA = "chutes.nvidia-fabric-evidence"
NVSWITCH_STATE_SCHEMA = "chutes.nvswitch-state"
MAX_NVSWITCHES = 64


async def _bounded_output(stream):
    result = bytearray()
    while True:
        block = await stream.read(65536)
        if not block:
            return bytes(result)
        result.extend(block)
        if len(result) > 4 * 1024 * 1024:
            raise NvTrustException("NVIDIA evidence output exceeds its size limit")


class NvEvidenceProvider:
    """NVIDIA GPU evidence and NVSwitch state through the guest's measured helper commands."""

    def __enter__(self):
        pynvml.nvmlInit()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            pynvml.nvmlShutdown()
        except Exception as e:
            logger.warning(f"nvmlShutdown failed: {e}")

        return False

    async def _last_output_line(self, argv: list[str], timeout: int) -> str:
        """Run one NVIDIA helper and return the last non-empty stdout line."""

        result = await asyncio.create_subprocess_exec(
            *argv,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd="/var/log/attestation-service",
        )

        # Drain both pipes while the process runs: an 8-GPU evidence document
        # can exceed a pipe buffer, so waiting before reading deadlocks.
        try:
            result_output, stderr_output, _ = await asyncio.wait_for(
                asyncio.gather(
                    _bounded_output(result.stdout),
                    _bounded_output(result.stderr),
                    result.wait(),
                ),
                timeout=timeout,
            )
        finally:
            if result.returncode is None:
                result.kill()
                await result.wait()

        if result.returncode != 0:
            if result.stderr is None:
                raise NvTrustException("No stderr from evidence command")
            logger.error(f"Failed to gather GPU evidence:{stderr_output[:3000]!r}")
            raise NvTrustException("Failed to gather evidence.")
        if result.stdout is None:
            raise NvTrustException("No stdout from evidence command")
        output_str = result_output.decode()

        lines = [line for line in output_str.strip().split("\n") if line.strip()]
        if not lines:
            raise NvTrustException("No output from evidence command")
        return lines[-1]

    async def get_evidence(
        self,
        name: str,
        nonce: str,
        gpu_ids: list[str] | None = None,
        *,
        multi_gpu_mode: str = "none",
        nvswitch_count: int = 0,
        ppcie_mode_off: bool = False,
    ) -> str:
        """NVIDIA evidence of this guest's GPUs (re-ordered to ``gpu_ids``) as a JSON string.

        ``ppcie_mode_off`` (GPU-only collection only): ``ppcie_mode=False``, prod's mode, for the
        prod-compat path.

        ``none``/``nvle``: the GPU item list as the collector prints it. ``protected-pcie``: the
        fabric bundle ``{"schema": "chutes.nvidia-fabric-evidence", "version": 1, "gpus": [...],
        "nvswitches": [...]}`` with exactly ``nvswitch_count`` switch items from the same
        collection.
        """

        try:
            if multi_gpu_mode not in MULTI_GPU_MODES:
                raise NvTrustException(f"Unknown multi-GPU mode {multi_gpu_mode!r}")
            argv = ["chutes-nvevidence", "--name", name, "--nonce", nonce]
            if type(ppcie_mode_off) is not bool:
                raise NvTrustException("ppcie_mode_off must be a boolean")
            if multi_gpu_mode != "protected-pcie":
                if nvswitch_count != 0:
                    raise NvTrustException(
                        "An NVSwitch count exists only for protected-pcie collection"
                    )
                if ppcie_mode_off:
                    if multi_gpu_mode != "none":
                        raise NvTrustException(
                            "prod's ppcie_mode=False collection is GPU-only (mode none)"
                        )
                    argv.append("--ppcie-mode-off")
                evidence_json = await self._last_output_line(argv, EVIDENCE_TIMEOUT_S)
                logger.info("Successfully generated NVTrust evidence")
                return self._filter_evidence(evidence_json, gpu_ids)
            if (
                not isinstance(nvswitch_count, int)
                or isinstance(nvswitch_count, bool)
                or not 1 <= nvswitch_count <= MAX_NVSWITCHES
                or ppcie_mode_off
            ):
                raise NvTrustException(
                    "protected-pcie collection needs an NVSwitch count"
                )
            argv += [
                "--multi-gpu-mode",
                "protected-pcie",
                "--nvswitch-count",
                str(nvswitch_count),
            ]
            bundle = self._parse_fabric_bundle(
                await self._last_output_line(argv, FABRIC_EVIDENCE_TIMEOUT_S),
                nvswitch_count,
            )
            gpus = json.loads(
                self._filter_evidence(json.dumps(bundle["gpus"]), gpu_ids)
            )
            logger.info("Successfully generated NVTrust fabric evidence")
            return json.dumps(
                {
                    "schema": FABRIC_EVIDENCE_SCHEMA,
                    "version": 1,
                    "gpus": gpus,
                    "nvswitches": bundle["nvswitches"],
                },
                ensure_ascii=True,
                allow_nan=False,
                separators=(",", ":"),
                sort_keys=True,
            )
        except Exception as e:
            logger.error(f"Unexpected error gathering GPU evidence:{e}")
            raise NvTrustException("Unexpected error gathering GPU evidence.")

    @staticmethod
    def _parse_fabric_bundle(line: str, nvswitch_count: int) -> dict:
        bundle = json.loads(line)
        if (
            not isinstance(bundle, dict)
            or set(bundle) != {"schema", "version", "gpus", "nvswitches"}
            or bundle["schema"] != FABRIC_EVIDENCE_SCHEMA
            or type(bundle["version"]) is not int
            or bundle["version"] != 1
            or not isinstance(bundle["gpus"], list)
            or not bundle["gpus"]
            or not isinstance(bundle["nvswitches"], list)
            or len(bundle["nvswitches"]) != nvswitch_count
            or any(
                not isinstance(item, dict)
                or set(item) != {"certificate", "evidence"}
                or not all(isinstance(item[key], str) and item[key] for key in item)
                for item in bundle["nvswitches"]
            )
        ):
            raise NvTrustException("NVIDIA fabric evidence bundle is not canonical")
        return bundle

    async def get_nvswitch_state(self, expected_count: int) -> list[dict]:
        """The raw NSCQ TNVL status of exactly ``expected_count`` switches, sorted by uuid;
        consumers judge it. Any failure, timeout or non-canonical answer raises.
        """

        try:
            if (
                not isinstance(expected_count, int)
                or isinstance(expected_count, bool)
                or not 1 <= expected_count <= MAX_NVSWITCHES
            ):
                raise NvTrustException("NVSwitch state needs an expected switch count")
            document = json.loads(
                await self._last_output_line(
                    ["chutes-nvswitch-state", "--expected-count", str(expected_count)],
                    NVSWITCH_STATE_TIMEOUT_S,
                )
            )
            switches = (
                document.get("nvswitches") if isinstance(document, dict) else None
            )
            if (
                not isinstance(document, dict)
                or set(document) != {"schema", "version", "nvswitches"}
                or document["schema"] != NVSWITCH_STATE_SCHEMA
                or type(document["version"]) is not int
                or document["version"] != 1
                or not isinstance(switches, list)
                or len(switches) != expected_count
                or any(
                    not isinstance(item, dict)
                    or set(item) != {"uuid", "tnvl_status"}
                    or not isinstance(item["uuid"], str)
                    or not item["uuid"]
                    or type(item["tnvl_status"]) is not int
                    for item in switches
                )
                or [item["uuid"] for item in switches]
                != sorted({item["uuid"] for item in switches})
            ):
                raise NvTrustException("NVSwitch state document is not canonical")
            return switches
        except Exception as e:
            logger.error(f"Unexpected error reading NVSwitch state:{e}")
            raise NvTrustException("Unexpected error reading NVSwitch state.")

    def _filter_evidence(self, evidence: str, target_gpu_ids: Optional[list[str]]):
        filtered_evidence = evidence
        if target_gpu_ids:
            formatted_targets = [
                gpu_id if gpu_id.startswith("GPU") else f"GPU-{str(uuid.UUID(gpu_id))}"
                for gpu_id in target_gpu_ids
            ]
            if formatted_targets:
                evidence_list = json.loads(evidence)
                all_gpu_uids = self._get_gpu_ids()
                if (
                    not isinstance(evidence_list, list)
                    or len(evidence_list) != len(all_gpu_uids)
                    or len(formatted_targets) != len(set(formatted_targets))
                    or not set(formatted_targets).issubset(all_gpu_uids)
                ):
                    raise NvTrustException(
                        "NVTrust evidence cannot be bound to the requested GPU UUIDs"
                    )
                # NVML enumeration order -> the caller's UUID order, so the signed request maps
                # each UUID to its evidence unambiguously.
                evidence_by_uuid = dict(zip(all_gpu_uids, evidence_list, strict=True))
                filtered_evidence = json.dumps(
                    [evidence_by_uuid[gpu_id] for gpu_id in formatted_targets],
                    ensure_ascii=True,
                    allow_nan=False,
                    separators=(",", ":"),
                )

        return filtered_evidence

    def _get_gpu_ids(self):
        device_count = pynvml.nvmlDeviceGetCount()

        gpu_uids = []
        for i in range(device_count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            value = pynvml.nvmlDeviceGetUUID(handle)
            if isinstance(value, bytes):
                value = value.decode("ascii")
            if value.startswith("GPU-"):
                value = f"GPU-{value[4:].lower()}"
            gpu_uids.append(value)

        return gpu_uids


def fabric_evidence_items(raw: str, multi_gpu_mode: str) -> tuple[list, list]:
    """(GPU items, NVSwitch items) of one ``get_evidence`` answer for ``multi_gpu_mode``."""

    document = json.loads(raw)
    if multi_gpu_mode == "protected-pcie":
        if (
            not isinstance(document, dict)
            or document.get("schema") != FABRIC_EVIDENCE_SCHEMA
        ):
            raise NvTrustException("protected-pcie evidence is not a fabric bundle")
        return list(document["gpus"]), list(document["nvswitches"])
    if multi_gpu_mode not in MULTI_GPU_MODES or not isinstance(document, list):
        raise NvTrustException("GPU evidence is not a GPU item list")
    return document, []
