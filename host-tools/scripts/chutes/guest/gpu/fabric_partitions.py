"""NVIDIA Fabric Manager partition client for ``partitioned`` HGX hosts (FM User Guide 2.3, ch. 6).

A ctypes client of ``libnvfm`` on the root-owned socket host setup writes. Deactivation is confirmed
by a live-list re-read, because FM returns FM_ST_UNINITIALIZED for two unrelated cases. The library
loads at first use; one session at a time per process.
"""

from __future__ import annotations

import contextlib
import ctypes
import threading
import time
from typing import Any, Callable, Iterator

# The FM SDK library by SONAME, from the pinned FM SDK package (``FM_SDK_PACKAGE`` in host setup).
FM_LIBRARY_NAME = "libnvfm.so.1"

# Socket paths host setup writes into fabricmanager.cfg (FM p.30, p.67): the FM API this client
# uses, and FM's internal IPC (effective on A100/H100 only, FM p.32; hardening on B200/B300).
FM_SOCKET_DIRECTORY = "/run/chutes-fabricmanager"
FM_CMD_UNIX_SOCKET_PATH = FM_SOCKET_DIRECTORY + "/fm-cmd.socket"
FM_UNIX_SOCKET_PATH = FM_SOCKET_DIRECTORY + "/fm-ipc.socket"

# SDK values the FM guide prints (p.49).
FM_MAX_FABRIC_PARTITIONS = 64
FM_MAX_NUM_GPUS = 16
# SDK values the FM guide does not print; the host image build checks them against the SDK header.
FM_MAX_STR_LENGTH = 256
FM_UUID_BUFFER_SIZE = 80
FM_DEVICE_PCI_BUS_ID_BUFFER_SIZE = 32
# MAKE_FM_PARAM_VERSION(typeName, ver) = sizeof(typeName) | (ver << 24)
FM_PARAM_VERSION_SHIFT = 24
FM_ST_SUCCESS = 0
FM_ST_BADPARAM = -1
FM_ST_GENERIC_ERROR = -2
FM_ST_NOT_SUPPORTED = -3
FM_ST_UNINITIALIZED = -4
FM_ST_TIMEOUT = -5
FM_ST_VERSION_MISMATCH = -6
FM_ST_IN_USE = -7
FM_ST_NOT_CONFIGURED = -8
FM_ST_CONNECTION_NOT_VALID = -9
FM_ST_NVLINK_ERROR = -10

# The header-checked values, by their header names (the image-build check).
FM_HEADER_DEFINES = {
    "FM_MAX_FABRIC_PARTITIONS": FM_MAX_FABRIC_PARTITIONS,
    "FM_MAX_NUM_GPUS": FM_MAX_NUM_GPUS,
    "FM_MAX_STR_LENGTH": FM_MAX_STR_LENGTH,
    "FM_UUID_BUFFER_SIZE": FM_UUID_BUFFER_SIZE,
    "FM_DEVICE_PCI_BUS_ID_BUFFER_SIZE": FM_DEVICE_PCI_BUS_ID_BUFFER_SIZE,
}
FM_RETURN_CODES = {
    "FM_ST_SUCCESS": FM_ST_SUCCESS,
    "FM_ST_BADPARAM": FM_ST_BADPARAM,
    "FM_ST_GENERIC_ERROR": FM_ST_GENERIC_ERROR,
    "FM_ST_NOT_SUPPORTED": FM_ST_NOT_SUPPORTED,
    "FM_ST_UNINITIALIZED": FM_ST_UNINITIALIZED,
    "FM_ST_TIMEOUT": FM_ST_TIMEOUT,
    "FM_ST_VERSION_MISMATCH": FM_ST_VERSION_MISMATCH,
    "FM_ST_IN_USE": FM_ST_IN_USE,
    "FM_ST_NOT_CONFIGURED": FM_ST_NOT_CONFIGURED,
    "FM_ST_CONNECTION_NOT_VALID": FM_ST_CONNECTION_NOT_VALID,
    "FM_ST_NVLINK_ERROR": FM_ST_NVLINK_ERROR,
}
# The versioned parameter macros the client uses: macro -> (struct type name, version).
FM_PARAM_VERSION_MACROS = {
    "fmConnectParams_version": ("fmConnectParams_v1", 1),
    "fmFabricPartitionList_version": ("fmFabricPartitionList_v2", 2),
}

# Bounds (the SDK's own connection timeout; the waits are re-read loops).
FM_CONNECT_TIMEOUT_MS = 5000
FM_READY_TIMEOUT_SECS = 180.0
FM_PARTITION_STATE_TIMEOUT_SECS = 60.0
FM_POLL_INTERVAL_SECS = 1.0
FM_SESSION_LOCK_TIMEOUT_SECS = 300.0

_RETURN_NAMES = {value: name for name, value in FM_RETURN_CODES.items()}
_UNAVAILABLE_CODES = frozenset(
    {
        FM_ST_NOT_CONFIGURED,
        FM_ST_NOT_SUPPORTED,
        FM_ST_TIMEOUT,
        FM_ST_CONNECTION_NOT_VALID,
    }
)
_SESSION_LOCK = threading.Lock()


class FmConnectParamsV1(ctypes.Structure):
    """``fmConnectParams_v1`` (FM p.49)."""

    _fields_ = [
        ("version", ctypes.c_uint),
        ("addressInfo", ctypes.c_char * FM_MAX_STR_LENGTH),
        ("timeoutMs", ctypes.c_uint),
        ("addressIsUnixSocket", ctypes.c_uint),
    ]


class FmFabricPartitionGpuInfo(ctypes.Structure):
    """``fmFabricPartitionGpuInfo_t`` (FM p.50)."""

    _fields_ = [
        ("physicalId", ctypes.c_uint),
        ("uuid", ctypes.c_char * FM_UUID_BUFFER_SIZE),
        ("pciBusId", ctypes.c_char * FM_DEVICE_PCI_BUS_ID_BUFFER_SIZE),
        ("numNvLinksAvailable", ctypes.c_uint),
        ("maxNumNvLinks", ctypes.c_uint),
        ("nvlinkLineRateMBps", ctypes.c_uint),
    ]


class FmFabricPartitionInfo(ctypes.Structure):
    """``fmFabricPartitionInfo_t`` (FM p.50; ``fmFabricPartitionId_t`` an unsigned int)."""

    _fields_ = [
        ("partitionId", ctypes.c_uint),
        ("isActive", ctypes.c_uint),
        ("numGpus", ctypes.c_uint),
        ("gpuInfo", FmFabricPartitionGpuInfo * FM_MAX_NUM_GPUS),
    ]


class FmFabricPartitionListV2(ctypes.Structure):
    """``fmFabricPartitionList_v2`` (FM p.50)."""

    _fields_ = [
        ("version", ctypes.c_uint),
        ("numPartitions", ctypes.c_uint),
        ("maxNumPartitions", ctypes.c_uint),
        ("partitionInfo", FmFabricPartitionInfo * FM_MAX_FABRIC_PARTITIONS),
    ]


def make_fm_param_version(structure: type, version: int) -> int:
    """``MAKE_FM_PARAM_VERSION`` over the in-tree structure."""

    return ctypes.sizeof(structure) | (version << FM_PARAM_VERSION_SHIFT)


FM_CONNECT_PARAMS_VERSION = make_fm_param_version(FmConnectParamsV1, 1)
FM_FABRIC_PARTITION_LIST_VERSION = make_fm_param_version(FmFabricPartitionListV2, 2)

# (symbol, argtypes); every symbol returns fmReturn_t (an int enum).
_SIGNATURES: tuple[tuple[str, tuple[Any, ...]], ...] = (
    ("fmLibInit", ()),
    ("fmLibShutdown", ()),
    (
        "fmConnect",
        (ctypes.POINTER(FmConnectParamsV1), ctypes.POINTER(ctypes.c_void_p)),
    ),
    ("fmDisconnect", (ctypes.c_void_p,)),
    (
        "fmGetSupportedFabricPartitions",
        (ctypes.c_void_p, ctypes.POINTER(FmFabricPartitionListV2)),
    ),
    ("fmActivateFabricPartition", (ctypes.c_void_p, ctypes.c_uint)),
    ("fmDeactivateFabricPartition", (ctypes.c_void_p, ctypes.c_uint)),
)


def return_code_name(code: int) -> str:
    return _RETURN_NAMES.get(code, f"FM_ST_UNKNOWN({code})")


def _failure(code: str, message: str, **evidence: Any) -> Exception:
    # Lazy: host setup imports this module's constants at image build without allocation's imports.
    from chutes.guest.gpu.allocation import GpuAllocationFailure

    return GpuAllocationFailure(code, message, evidence=evidence)


def _code_failure(operation: str, code: int, **evidence: Any) -> Exception:
    if operation == "connect" or code in _UNAVAILABLE_CODES:
        failure_code = "fabric_manager_unavailable"
    elif operation == "activate" and code == FM_ST_IN_USE:
        failure_code = "fabric_partition_in_use"
    elif operation == "activate" and code == FM_ST_BADPARAM:
        failure_code = "fabric_partition_unknown"
    else:
        failure_code = "fabric_manager_error"
    return _failure(
        failure_code,
        f"Fabric Manager {operation} returned {return_code_name(code)}",
        operation=operation,
        return_code=code,
        return_name=return_code_name(code),
        **evidence,
    )


def _default_loader(name: str) -> Any:
    return ctypes.CDLL(name)


def _load_library(loader: Callable[[str], Any] | None) -> Any:
    try:
        library = (loader or _default_loader)(FM_LIBRARY_NAME)
    except OSError as exc:
        raise _failure(
            "fabric_manager_unavailable",
            f"the FM SDK library {FM_LIBRARY_NAME} cannot be loaded: {exc}",
            operation="load",
            library=FM_LIBRARY_NAME,
            reason="library_missing",
        ) from exc
    for symbol, argtypes in _SIGNATURES:
        try:
            function = getattr(library, symbol)
        except AttributeError as exc:
            raise _failure(
                "fabric_manager_unavailable",
                f"the FM SDK library {FM_LIBRARY_NAME} lacks {symbol}",
                operation="load",
                library=FM_LIBRARY_NAME,
                symbol=symbol,
                reason="symbol_missing",
            ) from exc
        if hasattr(function, "argtypes"):
            # A real foreign function: declare its C signature.
            function.argtypes = list(argtypes)
            function.restype = ctypes.c_int
    return library


def _partition_id(value: Any) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not 0 <= value < FM_MAX_FABRIC_PARTITIONS
    ):
        raise _failure(
            "fabric_partition_unknown",
            f"invalid fabric partition id {value!r}",
            partition_id=repr(value),
        )
    return value


def _malformed(message: str) -> Exception:
    return _failure(
        "fabric_manager_error",
        f"malformed Fabric Manager partition list: {message}",
        operation="list",
    )


def _parse_partition_list(listing: FmFabricPartitionListV2) -> list[dict[str, Any]]:
    count = int(listing.numPartitions)
    if count > FM_MAX_FABRIC_PARTITIONS:
        raise _malformed(f"{count} partitions")
    partitions: dict[int, dict[str, Any]] = {}
    for index in range(count):
        info = listing.partitionInfo[index]
        partition_id = int(info.partitionId)
        gpus = int(info.numGpus)
        active = int(info.isActive)
        if partition_id in partitions:
            raise _malformed(f"partition {partition_id} listed twice")
        if not 1 <= gpus <= FM_MAX_NUM_GPUS:
            raise _malformed(f"partition {partition_id} has {gpus} GPUs")
        if active not in (0, 1):
            raise _malformed(f"partition {partition_id} isActive {active}")
        physical_ids = [int(info.gpuInfo[slot].physicalId) for slot in range(gpus)]
        if len(set(physical_ids)) != gpus:
            raise _malformed(f"partition {partition_id} repeats a GPU physical id")
        partitions[partition_id] = {
            "partition_id": partition_id,
            "physical_ids": sorted(physical_ids),
            "is_active": bool(active),
        }
    return [partitions[key] for key in sorted(partitions)]


def _entry(
    partitions: list[dict[str, Any]], partition_id: int
) -> dict[str, Any] | None:
    return next(
        (item for item in partitions if item["partition_id"] == partition_id), None
    )


class FabricPartitionClient:
    """The FM partition client; ``library_loader`` injects a fake ``libnvfm``.

    Each public method runs inside a session; ``with client:`` holds one session across several
    calls (init, connect, the calls, disconnect, shutdown).
    """

    def __init__(
        self,
        *,
        socket_path: str = FM_CMD_UNIX_SOCKET_PATH,
        library_loader: Callable[[str], Any] | None = None,
        connect_timeout_ms: int = FM_CONNECT_TIMEOUT_MS,
        ready_timeout_secs: float = FM_READY_TIMEOUT_SECS,
        state_timeout_secs: float = FM_PARTITION_STATE_TIMEOUT_SECS,
        poll_interval_secs: float = FM_POLL_INTERVAL_SECS,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        encoded = socket_path.encode("ascii")
        if not socket_path.startswith("/") or len(encoded) >= FM_MAX_STR_LENGTH:
            raise ValueError(f"invalid Fabric Manager socket path {socket_path!r}")
        self.socket_path = socket_path
        self._address = encoded
        self._library_loader = library_loader
        self._connect_timeout_ms = int(connect_timeout_ms)
        self._ready_timeout_secs = float(ready_timeout_secs)
        self._state_timeout_secs = float(state_timeout_secs)
        self._poll_interval_secs = float(poll_interval_secs)
        self._clock = clock
        self._sleep = sleep
        self._library: Any = None
        self._handle: ctypes.c_void_p | None = None
        self._depth = 0

    # -- the library and the session ------------------------------------------------------

    def _lib(self) -> Any:
        if self._library is None:
            self._library = _load_library(self._library_loader)
        return self._library

    def __enter__(self) -> "FabricPartitionClient":
        self._open()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self._close(raising=exc_type is None)

    @contextlib.contextmanager
    def _session(self) -> Iterator[None]:
        self._open()
        try:
            yield
        except BaseException:
            self._close(raising=False)
            raise
        self._close(raising=True)

    def _open(self) -> None:
        if self._depth:
            self._depth += 1
            return
        library = self._lib()
        if not _SESSION_LOCK.acquire(timeout=FM_SESSION_LOCK_TIMEOUT_SECS):
            raise _failure(
                "fabric_manager_unavailable",
                "another Fabric Manager session holds the FM SDK library",
                operation="session",
                reason="session_busy",
            )
        try:
            code = int(library.fmLibInit())
            if code != FM_ST_SUCCESS:
                raise _code_failure("init", code)
            params = FmConnectParamsV1()
            params.version = FM_CONNECT_PARAMS_VERSION
            params.addressInfo = self._address
            params.timeoutMs = self._connect_timeout_ms
            params.addressIsUnixSocket = 1
            handle = ctypes.c_void_p()
            code = int(library.fmConnect(ctypes.byref(params), ctypes.byref(handle)))
            if code != FM_ST_SUCCESS:
                library.fmLibShutdown()
                raise _code_failure("connect", code, socket_path=self.socket_path)
        except BaseException:
            _SESSION_LOCK.release()
            raise
        self._handle = handle
        self._depth = 1

    def _close(self, *, raising: bool) -> None:
        if self._depth > 1:
            self._depth -= 1
            return
        if not self._depth:
            return
        library, handle = self._library, self._handle
        self._depth, self._handle = 0, None
        codes = []
        try:
            try:
                codes.append(("disconnect", int(library.fmDisconnect(handle))))
            finally:
                codes.append(("shutdown", int(library.fmLibShutdown())))
        finally:
            _SESSION_LOCK.release()
        if raising:
            for operation, code in codes:
                if code != FM_ST_SUCCESS:
                    raise _code_failure(operation, code)

    def _read_list(self) -> tuple[int, list[dict[str, Any]] | None]:
        listing = FmFabricPartitionListV2()
        listing.version = FM_FABRIC_PARTITION_LIST_VERSION
        code = int(
            self._lib().fmGetSupportedFabricPartitions(
                self._handle, ctypes.byref(listing)
            )
        )
        if code != FM_ST_SUCCESS:
            return code, None
        return code, _parse_partition_list(listing)

    # -- partition calls ----------------------------------------------------------------------

    def supported_partitions(self) -> list[dict[str, Any]]:
        """The live list ``[{"partition_id", "physical_ids", "is_active"}]``, by id.

        Physical ids are the ``nvidia-smi -q`` module ids (FM p.52).
        """

        with self._session():
            code, partitions = self._read_list()
            if partitions is None:
                raise _code_failure("list", code)
            return partitions

    def wait_until_ready(self) -> list[dict[str, Any]]:
        """The live list once FM answers; a bounded wait over ``FM_ST_NOT_CONFIGURED`` only."""

        with self._session():
            deadline = self._clock() + self._ready_timeout_secs
            while True:
                code, partitions = self._read_list()
                if partitions is not None:
                    return partitions
                if code != FM_ST_NOT_CONFIGURED or self._clock() >= deadline:
                    raise _code_failure(
                        "list", code, ready_timeout_secs=self._ready_timeout_secs
                    )
                self._sleep(self._poll_interval_secs)

    def activate(self, partition_id: int) -> None:
        """One ``fmActivateFabricPartition`` call (Shared NVSwitch mode only, FM p.54)."""

        partition = _partition_id(partition_id)
        with self._session():
            code = int(self._lib().fmActivateFabricPartition(self._handle, partition))
            if code != FM_ST_SUCCESS:
                raise _code_failure("activate", code, partition_id=partition)

    def wait_until_active(self, partition_id: int) -> list[dict[str, Any]]:
        """A bounded live-list re-read until it shows ``partition_id`` active."""

        partition = _partition_id(partition_id)
        with self._session():
            deadline = self._clock() + self._state_timeout_secs
            while True:
                code, partitions = self._read_list()
                if partitions is None:
                    raise _failure(
                        "fabric_partition_activation_failed",
                        f"the live partition list could not be re-read "
                        f"({return_code_name(code)})",
                        partition_id=partition,
                        reread_return_code=code,
                    )
                entry = _entry(partitions, partition)
                if entry is None:
                    raise _failure(
                        "fabric_partition_unknown",
                        f"fabric partition {partition} is not in the live list",
                        partition_id=partition,
                    )
                if entry["is_active"]:
                    return partitions
                if self._clock() >= deadline:
                    raise _failure(
                        "fabric_partition_activation_failed",
                        f"fabric partition {partition} is not active after "
                        f"{self._state_timeout_secs:g}s",
                        partition_id=partition,
                    )
                self._sleep(self._poll_interval_secs)

    def deactivate(self, partition_id: int) -> list[dict[str, Any]]:
        """Deactivate, idempotently; success only when the re-read shows it inactive."""

        partition = _partition_id(partition_id)
        with self._session():
            code = int(self._lib().fmDeactivateFabricPartition(self._handle, partition))
            reread_code, partitions = self._read_list()
            if partitions is None:
                raise _failure(
                    "fabric_partition_deactivation_failed",
                    f"the live partition list could not be re-read "
                    f"({return_code_name(reread_code)})",
                    partition_id=partition,
                    return_code=code,
                    reread_return_code=reread_code,
                )
            entry = _entry(partitions, partition)
            if entry is None:
                raise _failure(
                    "fabric_partition_unknown",
                    f"fabric partition {partition} is not in the live list",
                    partition_id=partition,
                    return_code=code,
                )
            if entry["is_active"]:
                raise _failure(
                    "fabric_partition_deactivation_failed",
                    f"fabric partition {partition} is still active "
                    f"({return_code_name(code)})",
                    partition_id=partition,
                    return_code=code,
                )
            return partitions
