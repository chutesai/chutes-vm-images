"""The host launcher's NVIDIA Fabric Manager (FM) partition client
(``chutes.guest.gpu.fabric_partitions``) against a fake ``libnvfm``.

Every non-success code is a typed ``GpuAllocationFailure`` and every state change is confirmed by
a re-read; importing the module loads no library. The partition table is the HGX B200 default of
Table 12.4 in the NVIDIA Fabric Manager User Guide. Synthetic: no FM, SDK or GPU is touched.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (REPO_ROOT / "host-tools" / "scripts",):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from chutes.guest.gpu import fabric_partitions as fm  # noqa: E402
from chutes.guest.gpu.allocation import GpuAllocationFailure  # noqa: E402

# FM Table 12.4 (HGX B200 default partitions): id -> GPU physical (module) ids.
TABLE_12_4 = {
    1: [1, 2, 3, 4, 5, 6, 7, 8],
    2: [1, 2, 3, 4],
    3: [5, 6, 7, 8],
    4: [1, 2],
    5: [3, 4],
    6: [5, 6],
    7: [7, 8],
    **{8 + index: [index + 1] for index in range(8)},
}
HANDLE = 0x5EED
SYMBOLS = (
    "fmLibInit",
    "fmLibShutdown",
    "fmConnect",
    "fmDisconnect",
    "fmGetSupportedFabricPartitions",
    "fmActivateFabricPartition",
    "fmDeactivateFabricPartition",
)
FAILURE_CODES = sorted(
    code for code in fm.FM_RETURN_CODES.values() if code != fm.FM_ST_SUCCESS
) + [-99, 7]


class FakeFm:
    """A fake ``libnvfm``: Python callables, so the client declares no C signature on them."""

    def __init__(self, table=None, *, active=()):
        self.calls: list[tuple] = []
        self.table = {pid: list(ids) for pid, ids in (table or TABLE_12_4).items()}
        self.active = set(active)
        # symbol -> list of return codes to answer first (then FM_ST_SUCCESS).
        self.codes: dict[str, list[int]] = {}
        self.deactivate_takes_effect = True
        self.activate_takes_effect_after = 0
        self.pending_activation: int | None = None
        self.lists = 0

    def _code(self, symbol: str) -> int:
        queue = self.codes.get(symbol)
        return queue.pop(0) if queue else fm.FM_ST_SUCCESS

    def fmLibInit(self):
        self.calls.append(("fmLibInit",))
        return self._code("fmLibInit")

    def fmLibShutdown(self):
        self.calls.append(("fmLibShutdown",))
        return self._code("fmLibShutdown")

    def fmConnect(self, params_ref, handle_ref):
        params = params_ref._obj
        self.calls.append(
            (
                "fmConnect",
                params.addressInfo.decode("ascii"),
                params.addressIsUnixSocket,
                params.timeoutMs,
                params.version,
            )
        )
        code = self._code("fmConnect")
        if code == fm.FM_ST_SUCCESS:
            handle_ref._obj.value = HANDLE
        return code

    def fmDisconnect(self, handle):
        self.calls.append(("fmDisconnect", handle.value))
        return self._code("fmDisconnect")

    def fmGetSupportedFabricPartitions(self, handle, listing_ref):
        listing = listing_ref._obj
        self.calls.append(
            ("fmGetSupportedFabricPartitions", handle.value, listing.version)
        )
        code = self._code("fmGetSupportedFabricPartitions")
        if code != fm.FM_ST_SUCCESS:
            return code
        self.lists += 1
        if (
            self.pending_activation is not None
            and self.lists > self.activate_takes_effect_after
        ):
            self.active.add(self.pending_activation)
            self.pending_activation = None
        listing.numPartitions = len(self.table)
        listing.maxNumPartitions = fm.FM_MAX_FABRIC_PARTITIONS
        for index, (pid, ids) in enumerate(sorted(self.table.items())):
            info = listing.partitionInfo[index]
            info.partitionId = pid
            info.isActive = 1 if pid in self.active else 0
            info.numGpus = len(ids)
            # FM lists a partition's GPUs in its own order; the client sorts.
            for slot, physical_id in enumerate(reversed(ids)):
                info.gpuInfo[slot].physicalId = physical_id
        return code

    def fmActivateFabricPartition(self, handle, partition_id):
        self.calls.append(("fmActivateFabricPartition", handle.value, partition_id))
        code = self._code("fmActivateFabricPartition")
        if code == fm.FM_ST_SUCCESS:
            self.lists = 0
            self.pending_activation = partition_id
        return code

    def fmDeactivateFabricPartition(self, handle, partition_id):
        self.calls.append(("fmDeactivateFabricPartition", handle.value, partition_id))
        if self.deactivate_takes_effect:
            self.active.discard(partition_id)
        return self._code("fmDeactivateFabricPartition")


class Clock:
    def __init__(self):
        self.now = 1000.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def _client(fake, **kwargs):
    loads: list[str] = []

    def loader(name):
        loads.append(name)
        return fake

    clock = kwargs.pop("clock", None) or Clock()
    client = fm.FabricPartitionClient(
        library_loader=loader, clock=clock, sleep=clock.sleep, **kwargs
    )
    return client, loads, clock


def _names(fake) -> list[str]:
    return [call[0] for call in fake.calls]


class _Raises:
    def __init__(self, code: str):
        self.code = code
        self.failure: GpuAllocationFailure | None = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        assert exc_type is not None, f"no failure raised; expected {self.code}"
        assert isinstance(exc, GpuAllocationFailure), repr(exc)
        assert exc.code == self.code, (exc.code, exc.evidence)
        self.failure = exc
        return True


# --- Session, call sequence and C signatures --------------------------------------------------


IMPORT_PROBE = """
import ctypes, sys

loads = []


def record(*args, **kwargs):
    loads.append(args)
    raise AssertionError("a library was loaded")


ctypes.CDLL = record
ctypes.cdll.LoadLibrary = record
from chutes.guest.gpu import fabric_partitions as fm

fm.FabricPartitionClient()
assert fm.FM_CMD_UNIX_SOCKET_PATH and fm.FM_UNIX_SOCKET_PATH and fm.FM_HEADER_DEFINES
assert loads == [], loads
# Host setup imports this module's constants: the allocation graph is not pulled in.
assert "chutes.guest.gpu.allocation" not in sys.modules
print("no-library")
"""


def test_importing_the_module_or_building_a_client_loads_no_library():
    env = {
        **os.environ,
        "PYTHONPATH": str(REPO_ROOT / "host-tools" / "scripts"),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    result = subprocess.run(
        [sys.executable, "-B", "-c", IMPORT_PROBE],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "no-library"


def test_the_call_sequence_against_a_fake_library():
    fake = FakeFm()
    client, loads, _clock = _client(fake)
    assert loads == []  # loaded at first use
    with client:
        partitions = client.supported_partitions()
        client.activate(3)
    assert loads == [fm.FM_LIBRARY_NAME]
    assert fake.calls == [
        ("fmLibInit",),
        (
            "fmConnect",
            fm.FM_CMD_UNIX_SOCKET_PATH,
            1,
            fm.FM_CONNECT_TIMEOUT_MS,
            fm.FM_CONNECT_PARAMS_VERSION,
        ),
        ("fmGetSupportedFabricPartitions", HANDLE, fm.FM_FABRIC_PARTITION_LIST_VERSION),
        ("fmActivateFabricPartition", HANDLE, 3),
        ("fmDisconnect", HANDLE),
        ("fmLibShutdown",),
    ]
    assert partitions == [
        {"partition_id": pid, "physical_ids": ids, "is_active": False}
        for pid, ids in sorted(TABLE_12_4.items())
    ]
    # A bare call is its own session; the library stays loaded once.
    fake.calls.clear()
    client.supported_partitions()
    assert _names(fake) == [
        "fmLibInit",
        "fmConnect",
        "fmGetSupportedFabricPartitions",
        "fmDisconnect",
        "fmLibShutdown",
    ]
    assert loads == [fm.FM_LIBRARY_NAME]


def test_the_socket_constants_and_the_documented_layouts():
    assert fm.FM_CMD_UNIX_SOCKET_PATH.startswith(fm.FM_SOCKET_DIRECTORY + "/")
    assert fm.FM_UNIX_SOCKET_PATH.startswith(fm.FM_SOCKET_DIRECTORY + "/")
    assert fm.FM_CMD_UNIX_SOCKET_PATH != fm.FM_UNIX_SOCKET_PATH
    assert len(fm.FM_CMD_UNIX_SOCKET_PATH.encode()) < fm.FM_MAX_STR_LENGTH
    uint = ctypes.sizeof(ctypes.c_uint)
    assert ctypes.sizeof(fm.FmConnectParamsV1) == 3 * uint + fm.FM_MAX_STR_LENGTH
    gpu = 4 * uint + fm.FM_UUID_BUFFER_SIZE + fm.FM_DEVICE_PCI_BUS_ID_BUFFER_SIZE
    assert ctypes.sizeof(fm.FmFabricPartitionGpuInfo) == gpu
    partition = 3 * uint + fm.FM_MAX_NUM_GPUS * gpu
    assert ctypes.sizeof(fm.FmFabricPartitionInfo) == partition
    assert ctypes.sizeof(fm.FmFabricPartitionListV2) == (
        3 * uint + fm.FM_MAX_FABRIC_PARTITIONS * partition
    )
    assert fm.FM_CONNECT_PARAMS_VERSION == ctypes.sizeof(fm.FmConnectParamsV1) | 1 << 24
    assert fm.FM_FABRIC_PARTITION_LIST_VERSION == (
        ctypes.sizeof(fm.FmFabricPartitionListV2) | 2 << 24
    )
    # Every header-checked value is exposed by its header name (the image build checks them).
    assert fm.FM_HEADER_DEFINES == {
        "FM_MAX_FABRIC_PARTITIONS": 64,
        "FM_MAX_NUM_GPUS": 16,
        "FM_MAX_STR_LENGTH": fm.FM_MAX_STR_LENGTH,
        "FM_UUID_BUFFER_SIZE": fm.FM_UUID_BUFFER_SIZE,
        "FM_DEVICE_PCI_BUS_ID_BUFFER_SIZE": fm.FM_DEVICE_PCI_BUS_ID_BUFFER_SIZE,
    }
    assert len(set(fm.FM_RETURN_CODES.values())) == len(fm.FM_RETURN_CODES) == 11
    with pytest.raises(ValueError):
        fm.FabricPartitionClient(socket_path="relative.socket")
    with pytest.raises(ValueError):
        fm.FabricPartitionClient(socket_path="/" + "x" * fm.FM_MAX_STR_LENGTH)


def test_the_c_signatures_carry_the_structures_through_a_real_call_boundary():
    """Real ctypes foreign functions (callbacks) stand in for libnvfm's symbols."""

    seen: dict[str, object] = {}
    prototype0 = ctypes.CFUNCTYPE(ctypes.c_int)
    prototype1 = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)
    prototype2 = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
    prototype_id = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint)

    def connect(params_address, handle_address):
        params = fm.FmConnectParamsV1.from_address(params_address)
        seen["connect"] = (
            params.addressInfo.decode(),
            params.addressIsUnixSocket,
            params.version,
        )
        ctypes.c_void_p.from_address(handle_address).value = HANDLE
        return fm.FM_ST_SUCCESS

    def listing(handle, listing_address):
        result = fm.FmFabricPartitionListV2.from_address(listing_address)
        seen["list"] = (handle, result.version)
        result.numPartitions = 1
        result.partitionInfo[0].partitionId = 6
        result.partitionInfo[0].isActive = 1
        result.partitionInfo[0].numGpus = 2
        result.partitionInfo[0].gpuInfo[0].physicalId = 6
        result.partitionInfo[0].gpuInfo[1].physicalId = 5
        return fm.FM_ST_SUCCESS

    def by_id(name):
        def call(handle, partition_id):
            seen[name] = (handle, partition_id)
            return fm.FM_ST_SUCCESS

        return call

    library = type("Library", (), {})()
    library.fmLibInit = prototype0(lambda: fm.FM_ST_SUCCESS)
    library.fmLibShutdown = prototype0(lambda: fm.FM_ST_SUCCESS)
    library.fmConnect = prototype2(connect)
    library.fmDisconnect = prototype1(lambda handle: fm.FM_ST_SUCCESS)
    library.fmGetSupportedFabricPartitions = prototype2(listing)
    library.fmActivateFabricPartition = prototype_id(by_id("activate"))
    library.fmDeactivateFabricPartition = prototype_id(by_id("deactivate"))
    client = fm.FabricPartitionClient(library_loader=lambda name: library)
    with client:
        assert client.supported_partitions() == [
            {"partition_id": 6, "physical_ids": [5, 6], "is_active": True}
        ]
        client.activate(6)
    assert library.fmConnect.argtypes == [
        ctypes.POINTER(fm.FmConnectParamsV1),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    assert library.fmActivateFabricPartition.restype is ctypes.c_int
    assert seen["connect"] == (
        fm.FM_CMD_UNIX_SOCKET_PATH,
        1,
        fm.FM_CONNECT_PARAMS_VERSION,
    )
    assert seen["list"] == (HANDLE, fm.FM_FABRIC_PARTITION_LIST_VERSION)
    assert seen["activate"] == (HANDLE, 6)


# --- Return codes -----------------------------------------------------------------------------


def _expected(operation: str, code: int) -> str:
    unavailable = {
        fm.FM_ST_NOT_CONFIGURED,
        fm.FM_ST_NOT_SUPPORTED,
        fm.FM_ST_TIMEOUT,
        fm.FM_ST_CONNECTION_NOT_VALID,
    }
    if operation == "connect" or code in unavailable:
        return "fabric_manager_unavailable"
    if operation == "activate" and code == fm.FM_ST_IN_USE:
        return "fabric_partition_in_use"
    if operation == "activate" and code == fm.FM_ST_BADPARAM:
        return "fabric_partition_unknown"
    return "fabric_manager_error"


@pytest.mark.parametrize("code", FAILURE_CODES)
@pytest.mark.parametrize(
    ("operation", "symbol"),
    [
        ("init", "fmLibInit"),
        ("connect", "fmConnect"),
        ("list", "fmGetSupportedFabricPartitions"),
        ("activate", "fmActivateFabricPartition"),
        ("disconnect", "fmDisconnect"),
        ("shutdown", "fmLibShutdown"),
    ],
)
def test_every_non_success_code_is_a_typed_failure(operation, symbol, code):
    fake = FakeFm()
    fake.codes[symbol] = [code]
    client, _loads, _clock = _client(fake)
    call = client.activate if operation == "activate" else client.supported_partitions
    args = (4,) if operation == "activate" else ()
    with _Raises(_expected(operation, code)) as raised:
        call(*args)
    assert raised.failure.evidence["operation"] == operation
    assert raised.failure.evidence["return_code"] == code
    # The session is always closed and the process-wide lock released.
    assert fm._SESSION_LOCK.acquire(blocking=False)
    fm._SESSION_LOCK.release()
    names = _names(fake)
    if operation == "init":
        assert names == ["fmLibInit"]
    elif operation == "connect":
        assert names == ["fmLibInit", "fmConnect", "fmLibShutdown"]
    else:
        assert names[-2:] == ["fmDisconnect", "fmLibShutdown"]
    # The next session works.
    fake.calls.clear()
    assert len(client.supported_partitions()) == len(TABLE_12_4)


def test_fm_st_in_use_is_distinct():
    outcomes = {}
    for code in FAILURE_CODES:
        fake = FakeFm()
        fake.codes["fmActivateFabricPartition"] = [code]
        client, _loads, _clock = _client(fake)
        with _Raises(_expected("activate", code)) as raised:
            client.activate(2)
        outcomes[code] = raised.failure.code
    assert outcomes[fm.FM_ST_IN_USE] == "fabric_partition_in_use"
    assert [
        code
        for code, outcome in outcomes.items()
        if outcome == "fabric_partition_in_use"
    ] == [fm.FM_ST_IN_USE]


def test_the_ready_wait_is_bounded_and_waits_only_over_not_configured():
    fake = FakeFm()
    fake.codes["fmGetSupportedFabricPartitions"] = [fm.FM_ST_NOT_CONFIGURED] * 2
    client, _loads, clock = _client(fake)
    assert len(client.wait_until_ready()) == len(TABLE_12_4)
    assert clock.sleeps == [fm.FM_POLL_INTERVAL_SECS] * 2
    # Never ready: a typed failure at the bound.
    fake = FakeFm()
    fake.codes["fmGetSupportedFabricPartitions"] = [fm.FM_ST_NOT_CONFIGURED] * 10_000
    client, _loads, clock = _client(fake, ready_timeout_secs=5, poll_interval_secs=1)
    with _Raises("fabric_manager_unavailable"):
        client.wait_until_ready()
    assert clock.sleeps == [1.0] * 5
    # Not in Shared mode: no wait at all.
    fake = FakeFm()
    fake.codes["fmGetSupportedFabricPartitions"] = [fm.FM_ST_NOT_SUPPORTED]
    client, _loads, clock = _client(fake)
    with _Raises("fabric_manager_unavailable"):
        client.wait_until_ready()
    assert clock.sleeps == []


def _raw_list(fill):
    def answer(handle, listing_ref):
        fill(listing_ref._obj)
        return fm.FM_ST_SUCCESS

    return answer


def _partition(listing, index, pid, ids, active=0):
    info = listing.partitionInfo[index]
    info.partitionId, info.isActive, info.numGpus = pid, active, len(ids)
    for slot, physical_id in enumerate(ids):
        info.gpuInfo[slot].physicalId = physical_id


def _too_many(listing):
    listing.numPartitions = fm.FM_MAX_FABRIC_PARTITIONS + 1


def _no_gpu(listing):
    listing.numPartitions = 1
    _partition(listing, 0, 2, [])


def _too_many_gpus(listing):
    listing.numPartitions = 1
    _partition(listing, 0, 2, list(range(1, 17)))
    listing.partitionInfo[0].numGpus = fm.FM_MAX_NUM_GPUS + 1


def _repeated_gpu(listing):
    listing.numPartitions = 1
    _partition(listing, 0, 2, [1, 1])


def _repeated_partition(listing):
    listing.numPartitions = 2
    _partition(listing, 0, 4, [1, 2])
    _partition(listing, 1, 4, [3, 4])


def _odd_active(listing):
    listing.numPartitions = 1
    _partition(listing, 0, 4, [1, 2], active=2)


@pytest.mark.parametrize(
    ("fill", "reason"),
    [
        (_too_many, "65 partitions"),
        (_no_gpu, "has 0 GPUs"),
        (_too_many_gpus, "has 17 GPUs"),
        (_repeated_gpu, "repeats a GPU physical id"),
        (_repeated_partition, "listed twice"),
        (_odd_active, "isActive 2"),
    ],
)
def test_a_malformed_list_is_a_typed_failure(fill, reason):
    fake = FakeFm()
    fake.fmGetSupportedFabricPartitions = _raw_list(fill)
    client, _loads, _clock = _client(fake)
    with _Raises("fabric_manager_error") as raised:
        client.supported_partitions()
    assert reason in str(raised.failure)
    assert fm._SESSION_LOCK.acquire(blocking=False)
    fm._SESSION_LOCK.release()


# --- Deactivation and activation, confirmed by the re-read ------------------------------------


def test_deactivating_an_inactive_partition_is_confirmed_by_the_re_read():
    fake = FakeFm()
    fake.codes["fmDeactivateFabricPartition"] = [fm.FM_ST_UNINITIALIZED]
    client, _loads, _clock = _client(fake)
    partitions = client.deactivate(5)
    assert _entry(partitions, 5)["is_active"] is False
    assert _names(fake) == [
        "fmLibInit",
        "fmConnect",
        "fmDeactivateFabricPartition",
        "fmGetSupportedFabricPartitions",
        "fmDisconnect",
        "fmLibShutdown",
    ]


def _entry(partitions, pid):
    return next(item for item in partitions if item["partition_id"] == pid)


def test_the_same_code_while_the_re_read_shows_it_active_is_a_failure():
    fake = FakeFm(active={5})
    fake.deactivate_takes_effect = False
    fake.codes["fmDeactivateFabricPartition"] = [fm.FM_ST_UNINITIALIZED]
    client, _loads, _clock = _client(fake)
    with _Raises("fabric_partition_deactivation_failed") as raised:
        client.deactivate(5)
    assert raised.failure.evidence["return_code"] == fm.FM_ST_UNINITIALIZED


def test_success_is_also_confirmed_by_the_re_read():
    fake = FakeFm(active={4})
    client, _loads, _clock = _client(fake)
    assert _entry(client.deactivate(4), 4)["is_active"] is False
    fake = FakeFm(active={4})
    fake.deactivate_takes_effect = False
    client, _loads, _clock = _client(fake)
    with _Raises("fabric_partition_deactivation_failed"):
        client.deactivate(4)


@pytest.mark.parametrize(
    "reread",
    [fm.FM_ST_CONNECTION_NOT_VALID, fm.FM_ST_GENERIC_ERROR, fm.FM_ST_NOT_CONFIGURED],
)
def test_a_failing_re_read_is_a_failure(reread):
    fake = FakeFm(active={4})
    fake.codes["fmGetSupportedFabricPartitions"] = [reread]
    client, _loads, _clock = _client(fake)
    with _Raises("fabric_partition_deactivation_failed") as raised:
        client.deactivate(4)
    assert raised.failure.evidence["reread_return_code"] == reread


def test_an_id_absent_from_the_live_list_or_invalid_is_unknown():
    fake = FakeFm()
    fake.codes["fmDeactivateFabricPartition"] = [fm.FM_ST_BADPARAM]
    client, _loads, _clock = _client(fake)
    with _Raises("fabric_partition_unknown"):
        client.deactivate(40)
    for bad in (-1, fm.FM_MAX_FABRIC_PARTITIONS, True, "3", None):
        fake.calls.clear()
        with _Raises("fabric_partition_unknown"):
            client.deactivate(bad)
        with _Raises("fabric_partition_unknown"):
            client.activate(bad)
        assert fake.calls == []


def test_activation_is_confirmed_by_a_bounded_re_read():
    fake = FakeFm()
    fake.activate_takes_effect_after = 2
    client, _loads, clock = _client(fake)
    with client:
        client.activate(2)
        partitions = client.wait_until_active(2)
    assert _entry(partitions, 2)["is_active"] is True
    assert clock.sleeps == [fm.FM_POLL_INTERVAL_SECS] * 2
    # Never active within the bound.
    fake = FakeFm()
    client, _loads, clock = _client(fake, state_timeout_secs=3, poll_interval_secs=1)
    with _Raises("fabric_partition_activation_failed"):
        client.wait_until_active(2)
    assert clock.sleeps == [1.0] * 3
    # A failing re-read, and an unknown id.
    fake = FakeFm()
    fake.codes["fmGetSupportedFabricPartitions"] = [fm.FM_ST_CONNECTION_NOT_VALID]
    client, _loads, _clock = _client(fake)
    with _Raises("fabric_partition_activation_failed"):
        client.wait_until_active(2)
    with _Raises("fabric_partition_unknown"):
        client.wait_until_active(40)


# --- A missing library or symbol --------------------------------------------------------------


def test_a_missing_library_is_a_typed_failure_never_a_silent_success():
    def missing(name):
        raise OSError(f"{name}: cannot open shared object file")

    client = fm.FabricPartitionClient(library_loader=missing)
    calls = (
        client.supported_partitions,
        client.wait_until_ready,
        lambda: client.activate(2),
        lambda: client.wait_until_active(2),
        lambda: client.deactivate(2),
    )
    for call in calls:
        with _Raises("fabric_manager_unavailable") as raised:
            call()
        assert raised.failure.evidence["reason"] == "library_missing"
    with _Raises("fabric_manager_unavailable"):
        with client:
            pass


@pytest.mark.parametrize("symbol", SYMBOLS)
def test_a_missing_symbol_is_a_typed_failure(symbol):
    fake = FakeFm()
    library = type("Library", (), {})()
    for name in SYMBOLS:
        if name != symbol:
            setattr(library, name, getattr(fake, name))
    client, _loads, _clock = _client(library)
    with _Raises("fabric_manager_unavailable") as raised:
        client.supported_partitions()
    assert raised.failure.evidence["symbol"] == symbol
    assert fake.calls == []
    assert fm._SESSION_LOCK.acquire(blocking=False)
    fm._SESSION_LOCK.release()
