"""Unit tests for post-launch QEMU vCPU thread pinning helpers."""

from unittest.mock import MagicMock, patch

import pytest

from chutes.guest.post_launch import (
    HOST_CORES_PER_NODE,
    apply_post_launch_tuning,
    expand_cpulist,
    find_qemu_pid,
    host_gpu_bdfs,
    host_node_cores,
    pin_qemu_threads,
)

# --- expand_cpulist ---


def test_expand_cpulist_single_range():
    assert expand_cpulist("0-3") == [1, 2, 3]


def test_expand_cpulist_multiple_ranges():
    assert expand_cpulist("0-1,4-5") == [1, 4, 5]


def test_expand_cpulist_excludes_cpu_zero():
    assert 0 not in expand_cpulist("0,2,4")


def test_expand_cpulist_single_cpus():
    assert expand_cpulist("1,3,5") == [1, 3, 5]


def test_expand_cpulist_empty_string():
    assert expand_cpulist("") == []


# --- find_qemu_pid ---


def test_find_qemu_pid_returns_pid_when_pidfile_and_proc_exist(tmp_path):
    pidfile = tmp_path / "td.pid"
    pidfile.write_text("12345\n")

    with patch("chutes.guest.post_launch.os.path.exists", return_value=True):
        pid = find_qemu_pid(pidfile=str(pidfile))

    assert pid == 12345


def test_find_qemu_pid_returns_none_when_pidfile_missing(tmp_path):
    assert find_qemu_pid(pidfile=str(tmp_path / "missing.pid")) is None


def test_find_qemu_pid_returns_none_when_process_gone(tmp_path):
    pidfile = tmp_path / "td.pid"
    pidfile.write_text("99999\n")

    with patch("chutes.guest.post_launch.os.path.exists", return_value=False):
        pid = find_qemu_pid(pidfile=str(pidfile))

    assert pid is None


def test_find_qemu_pid_returns_none_for_corrupt_pidfile(tmp_path):
    pidfile = tmp_path / "td.pid"
    pidfile.write_text("not-a-number\n")
    assert find_qemu_pid(pidfile=str(pidfile)) is None


# --- apply_post_launch_tuning: the pin_threads gate ---


def test_apply_pins_threads_when_pid_found():
    pin = MagicMock()

    with (
        patch("chutes.guest.post_launch.find_qemu_pid", return_value=42),
        patch("chutes.guest.post_launch.pin_qemu_threads", pin),
        patch("chutes.guest.post_launch.time.sleep"),
    ):
        apply_post_launch_tuning(
            pidfile="/tmp/fake.pid",
            vcpus_total=16,
            host_nodes=[0, 1],
            guest_gpus=["0000:19:00.0"],
            pin_threads=True,
        )

    pin.assert_called_once_with(
        42, vcpus_total=16, host_nodes=[0, 1], guest_gpus=["0000:19:00.0"]
    )


def test_apply_skips_pin_when_pin_threads_false():
    pin = MagicMock()

    with (
        patch("chutes.guest.post_launch.pin_qemu_threads", pin),
        patch("chutes.guest.post_launch.time.sleep"),
    ):
        apply_post_launch_tuning(
            pidfile="/tmp/fake.pid",
            vcpus_total=16,
            host_nodes=[0, 1],
            guest_gpus=["0000:19:00.0"],
            pin_threads=False,
        )

    pin.assert_not_called()


def test_apply_warns_when_pid_not_found(capsys):
    pin = MagicMock()

    with (
        patch("chutes.guest.post_launch.find_qemu_pid", return_value=None),
        patch("chutes.guest.post_launch.pin_qemu_threads", pin),
        patch("chutes.guest.post_launch.time.sleep"),
    ):
        apply_post_launch_tuning(
            pidfile="/tmp/fake.pid",
            vcpus_total=16,
            host_nodes=[0, 1],
            guest_gpus=["0000:19:00.0"],
            pin_threads=True,
        )

    pin.assert_not_called()
    assert "Warning" in capsys.readouterr().out


# --- pin_qemu_threads: every GPU's own CPUs ---

# Two sockets of 32 cores with two threads: even CPUs on node 0, CPU n and n + 64 share a core.
_NODES = {node: [cpu for cpu in range(128) if cpu % 2 == node] for node in (0, 1)}
_GPUS = [f"0000:{bus}:00.0" for bus in ("19", "3b", "4c", "5d", "9b", "bb", "cb", "db")]


def _pin(guest_gpus, vcpus, *, host_gpus=_GPUS, cores=32, at_start=()):
    """CPUs each vCPU may use after pinning, by vCPU, and the IOthread's."""
    nodes = {n: [c for c in cpus if c % 64 < 2 * cores] for n, cpus in _NODES.items()}
    asked = {}

    def taskset(cmd, **_kwargs):
        assert cmd[:2] == ["taskset", "-pc"]
        asked[int(cmd[3])] = [int(cpu) for cpu in cmd[2].split(",")]
        return MagicMock(returncode=0)

    def node_cores(node):
        return [[c, c + 64] for c in nodes[node] if 0 < c < 64]

    with (
        patch("chutes.guest.post_launch._run_root", side_effect=taskset),
        patch(
            "chutes.guest.post_launch.host_node_cpus",
            side_effect=lambda node: [cpu for cpu in nodes[node] if cpu],
        ),
        patch("chutes.guest.post_launch.host_node_cores", side_effect=node_cores),
        patch("chutes.guest.post_launch.host_gpu_bdfs", return_value=list(host_gpus)),
        patch("chutes.guest.post_launch.gpus_at_start", return_value=list(at_start)),
        patch(
            "chutes.guest.post_launch._vcpu_thread_ids",
            return_value=[(vcpu, 1000 + vcpu) for vcpu in range(vcpus)],
        ),
        patch("chutes.guest.post_launch._iothread_ids", return_value=[5000]),
    ):
        pin_qemu_threads(
            42, vcpus_total=vcpus, host_nodes=[0, 1], guest_gpus=guest_gpus
        )
    return [asked[1000 + vcpu] for vcpu in range(vcpus)], asked[5000]


def test_eight_single_gpu_guests_never_share_a_cpu_and_leave_the_host_its_cores():
    taken = []
    for gpu in _GPUS:
        cpus, iothread = _pin([gpu], 14)
        # One CPU per vCPU, on the host node that holds the vCPU's memory.
        assert all(len(own) == 1 for own in cpus)
        assert [own[0] % 2 for own in cpus] == [0] * 7 + [1] * 7
        taken += [own[0] for own in cpus]
        assert iothread[0] not in taken
    assert len(taken) == len(set(taken)) == 8 * 14
    for node in (0, 1):
        whole = [
            core
            for core in range(node, 64, 2)
            if core not in taken and core + 64 not in taken
        ]
        # CPU 0's core comes on top of the cores the plan keeps free.
        assert len(whole) >= HOST_CORES_PER_NODE + (node == 0)
    assert 0 not in taken and 64 not in taken


def test_only_a_fixed_pair_of_gpus_shares_one_core_of_each_node():
    cores = {gpu: [own[0] % 64 for own in _pin([gpu], 14)[0]] for gpu in _GPUS}
    for gpu, own in cores.items():
        # Three whole cores and one thread of a fourth on each node, different cores first.
        assert len(set(own[:3])) == len(set(own[7:10])) == 3
        assert len(set(own[:7])) == len(set(own[7:])) == 4
        for other in set(_GPUS) - {gpu}:
            shared = set(own) & set(cores[other])
            # The same fixed pair on both nodes, each with its last vCPU of the node.
            pair = _GPUS.index(gpu) // 2 == _GPUS.index(other) // 2
            assert shared == ({own[6], own[13]} if pair else set())


def test_a_gpu_keeps_its_cpus_whatever_else_runs():
    assert _pin(["0000:cb:00.0"], 14) == _pin(["0000:cb:00.0"], 14)
    assert [own[0] for own in _pin(["0000:19:00.0"], 14)[0]] == [
        *(2, 4, 6, 66, 68, 70, 8),
        *(1, 3, 5, 65, 67, 69, 7),
    ]
    assert [own[0] for own in _pin(["0000:3b:00.0"], 14)[0]] == [
        *(10, 12, 14, 74, 76, 78, 72),
        *(9, 11, 13, 73, 75, 77, 71),
    ]


def test_a_gpu_keeps_its_cpus_when_another_one_drops_off_the_bus():
    """Counted among the GPUs that are still there, the next guest would get a running one's CPUs."""
    left = [gpu for gpu in _GPUS if gpu != _GPUS[2]]
    for gpu in left:
        assert _pin([gpu], 14, host_gpus=left, at_start=_GPUS) == _pin([gpu], 14)
    moved = {own[0] for own in _pin([_GPUS[4]], 14, host_gpus=left)[0]}
    assert moved & {own[0] for own in _pin([_GPUS[3]], 14)[0]}


def test_a_two_gpu_guest_gets_the_cpus_of_both():
    both = sorted(own[0] for own in _pin(_GPUS[2:4], 28)[0])
    single = [own[0] for gpu in _GPUS[2:4] for own in _pin([gpu], 14)[0]]
    assert both == sorted(single)


@pytest.mark.parametrize("count", [5, 6, 7])
def test_a_guest_with_most_gpus_leaves_the_others_their_cpus(count):
    many = {own[0] for own in _pin(_GPUS[:count], 14 * count)[0]}
    assert len(many) == 14 * count
    for gpu in _GPUS[count:]:
        assert not many & {own[0] for own in _pin([gpu], 14)[0]}


def test_a_guest_that_fills_a_host_with_unknown_gpus_keeps_one_cpu_per_vcpu():
    assert _pin(_GPUS, 120, host_gpus=[]) == _pin(_GPUS, 120)


def test_a_guest_with_the_whole_board_keeps_one_cpu_per_vcpu():
    cpus, iothread = _pin(_GPUS, 120)
    flat = [own[0] for own in cpus]
    assert all(len(own) == 1 for own in cpus) and len(set(flat)) == 120
    assert [cpu % 2 for cpu in flat] == [0] * 60 + [1] * 60
    assert 0 not in flat and iothread == [124] and 124 not in flat
    assert flat == [
        [cpu for cpu in _NODES[vcpu // 60] if cpu][vcpu % (63 + vcpu // 60)]
        for vcpu in range(120)
    ]


@pytest.mark.parametrize(
    "case",
    [
        {"guest_gpus": ["0000:aa:00.0"], "vcpus": 14},
        {"guest_gpus": [], "vcpus": 14},
        {"guest_gpus": _GPUS[:3], "vcpus": 28},
        {"guest_gpus": _GPUS[:1], "vcpus": 14, "host_gpus": []},
        {"guest_gpus": _GPUS[:1], "vcpus": 14, "cores": 29},
    ],
    ids=["unknown-gpu", "no-gpu", "uneven-share", "no-host-gpus", "too-few-cores"],
)
def test_without_a_plan_the_scheduler_spreads_the_guest_over_its_nodes(case, capsys):
    cpus, _iothread = _pin(case.pop("guest_gpus"), case.pop("vcpus"), **case)
    for vcpu, own in enumerate(cpus):
        assert len(own) > len(cpus) and 0 not in own
        assert {cpu % 2 for cpu in own} == {int(vcpu >= len(cpus) // 2)}
    assert "the scheduler spreads it" in capsys.readouterr().out


def test_host_gpus_are_read_from_sysfs_without_the_switches(tmp_path):
    for name, vendor, pci_class in (
        ("0000:bb:00.0", "0x10de", "0x030200"),
        ("0000:19:00.0", "0x10de", "0x030200"),
        ("0000:07:00.0", "0x10de", "0x068000"),
        ("0000:01:00.0", "0x102b", "0x030000"),
    ):
        (tmp_path / name).mkdir()
        (tmp_path / name / "vendor").write_text(vendor + "\n")
        (tmp_path / name / "class").write_text(pci_class + "\n")
    (tmp_path / "0000:ff:00.0").mkdir()
    assert host_gpu_bdfs(str(tmp_path)) == ["0000:19:00.0", "0000:bb:00.0"]
    assert host_gpu_bdfs(str(tmp_path / "missing")) == []


def test_host_cores_leave_out_the_core_of_cpu_zero(tmp_path):
    for cpu in range(8):
        path = tmp_path / f"cpu{cpu}" / "topology"
        path.mkdir(parents=True)
        (path / "thread_siblings_list").write_text(f"{cpu % 4},{cpu % 4 + 4}\n")
    with patch("chutes.guest.post_launch.host_node_cpus", return_value=[2, 4, 6]):
        assert host_node_cores(0, str(tmp_path)) == [[2, 6]]
        assert host_node_cores(0, str(tmp_path / "missing")) == []
        path = tmp_path / "cpu2" / "topology" / "thread_siblings_list"
        path.write_text("\n")
        assert host_node_cores(0, str(tmp_path)) == []
