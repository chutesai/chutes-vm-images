"""Topology fingerprints: the passed-through device shape that, with a profile's fixed CPU/RAM,
determines RTMR0.

A profile lists the shapes it has measurements for (``baselined_measurements``); detection
fingerprints a live host (``host_topology_fingerprint``) for comparison.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class NumaTopology:
    """Guest-NUMA path (host has exactly 2 NUMA nodes and the profile enables it).

    Each field is the per-device host NUMA node in sorted-BDF order: the node layout drives the
    guest PXB-PCIe grouping. Empty means the device class is not passed through.
    """

    gpu_nodes: tuple[int, ...]
    nvswitch_nodes: tuple[int, ...] = ()
    ib_nodes: tuple[int, ...] = ()


@dataclass(frozen=True)
class FlatTopology:
    """Flat fallback (host is not 2-NUMA-node, or the profile disables guest NUMA).

    One flat guest node with no PXB grouping, so only the device counts reach RTMR0.
    """

    gpu_count: int
    nvswitch_count: int = 0
    ib_count: int = 0


TopologyFingerprint = NumaTopology | FlatTopology
