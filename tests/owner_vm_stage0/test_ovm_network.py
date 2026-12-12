"""Stage-0 networking the owner OS keeps: the /run netplan (0600 on the file itself), kernel wg0
with the key on stdin, peers on 10.66.0.N/32."""

import os
import stat

import pytest
import yaml
from chutes_owner_vm_stage0 import network


@pytest.mark.parametrize("umask", [0o000, 0o022, 0o077])
def test_the_netplan_file_is_0600_whatever_the_umask(tmp_path, umask):
    path = tmp_path / "netplan" / "60-chutes-vm.yaml"
    previous = os.umask(umask)
    try:
        network.write_netplan(network.dhcp_netplan("42:01:0A:80:0F:DE"), path)
    finally:
        os.umask(previous)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    document = yaml.safe_load(path.read_text())
    ethernet = document["network"]["ethernets"]["primary"]
    assert ethernet == {
        "match": {"macaddress": "42:01:0a:80:0f:de"},
        "dhcp4": True,
        "critical": True,
    }
    assert document["network"]["renderer"] == "networkd"


def test_the_bare_metal_netplan_is_static_and_critical():
    document = network.static_netplan("192.0.2.10/24", "192.0.2.1", "8.8.8.8")
    ethernet = document["network"]["ethernets"]["any-ethernet"]
    assert ethernet["addresses"] == ["192.0.2.10/24"]
    assert ethernet["routes"] == [{"to": "default", "via": "192.0.2.1"}]
    assert ethernet["critical"] is True
    with pytest.raises(ValueError):
        network.static_netplan("192.0.2.10/24", "198.51.100.1", "8.8.8.8")
    with pytest.raises(ValueError):
        network.dhcp_netplan("not-a-mac")


def test_the_primary_nic_is_the_default_route(tmp_path):
    route = tmp_path / "route"
    route.write_text(
        "Iface\tDestination\tGateway\n"
        "wg0\t0000420A\t00000000\n"
        "ens4\t00000000\t01008000\n"
    )
    sys_net = tmp_path / "net"
    (sys_net / "ens4").mkdir(parents=True)
    (sys_net / "ens4" / "address").write_text("42:01:0a:80:0f:de\n")
    assert network.primary_nic(route, sys_net) == ("ens4", "42:01:0a:80:0f:de")


def fake_nic(sys_net, name, mac, driver=None):
    """A /sys/class/net entry; a bound device's ``device/driver`` links to its driver's directory."""
    (sys_net / name).mkdir(parents=True)
    (sys_net / name / "address").write_text(mac + "\n")
    if driver:
        drivers = sys_net.parent / "bus/pci/drivers" / driver
        drivers.mkdir(parents=True, exist_ok=True)
        (sys_net / name / "device").mkdir()
        (sys_net / name / "device" / "driver").symlink_to(drivers)


def no_route(tmp_path):
    route = tmp_path / "route"
    route.write_text("Iface\tDestination\tGateway\n")
    return route


def test_before_any_route_the_primary_nic_is_the_gvnic(tmp_path):
    """Stage 0 before its DHCP lease (no default route yet): the one NIC bound to gve."""
    sys_net = tmp_path / "class/net"
    fake_nic(sys_net, "lo", "00:00:00:00:00:00")
    fake_nic(sys_net, "wg0", "00:00:00:00:00:00")
    fake_nic(sys_net, "ens5", "52:54:00:12:34:56", driver="virtio_net")
    fake_nic(sys_net, "ens4", "42:01:0a:80:0f:de", driver="gve")
    route = no_route(tmp_path)
    assert network.nic_driver("ens4", sys_net) == "gve"
    assert network.nic_driver("wg0", sys_net) is None
    assert network.primary_nic(route, sys_net) == ("ens4", "42:01:0a:80:0f:de")
    assert network.netplan_for_gcp(route, sys_net)["network"]["ethernets"]["primary"][
        "match"
    ] == {"macaddress": "42:01:0a:80:0f:de"}


@pytest.mark.parametrize("gvnics", [0, 2])
def test_without_a_route_or_exactly_one_gvnic_the_primary_nic_is_refused(
    tmp_path, gvnics
):
    sys_net = tmp_path / "class/net"
    fake_nic(sys_net, "ens5", "52:54:00:12:34:56", driver="virtio_net")
    for index in range(gvnics):
        fake_nic(sys_net, f"ens{6 + index}", f"42:01:0a:80:0f:0{index}", driver="gve")
    with pytest.raises(RuntimeError, match=f"{gvnics} NICs bound to gve"):
        network.primary_nic(no_route(tmp_path), sys_net)


def test_the_default_route_names_the_primary_nic_before_the_driver(tmp_path):
    """After the lease the route decides (the handover's case)."""
    sys_net = tmp_path / "class/net"
    fake_nic(sys_net, "ens4", "42:01:0a:80:0f:de", driver="gve")
    fake_nic(sys_net, "ens5", "42:01:0a:80:0f:df", driver="gve")
    route = tmp_path / "route"
    route.write_text("Iface\tDestination\tGateway\nens5\t00000000\t01008000\n")
    assert network.primary_nic(route, sys_net) == ("ens5", "42:01:0a:80:0f:df")


@pytest.mark.asyncio
async def test_wireguard_takes_its_key_on_stdin_never_in_argv(runner):
    private, public = network.server_key()
    peers = [bytes(range(32)), bytes(range(1, 33))]
    runner.answer("ip link show", b"", returncode=1)  # no wg0 yet
    await network.configure_wireguard(private, peers, runner)
    argvs = [argv for argv, _ in runner.calls]
    assert argvs[1] == ["ip", "link", "add", "dev", "wg0", "type", "wireguard"]
    wg_argv, wg_stdin = runner.calls[2]
    assert wg_argv[:6] == [
        "wg",
        "set",
        "wg0",
        "private-key",
        "/dev/stdin",
        "listen-port",
    ]
    assert wg_argv[6] == "51820"
    from chutes_owner_vm_stage0.protocol import b64

    assert wg_stdin == (b64(private) + "\n").encode()
    assert all(b64(private) not in arg for argv in argvs for arg in argv)
    assert wg_argv[7:] == [
        "peer",
        b64(peers[0]),
        "allowed-ips",
        "10.66.0.2/32",
        "peer",
        b64(peers[1]),
        "allowed-ips",
        "10.66.0.3/32",
    ]
    assert ["ip", "address", "replace", "10.66.0.1/24", "dev", "wg0"] in argvs
    assert ["ip", "link", "set", "dev", "wg0", "mtu", "1280", "up"] in argvs


def test_the_result_wireguard_block_is_the_clients_shape():
    block = network.wireguard_block("PUB", [bytes(32)])
    assert set(block) == {
        "server_public_key",
        "listen_port",
        "overlay_server_ip",
        "peers",
    }
    assert block["overlay_server_ip"] == "10.66.0.1"
    assert block["peers"] == [{"public_key": "A" * 43 + "=", "address": "10.66.0.2/32"}]
