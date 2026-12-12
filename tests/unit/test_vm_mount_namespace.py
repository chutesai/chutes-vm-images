"""Owner filesystems must be mounted where subsequent app/SSH units can see them."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from chutes_vm_guest import service


def namespace_stats(monkeypatch, *, current=(4, 31), initial=(4, 31), error=None):
    def stat(path):
        if error is not None:
            raise error
        device, inode = {
            "/proc/self/ns/mnt": current,
            "/proc/1/ns/mnt": initial,
        }[path]
        return SimpleNamespace(st_dev=device, st_ino=inode)

    monkeypatch.setattr(service, "os", SimpleNamespace(stat=stat))


@pytest.mark.asyncio
async def test_private_namespace_rejects_before_identity_or_provisioning(monkeypatch):
    namespace_stats(monkeypatch, current=(4, 32))
    read = Mock(side_effect=AssertionError("must not read owner launch inputs"))
    create = Mock(side_effect=AssertionError("must not create guest identity"))
    monkeypatch.setattr(service, "read_regular", read)
    monkeypatch.setattr(service, "VmService", create)
    with pytest.raises(RuntimeError, match="guest init mount namespace"):
        await service.run()
    read.assert_not_called()
    create.assert_not_called()


def test_initial_mount_namespace_is_accepted(monkeypatch):
    namespace_stats(monkeypatch)
    service.require_initial_mount_namespace()


@pytest.mark.parametrize("current", [(4, 32), (5, 31)])
def test_namespace_comparison_uses_device_and_inode(monkeypatch, current):
    namespace_stats(monkeypatch, current=current)
    with pytest.raises(RuntimeError, match="guest init mount namespace"):
        service.require_initial_mount_namespace()


@pytest.mark.parametrize(
    "error", [PermissionError("private detail"), FileNotFoundError()]
)
def test_unavailable_namespace_inspection_fails_closed(monkeypatch, error):
    namespace_stats(monkeypatch, error=error)
    with pytest.raises(RuntimeError, match="guest init mount namespace") as failure:
        service.require_initial_mount_namespace()
    assert "private detail" not in str(failure.value)
