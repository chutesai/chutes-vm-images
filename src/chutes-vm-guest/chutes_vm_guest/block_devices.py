"""Resolve the measured SCSI by-id link once and pin its block-device descriptor."""

import os
import re
import stat
from contextlib import ExitStack, contextmanager

from chutes_guest_common.vm_volumes import vm_volume_by_id


@contextmanager
def open_volume_devices(serials: dict[str, str], *, dev_root: str = "/dev"):
    """Reject redirected links, non-block nodes and aliases before disk operations.

    Only the one standard udev link is followed explicitly. Every directory and
    final node is opened with O_NOFOLLOW; callers pass the retained descriptors
    to child processes so a later by-id replacement cannot redirect formatting.
    """
    with ExitStack() as stack:
        descriptors = {}
        if serials:
            directory_flags = (
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
            )
            dev_fd = os.open(dev_root, directory_flags)
            stack.callback(os.close, dev_fd)
            disk_fd = os.open("disk", directory_flags, dir_fd=dev_fd)
            stack.callback(os.close, disk_fd)
            by_id_fd = os.open("by-id", directory_flags, dir_fd=disk_fd)
            stack.callback(os.close, by_id_fd)
            devices = set()
            for identity, serial in serials.items():
                target = os.readlink(vm_volume_by_id(serial), dir_fd=by_id_fd)
                if not re.fullmatch(r"\.\./\.\./sd[a-z]+", target):
                    raise RuntimeError(
                        "VM volume by-id link must identify a whole SCSI disk"
                    )
                fd = os.open(
                    target.removeprefix("../../"),
                    os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
                    dir_fd=dev_fd,
                )
                stack.callback(os.close, fd)
                info = os.fstat(fd)
                if not stat.S_ISBLK(info.st_mode):
                    raise RuntimeError("VM volume must be a block device")
                if info.st_rdev in devices:
                    raise RuntimeError(
                        "VM volumes must resolve to distinct block devices"
                    )
                devices.add(info.st_rdev)
                descriptors[identity] = fd
        yield descriptors
