"""Validate the immutable application entrypoint before measurement and sealing."""

import argparse
import hashlib
import os
import re
import stat
from pathlib import Path


def application_tree_sha256(directory: Path) -> str:
    """Bind an explicit application directory without following links or devices.

    Imported directories become root-owned 0755 directories. Regular file modes
    are preserved, so their bytes and permissions both enter the build binding.
    This is also run against the copied guest tree before sealing it.
    """
    if ".." in directory.parts:
        raise ValueError("Application directory must not contain traversal")
    directory = directory.absolute()
    descriptor = os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    digest = hashlib.sha256()
    files = 0

    def identity(info: os.stat_result) -> tuple:
        return (
            info.st_dev,
            info.st_ino,
            info.st_mode,
            info.st_nlink,
            info.st_size,
            info.st_mtime_ns,
            info.st_ctime_ns,
        )

    def walk(parent: int, prefix: str, device: int) -> None:
        nonlocal files
        before = os.fstat(parent)
        if before.st_dev != device:
            raise ValueError("Application tree crosses a filesystem boundary")
        digest.update(f"directory\0{prefix}\0".encode("ascii"))
        for name in sorted(os.listdir(parent)):
            relative = f"{prefix}/{name}" if prefix else name
            if not re.fullmatch(r"[A-Za-z0-9_.-]{1,255}", name) or len(relative) > 768:
                raise ValueError("Application tree has a noncanonical path")
            info = os.stat(name, dir_fd=parent, follow_symlinks=False)
            if info.st_dev != device:
                raise ValueError("Application tree crosses a filesystem boundary")
            if stat.S_ISDIR(info.st_mode):
                child = os.open(
                    name,
                    os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                    dir_fd=parent,
                )
                try:
                    if identity(os.fstat(child)) != identity(info):
                        raise ValueError("Application directory changed during import")
                    walk(child, relative, device)
                finally:
                    os.close(child)
            elif stat.S_ISREG(info.st_mode):
                if info.st_nlink != 1 or info.st_mode & 0o7022:
                    raise ValueError(
                        f"Application file is linked, writable or privileged: {relative}"
                        " (chmod -R go-w DIR takes away write access for others)"
                    )
                child = os.open(
                    name,
                    os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                    dir_fd=parent,
                )
                try:
                    if identity(os.fstat(child)) != identity(info):
                        raise ValueError("Application file changed during import")
                    content = hashlib.sha256()
                    while chunk := os.read(child, 1024 * 1024):
                        content.update(chunk)
                    if identity(os.fstat(child)) != identity(info):
                        raise ValueError("Application file changed during import")
                finally:
                    os.close(child)
                digest.update(
                    f"file\0{relative}\0{stat.S_IMODE(info.st_mode):04o}\0"
                    f"{content.hexdigest()}\0".encode("ascii")
                )
                files += 1
            else:
                raise ValueError("Application tree contains a symlink or special file")
        if identity(os.fstat(parent)) != identity(before):
            raise ValueError("Application directory changed during import")

    try:
        for component in directory.parts[1:]:
            child = os.open(
                component,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=descriptor,
            )
            os.close(descriptor)
            descriptor = child
        walk(descriptor, "", os.fstat(descriptor).st_dev)
    finally:
        os.close(descriptor)
    if not files:
        raise ValueError("Application tree contains no regular files")
    return digest.hexdigest()


def _require_application_access(info: os.stat_result, *, directory: bool) -> None:
    # Require access using the unit's fixed UID/GID1000, without relying on extra groups.
    permissions = stat.S_IMODE(info.st_mode)
    required = 0o50 if info.st_gid == 1000 else 0o5
    if permissions & required != required:
        kind = "directory" if directory else "entrypoint"
        raise ValueError(f"Application account cannot read and execute the {kind}")


def validate_entrypoint(
    entrypoint: str, *, root: Path = Path("/"), owner_uid: int = 0
) -> None:
    """Walk descriptors without following links or crossing the immutable root."""
    if not re.fullmatch(r"/opt/application/[A-Za-z0-9_./-]{1,768}", entrypoint):
        raise ValueError("Entrypoint must be a bounded absolute application path")
    components = entrypoint.split("/")[1:]
    if any(component in {"", ".", ".."} for component in components):
        raise ValueError("Entrypoint path must have canonical components")
    directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        root_info = os.fstat(directory)
        if root_info.st_uid != owner_uid or root_info.st_mode & 0o022:
            raise ValueError("Root directory must be owned by root and immutable")
        _require_application_access(root_info, directory=True)
        root_device = root_info.st_dev
        for component in components[:-1]:
            child = os.open(
                component,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=directory,
            )
            os.close(directory)
            directory = child
            info = os.fstat(directory)
            if (
                info.st_uid != owner_uid
                or info.st_mode & 0o022
                or info.st_dev != root_device
            ):
                raise ValueError(
                    "Application ancestor must be owned by root and immutable"
                )
            _require_application_access(info, directory=True)
        before = os.stat(components[-1], dir_fd=directory, follow_symlinks=False)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("Entrypoint must be a regular file before opening it")
        descriptor = os.open(
            components[-1],
            os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
            dir_fd=directory,
        )
        try:
            info = os.fstat(descriptor)
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_nlink != 1
                or info.st_uid != owner_uid
                or info.st_mode & 0o6022
                or info.st_dev != root_device
                or info.st_size == 0
                or (info.st_dev, info.st_ino) != (before.st_dev, before.st_ino)
            ):
                raise ValueError(
                    "Entrypoint must be a single root-owned immutable regular file"
                )
            _require_application_access(info, directory=False)
        finally:
            os.close(descriptor)
    finally:
        os.close(directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entrypoint", nargs="?")
    parser.add_argument("--application-dir", type=Path)
    parser.add_argument("--expected-sha256", help="without it, the directory's digest is printed")
    args = parser.parse_args()
    try:
        if args.application_dir is not None and args.expected_sha256 is None:
            if args.entrypoint is not None:
                raise ValueError("Name the application directory alone to print its digest")
            print(application_tree_sha256(args.application_dir))
        elif args.application_dir is not None:
            if args.entrypoint is not None or not re.fullmatch(
                r"[0-9a-f]{64}", args.expected_sha256 or ""
            ):
                raise ValueError("Application import requires its exact build binding")
            if application_tree_sha256(args.application_dir) != args.expected_sha256:
                raise ValueError("Copied application differs from the build input")
        elif args.entrypoint and args.expected_sha256 is None:
            validate_entrypoint(args.entrypoint)
        else:
            raise ValueError("Expected one application entrypoint path")
    except (OSError, ValueError) as error:
        raise SystemExit(f"Invalid immutable application entrypoint: {error}") from None
