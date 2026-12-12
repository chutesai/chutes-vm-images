#!/usr/bin/env python3
"""Select deterministic source inputs from a Git index plus explicit artifacts."""

from __future__ import annotations

import os
import posixpath
import stat
import subprocess  # nosec B404
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterable, Sequence

_DIRECTORY_FLAGS = os.O_RDONLY | os.O_CLOEXEC | os.O_DIRECTORY | os.O_NOFOLLOW
_FILE_FLAGS = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW
FileIdentity = tuple[int, int, int, int, int, int]


@dataclass(frozen=True)
class _FileCapture:
    payload: bytes
    identity: FileIdentity


@dataclass(frozen=True)
class SourceFile:
    """One manifest/archive member with bytes captured from a safe file descriptor."""

    path: str
    origin: Path
    payload: bytes
    identity: FileIdentity
    mode: int

    def verified_payload(self) -> bytes:
        current = _capture_explicit_artifact(
            self.origin,
            f"GPU source {self.path}",
            expected_identity=self.identity,
        )
        if current.identity != self.identity or current.payload != self.payload:
            raise ValueError(f"GPU source changed after capture: {self.path}")
        return self.payload


def _run_git(root: Path, *arguments: str) -> bytes:
    result = subprocess.run(  # nosec B603 B607
        ["git", "-C", str(root), *arguments],
        check=False,
        capture_output=True,
    )
    if result.returncode != 0:
        error = result.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"GPU source requires a valid Git index: {error}")
    return result.stdout


def _canonical_relative_path(value: str, label: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if (
        not value
        or "\\" in value
        or path.is_absolute()
        or path.as_posix() != value
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise ValueError(f"{label} must be one canonical relative POSIX path")
    return path


def canonical_explicit_path(path: Path) -> str:
    """Return a lexical absolute key without following any symlink."""

    return os.path.abspath(os.fspath(path))


def _open_absolute_directory(path: Path, label: str) -> int:
    absolute = Path(canonical_explicit_path(path))
    current_fd: int | None = None
    try:
        current_fd = os.open("/", _DIRECTORY_FLAGS)
        for part in absolute.parts[1:]:
            next_fd = os.open(part, _DIRECTORY_FLAGS, dir_fd=current_fd)
            os.close(current_fd)
            current_fd = next_fd
        return current_fd
    except OSError as exc:
        if current_fd is not None:
            os.close(current_fd)
        raise ValueError(f"{label} could not be opened safely: {absolute}") from exc


def _stable_regular_payload(
    file_fd: int,
    label: str,
    expected_identity: FileIdentity | None = None,
) -> _FileCapture:
    before = os.fstat(file_fd)
    if not stat.S_ISREG(before.st_mode):
        raise ValueError(f"{label} is not a regular file")
    before_identity = (
        before.st_dev,
        before.st_ino,
        before.st_mode,
        before.st_size,
        before.st_mtime_ns,
        before.st_ctime_ns,
    )
    if expected_identity is not None and before_identity != expected_identity:
        raise ValueError(f"{label} changed after capture")
    chunks = []
    while chunk := os.read(file_fd, 1024 * 1024):
        chunks.append(chunk)
    after = os.fstat(file_fd)
    after_identity = (
        after.st_dev,
        after.st_ino,
        after.st_mode,
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    )
    payload = b"".join(chunks)
    if before_identity != after_identity or len(payload) != after.st_size:
        raise ValueError(f"{label} changed while it was being read")
    return _FileCapture(payload=payload, identity=after_identity)


def _read_regular_beneath(
    directory_fd: int,
    relative: PurePosixPath,
    label: str,
    expected_identity: FileIdentity | None = None,
) -> _FileCapture:
    current_fd = os.dup(directory_fd)
    file_fd: int | None = None
    try:
        for part in relative.parts[:-1]:
            next_fd = os.open(part, _DIRECTORY_FLAGS, dir_fd=current_fd)
            os.close(current_fd)
            current_fd = next_fd
        file_fd = os.open(relative.parts[-1], _FILE_FLAGS, dir_fd=current_fd)
        return _stable_regular_payload(file_fd, label, expected_identity)
    except OSError as exc:
        raise ValueError(f"{label} could not be opened safely: {relative}") from exc
    finally:
        if file_fd is not None:
            os.close(file_fd)
        os.close(current_fd)


def _capture_explicit_artifact(
    path: Path,
    label: str,
    expected_identity: FileIdentity | None = None,
) -> _FileCapture:
    absolute = Path(canonical_explicit_path(path))
    if len(absolute.parts) < 2:
        raise ValueError(f"{label} must name a regular file")
    root_fd = _open_absolute_directory(Path("/"), label)
    try:
        relative = PurePosixPath(*absolute.parts[1:])
        return _read_regular_beneath(
            root_fd,
            relative,
            label,
            expected_identity,
        )
    finally:
        os.close(root_fd)


def read_explicit_artifact(path: Path, label: str) -> bytes:
    """Capture one explicit file without following symlinks in any path component."""

    return _capture_explicit_artifact(path, label).payload


_INDEX_FILE_MODES = {b"100644": 0o644, b"100755": 0o755}
_GITLINK_MODE = b"160000"
_SYMLINK_MODE = b"120000"


@dataclass(frozen=True)
class _TrackedFile:
    mode: int
    capture: _FileCapture
    # Where the bytes were read, relative to the top-level repository; no component is a symlink.
    location: PurePosixPath


def _under(path: str, prefix: str) -> bool:
    return not prefix or path == prefix or path.startswith(prefix + "/")


def _read_link_beneath(directory_fd: int, relative: PurePosixPath, label: str) -> str:
    """The target of the symlink at ``relative`` (no symlink in its parent directories)."""

    current_fd = os.dup(directory_fd)
    try:
        for part in relative.parts[:-1]:
            next_fd = os.open(part, _DIRECTORY_FLAGS, dir_fd=current_fd)
            os.close(current_fd)
            current_fd = next_fd
        return os.readlink(relative.parts[-1], dir_fd=current_fd)
    except OSError as exc:
        raise ValueError(f"{label} could not be read safely: {relative}") from exc
    finally:
        os.close(current_fd)


def _checked_out_submodule(top: Path, path: PurePosixPath, commit: str) -> None:
    """The submodule at ``path`` is checked out there at ``commit``, the commit the index records."""

    submodule = top.joinpath(*path.parts)
    checked_out = False
    if submodule.is_dir() and not submodule.is_symlink():
        try:
            toplevel = _run_git(submodule, "rev-parse", "--show-toplevel")
            head = _run_git(submodule, "rev-parse", "--verify", "HEAD")
        except ValueError:
            pass
        else:
            checked_out = (
                Path(toplevel.decode("utf-8").strip()).resolve() == submodule.resolve()
                and head.decode("ascii").strip() == commit
            )
    if not checked_out:
        raise ValueError(
            f"GPU source submodule {path} is not checked out at its recorded commit {commit} "
            "(git submodule update --init --recursive)"
        )


def _repository_files(
    top: Path, top_fd: int, location: PurePosixPath, prefix: str
) -> dict[str, _TrackedFile]:
    """The regular files under ``prefix`` that the repository at ``top``/``location`` tracks, keyed
    by their path in that repository. A symlink under ``prefix`` that points into a submodule of the
    same repository contributes the files it reaches, under the symlink's path (the work tree's link
    must be the committed one); a submodule's other files are not read through any path a build
    uses and are not listed. Every submodule under ``prefix`` and every submodule a symlink reaches
    must be checked out at the commit the index records. Any other symlink, and any other entry
    type, under ``prefix`` is refused; entries outside ``prefix`` are not read."""

    root = top.joinpath(*location.parts)
    records = []
    gitlinks: dict[str, str] = {}
    for record in _run_git(root, "ls-files", "--cached", "--stage", "-z").split(b"\0"):
        if not record:
            continue
        try:
            metadata, raw_path = record.split(b"\t", 1)
            index_mode, object_id, stage = metadata.split(b" ", 2)
            index_path_text = raw_path.decode("utf-8")
            object_text = object_id.decode("ascii")
        except (UnicodeDecodeError, ValueError) as exc:
            raise ValueError("GPU source Git index record is malformed") from exc
        index_path = _canonical_relative_path(index_path_text, "Git index path")
        if index_mode == _GITLINK_MODE:
            gitlinks[index_path.as_posix()] = object_text
        if not _under(index_path.as_posix(), prefix):
            continue
        if stage != b"0":
            raise ValueError(f"GPU source index has an unresolved entry: {index_path}")
        records.append((index_mode, object_text, index_path))

    files: dict[str, _TrackedFile] = {}
    for index_mode, object_id, index_path in records:
        name = index_path.as_posix()
        read_path = PurePosixPath(*location.parts, *index_path.parts)
        if index_mode in _INDEX_FILE_MODES:
            files[name] = _TrackedFile(
                mode=_INDEX_FILE_MODES[index_mode],
                capture=_read_regular_beneath(
                    top_fd, read_path, f"GPU tracked source {read_path}"
                ),
                location=read_path,
            )
        elif index_mode == _GITLINK_MODE:
            _checked_out_submodule(top, read_path, object_id)
        elif index_mode == _SYMLINK_MODE:
            target = _run_git(root, "cat-file", "blob", object_id).decode("utf-8")
            label = f"GPU source symlink {read_path}"
            if _read_link_beneath(top_fd, read_path, label) != target:
                raise ValueError(f"{label} differs from its commit")
            resolved = posixpath.normpath(
                posixpath.join(index_path.parent.as_posix(), target)
            )
            submodule = next(
                (
                    path
                    for path in gitlinks
                    if not target.startswith("/") and resolved.startswith(path + "/")
                ),
                None,
            )
            if submodule is None:
                raise ValueError(f"GPU source index contains a symlink: {read_path}")
            submodule_path = PurePosixPath(*location.parts, *PurePosixPath(submodule).parts)
            _checked_out_submodule(top, submodule_path, gitlinks[submodule])
            inside = resolved[len(submodule) + 1 :]
            reached = _repository_files(top, top_fd, submodule_path, inside)
            if not reached:
                raise ValueError(f"{label} reaches no tracked file")
            for inner, item in reached.items():
                alias = name + inner[len(inside) :]
                if alias in files:
                    raise ValueError(f"GPU source index contains duplicate path: {alias}")
                files[alias] = item
        else:
            raise ValueError(
                f"GPU source index contains an unsupported file type: {read_path}"
            )
    return files


def tracked_source_files(
    source: Path,
    *,
    require_repository_root: bool,
) -> list[SourceFile]:
    """Capture regular tracked files, using the Git index only for membership.

    A committed symlink into a submodule (``firmware`` -> ``external/chutes-guest-boot/firmware``)
    contributes the files it reaches under the symlink's path, so every file is named by the path a
    build reads it at, as a copy at that path would be; the bytes are read from the submodule's own
    files, never through a symlink. Each submodule must be checked out at its recorded commit."""

    if source.is_symlink():
        raise ValueError("GPU source directory must not be a symlink")
    source = source.resolve()
    if not source.is_dir():
        raise ValueError(f"GPU source directory does not exist: {source}")
    top_level_output = _run_git(source, "rev-parse", "--show-toplevel")
    try:
        repository = Path(top_level_output.decode("utf-8").strip()).resolve()
    except UnicodeDecodeError as exc:
        raise ValueError("GPU source Git root is not valid UTF-8") from exc
    if require_repository_root and source != repository:
        raise ValueError("GPU source root must be the Git worktree top level")
    try:
        source_prefix = source.relative_to(repository)
    except ValueError as exc:
        raise ValueError("GPU source is outside its Git worktree") from exc

    prefix = PurePosixPath(*source_prefix.parts).as_posix() if source_prefix.parts else ""
    repository_fd = _open_absolute_directory(repository, "GPU source Git root")
    try:
        tracked = _repository_files(repository, repository_fd, PurePosixPath(), prefix)
    finally:
        os.close(repository_fd)
    selected: list[SourceFile] = []
    for name, item in tracked.items():
        manifest_path = name[len(prefix) + 1 :] if prefix else name
        selected.append(
            SourceFile(
                path=manifest_path,
                origin=repository.joinpath(*item.location.parts),
                payload=item.capture.payload,
                identity=item.capture.identity,
                mode=item.mode,
            )
        )
    if not selected:
        raise ValueError("GPU source Git index contains no files")
    return sorted(selected, key=lambda item: item.path)


def parse_generated_artifact(value: str) -> tuple[str, Path]:
    """Parse MANIFEST_PATH=SOURCE_PATH for an explicitly generated input."""

    if "=" not in value:
        raise ValueError("generated artifact must be MANIFEST_PATH=SOURCE_PATH")
    manifest_path, source_path = value.split("=", 1)
    _canonical_relative_path(manifest_path, "generated artifact path")
    if not source_path:
        raise ValueError("generated artifact source path must not be empty")
    return manifest_path, Path(source_path)


def capture_generated_artifacts(
    generated_artifacts: Sequence[tuple[str, Path]],
) -> list[SourceFile]:
    """Capture explicitly named generated inputs exactly once per source path."""

    captured: list[SourceFile] = []
    payloads: dict[str, _FileCapture] = {}
    seen: set[str] = set()
    for manifest_path_text, source_path in generated_artifacts:
        manifest_path = _canonical_relative_path(
            manifest_path_text, "generated artifact path"
        ).as_posix()
        if manifest_path in seen:
            raise ValueError(f"duplicate generated artifact path: {manifest_path}")
        seen.add(manifest_path)
        source_key = canonical_explicit_path(source_path)
        if source_key not in payloads:
            payloads[source_key] = _capture_explicit_artifact(
                source_path,
                f"generated artifact {manifest_path}",
            )
        capture = payloads[source_key]
        captured.append(
            SourceFile(
                path=manifest_path,
                origin=Path(source_key),
                payload=capture.payload,
                identity=capture.identity,
                mode=0o644,
            )
        )
    return sorted(captured, key=lambda item: item.path)


def merge_source_files(
    tracked: Iterable[SourceFile],
    generated: Iterable[SourceFile],
) -> list[SourceFile]:
    """Merge captured files and reject any logical path ambiguity."""

    selected = {item.path: item for item in tracked}
    for item in generated:
        if item.path in selected:
            raise ValueError(f"duplicate GPU source manifest path: {item.path}")
        selected[item.path] = item
    return [selected[path] for path in sorted(selected)]
