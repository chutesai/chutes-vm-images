"""Model images with the real tools: ``mkfs.erofs``, ``veritysetup``, ``losetup`` and ``mount``, then
``model_manifest.verify_snapshot`` over the mounted dm-verity view, as ``model_images`` runs them.

It needs root, the tools and the kernel's erofs and dm-verity support, and it attaches loop and
device-mapper devices, so it runs only when ``CHUTES_MODEL_IMAGE_INTEGRATION=1`` is set (a
privileged disposable container); otherwise it is skipped.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import shutil
from pathlib import Path

import pytest
from chutes_agent import model_check, model_images
from chutes_guest_common import model_manifest as mm

TOOLS = ("mkfs.erofs", "veritysetup", "losetup", "mount", "umount")
REPO = "chutes-test/real"
REVISION = "89abcdef0123456789abcdef0123456789abcdef"

pytestmark = pytest.mark.skipif(
    os.environ.get("CHUTES_MODEL_IMAGE_INTEGRATION") != "1"
    or os.geteuid() != 0
    or any(shutil.which(tool) is None for tool in TOOLS)
    or not Path("/dev/mapper/control").exists()
    or not Path("/dev/loop-control").exists(),
    reason="needs CHUTES_MODEL_IMAGE_INTEGRATION=1, root, the tools and loop/device-mapper devices",
)


async def run(argv, env=None, input_bytes=None):
    process = await asyncio.create_subprocess_exec(
        *argv, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, env=env
    )
    out, err = await process.communicate()
    return process.returncode, out.decode(errors="replace"), err.decode(errors="replace")


def _files():
    data = hashlib.sha256(b"weights").digest() * 9000  # 288000 bytes, several data blocks
    return {
        "config.json": b'{"model_type":"real"}\n',
        "model.safetensors": data,
        "tokenizer/vocab.txt": b"a\nb\nc\n",
        "copy-of-config.json": b'{"model_type":"real"}\n',
    }


def _declared(tmp_path, files):
    local = tmp_path / "local"
    for name, data in files.items():
        (local / name).parent.mkdir(parents=True, exist_ok=True)
        (local / name).write_bytes(data)
    digest = mm.manifest_digest(mm.compute_manifest(local, REPO, REVISION))
    return {"repo_id": REPO, "revision": REVISION, "manifest_sha256": digest}


class LocalSource:
    async def open(self, model, *, max_bytes):
        return model_images.Opened(model, None, None, None, True, None)

    async def close(self):
        return None


class LocalDownloader:
    def __init__(self, files):
        self.files_ = files

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return None

    async def files(self, repo_id, revision):
        return sorted((path, len(data)) for path, data in self.files_.items())

    async def download(self, repo_id, revision, path, destination, size):
        destination.write_bytes(self.files_[path])
        return hashlib.sha256(self.files_[path]).hexdigest()


@pytest.fixture
def recorded(monkeypatch):
    from chutes_agent import runtime_events_agent

    events = []

    async def record_model(config_id, model, store=None):
        events.append((config_id, dict(model)))

    monkeypatch.setattr(runtime_events_agent, "record_model", record_model)
    return events


def _mount_options(mountpoint: Path) -> set[str]:
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        fields = line.split()
        if fields[4] == str(mountpoint):
            return set(fields[5].split(",")) | set(line.split(" - ", 1)[1].split()[2].split(","))
    return set()


def _attached_under(root: Path) -> list[str]:
    prefix = str(root) + "/"
    mounts = [
        line.split()[4]
        for line in Path("/proc/self/mountinfo").read_text().splitlines()
        if line.split()[4].startswith(prefix)
    ]
    return mounts + model_images.open_devices()


@pytest.mark.asyncio
async def test_a_real_image_is_built_opened_under_verity_mounted_read_only_and_checked(tmp_path, recorded):
    files = _files()
    model = _declared(tmp_path, files)
    root = tmp_path / "models"
    root.mkdir()
    view = await model_images.load_models(
        config_id="cfg-real", models=[model], root=root, run=run, source=LocalSource(),
        max_bytes=1024**3, downloader_factory=lambda token: LocalDownloader(files),
    )
    try:
        assert recorded == [("cfg-real", model)]
        loaded = view.loaded[model["manifest_sha256"]]
        assert {"ro", "nodev", "nosuid", "noexec"} <= _mount_options(loaded.mountpoint)
        rc, out, _err = await run(["veritysetup", "status", loaded.dm_name])
        assert rc == 0 and "sha256" in out
        # The mounted view is the declared model, read through dm-verity again.
        snapshot, blobs = mm.hf_cache_snapshot(loaded.mountpoint, REPO, REVISION)
        document = mm.verify_snapshot(
            snapshot, REPO, REVISION, expected_sha256=model["manifest_sha256"], blobs_root=blobs
        )
        assert len(document["files"]) == len(files)
        # Read-only: nothing in it can be changed.
        with pytest.raises(OSError):
            (blobs / "new").write_bytes(b"x")
        target = blobs / hashlib.sha256(files["config.json"]).hexdigest()
        with pytest.raises(OSError):
            with open(target, "r+b") as handle:
                handle.write(b"x")
    finally:
        assert await view.teardown() is True
    assert _attached_under(root) == [] and not any(root.iterdir())


@pytest.mark.asyncio
async def test_a_block_changed_after_the_tree_was_built_is_refused(tmp_path, recorded):
    files = _files()
    model = _declared(tmp_path, files)
    root = tmp_path / "models"
    root.mkdir()
    marker = files["model.safetensors"][:64]

    async def tampering(argv, env=None, input_bytes=None):
        result = await run(argv, env, input_bytes)
        if argv[:2] == ["veritysetup", "format"]:
            image = Path(argv[-2])
            data = bytearray(image.read_bytes())
            offset = data.find(marker)
            assert offset >= 0
            data[offset] ^= 0x01
            image.write_bytes(bytes(data))
        return result

    with pytest.raises((model_check.ModelCheckRefused, model_images.ModelImageRefused)):
        await model_images.load_models(
            config_id="cfg-real", models=[model], root=root, run=tampering, source=LocalSource(),
            max_bytes=1024**3, downloader_factory=lambda token: LocalDownloader(files),
        )
    assert recorded == []
    assert _attached_under(root) == [] and not any(root.iterdir())


@pytest.mark.asyncio
async def test_a_root_hash_other_than_the_images_is_refused(tmp_path, recorded):
    files = _files()
    model = _declared(tmp_path, files)
    root = tmp_path / "models"
    root.mkdir()

    async def other_root(argv, env=None, input_bytes=None):
        rc, out, err = await run(argv, env, input_bytes)
        if argv[:2] == ["veritysetup", "format"]:
            out = out.replace(out.split("Root hash:", 1)[1].split()[0], "0" * 64)
        return rc, out, err

    with pytest.raises((model_check.ModelCheckRefused, model_images.ModelImageRefused)):
        await model_images.load_models(
            config_id="cfg-real", models=[model], root=root, run=other_root, source=LocalSource(),
            max_bytes=1024**3, downloader_factory=lambda token: LocalDownloader(files),
        )
    assert recorded == []
    assert _attached_under(root) == [] and not any(root.iterdir())
