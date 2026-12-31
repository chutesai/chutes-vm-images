"""Model images on the agent (``chutes_agent.model_images``): load, fill, refusal, the token's
reach, the verity geometry and teardown.

The tools are fakes: a "model image" here is a tar of the snapshot tree (``mkfs.erofs``), the fake
``mount`` extracts it into the mount point, and the fake ``veritysetup`` accepts an image only under
the root hash its own ``format`` printed for those bytes. ``model_check`` and ``model_manifest`` are
the real ones, so every check reads real files. The real tools run in
``test_model_images_integration.py``.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import tarfile
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import aiohttp
import pytest
from chutes_agent import model_check, model_images
from chutes_guest_common import model_manifest as mm
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID
from loguru import logger

REPO = "chutes-test/tiny"
REVISION = "0123456789abcdef0123456789abcdef01234567"
FILES = {"config.json": b'{"a":1}\n', "model.safetensors": b"\x00" * 16}
GOLDEN = "7e82cbf906c8d5a89293d48b8104c68c4d4e1b6cafe89647daa6f56d37528e3f"
MODEL = {"repo_id": REPO, "revision": REVISION, "manifest_sha256": GOLDEN}
TOKEN = "hf_" + "TestOnlyToken" * 3
BUDGET = 64 * 1024**2


# --- fakes -----------------------------------------------------------------------------------


def _layout(root: Path, files=FILES, repo=REPO, revision=REVISION) -> Path:
    """The cache layout the image holds: ``models--org--name/{blobs,snapshots/<rev>}``."""
    folder = root / model_images.repo_folder(repo)
    blobs, snapshot = folder / "blobs", folder / "snapshots" / revision
    blobs.mkdir(parents=True)
    snapshot.mkdir(parents=True)
    for name, data in files.items():
        digest = hashlib.sha256(data).hexdigest()
        (blobs / digest).write_bytes(data)
        link = snapshot / name
        link.parent.mkdir(parents=True, exist_ok=True)
        os.symlink("../" * (len(name.split("/")) + 1) + "blobs/" + digest, link)
    return root


def _tar_bytes(source: Path) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as archive:
        for path in sorted(source.rglob("*")):
            archive.add(path, arcname=str(path.relative_to(source)), recursive=False)
    return buffer.getvalue()


def _tar_image(source: Path) -> bytes:
    """A held image: the tar, padded to whole blocks as the agent pads ``mkfs.erofs`` output."""
    data = _tar_bytes(source)
    padded = max(-(-len(data) // 4096) * 4096, 8192)
    return data + b"\0" * (padded - len(data))


def _root_hash(image: bytes, salt: str) -> str:
    return hashlib.sha256(b"fake-verity" + bytes.fromhex(salt) + image).hexdigest()


class Tools:
    """losetup, veritysetup, mount, umount and mkfs.erofs as the fixed argv the agent runs."""

    def __init__(self, *, fail=()):
        self.calls = []
        self.envs = []
        self.loops = {}
        self.devices = {}
        self.mounts = {}
        self.fail = set(fail)
        self.next_loop = 7

    async def __call__(self, argv, env=None, input_bytes=None):
        argv = list(argv)
        self.calls.append(argv)
        self.envs.append(env)
        tool = argv[0]
        if tool in self.fail or " ".join(argv[:2]) in self.fail:
            return 1, "", f"{tool} failed"
        if argv[:4] == ["losetup", "--find", "--show", "--read-only"]:
            device = f"/dev/loop{self.next_loop}"
            self.next_loop += 1
            self.loops[device] = Path(argv[4])
            return 0, device + "\n", ""
        if argv[:2] == ["losetup", "-d"]:
            return (0, "", "") if self.loops.pop(argv[2], None) else (1, "", "no such loop")
        if argv[:2] == ["losetup", "--list"]:
            listed = [{"name": name, "back-file": str(path)} for name, path in self.loops.items()]
            return 0, json.dumps({"loopdevices": listed}), ""
        if tool == "mkfs.erofs":
            # Not a whole number of blocks: the agent pads it.
            Path(argv[-2]).write_bytes(_tar_bytes(Path(argv[-1])) + b"\0" * 512)
            return 0, "", ""
        if argv[:2] == ["veritysetup", "format"]:
            salt = next(item.split("=", 1)[1] for item in argv if item.startswith("--salt="))
            image, tree = Path(argv[-2]), Path(argv[-1])
            data = image.read_bytes()
            tree.write_bytes(b"\0" * model_images.expected_tree_bytes(len(data)))
            return 0, f"VERITY header information for {tree}\nRoot hash:      \t{_root_hash(data, salt)}\n", ""
        if argv[:2] == ["veritysetup", "open"]:
            options = {item.split("=", 1)[0]: item.split("=", 1)[1] for item in argv if item.startswith("--") and "=" in item}
            data_loop, name, hash_loop, root = argv[-4:]
            image = self.loops[data_loop].read_bytes()
            if (
                "--no-superblock" not in argv
                or options["--hash"] != "sha256"
                or int(options["--data-blocks"]) * 4096 != len(image)
                or self.loops[hash_loop].stat().st_size != model_images.expected_tree_bytes(len(image))
                or _root_hash(image, options["--salt"]) != root
            ):
                return 1, "", "Verification of root hash failed."
            self.devices[name] = self.loops[data_loop]
            return 0, "", ""
        if argv[:2] == ["veritysetup", "close"]:
            return (0, "", "") if self.devices.pop(argv[2], None) else (1, "", "no device")
        if tool == "mount":
            assert argv[1:5] == ["-t", "erofs", "-o", "ro,nodev,nosuid,noexec"], argv
            source, target = argv[5], Path(argv[6])
            assert source.startswith("/dev/mapper/"), source
            image = self.devices[source.removeprefix("/dev/mapper/")]
            with tarfile.open(fileobj=io.BytesIO(image.read_bytes()), mode="r:") as archive:
                archive.extractall(target, filter="tar")
            self.mounts[str(target)] = source
            return 0, "", ""
        if tool == "umount":
            if self.mounts.pop(argv[1], None) is None:
                return 1, "", "not mounted"
            return 0, "", ""
        raise AssertionError(f"unexpected command {argv}")


def _certificate():
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "storage")])
    now = datetime.now(timezone.utc)
    certificate = (
        x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
        .serial_number(1).not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(days=1)).sign(key, hashes.SHA256())
    )
    spki = certificate.public_key().public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    return certificate.public_bytes(serialization.Encoding.PEM).decode(), hashlib.sha256(spki).hexdigest()


CERT_PEM, CERT_SPKI = _certificate()
PEER = {"server_id": "storage-1", "host": "198.51.100.9", "port": 8445,
        "cert_pubkey_hash": CERT_SPKI, "attested_cert": CERT_PEM, "storage_incarnation": "i1"}
GRANT = "cmig1.9999999999." + "a" * 32 + "." + "b" * 64


class Validator:
    def __init__(self, *, token=TOKEN, manifest=None):
        self.requests = []
        self.token_requests = []
        self.token = token
        self.manifest = manifest

    async def request_capability(self, **kwargs):
        self.requests.append(kwargs)
        answer = {"capability": "cap-" + kwargs["request_id"], "capability_id": "c", "expires_at": "x",
                  "peer": dict(PEER), "manifest_sha256": self.manifest or kwargs["manifest_sha256"]}
        return answer

    async def request_download_token(self, **kwargs):
        self.token_requests.append(kwargs)
        return {"hf_token": self.token}


class Storage:
    """The storage TD's model image routes, held in memory."""

    def __init__(self, entries=None):
        self.entries = dict(entries or {})
        self.calls = []

    def __call__(self, peer):
        assert peer.cert_sha256 and peer.server_id == "storage-1"
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return None

    @staticmethod
    def _answer(manifest, held):
        return {"manifest_sha256": manifest, "root_hash": held["root"],
                "image_bytes": len(held["image"]), "tree_bytes": len(held["tree"])}

    async def open(self, **kwargs):
        self.calls.append(("open", kwargs))
        held = self.entries.get(kwargs["manifest_sha256"])
        answer = {"present": held is not None, "manifest_sha256": kwargs["manifest_sha256"],
                  "repo_id": kwargs["repo_id"], "revision": kwargs["revision"], "grant": GRANT}
        if held is not None:
            answer.update(self._answer(kwargs["manifest_sha256"], held))
        return answer

    async def fetch(self, manifest, part, destination, size, grant, root_hash):
        self.calls.append(("fetch", manifest, part, grant))
        held = self.entries.get(manifest)
        if held is None or held["root"] != root_hash:
            raise model_images.ModelImageChanged("the storage TD no longer holds the image it opened")
        data = held[part]
        assert len(data) == size
        destination.write_bytes(data)

    async def upload(self, manifest, grant, image, tree, root_hash):
        self.calls.append(("upload", manifest, grant))
        self.entries[manifest] = {"image": image.read_bytes(), "tree": tree.read_bytes(), "root": root_hash}

    async def drop(self, manifest, grant, root_hash):
        self.calls.append(("drop", manifest, grant))
        assert root_hash in (None, self.entries[manifest]["root"])
        self.entries.pop(manifest, None)


def _held(tmp_path, files=FILES, manifest=GOLDEN, *, root=None):
    """A storage entry for ``files`` (``root``: the root hash it claims; the true one by default)."""
    source = _layout(tmp_path / f"held-{len(list(tmp_path.iterdir()))}", files)
    image = _tar_image(source)
    return {"image": image, "tree": b"\0" * model_images.expected_tree_bytes(len(image)),
            "root": root or _root_hash(image, manifest)}


class Downloader:
    """Hugging Face as the fill sees it; records the token it was given."""

    tokens = []

    def __init__(self, token, files=FILES):
        Downloader.tokens.append(token)
        self.files_ = files

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return None

    async def files(self, repo_id, revision):
        return sorted((path, len(data)) for path, data in self.files_.items())

    async def download(self, repo_id, revision, path, destination, size):
        data = self.files_[path]
        destination.write_bytes(data)
        return hashlib.sha256(data).hexdigest()


def _scratch(tmp_path):
    root = tmp_path / "placement" / "models"
    root.mkdir(parents=True)
    return root


def _events():
    from chutes_agent import runtime_events_agent

    recorded = []

    async def record_model(config_id, model, store=None):
        recorded.append((config_id, dict(model)))

    return recorded, record_model


@pytest.fixture
def recorded(monkeypatch):
    from chutes_agent import runtime_events_agent

    events, record_model = _events()
    monkeypatch.setattr(runtime_events_agent, "record_model", record_model)
    return events


async def _load(tmp_path, source, tools, models=(MODEL,), downloader=Downloader, budget=BUDGET):
    return await model_images.load_models(
        config_id="cfg-1", models=list(models), root=_scratch(tmp_path), run=tools,
        source=source, max_bytes=budget, downloader_factory=downloader,
    )


PROD_ROUTE = "/storage/prod_chute/capability"
NATIVE_ROUTE = "/storage/gpu_lease/capability"


def _capability_source(storage, validator=None, path=PROD_ROUTE):
    return model_images.CapabilitySource(
        validator or Validator(), "lease-1", path=path, storage_factory=storage
    )


# --- geometry ----------------------------------------------------------------------------------


def test_the_tree_size_is_dm_veritys_for_the_block_count():
    # Measured with veritysetup 2.7.0 --no-superblock (sha256, 4096-byte blocks).
    for blocks, tree in ((2, 4096), (128, 4096), (129, 12288), (300, 16384), (16385, 540672)):
        assert model_images.expected_tree_bytes(blocks * 4096) == tree
    for size in (0, 4096, 4097, 8191, -8192, "8192", True):
        with pytest.raises(model_images.ModelImageError):
            model_images.expected_tree_bytes(size)


def test_an_entry_is_taken_only_with_this_models_digest_and_its_geometry():
    good = {"manifest_sha256": GOLDEN, "root_hash": "c" * 64, "image_bytes": 8192, "tree_bytes": 4096}
    assert model_images.entry_from_answer(good, GOLDEN, max_bytes=BUDGET).root_hash == "c" * 64
    for change in (
        {"manifest_sha256": "d" * 64},
        {"root_hash": "C" * 64},
        {"root_hash": "c" * 63},
        {"image_bytes": 8193},
        {"tree_bytes": 0},
        {"tree_bytes": 8192},
        {"image_bytes": "8192"},
    ):
        with pytest.raises(model_images.ModelImageError):
            model_images.entry_from_answer({**good, **change}, GOLDEN, max_bytes=BUDGET)
    with pytest.raises(model_images.ModelImageError, match="budget"):
        model_images.entry_from_answer(good, GOLDEN, max_bytes=12287)


def test_the_capability_answer_binds_the_manifest_and_pins_the_storage_certificate():
    answer = {"capability": "cap", "peer": dict(PEER), "manifest_sha256": GOLDEN}
    assert model_images.capability_from_answer(answer, GOLDEN).peer.spki_sha256 == CERT_SPKI
    other_pem, _other_spki = _certificate()
    for change in (
        {"manifest_sha256": "d" * 64},
        {"manifest_sha256": None},
        {"capability": ""},
        {"peer": {**PEER, "attested_cert": other_pem}},
        {"peer": {**PEER, "attested_cert": CERT_PEM + CERT_PEM}},
        {"peer": {**PEER, "host": "storage.example.org"}},
        {"peer": {**PEER, "port": 0}},
    ):
        with pytest.raises(model_images.ModelImageError):
            model_images.capability_from_answer({**answer, **change}, GOLDEN)


def test_the_download_token_answer_is_a_token_or_none():
    assert model_images.token_from_answer({"hf_token": TOKEN}) == TOKEN
    assert model_images.token_from_answer({"hf_token": None}) is None
    for answer in ({}, None, {"hf_token": "short"}, {"hf_token": "has space " * 3}, {"hf_token": 7}):
        with pytest.raises(model_images.ModelImageError) as refused:
            model_images.token_from_answer(answer)
        assert "has space" not in str(refused.value)


# --- load --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_held_image_loads_under_verity_read_only_and_is_checked(tmp_path, recorded):
    storage = Storage({GOLDEN: _held(tmp_path)})
    tools = Tools()
    validator = Validator()
    view = await _load(tmp_path, _capability_source(storage, validator), tools)
    # The capability names the lease and exactly the declared model.
    (request,) = validator.requests
    assert {key: request[key] for key in ("path", "lease_id", "repo_id", "revision", "manifest_sha256")} == {
        "path": PROD_ROUTE, "lease_id": "lease-1", "repo_id": REPO, "revision": REVISION,
        "manifest_sha256": GOLDEN,
    }
    assert [call[0] for call in storage.calls] == ["open", "fetch", "fetch"]
    # Nothing is downloaded, so no token is asked for.
    assert validator.token_requests == []
    assert all(call[3] == GRANT for call in storage.calls[1:])
    # losetup read-only, then dm-verity with the agent's fixed parameters, then a read-only mount
    # of the verity device (never of a loop device).
    kinds = [" ".join(call[:2]) for call in tools.calls]
    assert kinds == ["losetup --find", "losetup --find", "veritysetup open", "mount -t"]
    verity = tools.calls[2]
    name = model_images.DM_PREFIX + GOLDEN[:32]
    assert verity[:9] == [
        "veritysetup", "open", "--no-superblock", "--format=1", "--hash=sha256",
        "--data-block-size=4096", "--hash-block-size=4096",
        f"--data-blocks={len(storage.entries[GOLDEN]['image']) // 4096}", f"--salt={GOLDEN}",
    ]
    assert verity[9:] == ["/dev/loop7", name, "/dev/loop8", storage.entries[GOLDEN]["root"]]
    assert tools.calls[3][5] == f"/dev/mapper/{name}"
    # Checked and recorded once, over the mounted view.
    assert recorded == [("cfg-1", MODEL)]
    loaded = view.loaded[GOLDEN]
    assert str(loaded.mountpoint) in tools.mounts
    assert view.cache_dirs() == {GOLDEN: loaded.directory}
    # Read-only binds of exactly the blobs and the snapshot of the declared revision.
    folder = "models--chutes-test--tiny"
    assert view.bind_args() == [
        "-v", f"{loaded.mountpoint}/{folder}/blobs:/cache/hub/{folder}/blobs:ro,nosuid,nodev,noexec",
        "-v", f"{loaded.mountpoint}/{folder}/snapshots/{REVISION}:/cache/hub/{folder}/snapshots/{REVISION}:ro,nosuid,nodev,noexec",
    ]
    assert view.env() == {
        "CHUTES_MODEL_MANIFESTS": mm.canonical([MODEL]).decode(),
        "HF_HUB_OFFLINE": "1",
        "HF_HOME": "/cache",
    }
    # Teardown: unmount, close, detach, remove the copies.
    tools.calls.clear()
    assert await view.teardown() is True
    assert [" ".join(call[:2]) for call in tools.calls] == [
        "umount " + str(loaded.mountpoint), "veritysetup close", "losetup -d", "losetup -d",
    ]
    assert not tools.loops and not tools.devices and not tools.mounts
    assert not loaded.directory.exists() and view.loaded == {}


def _refilled(storage, tools, recorded, validator):
    """The held image was dropped, the model downloaded once in the same load and only the declared
    model recorded."""
    assert [call[0] for call in storage.calls if call[0] in ("open", "drop")] == ["open", "drop", "open"]
    assert len(Downloader.tokens) == len(validator.token_requests) == 1
    # The token is asked for the second opening, the one the storage TD answered with a miss.
    assert validator.token_requests[0]["request_id"] == validator.requests[1]["request_id"]
    assert recorded == [("cfg-1", MODEL)]


@pytest.mark.asyncio
async def test_other_content_under_its_own_root_is_dropped_and_the_model_filled(tmp_path, recorded):
    """The storage TD serves another model's bytes with a self-consistent root: the verity open passes,
    the check reads every file and refuses. The entry is dropped, and the load goes on with the
    declared model."""
    Downloader.tokens.clear()
    storage = Storage({GOLDEN: _held(tmp_path, {**FILES, "model.safetensors": b"\x01" * 16})})
    tools, validator = Tools(), Validator()
    view = await _load(tmp_path, _capability_source(storage, validator), tools)
    _refilled(storage, tools, recorded, validator)
    snapshot = view.loaded[GOLDEN].repo_root / "snapshots" / REVISION
    assert (snapshot / "model.safetensors").read_bytes() == FILES["model.safetensors"]
    await view.upload
    assert storage.entries[GOLDEN]["root"] == tools.calls[-2][-1]
    assert await view.teardown() is True and not tools.loops and not tools.devices


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["root", "tree", "budget", "unreadable"])
async def test_a_held_image_that_cannot_be_used_is_dropped_and_filled(tmp_path, recorded, monkeypatch, fault):
    """A root that does not name the image, a tree of another size, an entry beyond the budget, and an
    image the storage TD cannot send whole."""
    monkeypatch.setattr(model_images, "RETRY_DELAY_SECONDS", 0.0)
    Downloader.tokens.clear()
    held = _held(tmp_path)
    if fault == "root":
        held["root"] = "e" * 64
    elif fault == "tree":
        held["tree"] += b"\0" * 4096
    elif fault == "budget":
        held["image"] += b"\0" * BUDGET
        held["tree"] = b"\0" * model_images.expected_tree_bytes(len(held["image"]))

    class Faulty(Storage):
        async def fetch(self, *args):
            if fault == "unreadable":
                self.calls.append(("fetch", *args[:2]))
                args[2].write_bytes(b"part")
                raise model_images.ModelImageUnreadable("the storage TD's answer broke off")
            await super().fetch(*args)

    storage, tools, validator = Faulty({GOLDEN: held}), Tools(), Validator()
    view = await _load(tmp_path, _capability_source(storage, validator), tools)
    _refilled(storage, tools, recorded, validator)
    fetched = [call[2] for call in storage.calls if call[0] == "fetch"]
    # A transfer that breaks off is read once more before the image counts as unreadable.
    assert fetched == {"root": ["image", "tree"], "unreadable": ["image", "image"]}.get(fault, [])
    await view.upload
    assert await view.teardown() is True


@pytest.mark.asyncio
async def test_a_transfer_that_breaks_off_once_costs_no_download(tmp_path, recorded, monkeypatch):
    monkeypatch.setattr(model_images, "RETRY_DELAY_SECONDS", 0.0)
    Downloader.tokens.clear()
    broken = []

    class Once(Storage):
        async def fetch(self, manifest, part, destination, *args):
            if not broken:
                broken.append(part)
                destination.write_bytes(b"part")
                raise model_images.ModelImageUnreadable("the storage TD's answer broke off")
            await super().fetch(manifest, part, destination, *args)

    storage = Once({GOLDEN: _held(tmp_path)})
    view = await _load(tmp_path, _capability_source(storage), Tools())
    assert broken == ["image"] and Downloader.tokens == [] and recorded == [("cfg-1", MODEL)]
    assert not [call for call in storage.calls if call[0] == "drop"]
    await view.teardown()


@pytest.mark.asyncio
async def test_an_image_another_upload_replaced_is_opened_again_and_not_dropped(tmp_path, recorded):
    Downloader.tokens.clear()

    class Replaced(Storage):
        async def fetch(self, manifest, part, *args):
            await super().fetch(manifest, part, *args)
            if part == "image" and "other" in self.entries:
                self.entries[manifest] = self.entries.pop("other")

    first = _held(tmp_path)
    second = {**first, "image": first["image"] + b"\0" * 4096}
    second["root"] = _root_hash(second["image"], GOLDEN)
    storage, tools = Replaced({GOLDEN: first, "other": second}), Tools()
    view = await _load(tmp_path, _capability_source(storage), tools)
    assert [call[0] for call in storage.calls] == ["open", "fetch", "fetch", "open", "fetch", "fetch"]
    assert tools.calls[2][-1] == second["root"] and Downloader.tokens == []
    assert recorded == [("cfg-1", MODEL)]
    await view.teardown()


@pytest.mark.asyncio
async def test_a_load_opens_a_model_three_times_at_most_and_unwinds(tmp_path, recorded):
    """A storage TD that keeps answering with an image the check or dm-verity refuses."""
    Downloader.tokens.clear()

    class Stubborn(Storage):
        async def drop(self, manifest, grant, root_hash):
            self.calls.append(("drop", manifest, grant))

    storage, tools = Stubborn({GOLDEN: _held(tmp_path, root="e" * 64)}), Tools()
    with pytest.raises(model_images.ModelImageRefused, match="dm-verity"):
        await _load(tmp_path, _capability_source(storage), tools)
    kinds = [call[0] for call in storage.calls]
    assert kinds.count("open") == kinds.count("drop") == model_images.OPEN_ATTEMPTS == 3
    other = {**FILES, "model.safetensors": b"\x01" * 16}
    storage, tools = Stubborn({GOLDEN: _held(tmp_path, other)}), Tools()
    with pytest.raises(model_check.ModelCheckRefused, match="model_mismatch"):
        await _load(tmp_path / "again", _capability_source(storage), tools)
    kinds = [call[0] for call in storage.calls]
    assert kinds.count("open") == kinds.count("drop") == 2
    assert recorded == [] and Downloader.tokens == []
    assert not tools.loops and not tools.devices and not tools.mounts
    assert not any((tmp_path / "again" / "placement" / "models").iterdir())


@pytest.mark.asyncio
async def test_a_host_whose_scratch_is_full_keeps_its_image(tmp_path, recorded, monkeypatch):
    monkeypatch.setattr(model_images, "_free_bytes", lambda path: 0)
    storage = Storage({GOLDEN: _held(tmp_path)})
    with pytest.raises(model_images.ModelImageError, match="no room"):
        await _load(tmp_path, _capability_source(storage), Tools())
    assert GOLDEN in storage.entries and [call[0] for call in storage.calls] == ["open"]


@pytest.mark.asyncio
async def test_a_failed_mount_is_a_refusal_and_unwinds(tmp_path, recorded):
    storage = Storage({GOLDEN: _held(tmp_path)})
    tools = Tools(fail={"mount"})
    with pytest.raises(model_images.ModelImageRefused, match="does not mount"):
        await _load(tmp_path, _capability_source(storage), tools)
    # Dropped once; the image filled after it does not mount either, and that ends the load.
    assert [call[0] for call in storage.calls if call[0] != "fetch"] == ["open", "drop", "open"]
    assert not tools.loops and not tools.devices and recorded == []


@pytest.mark.asyncio
async def test_every_model_is_checked_before_any_is_recorded(tmp_path, recorded):
    other_files = {"config.json": b'{"b":2}\n'}
    other_repo = "chutes-test/zz"
    other_manifest = mm.manifest_digest(
        mm.build_manifest(other_repo, REVISION, [{"path": "config.json", "size": 8,
                                                 "sha256": hashlib.sha256(other_files["config.json"]).hexdigest()}])
    )
    other = {"repo_id": other_repo, "revision": REVISION, "manifest_sha256": other_manifest}
    tampered = _held(tmp_path, {"config.json": b'{"b":3}\n'}, other_manifest)
    tampered_source = _layout(tmp_path / "tampered-src", {"config.json": b'{"b":3}\n'}, repo=other_repo)
    tampered["image"] = _tar_image(tampered_source)
    tampered["tree"] = b"\0" * model_images.expected_tree_bytes(len(tampered["image"]))
    tampered["root"] = _root_hash(tampered["image"], other_manifest)
    storage = Storage({GOLDEN: _held(tmp_path), other_manifest: tampered})
    tools = Tools()
    # The other repository's files are not to be had: the load ends with nothing recorded.
    with pytest.raises(model_images.ModelImageError, match="not the declared model"):
        await _load(tmp_path, _capability_source(storage), tools, models=(MODEL, other))
    assert recorded == []
    # Only the refused model's entry is dropped.
    assert GOLDEN in storage.entries and other_manifest not in storage.entries
    assert not tools.mounts and not tools.devices and not tools.loops


# --- fill --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_miss_is_filled_checked_uploaded_and_then_loaded(tmp_path, recorded):
    Downloader.tokens.clear()
    storage, validator = Storage(), Validator()
    tools = Tools()
    lines = []
    sink = logger.add(lambda message: lines.append(str(message)), level="DEBUG")
    try:
        view = await _load(tmp_path, _capability_source(storage, validator), tools)
    finally:
        logger.remove(sink)
    assert Downloader.tokens == [TOKEN]
    # Asked once, for exactly the opening the storage TD answered with a miss.
    (asked,) = validator.token_requests
    assert asked.pop("path") == "/storage/prod_chute/download_token"
    assert asked == {key: value for key, value in validator.requests[0].items() if key != "path"}
    kinds = [" ".join(call[:2]) for call in tools.calls]
    assert kinds == [
        "mkfs.erofs -T0", "veritysetup format", "losetup --find", "losetup --find",
        "veritysetup open", "mount -t",
    ]
    # The image's UUID is the model's, so every machine that fills it builds the same image.
    assert tools.calls[0][1:5] == ["-T0", "--all-root", "-U", str(uuid.UUID(GOLDEN[:32]))]
    assert tools.calls[1][2:8] == [
        "--no-superblock", "--format=1", "--hash=sha256", "--data-block-size=4096",
        "--hash-block-size=4096", f"--salt={GOLDEN}",
    ]
    # Loaded and checked from the local copy, then uploaded under the grant with the same root.
    await view.upload
    assert [call[0] for call in storage.calls] == ["open", "upload"]
    held = storage.entries[GOLDEN]
    assert len(held["image"]) % 4096 == 0 and len(held["image"]) >= 8192
    assert tools.calls[4][-1] == held["root"]
    assert recorded == [("cfg-1", MODEL)]
    # The download tree is gone; only the image and its tree stay in scratch.
    loaded = view.loaded[GOLDEN]
    assert sorted(path.name for path in loaded.directory.iterdir()) == ["hub", "image.erofs", "image.verity"]
    # The token: never on argv, in a subprocess environment, a log line or a scratch file.
    text = "\n".join(lines)
    assert TOKEN not in text
    for argv, env in zip(tools.calls, tools.envs):
        assert all(TOKEN not in item for item in argv)
        assert env is None or all(TOKEN not in str(value) for value in env.values())
    for path in (tmp_path / "placement").rglob("*"):
        if path.is_file() and not path.is_symlink():
            assert TOKEN.encode() not in path.read_bytes()
    assert TOKEN not in os.environ.values()
    await view.teardown()


@pytest.mark.asyncio
async def test_a_public_model_fills_without_a_token(tmp_path, recorded):
    Downloader.tokens.clear()
    storage = Storage()
    view = await _load(tmp_path, _capability_source(storage, Validator(token=None)), Tools())
    assert Downloader.tokens == [None] and recorded == [("cfg-1", MODEL)]
    await view.teardown()


@pytest.mark.asyncio
async def test_a_download_of_other_files_is_refused_and_nothing_is_built(tmp_path, recorded):
    storage = Storage()
    tools = Tools()

    def other(token):
        return Downloader(token, {**FILES, "extra.txt": b"x"})

    with pytest.raises(model_images.ModelImageError, match="not the declared model"):
        await _load(tmp_path, _capability_source(storage), tools, downloader=other)
    assert tools.calls == [] and storage.entries == {} and recorded == []
    assert [call[0] for call in storage.calls] == ["open"]
    assert not any((tmp_path / "placement" / "models").iterdir())


@pytest.mark.asyncio
async def test_a_fill_beyond_the_cache_budget_is_refused_before_any_download(tmp_path, recorded):
    big = {"model.safetensors": b"\0" * (1024 * 1024)}
    fetched = []

    class Counting(Downloader):
        async def download(self, *args):
            fetched.append(args)
            return await super().download(*args)

    with pytest.raises(model_images.ModelImageError, match="budget"):
        await _load(tmp_path, _capability_source(Storage()), Tools(),
                    downloader=lambda token: Counting(token, big), budget=1024 * 1024)
    assert fetched == []


@pytest.mark.asyncio
async def test_an_upload_failure_still_loads_the_checked_local_image(tmp_path, recorded):
    class Refusing(Storage):
        async def upload(self, *args):
            raise model_images.ModelImageError("the storage TD answered HTTP 507 to an upload")

    view = await _load(tmp_path, _capability_source(Refusing()), Tools())
    assert recorded == [("cfg-1", MODEL)]
    await view.upload
    assert await view.teardown() is True


@pytest.mark.asyncio
async def test_the_load_returns_while_the_upload_runs_and_a_teardown_ends_it(tmp_path, recorded):
    class Slow(Storage):
        cancelled = closed = False

        async def upload(self, *args):
            self.calls.append(("upload",))
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self.cancelled = True
                raise

        async def __aexit__(self, *exc):
            self.closed = True

    storage, tools = Slow(), Tools()
    view = await _load(tmp_path, _capability_source(storage), tools)
    assert recorded == [("cfg-1", MODEL)] and not view.upload.done()
    await asyncio.sleep(0)
    assert storage.calls[-1] == ("upload",) and not storage.closed
    assert await view.teardown() is True
    assert storage.cancelled and storage.closed and view.upload is None
    assert not tools.mounts and not tools.loops
    assert not any((tmp_path / "placement" / "models").iterdir())


@pytest.mark.asyncio
async def test_a_model_the_check_refuses_is_never_uploaded(tmp_path, recorded, monkeypatch):
    storage = Storage()

    async def refuse(config_id, models, cache_dirs, **kwargs):
        raise model_check.ModelCheckRefused("the files are not the declared model")

    monkeypatch.setattr(model_images.model_check, "check_and_record", refuse)
    with pytest.raises(model_check.ModelCheckRefused):
        await _load(tmp_path, _capability_source(storage), Tools())
    await asyncio.sleep(0)
    assert [call[0] for call in storage.calls] == ["open"] and storage.entries == {}


# --- native launches ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_native_lease_fills_loads_and_drops_under_its_own_route(tmp_path, recorded):
    """A native per-workload GPU lease: every capability from /storage/gpu_lease/capability, then
    the same fill, upload, load, check and drop as a prod-compat lease. It gets no token."""
    Downloader.tokens.clear()
    storage = Storage()
    validator = Validator()
    tools = Tools()
    view = await _load(tmp_path, _capability_source(storage, validator, NATIVE_ROUTE), tools)
    assert [request["path"] for request in validator.requests] == [NATIVE_ROUTE]
    assert validator.requests[0]["lease_id"] == "lease-1"
    assert validator.requests[0]["manifest_sha256"] == GOLDEN
    assert Downloader.tokens == [None] and validator.token_requests == []
    await view.upload
    assert [call[0] for call in storage.calls] == ["open", "upload"]
    assert recorded == [("cfg-1", MODEL)]
    await view.teardown()
    # A later load hits the entry; other bytes under their own root are refused and dropped.
    storage.entries[GOLDEN] = _held(tmp_path, {**FILES, "config.json": b"{}"})
    view = await _load(tmp_path / "again", _capability_source(storage, Validator(), NATIVE_ROUTE), Tools())
    assert ("drop", GOLDEN, GRANT) in storage.calls and recorded == [("cfg-1", MODEL)] * 2
    await view.teardown()


def test_a_capability_comes_only_from_a_lease_route():
    for path in ("/storage/model/capabilities", "/storage/prod_chute/capability/", "", None):
        with pytest.raises(model_images.ModelImageError):
            model_images.CapabilitySource(Validator(), "lease-1", path=path)
    with pytest.raises(model_images.ModelImageError):
        model_images.CapabilitySource(Validator(), "../lease", path=NATIVE_ROUTE)


@pytest.mark.asyncio
async def test_the_validator_client_posts_exactly_the_request_to_the_route(monkeypatch):
    import httpx

    posted = []

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return None

        async def post(self, path, json=None):
            posted.append((path, json))
            return httpx.Response(200, json={"capability": "c"})

    client = model_images.ValidatorClient("https://validator.test", ca_path="/ca.pem", cert_path="/c", key_path="/k")
    monkeypatch.setattr(client, "_client", lambda: Client())
    for path in (PROD_ROUTE, NATIVE_ROUTE):
        answer = await client.request_capability(
            path=path, lease_id="lease-1", request_id="r-1", repo_id=REPO, revision=REVISION,
            manifest_sha256=GOLDEN,
        )
        assert answer == {"capability": "c"}
    assert posted == [
        (route, {"lease_id": "lease-1", "request_id": "r-1", "repo_id": REPO, "revision": REVISION,
                 "manifest_sha256": GOLDEN})
        for route in (PROD_ROUTE, NATIVE_ROUTE)
    ]
    posted.clear()
    model = {"lease_id": "lease-1", "request_id": "r-1", "repo_id": REPO, "revision": REVISION,
             "manifest_sha256": GOLDEN}
    await client.request_download_token(path="/storage/prod_chute/download_token", **model)
    assert posted == [("/storage/prod_chute/download_token", model)]
    posted.clear()
    for call, path in ((client.request_capability, "/storage/model/capabilities"),
                       (client.request_download_token, PROD_ROUTE)):
        with pytest.raises(model_images.ModelImageError):
            await call(path=path, **model)
    assert posted == []


# --- teardown ----------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_failed_unmount_keeps_the_devices_and_reports_it(tmp_path, recorded):
    storage = Storage({GOLDEN: _held(tmp_path)})
    tools = Tools()
    view = await _load(tmp_path, _capability_source(storage), tools)
    tools.fail = {"umount"}
    assert await view.teardown() is False
    assert tools.devices and tools.loops and GOLDEN in view.loaded
    tools.fail = set()
    assert await view.teardown() is True and not tools.devices and not tools.loops


@pytest.mark.asyncio
async def test_teardown_after_a_lost_agent_finds_every_mount_device_and_loop(tmp_path):
    root = tmp_path / "placement" / "models"
    mapper = tmp_path / "mapper"
    mapper.mkdir()
    (mapper / (model_images.DM_PREFIX + "a" * 32)).touch()
    (mapper / "luks-scratch").touch()
    mountinfo = tmp_path / "mountinfo"
    mountinfo.write_text(
        f"36 35 0:1 / {root}/{'a' * 64}/hub ro,nodev,nosuid,noexec - erofs /dev/mapper/x ro\n"
        "37 35 0:2 / /var/lib/containers rw - ext4 /dev/mapper/scratch rw\n"
    )
    tools = Tools()
    tools.loops = {"/dev/loop3": root / ("a" * 64) / "image.erofs", "/dev/loop4": Path("/other/file")}
    closed = []

    async def run(argv, env=None, input_bytes=None):
        if argv[:2] == ["veritysetup", "close"]:
            closed.append(argv[2])
            (mapper / argv[2]).unlink()
            return 0, "", ""
        if argv[0] == "umount":
            tools.calls.append(argv)
            return 0, "", ""
        return await tools(argv)

    assert await model_images.teardown_abandoned(root, run, mountinfo=str(mountinfo), mapper=str(mapper))
    assert ["umount", f"{root}/{'a' * 64}/hub"] in tools.calls
    assert closed == [model_images.DM_PREFIX + "a" * 32]
    assert set(tools.loops) == {"/dev/loop4"}
    assert model_images.open_devices(str(mapper)) == []


# --- the Hugging Face client -------------------------------------------------------------------


class _Content:
    def __init__(self, data):
        self.data = data

    async def iter_chunked(self, size):
        for start in range(0, len(self.data), 3):
            yield self.data[start : start + 3]


class _Response:
    def __init__(self, status, data=b"", headers=None):
        self.status = status
        self.content = _Content(data)
        self.headers = headers or {}
        self.released = False

    def release(self):
        self.released = True


class _Session:
    def __init__(self, routes):
        self.routes = routes
        self.requests = []

    async def get(self, url, headers=None, allow_redirects=True, timeout=None):
        assert allow_redirects is False
        self.requests.append((url, dict(headers or {})))
        return self.routes[url]


LISTING_URL = f"https://huggingface.co/api/models/{REPO}/revision/{REVISION}?blobs=true"


def _listing(**changes):
    document = {"sha": REVISION, "siblings": [
        {"rfilename": "config.json", "size": 8}, {"rfilename": "model.safetensors", "size": 16},
    ]}
    document.update(changes)
    return json.dumps(document).encode()


@pytest.mark.asyncio
async def test_the_token_goes_only_to_huggingface_co_never_on_a_redirect(tmp_path):
    resolve = f"https://huggingface.co/{REPO}/resolve/{REVISION}/model.safetensors"
    bridge = "https://cas-bridge.xethub.hf.co/xet/abc?sig=1"
    session = _Session({
        LISTING_URL: _Response(200, _listing()),
        resolve: _Response(302, headers={"Location": bridge}),
        bridge: _Response(200, FILES["model.safetensors"]),
    })
    async with model_images.HuggingFaceDownloader(TOKEN, session=session) as downloader:
        assert TOKEN not in repr(downloader)
        assert await downloader.files(REPO, REVISION) == [("config.json", 8), ("model.safetensors", 16)]
        digest = await downloader.download(REPO, REVISION, "model.safetensors", tmp_path / "blob", 16)
    assert digest == hashlib.sha256(FILES["model.safetensors"]).hexdigest()
    sent = {url: headers.get("Authorization") for url, headers in session.requests}
    assert sent == {LISTING_URL: f"Bearer {TOKEN}", resolve: f"Bearer {TOKEN}", bridge: None}
    assert downloader._token is None  # dropped on exit


class _Interrupted(_Content):
    """A connection that closes after ``data``."""

    async def iter_chunked(self, size):
        async for chunk in super().iter_chunked(size):
            yield chunk
        raise aiohttp.ClientPayloadError("https://cas-bridge.xethub.hf.co/xet/abc?sig=1")


class _Replies(_Session):
    """Answers each request to a URL with the next of its replies (an exception is raised)."""

    async def get(self, url, headers=None, allow_redirects=True, timeout=None):
        self.requests.append((url, dict(headers or {})))
        reply = self.routes[url].pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.mark.asyncio
async def test_an_interrupted_download_starts_again_from_an_empty_file(tmp_path, monkeypatch):
    monkeypatch.setattr(model_images, "RETRY_DELAY_SECONDS", 0)
    data = FILES["model.safetensors"]
    cut = _Response(200)
    cut.content = _Interrupted(data[:9])
    resolve = f"https://huggingface.co/{REPO}/resolve/{REVISION}/model.safetensors"
    session = _Replies({
        LISTING_URL: [_Response(503), _Response(200, _listing())],
        resolve: [cut, _Response(200, data[:4]), aiohttp.ServerDisconnectedError(), _Response(200, data)],
    })
    lines = []
    sink = logger.add(lambda message: lines.append(str(message)), level="DEBUG")
    try:
        async with model_images.HuggingFaceDownloader(TOKEN, session=session) as downloader:
            assert len(await downloader.files(REPO, REVISION)) == 2
            digest = await downloader.download(REPO, REVISION, "model.safetensors", tmp_path / "blob", 16)
    finally:
        logger.remove(sink)
    assert digest == hashlib.sha256(data).hexdigest() and (tmp_path / "blob").read_bytes() == data
    # Four warnings name the failure's type or status, never the signed URL.
    assert len(lines) == 4 and "sig=" not in "".join(lines) and TOKEN not in "".join(lines)


@pytest.mark.asyncio
async def test_downloads_give_up_after_their_attempts_and_a_refusal_is_not_repeated(tmp_path, monkeypatch):
    monkeypatch.setattr(model_images, "RETRY_DELAY_SECONDS", 0)
    resolve = f"https://huggingface.co/{REPO}/resolve/{REVISION}/config.json"
    for status, requests in ((500, model_images.DOWNLOAD_ATTEMPTS), (404, 1)):
        session = _Session({resolve: _Response(status)})
        async with model_images.HuggingFaceDownloader(None, session=session) as downloader:
            with pytest.raises(model_images.ModelImageError, match=f"HTTP {status}"):
                await downloader.download(REPO, REVISION, "config.json", tmp_path / str(status), 8)
        assert len(session.requests) == requests


@pytest.mark.asyncio
async def test_downloads_are_bounded_and_stay_on_hugging_face(tmp_path, monkeypatch):
    monkeypatch.setattr(model_images, "RETRY_DELAY_SECONDS", 0)
    resolve = f"https://huggingface.co/{REPO}/resolve/{REVISION}/config.json"
    cases = [
        (_Response(302, headers={"Location": "https://untrusted.example.org/x"}), "redirected away"),
        (_Response(302, headers={"Location": "http://cdn-lfs.hf.co/x"}), "plain https"),
        (_Response(200, b"0123456789"), "more than"),
        (_Response(200, b"0123"), "less than"),
        (_Response(401), "HTTP 401"),
    ]
    for index, (response, message) in enumerate(cases):
        routes = {resolve: response, "https://untrusted.example.org/x": _Response(200, b"x" * 8),
                  "http://cdn-lfs.hf.co/x": _Response(200, b"x" * 8)}
        async with model_images.HuggingFaceDownloader(TOKEN, session=_Session(routes)) as downloader:
            with pytest.raises(model_images.ModelImageError, match=message):
                await downloader.download(REPO, REVISION, "config.json", tmp_path / f"b{index}", 8)
    loop_routes = {resolve: _Response(302, headers={"Location": resolve})}
    async with model_images.HuggingFaceDownloader(None, session=_Session(loop_routes)) as downloader:
        with pytest.raises(model_images.ModelImageError, match="too many"):
            await downloader.download(REPO, REVISION, "config.json", tmp_path / "loop", 8)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        _listing(sha="f" * 40),
        _listing(siblings=[]),
        _listing(siblings=[{"rfilename": "../x", "size": 1}]),
        _listing(siblings=[{"rfilename": "a"}]),
        _listing(siblings=[{"rfilename": "a", "size": 1}, {"rfilename": "a", "size": 1}]),
        b"not json",
    ],
)
async def test_a_listing_of_another_commit_or_unsafe_paths_is_refused(body):
    session = _Session({LISTING_URL: _Response(200, body)})
    async with model_images.HuggingFaceDownloader(None, session=session) as downloader:
        with pytest.raises(model_images.ModelImageError):
            await downloader.files(REPO, REVISION)


def test_a_malformed_token_is_refused():
    for token in ("", "a b c d e f g h", "x" * 2000):
        with pytest.raises(model_images.ModelImageError):
            model_images.HuggingFaceDownloader(token)


# --- the storage client ------------------------------------------------------------------------


class _Context:
    def __init__(self, response):
        self.response = response

    async def __aenter__(self):
        return self.response

    async def __aexit__(self, *exc):
        return None


class _StorageSession:
    def __init__(self, response):
        self.response = response
        self.requests = []

    def _request(self, method, url, **kwargs):
        self.requests.append((method, url, kwargs))
        return _Context(self.response)

    def get(self, url, **kwargs):
        return self._request("GET", url, **kwargs)

    def post(self, url, **kwargs):
        return self._request("POST", url, **kwargs)

    def delete(self, url, **kwargs):
        return self._request("DELETE", url, **kwargs)


@pytest.mark.asyncio
async def test_the_storage_client_bounds_each_part_and_checks_the_open_answer(tmp_path):
    peer = model_images.peer_from_document(PEER)
    session = _StorageSession(_Response(200, b"x" * 9))
    client = model_images.StorageClient(peer, session=session)
    root = "c" * 64
    with pytest.raises(model_images.ModelImageRefused, match="more than"):
        await client.fetch(GOLDEN, "image", tmp_path / "a", 8, GRANT, root)
    session.response = _Response(200, b"x" * 7)
    with pytest.raises(model_images.ModelImageUnreadable, match="less than"):
        await client.fetch(GOLDEN, "tree", tmp_path / "b", 8, None, root)
    with pytest.raises(model_images.ModelImageError):
        await client.fetch(GOLDEN, "entry.json", tmp_path / "c", 8, GRANT, root)
    for status, kind in ((409, "Changed"), (404, "Changed"), (403, "Unreadable"), (500, "Unreadable")):
        session.response = _Response(status, b"")
        with pytest.raises(getattr(model_images, f"ModelImage{kind}")):
            await client.fetch(GOLDEN, "tree", tmp_path / f"s{status}", 8, GRANT, root)

    class Broken(_Response):
        @property
        def content(self):
            raise aiohttp.ClientPayloadError("Response payload is not completed")

        @content.setter
        def content(self, value):
            pass

    session.response = Broken(200, b"")
    with pytest.raises(model_images.ModelImageUnreadable, match="ClientPayloadError"):
        await client.fetch(GOLDEN, "tree", tmp_path / "d", 8, GRANT, root)
    assert session.requests[0][2]["headers"][model_images.IMAGE_GRANT_HEADER] == GRANT
    assert session.requests[0][2]["headers"][model_images.ROOT_HASH_HEADER] == root
    assert model_images.IMAGE_GRANT_HEADER not in session.requests[1][2]["headers"]
    session.response = _Response(200, b"{}")
    await client.drop(GOLDEN, GRANT, root)
    assert session.requests[-1][2]["headers"][model_images.ROOT_HASH_HEADER] == root
    await client.drop(GOLDEN, GRANT, None)
    assert model_images.ROOT_HASH_HEADER not in session.requests[-1][2]["headers"]
    answer = {"present": False, "manifest_sha256": GOLDEN, "repo_id": REPO, "revision": REVISION,
              "grant": GRANT}
    for change in ({}, {"manifest_sha256": "d" * 64}, {"revision": "f" * 40}, {"grant": "cmrg1.x"},
                   {"present": "no"}):
        session.response = _Response(200, json.dumps({**answer, **change}).encode())
        call = client.open(capability="cap", request_id="r", repo_id=REPO, revision=REVISION,
                           manifest_sha256=GOLDEN)
        if change:
            with pytest.raises(model_images.ModelImageError):
                await call
        else:
            assert (await call)["grant"] == GRANT
    assert session.requests[-1][2]["json"]["manifest_sha256"] == GOLDEN


@pytest.mark.asyncio
async def test_a_failed_download_cancels_the_others_before_the_scratch_goes(tmp_path, recorded):
    cancelled = []

    class Failing(Downloader):
        async def download(self, repo_id, revision, path, destination, size):
            if path == "config.json":
                raise model_images.ModelImageError("Hugging Face answered HTTP 500 for a file")
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.append(path)
                raise

    with pytest.raises(model_images.ModelImageError, match="HTTP 500"):
        await _load(tmp_path, _capability_source(Storage()), Tools(), downloader=Failing)
    assert cancelled == ["model.safetensors"]
    assert not any((tmp_path / "placement" / "models").iterdir()) and recorded == []
