"""The stage-0 service: listeners, the claim/keys/commit state machine, handover and rescue.

Listeners (one per-boot TLS key from ``chutes_vm_guest.service.generate_identity``):

=============================================  ====================  ==============================
8443 ``/tdx/quote`` (TDX); ``/snp/report``     none                  REPORTDATA = sha256(public-quote
``/snp/cert-chain`` (SEV-SNP); ``/vtpm/quote``                       tag ‖ nonce) ‖ sha256(SPKI)
(GCP SEV-SNP only)
8443 ``/owner-vm/v1/event-log`` ``/status``    none                  the event log
8443 ``/vm/identity`` (bare metal)             claim token           the signed launch claims
8443 ``/gpu/owner-evidence`` (GPU stage 0)     claim token           NVIDIA's evidence of the GPUs
8444 ``/owner-vm/v1/{volume,claim,keys,        claim token (+ OCK    claim, keys, commit
progress,result,commit,rescue-commit}``        on claim/keys/commit)
8444 ``/owner-vm/v2/volumes``                  claim token           data-volume discovery
8444 ``/owner-vm/v1/ssh-unlock``               claim token           unlock over SSH (``ssh_unlock``)
=============================================  ====================  ==============================

Data volumes (data-volumes/v1; ``data_volume``): a v2 keys message names them; the data-volume
check checks every named disk before any key is used (a refusal there refuses the session), the
data-volume step opens each after the OS volume under its own handler (it never refuses the
session), and the clean ones are mounted inside the prepared root before the handover.

Checks run in this order with fixed refusal codes: claim-once (one claim per boot) → claim-check
(token, schema, OCK signature, ``stage0_spki_sha256``, ``vm_id``, H(set); bare-metal SNP HOST_DATA)
→ volume-check (volume state against the mode, the header copy against ``expected_header_sha256``,
the LUKS policy) → ownership-event (register = baseline, then the ownership event, which names the
claim's ``source_sha256``; status ``claimed``) → the keys check (the claiming OCK, this boot and
claim, and a source that hashes to the claim's ``source_sha256``, else ``image_source_mismatch``).
A refusal before the ownership event leaves the boot unclaimed (5 attempts); after it only a
restart resets the boot. Stage 0 never powers off on a refusal and never times out waiting for the
owner.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import json
import logging
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from chutes_owner_vm_stage0 import (
    data_volume,
    events,
    gpu_launch,
    handover,
    image,
    integrate,
    network,
    protocol,
)
from chutes_owner_vm_stage0 import record as rec
from chutes_owner_vm_stage0 import rescue, ssh_unlock
from chutes_owner_vm_stage0 import token as tok
from chutes_owner_vm_stage0 import volume as vol
from chutes_owner_vm_stage0.protocol import Refusal
from fastapi import Header, Request

LOG = logging.getLogger("chutes-owner-vm-stage0")
SETTINGS_PATH = Path("/etc/chutes-owner-vm/stage0.json")
SECRETS = Path("/run/chutes-vm")
PUBLIC = Path("/run/chutes-owner-vm")
PUBLIC_CERT = PUBLIC / "identity.crt"
MAX_PRE_OWNERSHIP_EVENT_REFUSALS = 5
ATTEST_PORT = 8443
OWNER_PORT = 8444
SETTINGS_KEYS = frozenset(
    {
        "schema",
        "backend",
        "tee_type",
        "release",
        "kernel_release",
        "claim_token_key_directory",
        "seed_path",
        "managed_control_url",
        "api_ca_path",
        "launch_key_directory",
        "minimum_key_epoch",
        "dns_server",
        "data_volumes",
    }
)
SETTINGS_SCHEMA = protocol.PREFIX + "stage0-settings"
# data-volumes/v1: the feature and how many data volumes a keys message may name (v1
# allows 0 or 1).
DATA_VOLUMES_KEYS = frozenset({"feature", "max"})
DATA_VOLUMES_MAX = (0, 1)


class Unavailable(Exception):
    """A transient condition (answered 503 without a refusal code: the client retries)."""


def load_settings(path: Path = SETTINGS_PATH) -> dict:
    """The measured stage-0 settings baked into the verity root by the owner-vm-stage0 role."""
    settings = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(settings, dict)
        or set(settings) != SETTINGS_KEYS
        or settings["schema"] != SETTINGS_SCHEMA
    ):
        raise ValueError("the stage-0 settings do not carry exactly their keys")
    if settings["backend"] not in ("bare-metal", "gcp") or settings["tee_type"] not in (
        "tdx",
        "sev-snp",
    ):
        raise ValueError("unknown backend or TEE")
    for key in SETTINGS_KEYS - {"minimum_key_epoch", "data_volumes"}:
        if not isinstance(settings[key], str):
            raise ValueError(f"the stage-0 setting {key} is not text")
    if (
        type(settings["minimum_key_epoch"]) is not int
        or settings["minimum_key_epoch"] < 1
    ):
        raise ValueError("the stage-0 minimum key epoch is a positive integer")
    data = settings["data_volumes"]
    if (
        not isinstance(data, dict)
        or set(data) != DATA_VOLUMES_KEYS
        or data["feature"] != protocol.DATA_VOLUMES_FEATURE
        or type(data["max"]) is not int
        or data["max"] not in DATA_VOLUMES_MAX
    ):
        raise ValueError(
            "the stage-0 data_volumes setting is {feature: data-volumes/v1, max: 0 or 1}"
        )
    return settings


@dataclass
class Hooks:
    """The side effects the state machine performs (tests replace them with fakes)."""

    prepare_root: Callable = handover.prepare_root
    integrate: Callable = integrate.integrate
    configure_wireguard: Callable = network.configure_wireguard
    server_key: Callable = network.server_key
    finish: Callable = handover.finish
    drop_secrets: Callable = handover.drop_secrets
    rescue_host_key: Callable = rescue.prepare_host_key
    rescue_access: Callable = rescue.write_access
    rescue_start: Callable = rescue.start
    fetch: Callable = image.fetch
    tls_context: Callable = image.tls_context
    owner_host_key: Optional[Callable] = None
    after_commit_delay: float = 1.0
    unmount_root: Optional[Callable] = None
    rescue_mount_volumes: Callable = data_volume.mount_rescue
    # Unlock over SSH: the tunnel restriction and the unlock sshd (``ssh_unlock``).
    ssh_unlock_restrict: Callable = ssh_unlock.restrict_tunnel
    ssh_unlock_access: Callable = ssh_unlock.start_access


@dataclass
class Processing:
    """What the keys steps produced (kept until the commit)."""

    generation_read: int = 0
    copy: Any = None
    authorized_keys: dict = field(default_factory=dict)
    fs_check: Optional[str] = None


FORMAT_PHASE = "formatting the volume (integrity tags over the whole disk)"
# The disk of a GPU VM is large, and its GPUs wait for the first format.
GPU_FORMAT_WRITERS = 8


class Stage0:
    def __init__(
        self,
        *,
        release: str,
        backend,
        event_log: events.EventLog,
        owner_volume: vol.OwnerVolume,
        spki_sha256: str,
        boot_id: str,
        token_keys: dict,
        seed_path: str,
        run_command=vol.run,
        nextroot: Path = handover.NEXTROOT,
        claimed_marker: Path = SECRETS / "claimed",
        clock: Callable = time.time,
        hooks: Optional[Hooks] = None,
        start_refusal: Optional[str] = None,
        data_disks=None,
        data_volumes_max: int = 0,
    ):
        self.release = release
        # data-volumes/v1: the attached data disks and how many a keys message may name (settings).
        self.data_disks = data_disks or data_volume.NoDataDisks(run_command)
        self.data_volumes_max = data_volumes_max
        # The data-volume check's slots, one per keys entry, in volume_id order, and
        # discovery's data list as the check found it.
        self.data: list = []
        self.data_answer: Optional[list] = None
        self.backend = backend
        self.event_log = event_log
        self.volume = owner_volume
        self.spki_sha256 = spki_sha256
        self.boot_id = boot_id
        self.token_keys = token_keys
        self.seed_path = seed_path
        self.run = run_command
        self.nextroot = Path(nextroot)
        self.claimed_marker = Path(claimed_marker)
        self.clock = clock
        self.hooks = hooks or Hooks()
        self.lock = asyncio.Lock()
        self.stage = "locked"
        self.refusal: Optional[str] = start_refusal
        self.permanent_refusal = start_refusal
        self.pre_ownership_event_refusals = 0
        self.claim: Optional[protocol.Claim] = None
        self.bound: Optional[dict] = (
            None  # the token binding of this boot's claim (GCP)
        )
        self.view: Optional[vol.VolumeView] = None
        self.keys_received = False
        self.task: Optional[asyncio.Task] = None
        self.after: Optional[asyncio.Task] = None
        self.phase = "waiting for a claim"
        # GPU VMs: "preparing" while a first claim formats the disk, "ready" from then on (the heartbeat).
        self.disk: Optional[str] = None
        self.result: Optional[dict] = None
        self.result_sha256: Optional[str] = None
        self.mount_entry: Optional[dict] = None
        self.processing = Processing()
        self.committed = False
        self.final_refusal: Optional[str] = None
        self.root_mounted = False
        # Unlock over SSH (``ssh_unlock.PhraseMode``), once this boot's first ssh-unlock call came.
        self.phrase = None
        if start_refusal is not None:
            # Bare-metal SEV-SNP: the report's HOST_DATA is not this launch's.
            self.stage = "refused"
        if self.claimed_marker.exists():
            # A restart after the ownership event in this boot: the claim is spent.
            self.stage, self.refusal = "refused", "claim_already_made"
            self.permanent_refusal = "claim_already_made"

    # --- documents ---

    def status(self) -> dict:
        return protocol.status_document(
            stage=self.stage,
            boot_id=self.boot_id,
            release=self.release,
            launch_generation=self.backend.launch_generation,
            refusal=self.refusal,
        )

    def latest_refusal(self) -> Optional[str]:
        return self.refusal if self.refusal in protocol.REFUSAL_CODES else None

    def unlocking(self) -> bool:
        """Whether the owner's unlock runs now, a first install of a large image included."""
        over_ssh = self.phrase.task if self.phrase is not None else None
        return any(task and not task.done() for task in (self.task, over_ssh))

    # --- the claim token (every 8444 route and /vm/identity) ---

    def admit(self, authorization: str) -> dict:
        try:
            payload = tok.verify(
                tok.bearer(authorization),
                self.token_keys,
                audience=self.backend.audience,
                vm_id=self.backend.vm_id,
                claim_key_set_sha256=self.backend.claim_key_set_sha256,
            )
        except tok.TokenInvalid:
            raise Refusal("claim_token_invalid", 401) from None
        if self.bound is not None and (
            payload["vm_id"] != self.bound["vm_id"]
            or payload["claim_key_set_sha256"] != self.bound["claim_key_set_sha256"]
        ):
            raise Refusal("claim_token_invalid", 401)
        return payload

    # --- claim-once, claim-check, volume-check, ownership-event ---

    def _refused_before_claim(self, code: str) -> None:
        self.refusal = code
        self.pre_ownership_event_refusals += 1
        if self.pre_ownership_event_refusals >= MAX_PRE_OWNERSHIP_EVENT_REFUSALS:
            self.stage = "refused"

    @staticmethod
    def _check_volume(claim: protocol.Claim, view: vol.VolumeView) -> None:
        """The volume-check. ``unlock`` and ``recover`` need the LUKS2 volume whose header the client
        names (its pin; for a recovery, the header it observed on ``GET volume``).
        """
        if claim.mode == "first_claim":
            if view.state == "blank" or (
                claim.resume_first_claim and view.state == "luks2"
            ):
                return
            raise Refusal("volume_initialised")
        if view.state == "blank":
            raise Refusal("volume_blank")
        if view.state != "luks2":
            raise Refusal("luks_policy")
        if view.copy.header_sha256 != claim.expected_header_sha256:
            raise Refusal("header_mismatch")

    async def claim_request(self, raw: bytes, payload: dict) -> dict:
        async with self.lock:
            # claim-once
            if self.claim is not None or self.claimed_marker.exists():
                raise Refusal("claim_already_made")
            if self.stage == "refused":
                raise Refusal(
                    self.permanent_refusal or self.refusal or "claim_already_made"
                )
            view = None
            try:
                # claim-check
                if self.permanent_refusal is not None:
                    raise Refusal(self.permanent_refusal)
                claim = protocol.parse_claim(raw)
                if claim.stage0_spki_sha256 != self.spki_sha256:
                    # A valid claim for another stage 0 (another boot's TLS key): answered with its own
                    # code, never reported on the heartbeat.
                    raise Refusal("claim_other_boot")
                if claim.vm_id != payload["vm_id"] or (
                    self.backend.vm_id is not None and claim.vm_id != self.backend.vm_id
                ):
                    raise Refusal("vm_id_mismatch")
                if claim.claim_key_set_sha256 != payload["claim_key_set_sha256"] or (
                    self.backend.claim_key_set_sha256 is not None
                    and claim.claim_key_set_sha256 != self.backend.claim_key_set_sha256
                ):
                    raise Refusal("claim_key_unexpected")
                # volume-check
                view = await self.volume.inspect()
                self._check_volume(claim, view)
                # ownership-event (the precondition)
                if not self.event_log.at_baseline():
                    raise Refusal("register_not_baseline")
            except Refusal as refusal:
                if view is not None:
                    view.close()
                self._refused_before_claim(refusal.code)
                raise
            # ownership-event: before any key or root.
            body = {
                "vm_id": claim.vm_id,
                "stage0_release": self.release,
                "claim_key_set_sha256": claim.claim_key_set_sha256,
                "claim_key_spki_sha256": claim.claim_key_spki_sha256,
                "boot_id": self.boot_id,
                "stage0_spki_sha256": self.spki_sha256,
                "claim_sha256": claim.sha256,
                # The image this first claim writes (or null), in the register before any key.
                "source_sha256": claim.source_sha256,
            }
            self.claimed_marker.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            self.claimed_marker.write_text(claim.sha256, encoding="ascii")
            self.claim, self.view = claim, view
            self.bound = {
                "vm_id": claim.vm_id,
                "claim_key_set_sha256": claim.claim_key_set_sha256,
            }
            try:
                self.event_log.extend(protocol.OWNERSHIP_EVENT, body)
            except events.RegisterError:
                self.stage, self.refusal = "refused", "register_not_baseline"
                self.permanent_refusal = "register_not_baseline"
                raise Refusal("register_not_baseline") from None
            self.stage, self.refusal, self.phase = "claimed", None, "waiting for keys"
            return {"stage": "claimed", "boot_id": self.boot_id}

    # --- the keys steps: keys check, open, record, populate, handover ---

    async def keys_request(self, raw: bytes, payload: dict) -> dict:
        async with self.lock:
            if (
                self.claim is None
                or self.phrase is not None
                or self.stage != "claimed"
                or self.keys_received
            ):
                raise Refusal("claim_key_mismatch")
            try:
                keys = protocol.parse_keys(
                    raw,
                    self.claim,
                    boot_id=self.boot_id,
                    max_volumes=self.data_volumes_max,
                )
            except Refusal as refusal:
                # Refused unread; the claiming session may still send its own keys.
                self.refusal = refusal.code
                raise
            self.keys_received = True
            self.phase = "keys received"
            self.task = asyncio.create_task(self._process(keys))
            return {"stage": "claimed"}

    async def _process(self, keys: protocol.Keys) -> None:
        failure = {"code": "luks_policy"}
        try:
            if self.claim is None:
                raise Refusal("claim_key_mismatch")
            # Every named data disk is resolved, pinned
            # and checked against its mode before any key is used; a refusal refuses the session.
            failure["code"] = "volume_data_luks_policy"
            self.data = await data_volume.check_volumes(
                keys.volumes,
                self.data_disks,
                owner_device=self.volume.device_number() if keys.volumes else -1,
                set_phase=self._set_phase,
            )
            self.data_answer = sorted(
                (slot.discovery() for slot in self.data),
                key=lambda entry: entry["device_name"],
            )
            failure["code"] = "luks_policy"
            await self._unlock(self.claim, keys, failure)
        except Refusal as refusal:
            await self._abandon(refusal.code)
        except (
            Exception
        ) as exc:  # noqa: BLE001 - every failure after the ownership event is a fixed refusal
            LOG.error("unlock failed in %s: %s", self.phase, type(exc).__name__)
            await self._abandon(failure["code"])
        finally:
            keys.zero()

    def _set_phase(self, phase: str) -> None:
        self.phase = phase

    async def _abandon(self, code: str) -> None:
        with contextlib.suppress(Exception):
            await self._unmount_root()
        # Every data mapping (-data, then the LUKS mapping) after the root's unmount, then the
        # OS volume's.
        await data_volume.close_all(self.data)
        with contextlib.suppress(Exception):
            await self.volume.close()
        self.stage, self.refusal, self.phase = "refused", code, "refused"
        self.permanent_refusal = code

    async def _unmount_root(self) -> None:
        if self.root_mounted:
            if self.hooks.unmount_root is not None:
                await self.hooks.unmount_root()
            else:
                await self.run(["umount", "-R", str(self.nextroot)])
            self.root_mounted = False

    def _set(self, failure: dict, phase: str, code: str) -> None:
        self.phase, failure["code"] = phase, code

    async def _populate(self, keys: protocol.Keys, failure: dict) -> Optional[str]:
        """The populate step of a first claim: the seed or the owner's image onto ``owner-root``, checked and grown."""
        capacity = await self.volume.root_size()
        if keys.source == "seed":
            self._set(failure, "writing the seed", "image_incompatible")
            size = os.path.getsize(self.seed_path)
            if size > capacity:
                raise Refusal("image_incompatible")
            await asyncio.to_thread(self.volume.copy_seed, Path(self.seed_path))
            plaintext = None
        else:
            source = keys.source
            self._set(failure, "writing your image", "image_fetch_failed")
            context = self.hooks.tls_context()  # public CAs only

            def stream():
                with self.volume.root_writer() as write:
                    return image.decrypt(
                        self.hooks.fetch(source.url, context=context),
                        source,
                        capacity=capacity,
                        write=write,
                    )

            header = await asyncio.to_thread(stream)
            plaintext = header["plaintext_sha256"]
        self._set(failure, "checking the copied filesystem", "image_incompatible")
        try:
            await asyncio.to_thread(rec.ext4_kbytes_written, self.volume.root_reader())
        except rec.RecordInvalid:
            raise Refusal("image_incompatible") from None
        if await self.volume.fsck("-f", "-p") not in (0, 1, 2):
            raise Refusal("image_incompatible")
        await self.volume.grow_and_rename()
        return plaintext

    async def _reinspect(self, view: vol.VolumeView) -> vol.VolumeView:
        """The open step: the header must still be the copy the volume-check validated."""
        current = await self.volume.inspect()
        if (
            current.state != "luks2"
            or current.copy.header_sha256 != view.copy.header_sha256
        ):
            current.close()
            raise Refusal("header_mismatch")
        view.close()
        self.view = current
        return current

    async def _first_claim_volume(
        self, claim: protocol.Claim, keys: protocol.Keys, view, failure: dict
    ) -> vol.VolumeView:
        """The open step for a first claim: the opened volume with ``owner-root`` mapped, holding no
        record or this VM's generation-1 record.

        A blank volume is formatted. A resumed first claim restarts: the key must open the header the
        volume-check validated; this VM's generation-1 record restarts after the format, a zero record
        region restarts from the format, anything else (an unreadable region included: stage 0 never
        formats what an I/O error hides) is ``volume_initialised``. A post-format read that fails is
        ``luks_policy``.
        """
        volume = self.volume
        if view.state == "luks2":
            self._set(failure, "opening the volume", "luks_policy")
            view = await self._reinspect(view)
            await volume.open(view.copy, keys.volume_key)
            await volume.map_root()
            self._set(failure, "reading the generation record", "volume_initialised")
            try:
                record = await asyncio.to_thread(volume.read_record)
            except (rec.RecordInvalid, OSError):
                raise Refusal("volume_initialised") from None
            if record is not None:
                if record.vm_id != claim.vm_id or record.generation != 1:
                    raise Refusal("volume_initialised")
                return view
            await volume.close()
        self._set(
            failure,
            FORMAT_PHASE,
            "luks_policy",
        )
        self.disk = "preparing"
        await volume.format(keys.volume_key, self._format_progress)
        fresh = await volume.inspect()
        if fresh.state != "luks2":
            fresh.close()
            raise Refusal("luks_policy")
        view.close()
        self.view = fresh
        await volume.open(fresh.copy, keys.volume_key)
        await volume.map_root()
        self._set(failure, "reading the generation record", "luks_policy")
        try:
            record = await asyncio.to_thread(volume.read_record)
        except rec.RecordInvalid:
            raise Refusal("volume_foreign") from None
        except OSError:
            raise Refusal("luks_policy") from None
        if record is not None:
            raise Refusal("volume_initialised")
        return fresh

    def _format_progress(self, percent: int) -> None:
        if percent % 10 == 0:  # the owner's client prints each new phase
            self._set_phase(f"{FORMAT_PHASE}: {percent} %")

    async def _counters_or_none(self, rescue_mode: bool):
        """The record step's filesystem counters. An unreadable superblock refuses an unlock
        (``owner_fs_needs_repair``: use rescue); rescue only reports it (None).
        """
        try:
            return await self.volume.counters()
        except (rec.RecordInvalid, OSError):
            if not rescue_mode:
                raise Refusal("owner_fs_needs_repair") from None
            return None

    async def _unlock(
        self,
        claim: protocol.Claim,
        keys: protocol.Keys,
        failure: dict,
        *,
        wireguard_public: Optional[str] = None,
    ) -> None:
        volume = self.volume
        view = self.view
        if view is None:
            raise Refusal("luks_policy")
        rescue_mode = claim.rescue
        fs_check, counters_ok, plaintext = None, True, None
        recovery: Optional[dict] = None
        if claim.mode == "first_claim":
            view = await self._first_claim_volume(claim, keys, view, failure)
            self.disk = "ready"
            read = 0
            if read < keys.generation_floor:
                raise Refusal("generation_stale")
            self._write_record(claim, read + 1, rec.Counters(0, 0))
            plaintext = await self._populate(keys, failure)
        else:
            # The open step: the header must still be the copy the volume-check validated.
            self._set(failure, "opening the volume", "luks_policy")
            view = await self._reinspect(view)
            # A recovery is an unlock of the header the client observed: only the owner's
            # volume key opens it (else key_rejected, with nothing read), which proves ownership.
            await volume.open(view.copy, keys.volume_key)
            await volume.map_root()
            self.disk = "ready"
            self._set(failure, "reading the generation record", "volume_foreign")
            try:
                record = await asyncio.to_thread(volume.read_record)
            except rec.RecordInvalid:
                raise Refusal("volume_foreign") from None
            # The record step (a recovery's floor is the restored backup's)
            if record is None or record.vm_id != claim.vm_id:
                raise Refusal("volume_foreign")
            if record.generation < keys.generation_floor:
                raise Refusal("generation_stale")
            read = record.generation
            if claim.mode == "recover":
                recovery = {
                    "generation_record": record.document(),
                    "launch_generation": self.backend.launch_generation,
                }
            self._set(
                failure, "checking the filesystem counters", "fs_counter_regressed"
            )
            now = await self._counters_or_none(rescue_mode)
            counters_ok = now is not None and now.at_least(record.counters)
            if not counters_ok and not rescue_mode:
                raise Refusal("fs_counter_regressed")
            if rescue_mode:
                # The populate step in rescue: record G+1 first, then a read-only check; report only.
                # An unreadable superblock is needs_repair (e2fsck with a backup superblock).
                self._write_record(claim, read + 1, now or record.counters)
                if now is None:
                    fs_check = "needs_repair"
                else:
                    self._set(
                        failure,
                        "checking the filesystem (read only)",
                        "owner_fs_needs_repair",
                    )
                    fs_check = (
                        "clean" if await volume.fsck("-n") == 0 else "needs_repair"
                    )
            else:
                self._set(failure, "checking the filesystem", "owner_fs_needs_repair")
                if await volume.fsck("-p") not in (0, 1, 2):
                    raise Refusal("owner_fs_needs_repair")
                self._write_record(claim, read + 1, await volume.counters())
        # The data-volume step (no outcome refuses the session).
        context = data_volume.Context(
            release=self.release,
            clock=self.clock,
            set_phase=self._set_phase,
            rescue=rescue_mode,
        )
        for slot in self.data:
            await data_volume.process(slot, context)
        # The handover step
        self._set(failure, "preparing your system", "owner_fs_needs_repair")
        if wireguard_public is not None:
            # Unlock over SSH: wg0 already carries the boot's key and the gateway's peer.
            public = wireguard_public
        else:
            private, public = self.hooks.server_key()
            try:
                await self.hooks.configure_wireguard(
                    private, keys.wireguard_peers, self.run
                )
            finally:
                private[:] = b"\0" * len(private)
        rescue_key = None
        if rescue_mode:
            rescue_key = self.hooks.rescue_host_key()
            host_key = await self._owner_host_key_offline() or rescue_key
        else:
            await self.hooks.prepare_root(
                root_device=volume.root_path,
                authorized_keys=keys.authorized_keys,
                write_netplan=self.backend.netplan,
                run_command=self.run,
                nextroot=self.nextroot,
            )
            self.root_mounted = True
            if claim.mode == "first_claim":
                self._set(failure, "integrating your system", "image_incompatible")
                integrated = await self.hooks.integrate(str(self.nextroot), self.run)
                host_key = integrated["host_key"]
            else:
                with integrate.Root(str(self.nextroot)) as root:
                    host_key = integrate.host_key(root)
            # Each ready data volume mounted inside the prepared root before the handover.
            for slot in self.data:
                if slot.mountable:
                    await data_volume.mount(slot, self.nextroot, self.run)
        self.processing = Processing(
            generation_read=read,
            copy=view.copy,
            authorized_keys={
                user: list(lines) for user, lines in keys.authorized_keys.items()
            },
            fs_check=fs_check,
        )
        copy = view.copy
        self.mount_entry = {
            "name": "os",
            "mounted": True,
            "luks_uuid": copy.luks_uuid,
            "luks_header_sha256": copy.header_sha256,
            "luks_header_bytes": copy.header_bytes,
            "luks_integrity": "hmac-sha256",
            "disk_generation": read,
            "generation": read + 1,
        }
        self.result = protocol.result_document(
            vm_id=claim.vm_id,
            boot_id=self.boot_id,
            stage0_release=self.release,
            generation_read=read,
            generation_written=read + 1,
            luks_uuid=copy.luks_uuid,
            header_sha256=copy.header_sha256,
            header_bytes=copy.header_bytes,
            ssh_host_key=host_key,
            wireguard=network.wireguard_block(public, keys.wireguard_peers),
            image_plaintext_sha256=plaintext,
            rescue_host_key=rescue_key,
            fs_check=fs_check,
            fs_counters_ok=counters_ok,
            recovery=recovery,
            # A v2 keys message is answered with the v2 result (one entry per keys entry).
            volumes=(
                [slot.result() for slot in self.data] if keys.version == 2 else None
            ),
        )
        self.result_sha256 = protocol.message_sha256(self.result)
        self.stage, self.phase = "ready_for_commit", "waiting for your commit"

    def _write_record(
        self, claim: protocol.Claim, generation: int, counters: rec.Counters
    ) -> None:
        self.volume.write_record(
            rec.Record(
                vm_id=claim.vm_id,
                generation=generation,
                stage0_release=self.release,
                written_at=int(self.clock()),
                counters=counters,
            )
        )

    async def _owner_host_key_offline(self) -> Optional[str]:
        """Rescue: the owner OS's persisted host key, read with stage 0's ``debugfs`` (no mount)."""
        if self.hooks.owner_host_key is not None:
            return await self.hooks.owner_host_key()
        result = await self.run(
            [
                "debugfs",
                "-R",
                "cat /etc/ssh/ssh_host_ed25519_key.pub",
                self.volume.root_path,
            ],
            check=False,
        )
        fields = result.stdout.decode("ascii", errors="replace").split()
        if (
            result.returncode == 0
            and len(fields) >= 2
            and fields[0] == "ssh-ed25519"
            and protocol.valid_ssh_line(" ".join(fields[:2]))
        ):
            return " ".join(fields[:2])
        return None

    # --- results and commits ---

    def result_answer(self) -> dict:
        if self.result is None or self.stage not in (
            "ready_for_commit",
            "handing_over",
            "rescue",
        ):
            raise Refusal("result_not_ready")
        return self.result

    async def commit_request(
        self, raw: bytes, payload: dict, *, rescue_commit: bool
    ) -> dict:
        async with self.lock:
            if (
                self.claim is None
                or self.phrase is not None
                or self.result is None
                or self.result_sha256 is None
            ):
                raise Refusal("commit_mismatch")
            if self.final_refusal is not None:
                # The Chutes validator refused this launch for good: every later commit or
                # rescue-commit of this boot is refused alike.
                raise Refusal(self.final_refusal)
            protocol.parse_commit(
                raw, self.claim, rescue=rescue_commit, result_sha256=self.result_sha256
            )
            if self.committed:
                return {"stage": self.stage}  # idempotent: a lost response
            if self.stage != "ready_for_commit":
                raise Refusal("commit_mismatch")
            try:
                if rescue_commit:
                    await self.backend.seal()
                else:
                    await self.backend.ready(self.mount_entry)
            except protocol.LaunchRefused as refused:
                # Final for this boot: refuse the commit with the mapped code and keep reporting it
                # on the heartbeats; no handover, rescue event or power-off.
                LOG.warning(
                    "the Chutes validator refused this launch for good: %s",
                    refused.api_code,
                )
                self.final_refusal = refused.refusal
                self.stage, self.refusal = "refused", refused.refusal
                self.permanent_refusal = refused.refusal
                self.phase = "refused by the platform"
                raise Refusal(refused.refusal) from None
            except (
                Exception
            ) as exc:  # noqa: BLE001 - the Chutes validator is out of reach: retry the commit
                LOG.warning("guest authority not sealed: %s", type(exc).__name__)
                raise Unavailable("the platform did not seal this boot yet") from None
            label = protocol.RESCUE_EVENT if rescue_commit else protocol.HANDOVER_EVENT
            try:
                self.event_log.extend(
                    label,
                    {
                        "vm_id": self.claim.vm_id,
                        "boot_id": self.boot_id,
                        "result_sha256": self.result_sha256,
                    },
                )
            except events.RegisterError:
                raise Unavailable("the register did not take the event") from None
            self.committed = True
            self.stage = "rescue" if rescue_commit else "handing_over"
            self.phase = "rescue" if rescue_commit else "handing over to your system"
            self.after = asyncio.create_task(self._after_commit(rescue_commit))
            return {"stage": self.stage}

    async def _after_commit(self, rescue_commit: bool) -> None:
        await asyncio.sleep(self.hooks.after_commit_delay)
        try:
            if rescue_commit:
                await self.hooks.drop_secrets(self.run)
                self.hooks.rescue_access(self.processing.authorized_keys)
                # Each clean data volume at /mnt/volumes/<volume_id>, never at its own path.
                await self.hooks.rescue_mount_volumes(self.data, self.run)
                await self.hooks.rescue_start(
                    self.run,
                    mount_clean=self.processing.fs_check == "clean",
                    root_device=self.volume.root_path,
                )
            else:
                await self.hooks.finish(self.run)
        except Exception as exc:  # noqa: BLE001 - logged; the owner restarts the VM
            LOG.error("after-commit step failed: %s", type(exc).__name__)

    # --- the owner volume route ---

    async def volume_answer(self) -> dict:
        async with self.lock:
            return await self._os_answer()

    async def _os_answer(self) -> dict:
        if self.claim is not None and self.view is not None:
            return self.view.answer()
        view = await self.volume.inspect()
        try:
            return view.answer()
        finally:
            view.close()

    async def volumes_answer(self) -> dict:
        """``GET /owner-vm/v2/volumes``: the v1 answer as ``os`` plus the attached data disks as
        ``data`` (``volume_data_too_many`` above ``data_volumes.max``). After a keys message ``data`` is
        the data-volume check's snapshot for the rest of the boot (503 while it runs, ``[]`` after a v1
        message); after a data-volume refusal the disks are read afresh."""
        async with self.lock:
            answer = await self._os_answer()
            if self.data_answer is not None:
                return {"os": answer, "data": list(self.data_answer)}
            if self.keys_received and not (self.task is not None and self.task.done()):
                raise Unavailable("the data volumes are being checked")
            data = await data_volume.discover(
                self.data_disks,
                max_volumes=self.data_volumes_max,
                owner_device=self.volume.device_number(),
            )
            return {"os": answer, "data": data}


# --- HTTP ---------------------------------------------------------------------------------------------


def _answer(status: int, body: dict):
    from fastapi.responses import JSONResponse

    return JSONResponse(status_code=status, content=body)


def _refusal_response(refusal: Refusal):
    headers = {"WWW-Authenticate": "Bearer"} if refusal.status == 401 else None
    from fastapi.responses import JSONResponse

    return JSONResponse(
        status_code=refusal.status, content=refusal.body(), headers=headers
    )


def quote_routes(
    app, stage0: Stage0, *, tee_type: str, cert_path: str, gcp: bool
) -> None:
    """The public quote routes, as ``chutes_vm_guest`` serves them (public-quote tag, TLS SPKI), for
    this TEE only: TDX ``/tdx/quote``; SEV-SNP ``/snp/report`` and ``/snp/cert-chain``; GCP SEV-SNP also
    ``/vtpm/quote``, its binding register's quote. A GCP TDX VM serves no vTPM quote: the vTPM is
    outside the TD's TCB and RTMR3 is in the TD quote."""
    from fastapi import HTTPException

    if tee_type not in ("tdx", "sev-snp"):
        raise ValueError("the quote routes are TDX or SEV-SNP")
    admission = asyncio.Semaphore(2)

    def nonce_ok(nonce: str) -> None:
        if len(nonce) != 64 or any(c not in "0123456789abcdef" for c in nonce):
            raise HTTPException(400, "canonical 32-byte nonce required")

    async def quote(nonce: str):
        nonce_ok(nonce)
        if admission.locked():
            raise HTTPException(429, "attestation busy")
        from chutes_guest_common.report_data_tags import PUBLIC_QUOTE_TAG

        from chutes_guest_services.providers.base import get_quote_provider

        async with admission:
            value = await get_quote_provider(tee_type).get_quote(
                nonce, cert_path=cert_path, tag=PUBLIC_QUOTE_TAG
            )
        return base64.b64encode(value).decode()

    app.get("/tdx/quote" if tee_type == "tdx" else "/snp/report")(quote)
    if tee_type != "sev-snp":
        return

    @app.get("/snp/cert-chain")
    async def cert_chain(nonce: str):
        nonce_ok(nonce)
        if admission.locked():
            raise HTTPException(429, "attestation busy")
        from chutes_guest_common.report_data_tags import PUBLIC_QUOTE_TAG

        from chutes_guest_services.providers.snp import SnpQuoteProvider

        provider = SnpQuoteProvider()
        async with admission:
            await provider.get_quote(nonce, cert_path=cert_path, tag=PUBLIC_QUOTE_TAG)
        chain = getattr(provider, "last_cert_chain", None)
        return base64.b64encode(chain).decode() if chain else ""

    if gcp:

        @app.get("/vtpm/quote")
        async def vtpm_quote(nonce: str):
            nonce_ok(nonce)
            if admission.locked():
                raise HTTPException(429, "attestation busy")
            from chutes_guest_common.report_data_tags import report_data_nonce

            from chutes_guest_services.providers.base import (
                run_bounded_subprocess,
                usable_vtpm_quote,
                vtpm_qualifying_data,
            )

            qualifying = vtpm_qualifying_data(
                report_data_nonce("public-quote", nonce), stage0.spki_sha256
            )
            # Quoting PCR15 and reading the PCRs are two TPM commands; an event extended between them
            # (each under stage0.lock) would contradict the quote, so a quote holds the same lock.
            async with admission, stage0.lock:
                code, out, _err = await run_bounded_subprocess(
                    ["/usr/local/bin/chutes-vtpm-quote", "--nonce", qualifying], 10.0
                )
            if code != 0:
                raise HTTPException(
                    503,
                    "GCE vTPM quote is temporarily unavailable; retry",
                    headers={"Retry-After": "5"},
                )
            try:
                quote_document = usable_vtpm_quote(json.loads(out.decode()))
            except ValueError:
                raise HTTPException(
                    503, "GCE vTPM quote is temporarily unavailable; retry"
                ) from None
            log = None
            with contextlib.suppress(OSError):
                log = Path(
                    "/sys/kernel/security/tpm0/binary_bios_measurements"
                ).read_bytes()
            import hashlib

            return {
                **quote_document,
                "event_log": base64.b64encode(log).decode("ascii") if log else None,
                "event_log_sha256": hashlib.sha256(log).hexdigest() if log else None,
            }


def attestation_app(stage0: Stage0, *, tee_type: str, cert_path: str, gcp: bool):
    from fastapi import FastAPI, HTTPException
    from chutes_guest_common.asgi_limits import RequestBodyLimit

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    quote_routes(app, stage0, tee_type=tee_type, cert_path=cert_path, gcp=gcp)

    @app.get("/owner-vm/v1/event-log")
    async def event_log():
        try:
            return stage0.event_log.document()
        except LookupError:
            raise HTTPException(404, "no runtime register on this backend") from None

    @app.get("/owner-vm/v1/status")
    async def status():
        return stage0.status()

    @app.get("/vm/identity")
    async def identity(authorization: str = Header(default="")):
        try:
            stage0.admit(authorization)
            return stage0.backend.identity_document()
        except Refusal as refusal:
            return _refusal_response(refusal)
        except LookupError:
            raise HTTPException(404, "no identity route on this backend") from None

    if stage0.backend.gpu:
        from chutes_guest_services.exceptions import AttestationException

        @app.get("/gpu/owner-evidence")
        async def gpu_owner_evidence(
            nonce: str, authorization: str = Header(default="")
        ):
            try:
                stage0.admit(authorization)
                return await gpu_launch.evidence(
                    stage0.backend.claims, stage0.spki_sha256, nonce
                )
            except Refusal as refusal:
                return _refusal_response(refusal)
            except ValueError:
                raise HTTPException(400, "canonical 32-byte nonce required") from None
            except (AttestationException, RuntimeError, OSError, TimeoutError) as exc:
                LOG.warning("GPU evidence not collected: %s", type(exc).__name__)
                raise HTTPException(
                    409, "the GPU evidence is not available; retry"
                ) from None

    return RequestBodyLimit(app)


def owner_app(stage0: Stage0):
    from fastapi import FastAPI
    from chutes_guest_common.asgi_limits import RequestBodyLimit

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    async def handle(request, authorization, action):
        try:
            payload = stage0.admit(authorization)
            return _answer(200, await action(await request.body(), payload))
        except Refusal as refusal:
            return _refusal_response(refusal)
        except Unavailable:
            return _answer(503, {"detail": "unavailable; retry"})

    @app.get("/owner-vm/v1/volume")
    async def volume_route(request: Request, authorization: str = Header(default="")):
        return await handle(
            request, authorization, lambda _raw, _payload: stage0.volume_answer()
        )

    @app.get("/owner-vm/v2/volumes")
    async def volumes_route(request: Request, authorization: str = Header(default="")):
        return await handle(
            request, authorization, lambda _raw, _payload: stage0.volumes_answer()
        )

    @app.post("/owner-vm/v1/claim")
    async def claim(request: Request, authorization: str = Header(default="")):
        return await handle(request, authorization, stage0.claim_request)

    @app.post("/owner-vm/v1/keys")
    async def keys(request: Request, authorization: str = Header(default="")):
        return await handle(request, authorization, stage0.keys_request)

    @app.get("/owner-vm/v1/progress")
    async def progress(request: Request, authorization: str = Header(default="")):
        async def answer(_raw, _payload):
            return {"phase": stage0.phase}

        return await handle(request, authorization, answer)

    @app.get("/owner-vm/v1/result")
    async def result(request: Request, authorization: str = Header(default="")):
        async def answer(_raw, _payload):
            return stage0.result_answer()

        return await handle(request, authorization, answer)

    @app.post("/owner-vm/v1/commit")
    async def commit(request: Request, authorization: str = Header(default="")):
        return await handle(
            request,
            authorization,
            lambda raw, payload: stage0.commit_request(
                raw, payload, rescue_commit=False
            ),
        )

    @app.post("/owner-vm/v1/ssh-unlock")
    async def ssh_unlock_route(
        request: Request, authorization: str = Header(default="")
    ):
        return await handle(
            request,
            authorization,
            lambda raw, payload: ssh_unlock.ssh_unlock_request(stage0, raw, payload),
        )

    @app.get("/owner-vm/v1/ssh-unlock")
    async def ssh_unlock_read(
        request: Request, authorization: str = Header(default="")
    ):
        async def answer(_raw, _payload):
            return await ssh_unlock.ssh_unlock_state(stage0)

        return await handle(request, authorization, answer)

    @app.post("/owner-vm/v1/rescue-commit")
    async def rescue_commit(request: Request, authorization: str = Header(default="")):
        return await handle(
            request,
            authorization,
            lambda raw, payload: stage0.commit_request(
                raw, payload, rescue_commit=True
            ),
        )

    return RequestBodyLimit(app)


# --- startup -------------------------------------------------------------------------------------------


def boot_id(path: Path = Path("/proc/sys/kernel/random/boot_id")) -> str:
    return path.read_text(encoding="ascii").strip()


def make_event_log(
    settings: dict, *, baseline_file: Path = SECRETS / "rtmr3-baseline"
) -> events.EventLog:
    """The binding register by TEE, on either backend: TDX (bare metal and GCP c3) RTMR3 over the
    boot-time baseline (recorded at this service's first start in the boot, after rtmr3-extend.service,
    before anything else can extend it); GCP SEV-SNP the vTPM's PCR15 over zero; bare-metal SEV-SNP no
    register (its binding is the per-launch HOST_DATA)."""
    if settings["tee_type"] == "sev-snp":
        if settings["backend"] == "gcp":
            return events.EventLog(events.VtpmPcr15(), bytes(32))
        return events.EventLog(None, None)
    register = events.TdxRtmr3()
    if baseline_file.exists():
        baseline = bytes.fromhex(baseline_file.read_text(encoding="ascii").strip())
    else:
        baseline = register.read()
        baseline_file.write_text(baseline.hex(), encoding="ascii")
    return events.EventLog(register, baseline)


async def serve(settings: dict) -> None:
    import uvicorn
    from chutes_owner_vm_stage0 import backend_bm, backend_gcp
    from chutes_vm_guest.listener import config_options
    from chutes_vm_guest.policy import install_policy
    from chutes_vm_guest.service import (
        generate_identity,
        require_initial_mount_namespace,
    )

    require_initial_mount_namespace()
    gcp = settings["backend"] == "gcp"
    backend = (
        backend_gcp.GcpBackend(settings)
        if gcp
        else backend_bm.BareMetalBackend(settings, backend_bm.load_verified())
    )
    spki = generate_identity(str(SECRETS), backend.identity_name)
    PUBLIC.mkdir(mode=0o755, exist_ok=True)
    shutil.copyfile(SECRETS / "identity.crt", PUBLIC_CERT)
    os.chmod(PUBLIC_CERT, 0o644)
    await install_policy(False, sealed=False)

    async def own_report():
        from chutes_guest_services.providers.base import get_quote_provider

        return await get_quote_provider(settings["tee_type"]).get_quote(
            os.urandom(32).hex(), cert_path=str(PUBLIC_CERT)
        )

    start_refusal = await backend.start(spki, quote=own_report)
    stage0 = Stage0(
        release=settings["release"],
        backend=backend,
        event_log=make_event_log(settings),
        owner_volume=vol.OwnerVolume(
            resolve=backend.resolve_volume,
            format_writers=GPU_FORMAT_WRITERS if backend.gpu else 1,
        ),
        spki_sha256=spki,
        boot_id=boot_id(),
        token_keys=tok.load_keys(settings["claim_token_key_directory"]),
        seed_path=settings["seed_path"],
        start_refusal=start_refusal,
        # data-volumes/v1: GCP's ovol-<hex> NVMe disks; bare metal has none.
        data_disks=(data_volume.GcpDataDisks() if gcp else data_volume.NoDataDisks()),
        data_volumes_max=settings["data_volumes"]["max"],
    )

    def server(app, port):
        return uvicorn.Server(
            uvicorn.Config(
                app,
                host="0.0.0.0",  # nosec B104 - the stage-0 listeners
                port=port,
                ssl_certfile=str(SECRETS / "identity.crt"),
                ssl_keyfile=str(SECRETS / "identity.key"),
                log_level="warning",
                **config_options(),
            )
        )

    servers = [
        server(
            attestation_app(
                stage0,
                tee_type=settings["tee_type"],
                cert_path=str(PUBLIC_CERT),
                gcp=gcp,
            ),
            ATTEST_PORT,
        ),
        server(owner_app(stage0), OWNER_PORT),
    ]
    serving = [asyncio.create_task(s.serve()) for s in servers]
    heartbeat = asyncio.create_task(
        backend.heartbeat_loop(
            stage0.latest_refusal, stage0.unlocking, lambda: stage0.disk
        )
    )
    try:
        # A stop (SIGTERM) ends both listeners and the heartbeat never outlives them: a stop timeout
        # would fire FailureAction=reboot-force and turn the host's graceful Stop into a relaunch.
        await asyncio.gather(*serving)
    finally:
        heartbeat.cancel()


# httpx logs every request's full URL at INFO, and an image URL is a signed read grant: both
# loggers stay at WARNING.
QUIET_LOGGERS = ("httpx", "httpcore")


def configure_logging() -> None:
    """Stage 0's own lines at INFO; the HTTP client libraries at WARNING (no URL, query or header is logged)."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for name in QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="chutes-owner-vm-stage0")
    parser.add_argument("mode", choices=["boot-gate", "serve", "relocate-run"])
    args = parser.parse_args(argv)
    configure_logging()
    if args.mode == "relocate-run":
        raise SystemExit(handover.relocate_main())
    try:
        settings = load_settings()
        if args.mode == "boot-gate":
            from chutes_owner_vm_stage0 import backend_bm

            backend_bm.run_boot_gate(settings)
        else:
            from chutes_vm_guest.listener import ListenerEventLoop
            from chutes_vm_guest.service import limit_descriptors

            limit_descriptors()
            asyncio.run(serve(settings), loop_factory=ListenerEventLoop)
    except Exception as exc:  # noqa: BLE001 - the unit's failure action resets the VM
        LOG.error("stage 0 %s failed: %s", args.mode, type(exc).__name__)
        raise SystemExit(79 if args.mode == "boot-gate" else 80) from None


if __name__ == "__main__":
    main()
