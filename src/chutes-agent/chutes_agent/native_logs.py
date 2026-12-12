"""Bounded native stdout capture and placement-authenticated delivery.

Plaintext never leaves the guest except over TLS to the measured control origin.
The normalized ring is the SDK's read-only log source; the capture checkpoint and
one pending batch survive a collector restart in the agent's guest-memory tmpfs.
"""

import asyncio
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import ssl
import uuid

from chutes_agent.runtime_resources import save_json

WINDOW = 1024 * 1024
MAX_LINE = 16 * 1024
MAX_RECORDS = 500
IDLE_SECONDS = 10
REQUEST_TIMEOUT = 30


def _physical_records(raw):
    """CRI records end at LF; progress-bar carriage returns belong to the payload."""
    chunks = raw.split(b"\n")
    for chunk in chunks[:-1]:
        yield chunk + b"\n"
    if chunks[-1]:
        yield chunks[-1]


def records_digest(records):
    return hashlib.sha256(json.dumps(records, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode()).hexdigest()


def timestamp_ns(value):
    match = re.fullmatch(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.(\d{1,9}))?(Z|[+-]\d\d:\d\d)", value)
    if not match:
        raise ValueError("Invalid container log timestamp")
    second = datetime.fromisoformat(match[1] + ("+00:00" if match[3] == "Z" else match[3]))
    return str(int(second.timestamp()) * 10**9 + int((match[2] or "").ljust(9, "0")))


class NativeLogCollector:
    def __init__(self, resource, config, *, client=None, shipping_allowed=True):
        self.resource = resource
        self.identity = resource.identity
        self.directory = resource.root / "logs"
        self.path = self.directory / "raw.log"
        # The shipping cursor is control state: guest-memory tmpfs, never host-backed scratch.
        self.checkpoint = resource.state_root / "log-checkpoint.json"
        self.config = config
        self.client = client
        self.task = None
        self.closed = False
        if self.checkpoint.exists():
            self.state = json.loads(self.checkpoint.read_text())
            if self.state.get("identity") != self.identity:
                raise RuntimeError("Log checkpoint placement changed")
        else:
            self.state = {"identity": self.identity, "stream_id": str(uuid.uuid4()), "next_sequence": 1,
                          "offset": 0, "inode": None, "pending": None, "gaps": 0, "stopped": False,
                          "partial": {}}
            save_json(self.checkpoint, self.state)
        if not shipping_allowed and not self.state["stopped"]:
            # The verified custody policy denies platform log access. Shipping never
            # starts (whatever the validator answers); local and owner capture remain.
            self.state["stopped"] = True
            save_json(self.checkpoint, self.state)
        (self.directory / "_chute.log").touch(mode=0o644, exist_ok=True)
        self.state.setdefault("partial", {})
        self.state.setdefault("owner_cursor", {"offset": 0, "inode": None, "partial": {}})

    def deny_shipping(self):
        """A custody policy verified after the collector was built (a private-mount policy) denies
        platform log access: shipping stops at the next loop turn, dropping the pending batch, and
        never restarts; local and owner capture remain."""
        if not self.state["stopped"]:
            self.state["stopped"] = True
            save_json(self.checkpoint, self.state)

    def _append_ring(self, record):
        path = self.directory / "_chute.log"
        encoded = (record["log"] + "\n").encode("utf-8")
        maximum = self.resource.policy["logs"]["segment_bytes"]
        count = self.resource.policy["logs"]["retained_segments"]
        if path.stat().st_size + len(encoded) > maximum:
            (self.directory / f"_chute.log.{count - 1}").unlink(missing_ok=True)
            for index in range(count - 2, 0, -1):
                source = self.directory / f"_chute.log.{index}"
                if source.exists():
                    source.rename(self.directory / f"_chute.log.{index + 1}")
            path.rename(self.directory / "_chute.log.1")
            path.touch(mode=0o644)
        with path.open("ab") as handle:
            handle.write(encoded)

    def capture_owner_window(self):
        """Owner-visible output keeps advancing while remote delivery retries."""
        if not self.path.exists():
            return
        cursor = self.state["owner_cursor"]
        info = self.path.stat()
        if cursor["inode"] != info.st_ino or info.st_size < cursor["offset"]:
            cursor.update(offset=0, inode=info.st_ino, partial={})
        with self.path.open("rb") as handle:
            handle.seek(cursor["offset"])
            raw = handle.read(WINDOW)
        consumed = 0
        for line in _physical_records(raw):
            if not line.endswith(b"\n"):
                if len(raw) == WINDOW and consumed == 0:
                    consumed = len(raw)
                break
            try:
                _ts, stream, flag, message = line.decode("utf-8", errors="replace").rstrip("\n").split(" ", 3)
                if stream not in {"stdout", "stderr"} or flag not in {"P", "F"}:
                    raise ValueError("Unknown container record")
                message = (cursor["partial"].get(stream, "") + message).encode()[:MAX_LINE].decode("utf-8", errors="ignore")
                if flag == "P":
                    cursor["partial"][stream] = message
                else:
                    self._append_ring({"log": message})
                    cursor["partial"].pop(stream, None)
            except ValueError:
                pass
            consumed += len(line)
        cursor["offset"] += consumed

    def capture_window(self):
        self.capture_owner_window()
        if self.state["pending"] is not None or not self.path.exists():
            save_json(self.checkpoint, self.state)
            return
        info = self.path.stat()
        if self.state["inode"] != info.st_ino or info.st_size < self.state["offset"]:
            if self.state["inode"] is not None:
                self.state["gaps"] += 1
            self.state.update(inode=info.st_ino, offset=0)
            self.state["partial"] = {}
        records = []
        new_offset = self.state["offset"]
        with self.path.open("rb") as handle:
            handle.seek(new_offset)
            raw = handle.read(WINDOW)
        consumed = 0
        for line in _physical_records(raw):
            if not line.endswith(b"\n"):
                if len(raw) == WINDOW and consumed == 0:
                    # A malicious unbounded physical line cannot pin the reader forever.
                    self.state["gaps"] += 1
                    consumed = len(raw)
                break
            try:
                ts, stream, flag, message = line.decode("utf-8", errors="replace").rstrip("\n").split(" ", 3)
                if stream not in {"stdout", "stderr"} or flag not in {"P", "F"}:
                    raise ValueError("Unknown container record")
                message = (self.state["partial"].get(stream, "") + message).encode()[:MAX_LINE].decode("utf-8", errors="ignore")
                if flag == "P":
                    self.state["partial"][stream] = message
                    consumed += len(line)
                    continue
                record = {"seq": self.state["next_sequence"] + len(records), "ts": timestamp_ns(ts),
                          "stream": stream, "log": message}
                candidate = records + [record]
                # Envelope overhead stays below 4KiB; keep the whole request <=1MiB.
                if records and (len(candidate) > MAX_RECORDS or len(json.dumps(candidate, ensure_ascii=False).encode()) > WINDOW - 4096):
                    break
                records.append(record)
                self.state["partial"].pop(stream, None)
            except ValueError:
                self.state["gaps"] += 1
            consumed += len(line)
        self.state["offset"] = new_offset + consumed
        if records:
            self.state["pending"] = records
            self.state["next_sequence"] += len(records)
        save_json(self.checkpoint, self.state)

    def pending_body(self):
        records = self.state["pending"]
        if not records:
            return None
        return {"version": "native-logs-v1", **self.identity,
            "placement_binding": self.resource.placement_binding,
            "stream_id": self.state["stream_id"], "first_sequence": records[0]["seq"],
            "last_sequence": records[-1]["seq"], "batch_sha256": records_digest(records), "records": records}

    def acknowledge(self, reply):
        pending = self.state["pending"]
        if not pending:
            return
        if (reply.get("config_id") != self.identity["config_id"] or reply.get("stream_id") != self.state["stream_id"]
                or reply.get("acknowledged_sequence") != pending[-1]["seq"]):
            raise RuntimeError("Log acknowledgment does not match the pending batch")
        self.state["pending"] = None
        save_json(self.checkpoint, self.state)

    async def _loop(self):
        import httpx
        owned = self.client is None
        if owned:
            if not self.config.ca_path:
                raise RuntimeError("Native log delivery requires the measured control CA")
            context = ssl.create_default_context(cafile=self.config.ca_path)
            context.load_cert_chain(self.config.cert_path, self.config.key_path)
            self.client = httpx.AsyncClient(verify=context, timeout=REQUEST_TIMEOUT,
                                           base_url=self.config.resolved_managed_control_url(), trust_env=False)
        delay = 1
        try:
            while not self.closed:
                await asyncio.to_thread(self.capture_window)
                body = self.pending_body()
                if body and not self.state["stopped"]:
                    try:
                        response = await self.client.post(f"/native-runtime/{self.identity['config_id']}/logs", json=body)
                        if response.status_code in {204, 404, 410}:
                            self.state["stopped"] = True
                            self.state["pending"] = None
                            await asyncio.to_thread(save_json, self.checkpoint, self.state)
                        else:
                            response.raise_for_status()
                            self.acknowledge(response.json())
                        delay = 1
                    except (httpx.HTTPError, ValueError, RuntimeError):
                        # A 403 can be a renewal window: keep the pending batch and retry. Never log
                        # response bodies.
                        await asyncio.sleep(delay)
                        delay = min(30, delay * 2)
                        continue
                elif body:
                    # Capture cutoff only stops shipping; bounded local/owner reads remain.
                    self.state["pending"] = None
                    await asyncio.to_thread(save_json, self.checkpoint, self.state)
                await asyncio.sleep(0 if body else IDLE_SECONDS)
        finally:
            if owned and self.client is not None:
                await self.client.aclose()

    def start(self):
        self.task = asyncio.create_task(self._loop())

    async def close(self):
        # No network dependency may delay authoritative container teardown indefinitely.
        self.closed = True
        if self.task is not None:
            self.task.cancel()
            try:
                await self.task
            except asyncio.CancelledError:
                pass
            except Exception:
                self.state["gaps"] += 1
        # At most ten seconds of final delivery, so a logging outage cannot hold the placement.
        try:
            await asyncio.wait_for(self._flush_terminal(), timeout=10)
        except (asyncio.TimeoutError, OSError, RuntimeError, ValueError):
            self.state["gaps"] += 1
            save_json(self.checkpoint, self.state)

    async def _flush_terminal(self):
        import httpx
        if self.state["stopped"]:
            return
        context = ssl.create_default_context(cafile=self.config.ca_path)
        context.load_cert_chain(self.config.cert_path, self.config.key_path)
        async with httpx.AsyncClient(verify=context, timeout=10,
                base_url=self.config.resolved_managed_control_url(), trust_env=False) as client:
            try:
                for _ in range(2):
                    await asyncio.to_thread(self.capture_window)
                    body = self.pending_body()
                    if body is None:
                        return
                    response = await client.post(f"/native-runtime/{self.identity['config_id']}/logs", json=body)
                    if response.status_code == 204:
                        return
                    response.raise_for_status()
                    self.acknowledge(response.json())
            except httpx.HTTPError as exc:
                raise RuntimeError("Final native logs could not be delivered") from exc

    def metrics(self):
        return {"log_gap_events": self.state["gaps"],
                "log_pending_records": len(self.state["pending"] or []),
                "log_next_sequence": self.state["next_sequence"]}
