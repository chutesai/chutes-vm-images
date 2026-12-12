"""Bounded guest-only metrics; never exports process arguments or user content."""

import asyncio
import json
import ssl
import time

from chutes_agent.runtime_resources import save_json

SAMPLE_SECONDS = 15
SEND_SECONDS = 30
METRIC_KEYS = frozenset({
    "memory_current_bytes", "memory_peak_bytes", "pids_current", "cpu_usage_usec",
    "cpu_throttled_usec", "cpu_nr_throttled", "memory_oom", "memory_oom_kill", "memory_max",
    "scratch_free_bytes", "scratch_free_inodes", "disk_pressure", "log_gap_events",
    "log_pending_records", "log_next_sequence",
    *(f"{name}_{field}" for name in ("workload", "cache", "logs", "image_store")
      for field in ("limit_bytes", "used_bytes", "inodes")),
})
# The podman states of a container whose process has ended (no restart policy is set, so it
# never runs again on its own).
EXIT_STATUSES = frozenset({"exited", "stopped"})


def container_exit(state, metrics):
    """The exit evidence of a job container that ended on its own, or None. ``oom_killed`` also
    counts the placement cgroup's ``oom_kill``: with ``memory.oom.group`` 1 any OOM kill there
    killed the whole job, even when podman saw none.
    """
    status = state.get("Status") if isinstance(state, dict) else None
    if status not in EXIT_STATUSES:
        return None
    code = state.get("ExitCode")
    oom_kill = metrics.get("memory_oom_kill")
    group_killed = type(oom_kill) is int and oom_kill > 0
    return {
        "status": status,
        "exit_code": code if type(code) is int and -1 <= code <= 255 else None,
        "oom_killed": state.get("OOMKilled") is True or group_killed,
    }


def flatten_metrics(value):
    result = {key: val for key, val in value.items() if key in METRIC_KEYS and
              (val is None or type(val) in {int, bool} and 0 <= val <= 2**63 - 1)}
    for name, quota in value.get("quotas", {}).items():
        for field, val in quota.items():
            key = f"{name}_{field}"
            if key in METRIC_KEYS and type(val) is int and 0 <= val <= 2**63 - 1:
                result[key] = val
    return result


class NativeTelemetry:
    def __init__(self, resource, collector, relay, config, run, podman, container, *, client=None):
        self.resource, self.collector, self.relay = resource, collector, relay
        self.config, self.run, self.podman, self.container = config, run, podman, container
        self.client = client
        # The telemetry sequence is control state: guest-memory tmpfs, never scratch.
        self.checkpoint = resource.state_root / "telemetry-sequence.json"
        self.sequence = json.loads(self.checkpoint.read_text())["sequence"] if self.checkpoint.exists() else 0
        self.latest = None
        self.task = None
        # Set by the runner before its own stop; a container the agent stops did not exit.
        self.stopping = False

    async def sample(self):
        resource = await asyncio.to_thread(self.resource.metrics)
        try:
            network = await self.relay.observe()
        except Exception:
            network = {"policy_verified": False, "relay_state": "closed", "egress_policy_sha256": self.relay.digest}
        rc, output, _ = await self.run([self.podman, "inspect", self.container])
        complete, running, state = False, False, None
        if rc == 0:
            try:
                values = json.loads(output)
                state = values[0]["State"]
                running = state["Running"] is True
                complete = True
            except (ValueError, KeyError, IndexError, TypeError):
                state = None
        metrics = flatten_metrics({**resource, **self.collector.metrics()})
        self.latest = {"version": "native-runtime-v1", **self.resource.identity,
            "placement_binding": self.resource.placement_binding,
            "policy_sha256": self.resource.policy_sha256,
            "policy_verified": bool(resource["policy_verified"]),
            "egress_policy_verified": bool(network["policy_verified"]),
            "egress_policy_sha256": network["egress_policy_sha256"],
            "relay_state": network["relay_state"], "running": running,
            "inventory_complete": complete, "local_ready": None, "metrics": metrics}
        # A container that ended on its own reports how; the flag is read after the
        # inspection, so a stop the runner began first is never reported as an exit.
        ended = complete and not running and not self.stopping
        exited = container_exit(state, metrics) if ended else None
        if exited is not None:
            self.latest["exit"] = exited
        return self.latest

    async def _loop(self):
        import httpx
        owned = self.client is None
        if owned:
            if not self.config.ca_path:
                raise RuntimeError("Native telemetry requires the measured control CA")
            context = ssl.create_default_context(cafile=self.config.ca_path)
            context.load_cert_chain(self.config.cert_path, self.config.key_path)
            self.client = httpx.AsyncClient(verify=context, timeout=30,
                base_url=self.config.resolved_managed_control_url(), trust_env=False)
        last_send = 0
        try:
            while True:
                try:
                    value = await self.sample()
                    if time.monotonic() - last_send >= SEND_SECONDS:
                        self.sequence += 1
                        await asyncio.to_thread(save_json, self.checkpoint, {"sequence": self.sequence})
                        value = {**value, "sequence": self.sequence}
                        response = await self.client.post(f"/native-runtime/{self.resource.identity['config_id']}/telemetry", json=value)
                        response.raise_for_status()
                        reply = response.json()
                        if reply.get("config_id") != value["config_id"] or reply.get("acknowledged_sequence") != self.sequence:
                            raise RuntimeError("Native telemetry acknowledgment mismatch")
                        last_send = time.monotonic()
                except Exception:
                    # Collection failure never takes down authenticated lifecycle/control.
                    self.latest = None
                await asyncio.sleep(SAMPLE_SECONDS)
        finally:
            if owned and self.client is not None:
                await self.client.aclose()

    def start(self):
        self.task = asyncio.create_task(self._loop())

    async def close(self):
        if self.task is not None:
            self.task.cancel()
            try:
                await self.task
            except asyncio.CancelledError:
                pass
            except Exception:
                self.latest = None
