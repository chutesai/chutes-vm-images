"""Root-owned same-boot operation journal. Corruption never means an idle guest."""
import json
import hashlib
import os
from pathlib import Path


class LifecycleJournal:
    def __init__(self, path, enrollment_generation):
        self.path = Path(path)
        self.enrollment_generation = enrollment_generation
        try:
            self.state = json.loads(self.path.read_text("ascii"))
        except FileNotFoundError:
            self.state = {"version": 1, "enrollment_generation": enrollment_generation,
                "revision": 0, "terminal_generation": 0, "active": None, "last_stop": None}
        if (not isinstance(self.state, dict) or self.state.get("version") != 1
                or self.state.get("enrollment_generation") != enrollment_generation
                or type(self.state.get("revision")) is not int
                or type(self.state.get("terminal_generation")) is not int):
            raise RuntimeError("CPU lifecycle journal is corrupt or belongs to another enrollment")

    def save(self):
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(str(self.path) + ".tmp", os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "w") as stream:
            json.dump(self.state, stream, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(str(self.path) + ".tmp", self.path)
        parent_fd = os.open(self.path.parent, os.O_DIRECTORY)
        try:
            os.fsync(parent_fd)
        finally:
            os.close(parent_fd)

    def identity(self, data):
        required = ("server_id", "config_id", "enrollment_generation", "placement_generation", "operation_id")
        result = {name: data.get(name) for name in required}
        if (result["enrollment_generation"] != self.enrollment_generation
                or type(result["placement_generation"]) is not int
                or result["placement_generation"] <= 0
                or any(not isinstance(result[key], str) or not result[key] for key in ("server_id", "config_id", "operation_id"))):
            raise RuntimeError("CPU operation has invalid enrollment/placement identity")
        return result

    def begin(self, data):
        identity = self.identity(data)
        payload_sha256 = hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        if identity["placement_generation"] <= self.state["terminal_generation"]:
            raise RuntimeError("Deployment belongs to an already stopped placement")
        active = self.state["active"]
        if active is not None and active != identity:
            raise RuntimeError("Another placement still owns the guest")
        if active == identity:
            if self.state.get("active_payload_sha256") != payload_sha256:
                raise RuntimeError("Placement operation replay changed its payload")
            return False
        self.state["active"] = identity
        self.state["active_payload_sha256"] = payload_sha256
        self.state["revision"] += 1
        self.save()
        return True

    def stopped(self, data, *, security_cleanup_complete):
        """Retire the placement. ``security_cleanup_complete`` is the stop's proven value
        (container absence plus the volume and managed-image residue proof); every caller
        states it, and it is recorded in ``last_stop`` exactly as given."""
        if type(security_cleanup_complete) is not bool:
            raise TypeError("security_cleanup_complete must be a bool")
        identity = self.identity(data)
        active = self.state["active"]
        if active is not None and active != identity:
            # A stale stop may prove its own absence; it cannot retire the current placement.
            return {**identity, "status": "stale", "lifecycle_revision": self.state["revision"]}
        self.state["terminal_generation"] = max(self.state["terminal_generation"], identity["placement_generation"])
        self.state["active"] = None
        self.state["revision"] += 1
        result = {
            **identity,
            "status": "stopped",
            "lifecycle_revision": self.state["revision"],
            "container_absent": True,
            "security_cleanup_complete": security_cleanup_complete,
        }
        self.state["last_stop"] = result
        self.save()
        return result

    def record_cleanup_proof(self, data):
        """A replayed stop proved the residue it could not prove before: record
        ``security_cleanup_complete: True`` in ``last_stop`` under a new lifecycle revision, so the
        validator's ``lifecycle_revision`` comparison sees the healed record.
        """
        identity = self.identity(data)
        last_stop = self.state.get("last_stop")
        if not last_stop or any(
            last_stop.get(key) != value for key, value in identity.items()
        ):
            raise RuntimeError("No recorded stop of this placement to heal")
        self.state["revision"] += 1
        result = {
            **last_stop,
            "security_cleanup_complete": True,
            "lifecycle_revision": self.state["revision"],
        }
        self.state["last_stop"] = result
        self.save()
        return result
