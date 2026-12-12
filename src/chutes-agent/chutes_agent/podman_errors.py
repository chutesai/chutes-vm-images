"""Bounded Podman diagnostics without workload credentials or terminal controls."""

import re
from pathlib import Path


def failure(
    operation: str,
    returncode: int,
    stderr: str,
    *,
    launch_token: str,
    key_env_file: Path,
) -> RuntimeError:
    """Keep the OCI failure while withholding diagnostics we cannot safely redact."""
    if len(stderr.encode("utf-8")) > 65536:
        detail = "diagnostic exceeded the logging limit"
    else:
        try:
            secrets = [launch_token]
            secrets.extend(
                line.partition("=")[2]
                for line in key_env_file.read_text("ascii").splitlines()
                if "=" in line
            )
        except (OSError, UnicodeError):
            detail = "diagnostic withheld: credential redaction unavailable"
        else:
            detail = stderr
            for secret in secrets:
                if secret:
                    detail = detail.replace(secret, "[redacted]")
            detail = re.sub(
                r"-----BEGIN [^-]*PRIVATE KEY-----.*?-----END [^-]*PRIVATE KEY-----",
                "[redacted private key]",
                detail,
                flags=re.DOTALL,
            )
            detail = re.sub(
                r"eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+",
                "[redacted token]",
                detail,
            )
            detail = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", detail)
            detail = " ".join(
                "".join(char if char.isprintable() else " " for char in detail).split()
            )
            detail = detail.encode("utf-8")[:2048].decode("utf-8", errors="ignore")
            detail = detail or "no diagnostic output"
    return RuntimeError(f"podman {operation} failed (exit {returncode}): {detail}")
