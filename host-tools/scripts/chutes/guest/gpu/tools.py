"""NVIDIA GPU admin tools installer.

Installs the nvidia-gpu-tools CLI into a venv from the bundle in ``host-tools/scripts/gpu-tools/``
(a source-locked wheel of NVIDIA gpu-admin-tools and its builder), which ships on the L0 and is
not in this repository.
"""

import hashlib
import json
import os
import re
import subprocess
import sys

GPU_ADMIN_WHEEL = "nvidia_gpu_admin_tools-2026.6.5-py3-none-any.whl"
GPU_ADMIN_WHEEL_SHA256 = (
    "4072fd2f436f975528d7c08f9101cf8b1838f5ee0b5ed98ccf139053cbc5ce1a"
)
GPU_ADMIN_SOURCE_LOCK = "source-lock.json"


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as infile:
        for chunk in iter(lambda: infile.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _scripts_dir() -> str:
    """Return the host-tools/scripts/ directory (parent of the chutes package)."""
    return os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    )


def _load_source_lock(bundled_tools_dir: str) -> dict:
    path = os.path.join(bundled_tools_dir, GPU_ADMIN_SOURCE_LOCK)
    try:
        with open(path, encoding="ascii") as source:
            lock = json.load(source)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("GPU admin source lock is unavailable or invalid") from exc
    if (
        not isinstance(lock, dict)
        or set(lock)
        != {
            "schema",
            "version",
            "repository",
            "commit",
            "source_version",
            "archive_sha256",
            "wheel_filename",
            "wheel_sha256",
        }
        or lock.get("schema") != "chutes.gpu-admin-source-lock"
        or lock.get("version") != 1
        or lock.get("repository") != "https://github.com/NVIDIA/gpu-admin-tools"
        or not re.fullmatch(r"[0-9a-f]{40}", str(lock.get("commit") or ""))
        or not re.fullmatch(r"[0-9a-f]{64}", str(lock.get("archive_sha256") or ""))
        or lock.get("wheel_filename") != GPU_ADMIN_WHEEL
        or lock.get("wheel_sha256") != GPU_ADMIN_WHEEL_SHA256
    ):
        raise RuntimeError("GPU admin source lock has a non-canonical schema")
    return lock


def authorized_gpu_admin_wheel(bundled_tools_dir: str | None = None) -> dict:
    if bundled_tools_dir is None:
        bundled_tools_dir = os.path.join(_scripts_dir(), "gpu-tools")
    wheel_files = sorted(
        filename
        for filename in os.listdir(bundled_tools_dir)
        if filename.endswith(".whl")
    )
    if wheel_files != [GPU_ADMIN_WHEEL]:
        raise FileNotFoundError(
            f"GPU tools directory must contain exactly {GPU_ADMIN_WHEEL}; "
            f"found {wheel_files!r}."
        )
    wheel_file = os.path.join(bundled_tools_dir, GPU_ADMIN_WHEEL)
    wheel_digest = _sha256_file(wheel_file)
    _load_source_lock(bundled_tools_dir)
    if wheel_digest != GPU_ADMIN_WHEEL_SHA256:
        raise RuntimeError(
            "GPU admin tools wheel digest differs from its sole source-lock authority"
        )
    return {
        "wheel": GPU_ADMIN_WHEEL,
        "sha256": wheel_digest,
        "authority": "source-locked-wheel",
    }


def _cli_healthy(expected_cli: str, venv_python: str) -> bool:
    """True if nvidia-gpu-tools runs (``--help`` exits 0), not only when it is on PATH.

    The CLI's venv is bound to one Python minor version, so an OS upgrade can leave it broken.
    """
    which = subprocess.run(["which", "nvidia-gpu-tools"], capture_output=True)
    if which.returncode != 0 or os.path.realpath(
        which.stdout.decode().strip()
    ) != os.path.realpath(expected_cli):
        return False
    version = subprocess.run(
        [
            venv_python,
            "-c",
            (
                "import importlib.metadata as m;"
                "print(m.version('nvidia-gpu-admin-tools'))"
            ),
        ],
        capture_output=True,
        text=True,
    )
    if version.returncode != 0 or version.stdout.strip() != "2026.6.5":
        return False
    try:
        probe = subprocess.run(
            [expected_cli, "--help"], capture_output=True, timeout=15
        )
    except (subprocess.TimeoutExpired, OSError):
        return False
    return probe.returncode == 0


def _venv_matches_system_python(venv_dir: str) -> bool:
    """Return True if pyvenv.cfg's ``version`` matches the running Python's ``X.Y``."""
    cfg = os.path.join(venv_dir, "pyvenv.cfg")
    if not os.path.exists(cfg):
        return False
    try:
        with open(cfg) as fh:
            content = fh.read()
    except OSError:
        return False
    target = f"{sys.version_info.major}.{sys.version_info.minor}"
    for line in content.splitlines():
        key, _, value = line.partition("=")
        if key.strip() == "version":
            value = value.strip()
            return value == target or value.startswith(target + ".")
    return False


def ensure_gpu_tools_available() -> str:
    """Ensure the nvidia-gpu-tools CLI is available and runs; (re)install it from the bundled wheel.

    Returns the command string. Raises FileNotFoundError without the wheel, RuntimeError or
    CalledProcessError when the install fails.
    """
    result = subprocess.run(["which", "python3"], capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(
            "python3 is not available. Please install python3 to install GPU admin tools."
        )

    result = subprocess.run(["python3", "-m", "venv", "--help"], capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(
            "The python3-venv package is not installed. "
            "Please install it using: sudo apt install python3-venv\n"
            "After installing, the script will automatically create a virtual environment "
            "and install the GPU admin tools."
        )

    bundled_tools_dir = os.path.join(_scripts_dir(), "gpu-tools")
    if not os.path.exists(bundled_tools_dir):
        raise FileNotFoundError(
            f"GPU tools directory not found: {bundled_tools_dir}. "
            "The L0 host image ships the GPU admin tools bundle (a source-locked wheel) "
            "in this directory."
        )

    wheel_files = sorted(f for f in os.listdir(bundled_tools_dir) if f.endswith(".whl"))
    if not wheel_files:
        # The bundle's builder rebuilds the wheel from the source lock's pinned commit.
        builder = os.path.join(bundled_tools_dir, "bundle-tools.sh")
        if not os.path.isfile(builder):
            raise FileNotFoundError(
                "pinned GPU admin tools source builder is unavailable"
            )
        subprocess.check_call(["bash", builder])
        wheel_files = sorted(
            f for f in os.listdir(bundled_tools_dir) if f.endswith(".whl")
        )
    accepted_wheel = authorized_gpu_admin_wheel(bundled_tools_dir)
    wheel_file = os.path.join(bundled_tools_dir, GPU_ADMIN_WHEEL)
    venv_dir = os.path.join(bundled_tools_dir, "venv")
    venv_python = os.path.join(venv_dir, "bin", "python")
    venv_pip = os.path.join(venv_dir, "bin", "pip")
    venv_bin = os.path.join(venv_dir, "bin")
    cli_in_venv = os.path.join(venv_bin, "nvidia-gpu-tools")
    cli_symlink = "/usr/local/bin/nvidia-gpu-tools"
    if _cli_healthy(cli_in_venv, venv_python):
        print(
            "  Accepted GPU admin tools wheel "
            f"{accepted_wheel['sha256']} ({accepted_wheel['authority']})"
        )
        return "nvidia-gpu-tools"

    def _create_venv() -> None:
        print("  Creating virtual environment for GPU admin tools...")
        try:
            subprocess.check_call(
                ["sudo", "python3", "-m", "venv", venv_dir],
                stderr=subprocess.STDOUT,
            )
        except subprocess.CalledProcessError as e:
            raise RuntimeError(
                f"Failed to create virtual environment: {e}\n"
                "The python3-venv package may not be installed. "
                "Please install it using: sudo apt install python3-venv"
            )

    # Recreate a venv built for another Python minor version.
    if os.path.exists(venv_dir) and not _venv_matches_system_python(venv_dir):
        print("  GPU tools venv was built for a different Python — recreating...")
        subprocess.check_call(["sudo", "rm", "-rf", venv_dir])

    if not os.path.exists(venv_dir):
        _create_venv()

    if not os.path.exists(venv_pip):
        print("  Bootstrapping pip in virtual environment...")
        try:
            subprocess.check_call(
                ["sudo", venv_python, "-m", "ensurepip", "--upgrade"],
                stderr=subprocess.STDOUT,
            )
        except subprocess.CalledProcessError:
            print(
                "  Stale virtual environment detected (ensurepip unavailable) — recreating..."
            )
            subprocess.check_call(["sudo", "rm", "-rf", venv_dir])
            _create_venv()
            # Still no pip after a clean recreate: the venv package itself is broken.
            if not os.path.exists(venv_pip):
                subprocess.check_call(
                    ["sudo", venv_python, "-m", "ensurepip", "--upgrade"],
                    stderr=subprocess.STDOUT,
                )

    print(
        f"  Installing GPU admin tools from bundled wheel: {os.path.basename(wheel_file)}"
    )
    subprocess.check_call(
        [
            "sudo",
            venv_pip,
            "install",
            "--quiet",
            "--upgrade",
            "--no-deps",
            wheel_file,
        ]
    )

    if not os.path.exists(cli_in_venv):
        raise RuntimeError(
            "nvidia-gpu-tools CLI not found in venv after installation. "
            "The wheel may not have installed correctly or the entry point is misconfigured."
        )

    test_result = subprocess.run(
        [cli_in_venv, "--help"], capture_output=True, timeout=5
    )
    if test_result.returncode != 0:
        error_msg = (
            test_result.stderr.decode() if test_result.stderr else "Unknown error"
        )
        raise RuntimeError(
            f"nvidia-gpu-tools CLI entry point is broken. "
            f"The wheel was not built correctly. Error: {error_msg}\n"
            f"Please rebuild the wheel using: cd {bundled_tools_dir} && ./bundle-tools.sh"
        )

    # lexists: a dangling symlink into a removed venv must be replaced too.
    if os.path.lexists(cli_symlink):
        if os.path.islink(cli_symlink):
            subprocess.check_call(["sudo", "rm", cli_symlink])
        else:
            raise RuntimeError(
                f"Cannot create symlink: {cli_symlink} exists and is not a symlink. "
                "Please remove it manually and try again."
            )

    print(f"  Creating system-wide symlink: {cli_symlink}")
    subprocess.check_call(["sudo", "ln", "-s", cli_in_venv, cli_symlink])

    result = subprocess.run(["which", "nvidia-gpu-tools"], capture_output=True)
    if result.returncode == 0:
        print(
            "  Accepted GPU admin tools wheel "
            f"{accepted_wheel['sha256']} ({accepted_wheel['authority']})"
        )
        return "nvidia-gpu-tools"
    else:
        raise RuntimeError(
            "nvidia-gpu-tools installation succeeded but CLI not found in PATH. "
            f"Symlink created at {cli_symlink}, but it may not be in your PATH."
        )
