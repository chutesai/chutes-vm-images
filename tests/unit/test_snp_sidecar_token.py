"""The dm-verity export's measured sidecars.

The export task runs in bash through test-local Jinja/shell shims over a synthetic ``/boot`` and
repository root: a managed bare-metal SEV-SNP sidecar carries its role's platform-table token, the
console token stays last, a drifted or over-long line refuses, and the TDX CPU, GCP and owner
sidecars are pinned byte for byte.
"""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from tests.unit.test_cmdline_hardening_contract import (
    _ansible_environment,
    _dm_verity_task,
)

ROOT = Path(__file__).resolve().parents[2]
DRIVER = ROOT / "guest-tools/scripts/snp-platform-tables.py"
SNP_GPU_DOCUMENT = (
    "host-tools/scripts/chutes/guest/gpu-platform-launch-profiles.sev-snp.json"
)
ROOTHASH = "ab" * 32
HARDENING = "panic=1 systemd.import_credentials=no systemd.ssh_auto=no"
BASE = (
    f"root=/dev/mapper/verity-root verity.roothash={ROOTHASH} fastboot {HARDENING} ro"
)
MANAGED_PAIR = "lockdown=integrity module.sig_enforce=1"
CONSOLE = "console=ttyS0,115200n8"
KERNEL = b"synthetic locked bzImage 7.0.0-30-generic"
CPU_RELEASE = "7.0.0-30-generic"
# The sidecars the export writes for these renders (the TDX CPU and GCP lines carry no token):
# sha256 of the exact bytes.
PINNED_SIDECAR_SHA256 = {
    # A managed TDX CPU image (the managed pair).
    "tdx-cpu": hashlib.sha256(f"{BASE} {MANAGED_PAIR}\n".encode()).hexdigest(),
    # A GCP TDX CPU image (the export writes its tdx-cmdline too).
    "gcp-tdx-cpu": hashlib.sha256(f"{BASE} {MANAGED_PAIR}\n".encode()).hexdigest(),
    # An owner (BYOVM) bare-metal SEV-SNP CPU image without the owner lockdown switch.
    "owner-snp-cpu": hashlib.sha256(f"{BASE}\n".encode()).hexdigest(),
}


def _load_driver():
    import importlib.util

    spec = importlib.util.spec_from_file_location("sidecar_snp_platform_tables", DRIVER)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


driver = _load_driver()


def _member(text: str) -> str:
    return hashlib.sha384(text.encode()).hexdigest()


def _tree(tmp_path: Path, *, active_gpu: bool = False) -> Path:
    """A repository root: the real driver, declared synthetic firmware pins, an SNP GPU document."""

    root = tmp_path / "repo"
    (root / "guest-tools/scripts").mkdir(parents=True)
    (root / "guest-tools/scripts/snp-platform-tables.py").symlink_to(DRIVER)
    (root / "firmware").mkdir()
    for name in ("OVMF.amdsev.fd", "OVMF.amdsev.1g.fd"):
        (root / "firmware" / f"{name}.sha256").write_text(
            hashlib.sha256(name.encode()).hexdigest() + "\n"
        )
    document = root / SNP_GPU_DOCUMENT
    document.parent.mkdir(parents=True)
    if active_gpu:
        from chutes.guest.gpu_tdx_profiles import canonical_profile_bytes

        from tests.host.test_gpu_snp_platform_launch import _vector_document

        document.write_bytes(canonical_profile_bytes(_vector_document()))
    else:
        document.write_bytes((ROOT / SNP_GPU_DOCUMENT).read_bytes())
    return root


def _declared_platform_tables(root: Path, *, members: int = 4, gpu: bool = False) -> dict:
    """A fake declared platform-table document bound to ``root``'s pins and the committed
    launch contract."""

    from chutes.guest import snp_profiles

    contract = snp_profiles.load()
    body = {
        "schema": driver.SCHEMA,
        "version": 1,
        "status": "declared",
        "firmware": {
            variant: driver.read_pin(root, variant) for variant in ("cpu", "gpu")
        },
        "qemu": {
            "package_version": contract.qemu_package_version,
            "binary_sha256": contract.qemu_binary_sha256,
        },
        "contract_sha256": contract.sha256,
        "roles": {},
        "records": [],
    }
    for role in ("chute", "storage"):
        transcripts = [
            {
                "id": profile.profile_id,
                "vcpus": profile.vcpus,
                "memory_mib": profile.memory_mib,
                "sha384": _member(f"{role} {index % members}"),
            }
            for index, profile in enumerate(contract.profiles)
        ]
        body["roles"][role] = {
            "transcripts": transcripts,
            "token": driver.render_token([item["sha384"] for item in transcripts]),
        }
    if gpu:
        _document, shapes = driver.active_gpu_shapes(root / SNP_GPU_DOCUMENT)
        transcripts = [
            {
                "id": shape.shape_id,
                "vcpus": shape.vcpus,
                "memory_mib": shape.memory_mib,
                "sha384": _member(f"gpu {shape.shape_id}"),
            }
            for _profile, shape in shapes
        ]
        body["gpu"] = {
            "document_sha256": _document.digest_sha256,
            "shapes": transcripts,
            "token": driver.render_token([item["sha384"] for item in transcripts]),
        }
    output = driver.body_sha256(body)
    body["records"] = [
        {
            "artifact": "snp-platform-tables",
            "inputs_sha256": "1" * 64,
            "output_sha256": output,
            "builder_public_key_sha256": key * 64,
            "signature": "fake-signature",
        }
        for key in ("a", "b")
    ]
    return body


def _write(path: Path, document: dict) -> Path:
    path.write_text(json.dumps(document, indent=2) + "\n")
    return path


def _lock(
    tmp_path: Path, *, digest: str | None = None, status="declared", name="kernel-lock"
) -> Path:
    lock = {
        "schema": "chutes.kernel-build-lock.v1",
        "status": status,
        "expected_sha256": digest or hashlib.sha256(KERNEL).hexdigest(),
    }
    return _write(tmp_path / f"{name}.json", lock)


def _export(tmp_path: Path, *, mutate=None, boot_kernels=(CPU_RELEASE,), **variables):
    export = _dm_verity_task("Export direct-boot artifacts")
    boot = tmp_path / "boot"
    boot.mkdir(parents=True, exist_ok=True)
    for release in boot_kernels:
        payload = (
            KERNEL if release == CPU_RELEASE else b"another kernel " + release.encode()
        )
        (boot / f"vmlinuz-{release}").write_bytes(payload)
        (boot / f"initrd.img-{release}").write_bytes(b"initrd " + release.encode())
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    context = {
        "verity_boot_mount": str(boot),
        "final_img_path": str(out / "1.14.0.qcow2"),
        "verity_root_hash": ROOTHASH,
        "gpu_debug_console": False,
        "debug_build": False,
        "dmv_is_snp": False,
        "dmv_kernel_release": CPU_RELEASE,
        "dmv_managed_bare_metal": True,
        "dmv_snp_token_role": "chute",
        "cpu_only": True,
        "gpu_artifact": False,
        "tee_type": "tdx",
        **variables,
    }
    script = (
        _ansible_environment()
        .from_string(export["ansible.builtin.shell"]["cmd"])
        .render(**context)
    )
    if mutate is not None:
        script = mutate(script)
    return subprocess.run(["/bin/bash", "-c", script], capture_output=True, text=True)


def _snp(tmp_path: Path, root: Path, tables_path: Path, **variables) -> dict:
    return {
        "dmv_is_snp": True,
        "tee_type": "sev-snp",
        "repo_root": str(root),
        "snp_platform_tables_path": str(tables_path),
        "guest_kernel_lock_path": str(_lock(tmp_path)),
        **variables,
    }


def _sidecar(tmp_path: Path, name: str) -> str:
    return (tmp_path / "out" / f"1.14.0.{name}").read_text()


# --- the token, efi=noruntime and the console token -----------------------------------------


@pytest.mark.parametrize("role", ["chute", "storage"])
def test_a_managed_snp_cpu_sidecar_carries_its_roles_token(tmp_path, role):
    root = _tree(tmp_path)
    document = _declared_platform_tables(root)
    tables_path = _write(tmp_path / "platform-tables.json", document)
    result = _export(
        tmp_path,
        **_snp(tmp_path, root, tables_path, dmv_snp_token_role=role, debug_build=True),
    )
    assert result.returncode == 0, result.stderr
    token = document["roles"][role]["token"]
    assert _sidecar(tmp_path, "snp-cmdline") == (
        f"{BASE} {MANAGED_PAIR} {token} {CONSOLE}\n"
    )
    assert token.count(",") == 3  # four members: one per vCPU class


def test_the_snp_gpu_sidecar_carries_efi_noruntime_the_token_and_the_console_last(
    tmp_path,
):
    root = _tree(tmp_path, active_gpu=True)
    document = _declared_platform_tables(root, gpu=True)
    tables_path = _write(tmp_path / "platform-tables.json", document)
    result = _export(
        tmp_path,
        **_snp(
            tmp_path,
            root,
            tables_path,
            cpu_only=False,
            gpu_artifact=True,
            dmv_snp_token_role="gpu",
            gpu_debug_console=True,
        ),
    )
    assert result.returncode == 0, result.stderr
    assert _sidecar(tmp_path, "snp-cmdline.platform") == (
        f"{BASE} management_mode=platform efi=noruntime {document['gpu']['token']} "
        f"{CONSOLE}\n"
    )


def test_the_tdx_gpu_sidecar_carries_efi_noruntime_and_no_token(tmp_path):
    result = _export(
        tmp_path,
        cpu_only=False,
        gpu_artifact=True,
        guest_kernel_lock_path=str(_lock(tmp_path)),
    )
    assert result.returncode == 0, result.stderr
    assert _sidecar(tmp_path, "tdx-cmdline.platform") == (
        f"{BASE} management_mode=platform efi=noruntime\n"
    )


@pytest.mark.parametrize("gpu", [False, True], ids=["cpu", "gpu"])
def test_the_assertion_refuses_an_snp_sidecar_without_its_token(tmp_path, gpu):
    root = _tree(tmp_path, active_gpu=gpu)
    tables_path = _write(
        tmp_path / "platform-tables.json", _declared_platform_tables(root, gpu=gpu)
    )
    variables = _snp(tmp_path, root, tables_path)
    if gpu:
        variables.update(cpu_only=False, gpu_artifact=True, dmv_snp_token_role="gpu")

    def drop_token(script: str) -> str:
        # A drifted producer: the printf argument loses the token, the grammar keeps it.
        assert (
            script.count('"${token_suffix}${console_suffix}" >') == 1
            or script.count(
                '"${managed_suffix}${owner_seal_suffix}${token_suffix}${console_suffix}" >'
            )
            == 1
        )
        return script.replace(
            '"${token_suffix}${console_suffix}" >', '"${console_suffix}" >'
        ).replace(
            '"${managed_suffix}${owner_seal_suffix}${token_suffix}${console_suffix}" >',
            '"${managed_suffix}${owner_seal_suffix}${console_suffix}" >',
        )

    result = _export(tmp_path, mutate=drop_token, **variables)
    assert result.returncode != 0
    assert "differs from the measured cmdline grammar" in result.stderr


def test_the_assertion_refuses_a_line_over_2033_bytes(tmp_path):
    root = _tree(tmp_path)
    document = _declared_platform_tables(root, members=16)
    tables_path = _write(tmp_path / "platform-tables.json", document)
    token = document["roles"]["chute"]["token"]
    assert token.count(",") == 15
    line = f"{BASE} {MANAGED_PAIR} {token}"
    filler = "x" * (2034 - len(line) - 1)

    def lengthen(script: str) -> str:
        assert script.count('token_suffix=" ${token}"') == 1
        return script.replace(
            'token_suffix=" ${token}"', f'token_suffix=" ${{token}} {filler}"'
        )

    # One byte over the budget refuses; the same line one byte shorter passes.
    over = _export(tmp_path / "over", mutate=lengthen, **_snp(tmp_path, root, tables_path))
    assert over.returncode != 0
    assert "exceeds the 2033-byte line budget" in over.stderr
    filler = filler[:-1]
    fits = _export(tmp_path / "fits", mutate=lengthen, **_snp(tmp_path, root, tables_path))
    assert fits.returncode == 0, fits.stderr
    assert len(_sidecar(tmp_path / "fits", "snp-cmdline")) == 2033 + 1


def test_an_undeclared_or_mismatched_platform_table_document_refuses_the_snp_export(
    tmp_path,
):
    root = _tree(tmp_path)
    document = _declared_platform_tables(root)
    undeclared = copy.deepcopy(document)
    undeclared.update(status="not-declared")
    other_pin = copy.deepcopy(document)
    other_pin["firmware"]["cpu"] = "0" * 64
    other_contract = copy.deepcopy(document)
    other_contract["contract_sha256"] = "0" * 64
    for label, bad, message in (
        (
            "undeclared",
            undeclared,
            "an undeclared platform-table document carries no transcript",
        ),
        ("other-pin", other_pin, "firmware differs from the committed firmware pins"),
        ("other-contract", other_contract, "contract_sha256 differs"),
    ):
        tables_path = _write(tmp_path / f"{label}.json", bad)
        result = _export(tmp_path / label, **_snp(tmp_path, root, tables_path))
        assert result.returncode != 0, label
        assert message in result.stderr, (label, result.stderr)
        assert not (tmp_path / label / "out/1.14.0.snp-cmdline").exists()
    # The committed document, declared over the committed firmware pins, refuses by name against
    # this synthetic tree, whose pins differ.
    result = _export(
        tmp_path / "committed",
        **_snp(tmp_path, root, ROOT / "guest-tools/snp-platform-tables.26.04.json"),
    )
    assert result.returncode != 0
    assert "firmware differs from the committed firmware pins" in result.stderr


def test_the_snp_gpu_export_needs_a_gpu_section_of_the_installed_document(tmp_path):
    # No gpu section: refused by name (the committed SEV-SNP GPU document has no shape).
    root = _tree(tmp_path)
    tables_path = _write(tmp_path / "no-gpu.json", _declared_platform_tables(root))
    gpu = dict(cpu_only=False, gpu_artifact=True, dmv_snp_token_role="gpu")
    result = _export(tmp_path / "none", **_snp(tmp_path, root, tables_path, **gpu))
    assert result.returncode != 0
    assert "no SEV-SNP GPU shape is committed: no platform-table token" in result.stderr
    # A gpu section predicted for another document than the one the image installs.
    active = _tree(tmp_path / "active", active_gpu=True)
    document = _declared_platform_tables(active, gpu=True)
    other = copy.deepcopy(document)
    other["gpu"]["document_sha256"] = "0" * 64
    tables_path = _write(tmp_path / "other.json", other)
    result = _export(tmp_path / "other", **_snp(tmp_path, active, tables_path, **gpu))
    assert result.returncode != 0
    assert "another SEV-SNP GPU document" in result.stderr
    # The matching one renders its token.
    tables_path = _write(tmp_path / "match.json", document)
    result = _export(tmp_path / "match", **_snp(tmp_path, active, tables_path, **gpu))
    assert result.returncode == 0, result.stderr
    assert document["gpu"]["token"] in _sidecar(
        tmp_path / "match", "snp-cmdline.platform"
    )


# --- the exact kernel release and the kernel build lock ------------------------------------------


def test_the_export_copies_the_classs_exact_release(tmp_path):
    result = _export(
        tmp_path,
        boot_kernels=(CPU_RELEASE, "7.0.0-99-generic"),
        guest_kernel_lock_path=str(_lock(tmp_path)),
    )
    assert result.returncode == 0, result.stderr
    out = tmp_path / "out"
    assert (out / "1.14.0.vmlinuz").read_bytes() == KERNEL
    assert (out / "1.14.0.initrd").read_bytes() == b"initrd " + CPU_RELEASE.encode()
    assert (
        f"kernel=vmlinuz-{CPU_RELEASE} initrd=initrd.img-{CPU_RELEASE}" in result.stdout
    )
    # The release absent from /boot refuses before anything is exported.
    missing = _export(
        tmp_path / "missing",
        boot_kernels=("7.0.0-99-generic",),
        guest_kernel_lock_path=str(_lock(tmp_path)),
    )
    assert missing.returncode != 0
    assert f"kernel release {CPU_RELEASE}" in missing.stderr
    assert not (tmp_path / "missing/out/1.14.0.vmlinuz").exists()


@pytest.mark.parametrize(
    ("lock", "message"),
    [
        ("absent", "no kernel build lock names"),
        ("empty", "no kernel build lock names"),
        ("undeclared", "is not declared"),
        ("other", "is not the declared bzImage"),
    ],
)
def test_a_managed_build_refuses_a_kernel_off_its_declared_lock(
    tmp_path, lock, message
):
    paths = {
        "absent": str(tmp_path / "absent.json"),
        "empty": "",
        "undeclared": str(_lock(tmp_path, status="not-declared", name="undeclared")),
        "other": str(_lock(tmp_path, digest="0" * 64, name="other")),
    }
    result = _export(tmp_path / lock, guest_kernel_lock_path=paths[lock])
    assert result.returncode != 0
    assert message in result.stderr
    assert not (tmp_path / lock / "out/1.14.0.tdx-cmdline").exists()


# Plain Jinja renders the class kernel-release expression (``dmv_kernel_release``) differently from
# ansible-core (it turns the ``'\1'`` backreference into a control character), so it is not
# rendered here.


# --- The TDX CPU, GCP and owner sidecars --------------------------------------------------


@pytest.mark.parametrize(
    ("label", "variables", "sidecar"),
    [
        ("tdx-cpu", {}, "tdx-cmdline"),
        (
            "gcp-tdx-cpu",
            {"provider": "gcp", "dmv_managed_bare_metal": False},
            "tdx-cmdline",
        ),
        (
            "owner-snp-cpu",
            {
                "dmv_is_snp": True,
                "tee_type": "sev-snp",
                "chutes_byovm": True,
                "dmv_managed_bare_metal": False,
                # An owner build reads no platform-table document: this path does not exist.
                "repo_root": "/nonexistent-repo",
                "snp_platform_tables_path": "/nonexistent-repo/platform-tables.json",
            },
            "snp-cmdline",
        ),
    ],
)
def test_the_tdx_cpu_gcp_and_owner_sidecars_are_pinned(
    tmp_path, label, variables, sidecar
):
    # Byte-identical to the pinned digests: a changed CPU TDX printf or a token appended to
    # owner builds fails here.
    result = _export(tmp_path, guest_kernel_lock_path=str(_lock(tmp_path)), **variables)
    assert result.returncode == 0, result.stderr
    digest = hashlib.sha256((tmp_path / "out" / f"1.14.0.{sidecar}").read_bytes())
    assert digest.hexdigest() == PINNED_SIDECAR_SHA256[label]
