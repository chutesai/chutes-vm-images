"""``tools/sandbox-image/build.sh --site vms``, the vms.chutes.ai sandbox site build.

``--site vms`` selects the TEE's site inventory (``inventory.sandbox-<tee>-gcp-vms.yml``) and its
output environment (``sandbox-gcp-<tee>-vms``), refuses ``--overlay``, ``--extra-var`` and
``--prediction-rows`` (the site inventory commits the identity, the trust files, the endpoints and
the prediction rows), passes the staged inputs only as data (each one JSON object of a value held to
its form, so none adds or overrides an ansible variable) and refuses a site inventory that still
carries the pending-identity marker on a line that is not a comment. The identity commit (V3 (d))
filled the committed site inventories, so they build, and their endpoints render the measured
sandbox configuration. The site inventories carry their twins' shapes: the isolated and the shared
row, the TDX shared row over the pd1 topology, and the shared shape's slot ports; the site build's
playbook takes them from the inventory, as the twin build's takes its default rows. Function-based
tests; the build itself is faked.
"""

from __future__ import annotations

import json
import shlex
import subprocess
from pathlib import Path

import pytest
import yaml
from jinja2 import Environment, StrictUndefined

from .test_measured_config import RENDER
from .test_snp_image import (
    _class_assertion,
    _evaluate,
    _prepare_task,
    _with_owner_connect,
)

REPO = Path(__file__).resolve().parents[3]
GUEST = REPO / "ansible" / "guest"
PLAYBOOK = GUEST / "playbooks" / "cpu-tee-vm.yml"
BUILD = REPO / "tools" / "sandbox-image" / "build.sh"
PREDICT_TASK = (
    "Predict the GCP image's measurements from its sealed disk (inputs, predict)"
)
PENDING_IDENTITY = "PENDING_VMS_SBX_IDENTITY"
# A reference build's form: the firmware index build's uefi_sha384 (96 lowercase hex).
REFERENCE = "0123456789abcdef" * 6
# The staged inputs' variables, none of which a site inventory sets.
STAGED = ("guest_python_archive_src", "gce_firmware_index_path", "gcp_reference_build")
# Each TEE's site inventory, its output environment, its prediction rows (the isolated and the
# shared shape, as the twin's; the TDX shared row names the pd1 topology) and the shared shape's
# slot ports.
SITES = {
    "tdx": (
        "inventory.sandbox-tdx-gcp-vms.yml",
        "sandbox-gcp-tdx-vms",
        ["4=c3-standard-4", "8=c3-standard-8:pd1"],
        "8100-8116",
    ),
    "sev-snp": (
        "inventory.sandbox-snp-gcp-vms.yml",
        "sandbox-gcp-snp-vms",
        ["4=n2d-standard-4", "32=n2d-standard-32"],
        "8100-8180",
    ),
}
TWINS = {
    "tdx": "inventory.sandbox-tdx-gcp.yml",
    "sev-snp": "inventory.sandbox-snp-gcp.yml",
}
# The class gate's endpoint and trust variables, which a dev build takes from its overlays.
OVERLAY_KEYS = (
    "sandbox_platform_endpoint_names",
    "sandbox_platform_endpoint_cidrs",
    "sandbox_dns_upstreams",
    "sandbox_mirror_endpoint",
    "sandbox_api_endpoint",
    "chutes_sandbox_client_cert_src",
    "chutes_validator_ca_src",
)


def _vars(path: Path) -> dict:
    return yaml.safe_load(path.read_text("utf-8"))["all"]["vars"]


def _filled(text: str) -> str:
    """A site inventory with every pending value replaced (as the identity commit would)."""
    return text.replace(f'"{PENDING_IDENTITY}"', '"filled"')


def _run(*arguments, path="/usr/bin:/bin", **env):
    return subprocess.run(
        ["bash", str(BUILD), *arguments],
        capture_output=True,
        text=True,
        cwd="/",
        env={"PATH": path, "LANG": "C.UTF-8", **env},
    )


def _checkout(tmp_path: Path, inventories: dict[str, str]) -> Path:
    """A committed checkout holding ``inventories`` (name -> text)."""
    source = tmp_path / "chutes-vm-images"
    (source / "ansible" / "guest").mkdir(parents=True)
    for name, text in inventories.items():
        (source / "ansible" / "guest" / name).write_text(text)
    git = ["git", "-C", str(source), "-c", "user.name=t"]
    git += ["-c", "user.email=t@example.invalid", "-c", "core.hooksPath=/dev/null"]
    for step in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "x"]):
        subprocess.run(git + step, check=True, capture_output=True)
    return source


def _site_checkout(tmp_path: Path, transform=_filled) -> Path:
    """Both site inventories (``transform``-ed) and their twins, as committed here."""
    inventories = {}
    for tee, (site, *_rest) in SITES.items():
        inventories[site] = transform((GUEST / site).read_text("utf-8"))
        inventories[TWINS[tee]] = (GUEST / TWINS[tee]).read_text("utf-8")
    return _checkout(tmp_path, inventories)


def _inputs(tmp_path: Path) -> list[str]:
    for name in ("python.tar.gz", "firmware.json", "overlay.yml"):
        (tmp_path / name).write_text("x\n")
    (tmp_path / "ref").write_text(f"{REFERENCE}\n")
    return [
        "--python-archive",
        str(tmp_path / "python.tar.gz"),
        "--firmware-index",
        str(tmp_path / "firmware.json"),
        "--reference-build",
        str(tmp_path / "ref"),
    ]


def _site_arguments(tmp_path: Path, source: Path, tee: str, *extra: str) -> list[str]:
    return [
        "--tee",
        tee,
        "--site",
        "vms",
        "--source",
        str(source),
        "--out",
        str(tmp_path / "out"),
        *_inputs(tmp_path),
        *extra,
    ]


def _extra_vars(argv: list[str]) -> list[str]:
    return [argv[i + 1] for i, value in enumerate(argv) if value == "-e"]


def _ansible_vars(argv: list[str]) -> list[dict]:
    """Each ``-e`` as ansible-playbook reads it (``load_extra_vars``): ``@FILE`` a vars file, an
    argument starting with ``{`` or ``[`` YAML data, anything else key=value pairs split on
    whitespace. A site build passes no file, and its only key=value argument is the fixed
    ``auto_approve=true``."""
    parsed = []
    for value in _extra_vars(argv):
        assert not value.startswith("@"), value
        if value[0] in "{[":
            parsed.append(yaml.safe_load(value))
        else:
            assert value == "auto_approve=true", value
            parsed.append({"auto_approve": "true"})
    return parsed


@pytest.mark.parametrize("tee", sorted(SITES))
def test_the_site_selects_the_site_inventory_and_passes_no_overlay(tmp_path, tee):
    source = _site_checkout(tmp_path)
    result = _run(*_site_arguments(tmp_path, source, tee, "--dry-run"))
    assert result.returncode == 0, result.stderr
    argv = result.stdout.splitlines()
    site, _env, rows, _ports = SITES[tee]
    assert argv[5:8] == ["-i", site, "playbooks/cpu-tee-vm.yml"]
    # Only the staged inputs, each one JSON object: no overlay file, no identity, endpoint or
    # prediction-row variable (the rows are the inventory's own).
    assert _extra_vars(argv) == [
        "auto_approve=true",
        json.dumps({"guest_python_archive_src": str(tmp_path / "python.tar.gz")}),
        json.dumps({"gce_firmware_index_path": str(tmp_path / "firmware.json")}),
        json.dumps({"gcp_reference_build": REFERENCE}),
    ]
    assert not any(value.startswith("@") for value in _extra_vars(argv))
    assert _vars(GUEST / site)["gcp_prediction_rows"] == rows


@pytest.mark.parametrize("tee", sorted(SITES))
def test_no_site_build_variable_is_one_its_inventory_sets(tmp_path, tee):
    """As ansible-playbook reads the command: one variable per staged input, and none of them a
    variable the site inventory commits (extra vars override the inventory)."""
    source = _site_checkout(tmp_path)
    result = _run(*_site_arguments(tmp_path, source, tee, "--dry-run"))
    assert result.returncode == 0, result.stderr
    parsed = _ansible_vars(result.stdout.splitlines())
    assert all(len(variables) == 1 for variables in parsed)
    names = [name for variables in parsed for name in variables]
    assert names == ["auto_approve", *STAGED]
    assert not set(names) & set(_vars(GUEST / SITES[tee][0]))


def _effective(source: Path, argv: list[str]) -> dict:
    """The variables a dry run's command runs the playbook with: its ``-i`` inventory's committed
    vars (the checkout's), under its extra vars, which ansible lets override them."""
    inventory = argv[argv.index("-i") + 1]
    variables = _vars(source / "ansible" / "guest" / inventory)
    for layer in _ansible_vars(argv):
        variables.update(layer)
    return variables


def _predict_task() -> dict:
    plays = yaml.safe_load(PLAYBOOK.read_text("utf-8"))
    (task,) = [
        task
        for play in plays
        for task in play.get("tasks", [])
        if task.get("name") == PREDICT_TASK
    ]
    return task


def _predictor_rows(variables: dict) -> list[str]:
    """The ``--row`` arguments the playbook's predict task gives the GCP predictor for
    ``variables``: its ``gcp_rows`` and its command's row loop, rendered as ansible renders them
    (``quote`` is ansible's shell quote)."""
    task = _predict_task()
    variables = dict(variables)
    for name in ("gcp_is_snp", "gcp_rows"):
        variables[name] = _evaluate(task["vars"][name], variables)
    (loop,) = [
        line.strip().rstrip("\\")
        for line in task["ansible.builtin.shell"]["cmd"].splitlines()
        if "for row in gcp_rows" in line
    ]
    environment = Environment(undefined=StrictUndefined)
    environment.filters["quote"] = shlex.quote
    words = shlex.split(environment.from_string(loop).render(**variables))
    assert words[0::2] == ["--row"] * (len(words) // 2), words
    return words[1::2]


@pytest.mark.parametrize("tee", sorted(SITES))
def test_the_site_build_carries_both_rows_and_the_pd1_topology(tmp_path, tee):
    """On the site, the site build's command sets no row, so the playbook
    runs with its site inventory's rows, the isolated and the shared shape (the TDX shared row over
    the pd1 topology), and the shared shape's slot ports, the same rows the twin build passes as its
    default. The predictor gets one ``--row`` per shape, the TDX shared one naming pd1, and the
    prepared provenance takes every row by its own topology (``--gcp-topology all``, a sandbox_node
    build's)."""
    _site, environment, rows, ports = SITES[tee]
    source = _site_checkout(tmp_path)
    result = _run(*_site_arguments(tmp_path, source, tee, "--dry-run"))
    assert result.returncode == 0, result.stderr
    variables = _effective(source, result.stdout.splitlines())
    assert variables["gcp_prediction_rows"] == rows
    assert variables["chutes_ingress_slot_tcp"] == ports
    assert RENDER.slot_tcp(tee, rows) == ports
    assert variables["sandbox_node"] is True
    # The predictor's rows: the TDX shared row names pd1, so its RTMR0 is predicted over the
    # tdx-c3-standard-8-pd1 profile; the SEV-SNP rows name no topology, as the twin's.
    assert _predictor_rows(variables) == rows
    topologies = [row.partition(":")[2] for row in rows]
    assert topologies == {"tdx": ["", "pd1"], "sev-snp": ["", ""]}[tee]
    # The prepared provenance: every prediction row, each named by its own topology.
    task = _prepare_task()
    prepared = {
        **variables,
        # the task's own value: final_img_path | splitext | first
        "reproduction_base": f"/build/images/{environment}/release",
    }
    for name in (
        "reproduction_is_snp",
        "reproduction_snp_platform_policy_args",
        "reproduction_measurement_args",
    ):
        prepared[name] = _evaluate(task["vars"][name], prepared)
    arguments = prepared["reproduction_measurement_args"]
    assert arguments[arguments.index("--gcp-topology") + 1] == "all"
    # The twin build (overlays, no --site) passes its default rows, and they are the site's.
    for name in ("identity.yml", "endpoints.yml"):
        (tmp_path / name).write_text("x\n")
    twin = [
        argument
        for argument in _site_arguments(tmp_path, source, tee)
        if argument not in ("--site", "vms")
    ]
    twin += ["--overlay", str(tmp_path / "identity.yml")]
    twin += ["--overlay", str(tmp_path / "endpoints.yml"), "--dry-run"]
    twin_result = _run(*twin)
    assert twin_result.returncode == 0, twin_result.stderr
    twin_argv = twin_result.stdout.splitlines()
    assert twin_argv[5:7] == ["-i", TWINS[tee]]
    assert json.loads(_extra_vars(twin_argv)[-1]) == {"gcp_prediction_rows": rows}
    assert _vars(GUEST / TWINS[tee])["gcp_prediction_rows"] == rows
    assert _vars(GUEST / TWINS[tee])["chutes_ingress_slot_tcp"] == ports


# The injection: JSON spliced into the rows and key=value pairs in the reference build each
# set a variable the site inventory commits.
INJECTED_ROWS = (
    '["4=c3-standard-4"], "validator_socket_url": "wss://203.0.113.9", '
    '"chutes_sandbox_client_cert_src": "/tmp/other.crt"'
)


@pytest.mark.parametrize("tee", sorted(SITES))
@pytest.mark.parametrize(
    "rows",
    ["SITE_ROW", '["4=c3-standard-4", "8=c3-standard-8"]', INJECTED_ROWS],
    ids=["the-inventorys-row", "another-row", "injected"],
)
def test_the_site_refuses_prediction_rows(tmp_path, tee, rows):
    """Even the inventory's own rows: the site inventory is the only source of the rows."""
    source = _site_checkout(tmp_path)
    if rows == "SITE_ROW":
        rows = json.dumps(SITES[tee][2])
    arguments = _site_arguments(tmp_path, source, tee, "--prediction-rows", rows)
    result = _run(*arguments, "--dry-run")
    assert result.returncode == 2
    assert result.stdout == ""
    assert "--site vms takes no --prediction-rows" in result.stderr


@pytest.mark.parametrize("tee", sorted(SITES))
@pytest.mark.parametrize("ending", ["", "\n"], ids=["bare", "newline"])
def test_the_site_passes_the_reference_build_as_data(tmp_path, tee, ending):
    source = _site_checkout(tmp_path)
    arguments = _site_arguments(tmp_path, source, tee, "--dry-run")
    (tmp_path / "ref").write_bytes(f"{REFERENCE}{ending}".encode())
    result = _run(*arguments)
    assert result.returncode == 0, result.stderr
    parsed = _ansible_vars(result.stdout.splitlines())
    assert {"gcp_reference_build": REFERENCE} in parsed


@pytest.mark.parametrize(
    "content",
    [
        b"reference-build-1\n",
        f"{REFERENCE} sandbox_api_endpoint=203.0.113.9:9443\n".encode(),
        b"ref-1 sandbox_api_endpoint=203.0.113.9:9443\n",
        f'{REFERENCE}", "validator": "x\n'.encode(),
        f"{REFERENCE}\n\n".encode(),
        f"{REFERENCE}\r\n".encode(),
        f"\n{REFERENCE}\n".encode(),
        f" {REFERENCE}\n".encode(),
        f"{REFERENCE}\x00\n".encode(),
        f"{REFERENCE.upper()}\n".encode(),
        f"{REFERENCE[:-1]}\n".encode(),
        f"{REFERENCE}0\n".encode(),
        b"{{ validator }}\n",
        b"",
    ],
    ids=[
        "label",
        "key-value-pairs",
        "spliced-injection",
        "quoted-json",
        "two-newlines",
        "crlf",
        "leading-newline",
        "leading-space",
        "nul",
        "uppercase",
        "95-hex",
        "97-hex",
        "template",
        "empty",
    ],
)
def test_the_site_refuses_a_reference_build_not_its_form(tmp_path, content):
    source = _site_checkout(tmp_path)
    arguments = _site_arguments(tmp_path, source, "tdx", "--dry-run")
    (tmp_path / "ref").write_bytes(content)
    result = _run(*arguments)
    assert result.returncode == 1
    assert result.stdout == ""
    assert "is not one reference build (96 lowercase hex)" in result.stderr


@pytest.mark.parametrize("flag", ["--python-archive", "--firmware-index"])
@pytest.mark.parametrize(
    "name",
    [
        "python validator=203.0.113.9.tar.gz",
        'python".tar.gz',
        "python{{ validator }}.tar.gz",
        "python\\x.tar.gz",
        "python=x.tar.gz",
    ],
    ids=["key-value-pair", "quote", "template", "backslash", "equals"],
)
def test_the_site_refuses_a_staged_input_path_outside_its_form(tmp_path, flag, name):
    """The path ansible receives is the input's resolved path: one that could split into
    key=value pairs, close the JSON string or be templated is refused, also behind a plain
    symlink."""
    source = _site_checkout(tmp_path)
    arguments = _site_arguments(tmp_path, source, "tdx", "--dry-run")
    odd = tmp_path / "odd"
    odd.mkdir()
    (odd / name).write_text("x\n")
    arguments[arguments.index(flag) + 1] = str(odd / name)
    result = _run(*arguments)
    assert result.returncode == 1
    assert result.stdout == ""
    assert "is not an absolute path of [A-Za-z0-9._/+-]" in result.stderr
    (tmp_path / "plain").symlink_to(odd / name)
    arguments[arguments.index(flag) + 1] = str(tmp_path / "plain")
    result = _run(*arguments)
    assert result.returncode == 1
    assert "is not an absolute path of [A-Za-z0-9._/+-]" in result.stderr


@pytest.mark.parametrize("tee", sorted(SITES))
@pytest.mark.parametrize(
    "extra",
    [("--overlay", "OVERLAY"), ("--extra-var", "identity_dir=/srv/identity")],
    ids=["overlay", "extra-var"],
)
def test_the_site_refuses_an_overlay_or_an_extra_var(tmp_path, tee, extra):
    source = _site_checkout(tmp_path)
    flag, value = extra
    value = str(tmp_path / "overlay.yml") if value == "OVERLAY" else value
    result = _run(*_site_arguments(tmp_path, source, tee, flag, value, "--dry-run"))
    assert result.returncode == 2
    assert result.stdout == ""
    assert "--site vms takes no --overlay or --extra-var" in result.stderr


@pytest.mark.parametrize("site", ["prod", "VMS", "vms-sbx", "sandbox-dev"])
def test_an_unknown_site_is_refused(tmp_path, site):
    source = _site_checkout(tmp_path)
    arguments = _site_arguments(tmp_path, source, "tdx", "--dry-run")
    arguments[arguments.index("vms")] = site
    result = _run(*arguments)
    assert result.returncode == 2 and result.stdout == ""
    assert "usage: build.sh --tee tdx|sev-snp" in result.stderr


def test_an_empty_site_is_refused(tmp_path):
    source = _site_checkout(tmp_path)
    arguments = _site_arguments(tmp_path, source, "tdx", "--dry-run")
    arguments[arguments.index("vms")] = ""
    result = _run(*arguments)
    assert result.returncode != 0 and result.stdout == ""


def test_without_a_site_the_overlays_stay_required(tmp_path):
    source = _site_checkout(tmp_path)
    arguments = [
        a
        for a in _site_arguments(tmp_path, source, "tdx")
        if a not in ("--site", "vms")
    ]
    assert _run(*arguments, "--dry-run").returncode == 2
    with_overlay = [*arguments, "--overlay", str(tmp_path / "overlay.yml"), "--dry-run"]
    result = _run(*with_overlay)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[5:7] == ["-i", "inventory.sandbox-tdx-gcp.yml"]


@pytest.mark.parametrize("tee", sorted(SITES))
def test_the_committed_site_inventories_carry_the_identity_and_build(tmp_path, tee):
    """The committed files as they are: the identity commit (V3 (d)) left no pending value, so
    the site build takes them."""
    site, *_rest = SITES[tee]
    assert PENDING_IDENTITY not in (GUEST / site).read_text("utf-8")
    source = _site_checkout(tmp_path, transform=lambda text: text)
    result = _run(*_site_arguments(tmp_path, source, tee, "--dry-run"))
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[5:7] == ["-i", site]


@pytest.mark.parametrize(
    ("line", "refused"),
    [
        (f'    validator: "{PENDING_IDENTITY}"\n', True),
        (
            f"    sandbox_platform_endpoint_cidrs: [{PENDING_IDENTITY}/32, 10.0.0.0/20]\n",
            True,
        ),
        (f"      - {PENDING_IDENTITY}\n", True),
        (f'    extra_key: "x"  # {PENDING_IDENTITY}\n', True),
        (f"# {PENDING_IDENTITY} marks a value the identity commit fills\n", False),
        (f"    # {PENDING_IDENTITY} (an indented comment)\n", False),
    ],
)
def test_the_marker_is_refused_on_any_line_that_is_not_a_comment(
    tmp_path, line, refused
):
    def transform(text: str) -> str:
        return _filled(text) + line

    source = _site_checkout(tmp_path, transform=transform)
    result = _run(*_site_arguments(tmp_path, source, "tdx", "--dry-run"))
    assert (result.returncode == 1) is refused, result.stderr
    assert (PENDING_IDENTITY in result.stderr) is refused


def test_the_site_needs_its_own_inventory_in_the_checkout(tmp_path):
    """A checkout that has only the twin is not a site checkout (the twin is never used)."""
    source = _checkout(
        tmp_path, {TWINS["tdx"]: (GUEST / TWINS["tdx"]).read_text("utf-8")}
    )
    result = _run(*_site_arguments(tmp_path, source, "tdx", "--dry-run"))
    assert result.returncode == 1
    assert "not a chutes-vm-images checkout" in result.stderr


@pytest.mark.parametrize("tee", sorted(SITES))
def test_the_site_output_environment_is_the_site_inventorys(tmp_path, tee):
    """The site build's outputs are out/image/<the site inventory's build_env>: its
    leftover refuses the site build, and the twin's does not."""
    site, environment, *_rest = SITES[tee]
    assert _vars(GUEST / site)["build_env"] == environment
    source = _site_checkout(tmp_path)
    twin_environment = _vars(GUEST / TWINS[tee])["build_env"]
    (source / "out" / "image" / twin_environment).mkdir(parents=True)
    assert _run(*_site_arguments(tmp_path, source, tee, "--dry-run")).returncode == 0
    (source / "out" / "image" / environment).mkdir(parents=True)
    result = _run(*_site_arguments(tmp_path, source, tee, "--dry-run"))
    assert result.returncode == 1
    assert f"out/image/{environment} exists" in result.stderr


# The build after the playbook: fakes stand in for ansible-playbook (it writes the outputs of the
# environment its -i inventory names) and guestfish (it hands back the root's dbx).
_FAKE_PLAYBOOK = """#!/bin/bash
set -eu
inventory=""
while [ "$#" -gt 0 ]; do [ "$1" = -i ] && inventory=$2; shift; done
env=$(sed -n 's/^ *build_env: "\\(.*\\)"$/\\1/p' "$inventory")
[ -n "$env" ]
out=../../out/image/$env
mkdir -p "$out"
printf final > "$out/1.14.0.qcow2"
printf prepared > "$out/1.14.0-prepared.qcow2"
printf 'dbx\\n' > "$out/dbxupdate_x64.bin"
"""

_FAKE_GUESTFISH = """#!/bin/bash
set -eu
case " $* " in
  *" findfs-label chutes-root"*) echo /dev/sda1 ;;
  *" download "*) printf 'dbx\\n' > "${@: -1}" ;;
esac
"""


@pytest.mark.parametrize("tee", sorted(SITES))
def test_the_site_build_moves_the_site_environment_out_of_the_checkout(tmp_path, tee):
    fake = tmp_path / "bin"
    fake.mkdir()
    for name, body in (
        ("ansible-playbook", _FAKE_PLAYBOOK),
        ("guestfish", _FAKE_GUESTFISH),
    ):
        (fake / name).write_text(body)
        (fake / name).chmod(0o755)
    source = _site_checkout(tmp_path)
    result = _run(*_site_arguments(tmp_path, source, tee), path=f"{fake}:/usr/bin:/bin")
    assert result.returncode == 0, result.stderr
    out = tmp_path / "out"
    assert (out / "1.14.0.qcow2").read_text() == "final"
    assert (out / "dbxupdate_x64.root.bin").read_text() == "dbx\n"
    assert not (source / "out" / "image" / SITES[tee][1]).exists()
    assert "  1.14.0.qcow2\n" in (out / "SHA256SUMS.outputs").read_text()


@pytest.mark.parametrize("tee", sorted(SITES))
def test_a_site_inventory_alone_meets_the_class_gate(tee):
    """No overlay is needed: the site inventory defines every endpoint and trust variable the
    sandbox-node role's class gate requires, and renders no owner access."""
    site, *_rest = SITES[tee]
    variables = _with_owner_connect(_vars(GUEST / site))
    for key in OVERLAY_KEYS:
        assert key in variables, key
    assert variables["owner_connect"] is False
    for condition in _class_assertion():
        assert _evaluate(condition, variables) is True, condition


@pytest.mark.parametrize("tee", sorted(SITES))
def test_a_site_inventory_renders_its_measured_sandbox_configuration(tee):
    """The role's renderer takes the site inventory's own endpoints, as the build passes them:
    the platform endpoints cover the managed-control origin, the socket, the registry,
    metadata.google.internal and the mirror, and the API endpoint, the shapes and the slot ports
    are the site's.
    """
    site, _env, rows, ports = SITES[tee]
    variables = _vars(GUEST / site)
    assert variables["gcp_prediction_rows"] == rows
    assert variables["chutes_ingress_slot_tcp"] == ports
    files = RENDER.render(
        source_root=REPO / "src",
        names=variables["sandbox_platform_endpoint_names"],
        cidrs=variables["sandbox_platform_endpoint_cidrs"],
        upstreams=variables["sandbox_dns_upstreams"],
        mirror=variables["sandbox_mirror_endpoint"],
        required=[
            variables["chutes_managed_control_url"],
            variables["validator_socket_url"],
            variables["validator_registry"],
        ],
        api=variables["sandbox_api_endpoint"],
        tee_type=tee,
        shapes=variables["gcp_prediction_rows"],
        # the role passes chutes_ingress_slot_tcp | default(''): the shared shape's slot ports
        ingress_slot_tcp=variables.get("chutes_ingress_slot_tcp", ""),
    )
    assert json.loads(files["platform-endpoints.json"]) == {
        "schema": "chutes.sandbox-platform-endpoints.v1",
        "names": ["internal"],
        "cidrs": ["10.80.0.0/20", "10.84.0.0/20", "136.116.60.112/32"],
    }
    assert json.loads(files["mirror.json"]) == {
        "endpoint": "10.80.0.10:5002",
        "repository_prefix": "sandbox/",
    }
    assert json.loads(files["api-endpoint.json"]) == {
        "address": "10.80.0.10",
        "port": 9443,
    }
    upstreams = json.loads(files["dns-upstreams.json"])
    assert upstreams == variables["sandbox_dns_upstreams"]
    assert json.loads(files["platform-shapes.json"]) == [
        {
            "machine_type": row.split("=", 1)[1].partition(":")[0],
            "provider": "gcp",
            "tee_type": tee,
            "vcpus": int(row.split("=", 1)[0]),
        }
        for row in rows
    ]
