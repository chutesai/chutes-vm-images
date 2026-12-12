"""The build-time ``nginx -t`` checks rewrite the listens so nginx can load them.

nginx is not installed here, so the tests apply each validation task's own ``sed`` expressions to a
copy of each installed server block: exactly one ``listen 127.0.0.1:18443 ssl;`` per block must
remain, since a duplicate listen is a configuration-load error that would stop every GPU build.
"""

import re
import shlex
import subprocess
from pathlib import Path

import pytest
import yaml
from jinja2 import Environment, StrictUndefined

_ROLE = Path(__file__).resolve().parents[2] / "ansible/guest/roles/attestation-service"
_STANDALONE_TASK = _ROLE / "tasks/deploy-standalone-attestation-proxy.yml"
_FRONT_TASK = _ROLE / "tasks/deploy-cpu-attestation-front.yml"
_FRONT_TEMPLATE = _ROLE / "templates/chutes-cpu-attestation.conf.j2"
OWNER_CONFS = (
    _ROLE / "files/standalone-proxy/chutes-owner-evidence.conf",
    _ROLE / "files/sev-snp/chutes-owner-evidence.conf",
)


def validation_sed_expressions(task_file: Path) -> list[str]:
    """The ``-e`` expressions of the ``sed`` call in the task file's validation shell task."""

    tasks = yaml.safe_load(task_file.read_text(encoding="utf-8"))
    (validate,) = [task for task in tasks if task["name"].startswith("Validate")]
    script = validate["ansible.builtin.shell"].replace("\\\n", " ")
    (line,) = [line for line in script.splitlines() if line.strip().startswith("sed ")]
    words = shlex.split(line)
    return [words[index + 1] for index, word in enumerate(words) if word == "-e"]


def apply_validation_rewrite(expressions, text: str, workdir: Path) -> str:
    """Run the task's sed program (with ``$d`` = ``workdir``) over ``text``."""

    source = workdir / "server.conf"
    source.write_text(text, encoding="utf-8")
    argv = ["sed"]
    for expression in expressions:
        argv += ["-e", expression.replace("$d", str(workdir))]
    proc = subprocess.run(
        argv + [str(source)], capture_output=True, text=True, timeout=30, check=True
    )
    return proc.stdout


def server_listens(text: str) -> list[list[str]]:
    """The ``listen`` values of each ``server { ... }`` block."""

    blocks = re.split(r"^\s*server\s*\{", text, flags=re.MULTILINE)[1:]
    assert blocks, "no server block"
    return [
        re.findall(r"^\s*listen\s+([^;]+);", block, flags=re.MULTILINE)
        for block in blocks
    ]


def assert_loadable_validation_copy(rewritten: str, workdir: Path) -> None:
    for listens in server_listens(rewritten):
        assert listens == ["127.0.0.1:18443 ssl"], listens
    assert not re.search(r"^\s*listen\s+\S*:8443\b", rewritten, flags=re.MULTILINE)
    assert f"ssl_certificate {workdir}/c.pem;" in rewritten
    assert f"ssl_certificate_key {workdir}/k.pem;" in rewritten
    assert "/etc/attestation-service/certs/" not in rewritten


def test_the_standalone_validation_rewrites_the_owner_listener_it_installs():
    expressions = validation_sed_expressions(_STANDALONE_TASK)
    assert expressions[2:] == [
        "s#listen 0.0.0.0:8443 ssl;#listen 127.0.0.1:18443 ssl;#",
        r"/listen \[::\]:8443 ssl;/d",
    ]
    tasks = yaml.safe_load(_STANDALONE_TASK.read_text(encoding="utf-8"))
    (validate,) = [task for task in tasks if task["name"].startswith("Validate")]
    assert (
        "/etc/nginx/conf.d/chutes-owner-evidence.conf"
        in validate["ansible.builtin.shell"]
    )
    assert "chutes-attestation-proxy.conf" not in validate["ansible.builtin.shell"]


@pytest.mark.parametrize("conf", OWNER_CONFS, ids=["tdx", "sev-snp"])
def test_every_owner_listener_keeps_exactly_one_listen_after_the_rewrite(
    tmp_path, conf
):
    text = conf.read_text(encoding="utf-8")
    # The installed block declares both listens (the case a single-address rewrite breaks).
    assert server_listens(text) == [["0.0.0.0:8443 ssl", "[::]:8443 ssl"]]
    rewritten = apply_validation_rewrite(
        validation_sed_expressions(_STANDALONE_TASK), text, tmp_path
    )
    assert_loadable_validation_copy(rewritten, tmp_path)


@pytest.mark.parametrize("conf", OWNER_CONFS, ids=["tdx", "sev-snp"])
def test_rewriting_both_listens_to_one_address_is_detected(tmp_path, conf):
    """A single-address rewrite maps both listens to the loopback test port: a repeated address in
    one block."""

    r0 = [
        "s#/etc/attestation-service/certs/server.crt#$d/c.pem#",
        "s#/etc/attestation-service/certs/server.key#$d/k.pem#",
        r"s#listen \(0.0.0.0\|\[::\]\):8443 ssl;#listen 127.0.0.1:18443 ssl;#",
    ]
    rewritten = apply_validation_rewrite(r0, conf.read_text(encoding="utf-8"), tmp_path)
    assert server_listens(rewritten) == [["127.0.0.1:18443 ssl", "127.0.0.1:18443 ssl"]]
    with pytest.raises(AssertionError):
        assert_loadable_validation_copy(rewritten, tmp_path)


# --- the managed CPU attestation front ----------------------------------------------------------

FRONT_VARIANTS = {
    "tdx-bare-metal": {"tee_type": "tdx", "provider": "bare-metal"},
    "tdx-gcp": {"tee_type": "tdx", "provider": "gcp"},
    "sev-snp-bare-metal": {"tee_type": "sev-snp", "provider": "bare-metal"},
    "sev-snp-gcp": {"tee_type": "sev-snp", "provider": "gcp"},
    "sev-snp-no-provider": {"tee_type": "sev-snp"},
    "tdx-port-9443": {
        "tee_type": "tdx",
        "provider": "bare-metal",
        "attestation_user_port": 9443,
    },
}


def _render(text: str, variables: dict) -> str:
    return Environment(undefined=StrictUndefined).from_string(text).render(**variables)


def test_the_front_validation_rewrites_the_installed_front_on_its_rendered_port():
    expressions = validation_sed_expressions(_FRONT_TASK)
    assert expressions[2:] == [
        "s#listen 0.0.0.0:{{ attestation_user_port | default(8443) }} ssl;"
        "#listen 127.0.0.1:18443 ssl;#",
        r"/listen \[::\]:{{ attestation_user_port | default(8443) }} ssl;/d",
    ]
    tasks = yaml.safe_load(_FRONT_TASK.read_text(encoding="utf-8"))
    (validate,) = [task for task in tasks if task["name"].startswith("Validate")]
    assert (
        "/etc/nginx/conf.d/chutes-cpu-attestation.conf"
        in validate["ansible.builtin.shell"]
    )
    assert "nginx -t" in validate["ansible.builtin.shell"]


@pytest.mark.parametrize("variant", sorted(FRONT_VARIANTS))
def test_every_rendered_front_keeps_exactly_one_listen_after_the_rewrite(
    tmp_path, variant
):
    variables = FRONT_VARIANTS[variant]
    front = _render(_FRONT_TEMPLATE.read_text(encoding="utf-8"), variables)
    port = variables.get("attestation_user_port", 8443)
    assert server_listens(front) == [[f"0.0.0.0:{port} ssl", f"[::]:{port} ssl"]]
    expressions = [
        _render(expression, variables)
        for expression in validation_sed_expressions(_FRONT_TASK)
    ]
    rewritten = apply_validation_rewrite(expressions, front, tmp_path)
    for listens in server_listens(rewritten):
        assert listens == ["127.0.0.1:18443 ssl"], listens
    assert not re.search(rf"^\s*listen\s+\S*:{port}\b", rewritten, flags=re.MULTILINE)
    assert f"ssl_certificate {tmp_path}/c.pem;" in rewritten
    assert f"ssl_certificate_key {tmp_path}/k.pem;" in rewritten
