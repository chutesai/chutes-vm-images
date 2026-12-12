"""The agent drop-in. The unit plus the drop-in give the effective environment (the last assignment
wins); with exactly that environment the sandbox handler, the session module and the agent service
import and the flag is set; without the drop-in they do not."""

from __future__ import annotations

from pathlib import Path

from .test_units import DEFAULTS, _check, _tree, environment, parse_unit

REPO = Path(__file__).resolve().parents[3]
AGENT_UNIT = REPO / "ansible/guest/roles/chutes-agent/files/chutes-agent.service"
DROP_IN = REPO / "ansible/guest/roles/sandbox-node/files/50-sandbox.conf"
# The guest venv provides chutes-guest-services and chutes-guest-common as installed packages; this clone's sources
# stand in for them after the unit's own path (the test venv's editable installs point at another
# checkout).
VENV_STAND_IN = [
    str(REPO / "src/chutes-guest-services"),
    str(REPO / "src/chutes-guest-common"),
]
FLAG_CODE = (
    "from chutes_agent.config import AgentConfig; print(AgentConfig().sandbox_node)"
)


def effective(*units) -> dict[str, str]:
    env: dict[str, str] = {}
    for unit in units:
        env.update(environment(parse_unit(unit)))
    return env


def test_the_drop_in_keeps_the_agent_path_first_and_sets_the_flag():
    env = effective(AGENT_UNIT, DROP_IN)
    assert env["PYTHONPATH"] == "/opt/chutes-agent:/opt/chutes-sandbox"
    assert env["CHUTES_SANDBOX_NODE"] == "1"
    assert effective(AGENT_UNIT)["PYTHONPATH"] == "/opt/chutes-agent"
    assert "CHUTES_SANDBOX_NODE" not in effective(AGENT_UNIT)


def test_with_the_drop_in_the_sandbox_handler_imports_and_the_flag_is_true(tmp_path):
    opt = _tree(tmp_path)
    env = {
        key: value
        for key, value in effective(AGENT_UNIT, DROP_IN).items()
        if key in ("PYTHONPATH", "CHUTES_SANDBOX_NODE")
    }
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    result = _check(opt, env, DEFAULTS["sandbox_import_check_agent"], VENV_STAND_IN)
    assert result.returncode == 0, result.stderr[-2000:]
    flag = _check(opt, env, FLAG_CODE, VENV_STAND_IN)
    assert flag.stdout.strip() == "True"


def test_without_the_drop_in_the_import_fails_and_the_flag_is_false(tmp_path):
    opt = _tree(tmp_path)
    env = {
        key: value
        for key, value in effective(AGENT_UNIT).items()
        if key in ("PYTHONPATH", "CHUTES_SANDBOX_NODE")
    }
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    result = _check(opt, env, DEFAULTS["sandbox_import_check_agent"], VENV_STAND_IN)
    assert result.returncode != 0 and "chutes_sandbox" in result.stderr
    flag = _check(opt, env, FLAG_CODE, VENV_STAND_IN)
    assert flag.returncode == 0 and flag.stdout.strip() == "False"
