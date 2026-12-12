"""No build option turns the measured runtime statement off.

Every agent-bearing image built from this source produces statements (the Chutes validator requests
them over the agent's command channel), and the agent serves them on no other socket.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROLE = ROOT / "ansible" / "guest" / "roles" / "chutes-agent"


def test_no_statement_switch_and_no_direct_statement_socket():
    sites = {
        "agent.env": ROLE / "files" / "agent.env",
        "defaults": ROLE / "defaults" / "main.yml",
        "tasks": ROLE / "tasks" / "main.yml",
        "config": ROOT / "src" / "chutes-agent" / "chutes_agent" / "config.py",
    }
    for name, path in sites.items():
        text = path.read_text(encoding="utf-8")
        assert "CHUTES_RUNTIME_STATEMENT_ENABLED" not in text, name
        assert "chutes_runtime_statement_enabled" not in text, name
        assert "runtime_statement_enabled" not in text, name
        assert "CHUTES_RUNTIME_STATEMENT_DIRECT_PORT" not in text, name
        assert "runtime_statement_direct_port" not in text, name
