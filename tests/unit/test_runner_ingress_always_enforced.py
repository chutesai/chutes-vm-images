"""The runner has no unenforced (marker-less) deploy path, and the placement relay
(``chutes_agent.egress``) serves only the live launch-config routes.

No branch publishes job ports on loopback, a deploy whose base table is not live is refused before
any pull, and the relay forwards neither the bare ``/instances/launch_config/{id}`` path nor its
``/attest`` sub-path (the Chutes validator answers both with 410).
"""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest
import test_chute_runner_signed_body as signed_body_harness
from chutes_agent import ingress_policy
from chutes_agent.runner import ChuteRunner
from test_chute_runner_signed_body import Harness, _body, _token
from test_placement_relay import _relay

harness_env = signed_body_harness.harness_env
AGENT = Path(__file__).resolve().parents[2] / "src" / "chutes-agent" / "chutes_agent"


def _flat(text: str | None) -> str:
    return " ".join((text or "").split())


def test_the_runner_has_no_unenforced_deploy_path():
    for method in (ChuteRunner._deploy_fenced, ChuteRunner._run_workload_container):
        assert "policy_enforced" not in inspect.signature(method).parameters, method
    assert not hasattr(ingress_policy, "LOOPBACK_HOST_IP")
    deploy = inspect.getsource(ChuteRunner._deploy_one)
    assert "ingress_policy.enforced(" not in deploy
    assert deploy.index("ingress_policy.verify_base_policy()") < deploy.index(
        "self._deploy_fenced("
    )
    run = inspect.getsource(ChuteRunner._run_workload_container)
    assert (
        "ingress_policy.publish_args(job_ports, self.config.ingress_overlay_ip)" in run
    )


def test_no_text_describes_a_marker_less_gpu_guest():
    sources = (
        "ingress_policy.py",
        "runner.py",
        "config.py",
        "custody_recipient.py",
        "service.py",
    )
    for name in sources:
        source = (AGENT / name).read_text(encoding="utf-8")
        text = _flat(source)
        for stale in (
            "published on loopback only",
            "publish on loopback only",
            "on loopback only otherwise",
            "loopback-only publication",
            "independently of the guest's ingress implementation",
            "which carries no owner-connect stack",
            "Per-workload GPU guests use a different ingress implementation",
        ):
            assert stale not in text, (name, stale)
        # No text describes a loopback publication path. The one mention is publish_args'
        # wildcard refusal, whose message also covers the loopback entry
        # (publish_args_unenforced) of tests/fixtures/cpu_job_ingress_contract_v1.json.
        mentions = [
            line.strip() for line in source.splitlines() if "loopback" in line.lower()
        ]
        expected = (
            ['"job ports must be published on the overlay or loopback address"']
            if name == "ingress_policy.py"
            else []
        )
        assert mentions == expected, (name, mentions)


@pytest.mark.asyncio
async def test_a_deploy_without_a_live_base_table_is_refused_before_any_pull(
    harness_env, tmp_path, attested_identity, launch_signer
):
    """The harness image carries no marker file; the base-table check decides, and it fails
    closed before the pull.
    """
    harness = Harness(tmp_path, attested_identity, launch_signer)
    assert not ingress_policy.enforced(harness.config)

    async def not_installed(*_args, **_kwargs):
        harness.ingress.calls.append(("verify_base_policy",))
        raise RuntimeError(
            "in-guest ingress policy is not installed (table inet chutes_ingress)"
        )

    harness.ingress.verify_base_policy = not_installed
    job_ports = [{"port": 8888, "proto": "http"}]
    token = _token(launch_signer, job_ports=job_ports)
    with pytest.raises(RuntimeError, match="in-guest ingress policy is not installed"):
        await harness.deploy(_body(launch_signer, token=token, job_ports=job_ports))
    assert harness.pulls() == []
    assert not [call for call in harness.calls if call[2:3] == ["create"]]
    assert harness.ingress.calls == [("verify_base_policy",)]


def test_the_relay_forwards_only_the_live_launch_config_routes():
    relay = _relay()
    base = "/instances/launch_config/config-a"
    for method, suffix in (
        ("GET", "/nonce"),
        ("POST", "/tee"),
        ("PUT", "/tee"),
        ("POST", "/logs"),
        ("GET", "/activate"),
    ):
        assert relay._api_allowed(method, base + suffix), (method, suffix)
    for method, path in (
        ("POST", base),
        ("PUT", base),
        ("POST", base + "/attest"),
        ("POST", base + "/graval"),
        ("PUT", base + "/graval"),
        ("GET", base + "/"),
        ("POST", "/instances/launch_config/config-b/tee"),
    ):
        assert not relay._api_allowed(method, path), (method, path)
