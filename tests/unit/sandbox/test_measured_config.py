"""The measured sandbox configuration rendered on the build host, and what the agent reads back from
it."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
import yaml
from chutes_sandbox.measured import load_measured
from chutes_sandbox_common import sandbox_session as ss

REPO = Path(__file__).resolve().parents[3]
ROLE = REPO / "ansible/guest/roles/sandbox-node"
FIXTURES = REPO / "tests/fixtures"
START = json.loads((FIXTURES / "sandbox_start_v1.json").read_text())
EGRESS_VECTORS = json.loads((FIXTURES / "sandbox_egress_plan_v1.json").read_text())
START_V2 = json.loads((FIXTURES / "sandbox_start_v2_runner.json").read_text())
API = "{address}:{port}".format(**START_V2["api_endpoint_file"]["document"])
NAMES = ["sandbox-api", "internal", "93-184-216-34.sslip.example"]
CIDRS = ["93.184.216.34/32", "10.16.0.0/20"]
UPSTREAMS = [
    {"address": "1.1.1.1", "port": 853, "server_name": "cloudflare-dns.com"},
    {"address": "8.8.8.8", "port": 853, "server_name": "dns.google"},
]
# The validator overlay's origins: IP literals on the stack's VPC address, so no project-scoped
# name is measured.
REQUIRED = [
    "https://10.16.0.10",
    "wss://10.16.0.10",
    "10.16.0.10:5000",
]


def _renderer():
    spec = importlib.util.spec_from_file_location(
        "_p2_measured_config", ROLE / "files/sandbox_measured_config.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RENDER = _renderer()
# The NIC's slot port range for an image with a shared shape (8100 + i, i < slots_max).
SLOT_PORTS = {"c3-standard-8": "8100-8116", "n2d-standard-32": "8100-8180"}


def _slot_ports(rows) -> str:
    """The slot port range the image's rows need (``""``: no shared shape)."""
    if not isinstance(rows, list):
        return ""
    machines = [
        row.partition("=")[2].partition(":")[0] for row in rows if isinstance(row, str)
    ]
    return max((SLOT_PORTS[m] for m in machines if m in SLOT_PORTS), default="")


def _render(**overrides):
    arguments = dict(
        source_root=REPO / "src",
        names=NAMES,
        cidrs=CIDRS,
        upstreams=UPSTREAMS,
        mirror="10.16.0.10:5002",
        required=REQUIRED,
        api=API,
        tee_type="tdx",
        shapes=["4=c3-standard-4"],
    )
    arguments.update(overrides)
    arguments.setdefault("ingress_slot_tcp", _slot_ports(arguments["shapes"]))
    return RENDER.render(**arguments)


def test_the_canonical_render_matches_the_published_platform_endpoints():
    files = _render()
    document = json.loads(files["platform-endpoints.json"])
    assert (
        document == EGRESS_VECTORS["platform_endpoints"] == START["platform_endpoints"]
    )
    assert files["platform-endpoints.json"] == ss.canonical(document)
    assert files["dns-upstreams.json"] == ss.canonical(UPSTREAMS)
    assert json.loads(files["mirror.json"]) == {
        "endpoint": "10.16.0.10:5002",
        "repository_prefix": "sandbox/",
    }
    # The fixtures carry the neutral mirror; the platform document is the first revision.
    assert START["mirror"] == {
        "endpoint": "198.51.100.10:5002",
        "repository_prefix": "sandbox/",
    }


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (
            {
                "names": ["internal", "93-184-216-34.sslip.example"],
                "required": ["https://sandbox-api"],
            },
            "sandbox-api",
        ),
        (
            {"names": ["sandbox-api", "93-184-216-34.sslip.example"]},
            "metadata.google.internal",
        ),
        ({"cidrs": ["93.184.216.34/32"]}, "10.16.0.10"),
        ({"mirror": "10.90.0.10:5002"}, "10.90.0.10"),
        ({"cidrs": ["93.184.216.34/32", "10.16.0.1/20"]}, "strict"),
        ({"mirror": "10.16.0.10"}, "host:port"),
        (
            {
                "upstreams": [
                    {"address": "10.16.0.5", "port": 853, "server_name": "dns.internal"}
                ]
            },
            "public",
        ),
        (
            {
                "upstreams": [
                    {"address": "1.1.1.1", "port": 53, "server_name": "one.one"}
                ]
            },
            "853",
        ),
    ],
)
def test_a_build_without_coverage_or_with_a_bad_input_is_refused(overrides, message):
    with pytest.raises(RENDER.ConfigError) as caught:
        _render(**overrides)
    assert message in str(caught.value)


def test_the_egress_manifest_lists_the_installed_sources_only(tmp_path):
    files = _render()
    entries = json.loads(files["egress-manifest.json"])
    assert files["egress-manifest.json"] == ss.canonical(entries)
    assert entries == sorted(entries, key=lambda entry: entry["path"])
    paths = [entry["path"] for entry in entries]
    assert "chutes_sandbox_egress/dns.py" in paths
    assert "chutes_sandbox_common/sandbox_egress_plan.py" in paths
    assert all(
        p.startswith(("chutes_sandbox_egress/", "chutes_sandbox_common/"))
        for p in paths
    )
    assert not any("__pycache__" in p or p.endswith(".pyc") for p in paths)
    for entry in entries:
        source = {
            "chutes_sandbox_egress": REPO
            / "src/chutes-sandbox-egress/chutes_sandbox_egress",
            "chutes_sandbox_common": REPO
            / "src/chutes-sandbox-common/chutes_sandbox_common",
        }[entry["path"].split("/", 1)[0]]
        data = (source / entry["path"].split("/", 1)[1]).read_bytes()
        assert entry["sha256"] == hashlib.sha256(data).hexdigest()


def test_the_manifest_ignores_bytecode_in_the_source_tree(tmp_path):
    root = tmp_path / "src"
    for source, _ in RENDER.MANIFEST_PACKAGES:
        package = root / source
        (package / "__pycache__").mkdir(parents=True)
        (package / "__init__.py").write_text("x = 1\n")
        (package / "__pycache__" / "__init__.cpython-313.pyc").write_bytes(b"\x00")
        (package / "stray.pyc").write_bytes(b"\x00")
    paths = [entry["path"] for entry in json.loads(RENDER.manifest(root))]
    assert paths == [
        "chutes_sandbox_common/__init__.py",
        "chutes_sandbox_egress/__init__.py",
    ]


def test_the_rendered_files_load_as_the_agent_reads_them(tmp_path):
    etc = tmp_path / "etc"
    etc.mkdir()
    for name, data in _render().items():
        (etc / name).write_bytes(data)
    (etc / "ca-bundle.pem").write_text("bundle\n")
    (etc / "sandbox-api-client.crt").write_text(START["client_certificate_pem"])
    certs = tmp_path / "certs.d" / "10.16.0.10:5002"
    certs.mkdir(parents=True)
    ca = b"validator CA\n"
    (certs / "ca.crt").write_bytes(ca)
    measured = load_measured(etc, tmp_path / "certs.d")
    assert measured.mirror_ca_sha256 == hashlib.sha256(ca).hexdigest()
    assert (
        measured.egress_service_sha256
        == hashlib.sha256((etc / "egress-manifest.json").read_bytes()).hexdigest()
    )
    assert measured.platform == START["platform_endpoints"]
    assert (
        measured.client_spki_sha256
        == START["payloads"]["valid"][0]["payload"]["client_spki_sha256"]
    )


def test_the_role_installs_the_certs_d_entry_from_the_baked_validator_ca():
    tasks = yaml.safe_load((ROLE / "tasks/main.yml").read_text("utf-8"))
    (entry,) = [
        task
        for task in tasks
        if task["name"]
        == "Trust the validator CA for the mirror endpoint only (podman certs.d)"
    ]
    copy = entry["ansible.builtin.copy"]
    assert copy["src"] == "{{ chutes_validator_ca_src }}"
    assert (
        copy["dest"] == "/etc/containers/certs.d/{{ sandbox_mirror_endpoint }}/ca.crt"
    )
    agent_tasks = (REPO / "ansible/guest/roles/chutes-agent/tasks/main.yml").read_text(
        "utf-8"
    )
    assert (
        'src: "{{ chutes_validator_ca_src }}"' in agent_tasks
    )  # the same file the agent bakes


def test_the_constant_container_files():
    assert (ROLE / "files/resolv.conf").read_text() == "nameserver 127.0.0.53\n"
    # Docker's ::1 line beside the IPv4 one
    assert (ROLE / "files/hosts").read_text() == (
        "127.0.0.1 localhost sandbox\n::1 localhost ip6-localhost ip6-loopback\n"
    )


def test_the_api_endpoint_file_is_the_canonical_measured_endpoint():
    """``api-endpoint.json`` is canonical ``{address, port}`` (the vectors' value)."""
    files = _render()
    assert files["api-endpoint.json"] == ss.canonical(
        START_V2["api_endpoint_file"]["document"]
    )
    assert (
        START_V2["api_endpoint_file"]["path"] == "/etc/chutes-sandbox/api-endpoint.json"
    )
    assert files["api-endpoint.json"] == b'{"address":"198.51.100.10","port":9443}'


@pytest.mark.parametrize(
    "api",
    [
        "sandbox-api:9443",
        "198.51.100.10",
        "198.51.100.10:0",
        "198.51.100.10:65536",
        "198.51.100.10:09443",
        "198.51.100.010:9443",
        "[2001:db8::1]:9443",
        "198.51.100.10:-1",
    ],
)
def test_a_bad_api_endpoint_is_refused(api):
    with pytest.raises(RENDER.ConfigError) as caught:
        _render(api=api)
    assert "API endpoint" in str(caught.value)


def test_the_api_endpoint_is_a_required_argument(tmp_path, capsys):
    with pytest.raises(SystemExit):
        RENDER.main(
            [
                "--out",
                str(tmp_path),
                "--source-root",
                str(REPO / "src"),
                "--names",
                json.dumps(NAMES),
                "--cidrs",
                json.dumps(CIDRS),
                "--upstreams",
                json.dumps(UPSTREAMS),
                "--mirror",
                "10.16.0.10:5002",
                "--required",
                json.dumps(REQUIRED),
            ]
        )
    assert "--api-endpoint" in capsys.readouterr().err


def test_the_agent_reads_the_api_endpoint_back(tmp_path):
    etc = tmp_path / "etc"
    etc.mkdir()
    for name, data in _render().items():
        (etc / name).write_bytes(data)
    (etc / "ca-bundle.pem").write_text("bundle\n")
    (etc / "sandbox-api-client.crt").write_text(START["client_certificate_pem"])
    (tmp_path / "certs.d" / "10.16.0.10:5002").mkdir(parents=True)
    (tmp_path / "certs.d" / "10.16.0.10:5002" / "ca.crt").write_bytes(b"ca\n")
    assert load_measured(etc, tmp_path / "certs.d").api_endpoint == {
        "address": "198.51.100.10",
        "port": 9443,
    }


@pytest.mark.parametrize(
    "content",
    [
        b'{"address":"198.51.100.10"}',
        b'{"address":"sandbox-api","port":9443}',
        b'{"address":"198.51.100.10","port":"9443"}',
        b'{"port":9443,"address":"198.51.100.10"}',
        b'{"address":"198.51.100.10","port":9443,"tls":true}',
    ],
)
def test_a_bad_measured_api_endpoint_fails_the_load(tmp_path, content):
    from chutes_sandbox.errors import SessionFailed

    etc = tmp_path / "etc"
    etc.mkdir()
    for name, data in _render().items():
        (etc / name).write_bytes(data)
    (etc / "api-endpoint.json").write_bytes(content)
    (etc / "ca-bundle.pem").write_text("bundle\n")
    (etc / "sandbox-api-client.crt").write_text(START["client_certificate_pem"])
    (tmp_path / "certs.d" / "10.16.0.10:5002").mkdir(parents=True)
    (tmp_path / "certs.d" / "10.16.0.10:5002" / "ca.crt").write_bytes(b"ca\n")
    with pytest.raises(SessionFailed):
        load_measured(etc, tmp_path / "certs.d")


def test_the_role_renders_installs_and_requires_the_api_endpoint():
    tasks = yaml.safe_load((ROLE / "tasks/main.yml").read_text("utf-8"))
    by_name = {task["name"]: task for task in tasks}
    gate = next(t for t in tasks if t["name"].startswith("Require the sandbox class"))
    assert "sandbox_api_endpoint is defined" in gate["ansible.builtin.assert"]["that"]
    render = next(t for t in tasks if t["name"].startswith("Render and check"))
    argv = render["ansible.builtin.command"]["argv"]
    assert argv[argv.index("--api-endpoint") + 1] == "{{ sandbox_api_endpoint }}"
    install = by_name["Install the measured configuration rendered on the build host"]
    assert "api-endpoint.json" in install["loop"]


# The mirror's address comes from the measured mirror.json, never from code ---------


def _loaded(tmp_path, mirror="10.16.0.10:5002"):
    etc = tmp_path / "etc"
    etc.mkdir()
    for name, data in _render(mirror=mirror).items():
        (etc / name).write_bytes(data)
    (etc / "ca-bundle.pem").write_text("bundle\n")
    (etc / "sandbox-api-client.crt").write_text(START["client_certificate_pem"])
    (tmp_path / "certs.d" / mirror).mkdir(parents=True)
    (tmp_path / "certs.d" / mirror / "ca.crt").write_bytes(b"ca\n")
    return etc


@pytest.mark.parametrize("mirror", ["10.16.0.10:5002", "10.16.0.77:5443"])
def test_the_mirror_host_is_the_measured_mirror_address(tmp_path, mirror):
    measured = load_measured(_loaded(tmp_path, mirror), tmp_path / "certs.d")
    assert measured.mirror_host == mirror.split(":")[0]


@pytest.mark.parametrize(
    "endpoint", ["mirror.example:5002", "10.16.0.10", "10.16.0.10:", "10.16.0.10:0x1"]
)
def test_a_mirror_endpoint_that_is_not_an_address_and_port_fails_the_load(
    tmp_path, endpoint
):
    from chutes_sandbox.errors import SessionFailed

    etc = _loaded(tmp_path)
    (etc / "mirror.json").write_text(
        json.dumps({"endpoint": endpoint, "repository_prefix": "sandbox/"})
    )
    with pytest.raises(SessionFailed):
        load_measured(etc, tmp_path / "certs.d")


def test_the_render_refuses_a_mirror_name():
    with pytest.raises(RENDER.ConfigError, match="IPV4ADDRESS"):
        _render(
            names=[*NAMES, "mirror.example"],
            mirror="mirror.example:5002",
        )


def test_no_mirror_address_is_left_in_the_agent_code():
    import chutes_sandbox.launch as launch

    assert not hasattr(launch, "MIRROR_HOST")
    for path in (REPO / "src" / "chutes-sandbox" / "chutes_sandbox").rglob("*.py"):
        assert "10.16.0.10" not in path.read_text("utf-8"), path.name


@pytest.mark.asyncio
async def test_the_start_routes_to_the_measured_mirror_address(tmp_path):
    from .fakes import FakeTD, payload
    from .test_start import Clock, _starter

    td = FakeTD(tmp_path)
    ack = await _starter(td, Clock()).start(payload())
    assert ack["status"] == "ok", ack
    lookups = [call for call in td.calls if call[:4] == ["ip", "-j", "route", "get"]]
    assert lookups == [
        ["ip", "-j", "route", "get", START["mirror"]["endpoint"].split(":")[0]]
    ]


# platform-shapes.json, the image's member shapes ----------

C3_4 = {
    "machine_type": "c3-standard-4",
    "provider": "gcp",
    "tee_type": "tdx",
    "vcpus": 4,
}
C3_8 = {
    "machine_type": "c3-standard-8",
    "provider": "gcp",
    "tee_type": "tdx",
    "vcpus": 8,
}
N2D_4 = {
    "machine_type": "n2d-standard-4",
    "provider": "gcp",
    "tee_type": "sev-snp",
    "vcpus": 4,
}
N2D_32 = {**N2D_4, "machine_type": "n2d-standard-32", "vcpus": 32}


def test_no_sandbox_source_names_the_retired_shape_file():
    """platform-shapes.json replaced platform-shape.json: the sandbox packages, the role and the
    docs name only the new file."""
    roots = [
        REPO / "src" / name
        for name in (
            "chutes-sandbox",
            "chutes-sandboxd",
            "chutes-sandbox-common",
            "chutes-sandbox-egress",
            "chutes-sandbox-member",
        )
    ] + [ROLE, REPO / "docs"]
    named = [
        str(path.relative_to(REPO))
        for root in roots
        for path in sorted(root.rglob("*"))
        if path.is_file()
        and path.suffix in (".py", ".md", ".yml", ".j2", ".json", ".service")
        and "platform-shape.json" in path.read_text("utf-8", "replace")
    ]
    assert named == []


@pytest.mark.parametrize(
    ("tee", "rows", "table"),
    [
        ("tdx", ["4=c3-standard-4"], [C3_4]),
        ("sev-snp", ["4=n2d-standard-4"], [N2D_4]),
        # The rows: the shared TDX row names its pd1 topology, the SEV-SNP one may not
        ("tdx", ["4=c3-standard-4", "8=c3-standard-8:pd1"], [C3_4, C3_8]),
        ("tdx", ["8=c3-standard-8:pd1", "4=c3-standard-4"], [C3_4, C3_8]),
        ("sev-snp", ["4=n2d-standard-4", "32=n2d-standard-32"], [N2D_4, N2D_32]),
        ("sev-snp", ["32=n2d-standard-32:pd1", "4=n2d-standard-4"], [N2D_4, N2D_32]),
    ],
)
def test_the_platform_shapes_file_is_the_images_shape_table(tmp_path, tee, rows, table):
    files = _render(tee_type=tee, shapes=rows)
    assert files["platform-shapes.json"] == ss.canonical(table)
    assert "platform-shape.json" not in files
    etc = _loaded(tmp_path)
    (etc / "platform-shapes.json").write_bytes(files["platform-shapes.json"])
    measured = load_measured(etc, tmp_path / "certs.d")
    assert list(measured.shapes) == table
    for row in table:
        assert measured.shape_for(row["vcpus"]) == row


@pytest.mark.parametrize(
    ("tee", "rows"),
    [
        ("tdx", ["4=n2d-standard-4"]),
        ("sev-snp", ["4=c3-standard-4"]),
        ("tdx", ["8=c3-standard-4"]),
        ("tdx", ["4=c3-standard-22"]),
        ("sgx", ["4=c3-standard-4"]),
        ("tdx", ["c3-standard-4"]),
        ("tdx", ["four=c3-standard-4"]),
        ("tdx", ["4=c3-standard-4:pd1"]),
        ("tdx", ["8=c3-standard-8:pd2"]),
        ("tdx", []),
        ("tdx", ["4=c3-standard-4", "4=c3-standard-4"]),
        ("tdx", "4=c3-standard-4"),
    ],
)
def test_a_build_for_no_member_shape_table_is_refused(tee, rows):
    with pytest.raises(RENDER.ConfigError):
        _render(tee_type=tee, shapes=rows)


@pytest.mark.parametrize(
    "rows",
    [
        ["4=c3-standard-4", "8=c3-standard-8"],
        ["8=c3-standard-8", "4=c3-standard-4"],
        ["8=c3-standard-8"],
    ],
)
def test_a_shared_tdx_row_without_its_pd1_topology_is_refused(tmp_path, capsys, rows):
    """``8=c3-standard-8`` would be predicted and signed boot-disk-only (a ``cpu-gcp-tdx-<v>-8vcpu``
    row) while the image's shape table offered the shared shape and opened its slot ports; the
    renderer refuses it before the build, with the slot ports the shared shape would need, at the
    table, the port range and the CLI."""
    message = "names no disk topology: c3-standard-8 is predicted over its pd1 topology"
    with pytest.raises(RENDER.ConfigError, match=message):
        RENDER.platform_shapes("tdx", rows)
    with pytest.raises(RENDER.ConfigError, match=message):
        RENDER.slot_tcp("tdx", rows)
    with pytest.raises(RENDER.ConfigError, match=message):
        _render(tee_type="tdx", shapes=rows, ingress_slot_tcp="8100-8116")
    argv = [
        "--out", str(tmp_path / "out"), "--source-root", str(REPO / "src"),
        "--names", json.dumps(NAMES), "--cidrs", json.dumps(CIDRS),
        "--upstreams", json.dumps(UPSTREAMS), "--mirror", "10.16.0.10:5002",
        "--required", json.dumps(REQUIRED), "--api-endpoint", API,
        "--tee-type", "tdx", "--shapes", json.dumps(rows), "--ingress-slot-tcp", "8100-8116",
    ]  # fmt: skip
    assert RENDER.main(argv) == 2
    assert message in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
    # The same rows with the topology named render the shared shape and its ports.
    named = [row + ":pd1" if row.startswith("8=") else row for row in rows]
    assert RENDER.slot_tcp("tdx", named) == "8100-8116"
    rendered = _render(tee_type="tdx", shapes=named)["platform-shapes.json"]
    assert rendered == ss.canonical([C3_4, C3_8] if len(rows) == 2 else [C3_8])


def test_only_tdx_rows_must_name_their_topology():
    """The SEV-SNP shared row names no topology until its capture shows the data disk moves a pinned
    PCR; its pd1 form stays accepted as well."""
    assert RENDER.TOPOLOGY_NAMED == ("tdx",)
    assert {
        key for key, (_, topology) in RENDER.SHAPES.items() if topology is not None
    } == {("tdx", "c3-standard-8"), ("sev-snp", "n2d-standard-32")}
    for rows in (
        ["4=n2d-standard-4", "32=n2d-standard-32"],
        ["32=n2d-standard-32:pd1"],
    ):
        assert RENDER.slot_tcp("sev-snp", rows) == "8100-8180"
    # The isolated rows have no topology to name, and naming one is refused.
    assert RENDER.platform_shapes("tdx", ["4=c3-standard-4"]) == [C3_4]
    with pytest.raises(RENDER.ConfigError, match="topology is None"):
        RENDER.platform_shapes("tdx", ["4=c3-standard-4:pd1"])


def test_the_renderer_shapes_are_session_v4s():
    assert RENDER.SHAPES == {
        key: (row["vcpus"], row["topology"]) for key, row in ss.SHAPES_V4.items()
    }
    # the slot ports are member v2's (17 and 81), every claim's
    assert RENDER.SLOTS_MAX == {
        key: row["slots_max"] for key, row in ss.SHAPES_MEMBER_V2.items()
    }
    assert RENDER.SLOTS_MAX == {
        ("tdx", "c3-standard-8"): 17,
        ("sev-snp", "n2d-standard-32"): 81,
    }
    assert RENDER.SLOT_PORT_BASE == ss.SLOT_PORT_BASE == ss.slot_port(0)


# The ingress policy accepts exactly the shared slots' ports ----------------


@pytest.mark.parametrize(
    ("tee", "rows", "ports"),
    [
        ("tdx", ["4=c3-standard-4"], ""),
        ("sev-snp", ["4=n2d-standard-4"], ""),
        ("tdx", ["4=c3-standard-4", "8=c3-standard-8:pd1"], "8100-8116"),
        ("tdx", ["8=c3-standard-8:pd1"], "8100-8116"),
        ("sev-snp", ["4=n2d-standard-4", "32=n2d-standard-32"], "8100-8180"),
        ("sev-snp", ["32=n2d-standard-32:pd1"], "8100-8180"),
    ],
)
def test_the_ingress_slot_ports_are_every_slot_index_of_the_shared_shapes(
    tee, rows, ports
):
    """Slot i's sandboxd serves on 8100 + i for i < slots_max (ss.slot_port): the image's NIC
    accepts that range for its largest shared shape, and nothing on an isolated image.
    """
    assert RENDER.slot_tcp(tee, rows) == ports
    if ports:
        machine = next(
            row.partition("=")[2].partition(":")[0]
            for row in rows
            if (tee, row.partition("=")[2].partition(":")[0]) in RENDER.SLOTS_MAX
        )
        slots_max = ss.SHAPES_MEMBER_V2[(tee, machine)]["slots_max"]
        assert ports == f"{ss.slot_port(0)}-{ss.slot_port(slots_max - 1)}"
    files = _render(tee_type=tee, shapes=rows, ingress_slot_tcp=ports)
    assert "platform-shapes.json" in files


@pytest.mark.parametrize(
    ("tee", "rows", "ports"),
    [
        ("tdx", ["4=c3-standard-4", "8=c3-standard-8:pd1"], ""),
        ("tdx", ["4=c3-standard-4", "8=c3-standard-8:pd1"], "8100-8115"),
        ("tdx", ["4=c3-standard-4", "8=c3-standard-8:pd1"], "8100-8180"),
        ("tdx", ["4=c3-standard-4"], "8100-8116"),
        ("sev-snp", ["4=n2d-standard-4", "32=n2d-standard-32"], "8100-8116"),
        ("sev-snp", ["4=n2d-standard-4"], "8100-8180"),
    ],
)
def test_a_build_whose_ingress_slot_ports_do_not_match_its_shapes_is_refused(
    tee, rows, ports
):
    """A shared image whose ingress policy does not accept its slots' ports would drop every
    connection to them; an isolated one that accepts them opens ports nothing serves."""
    with pytest.raises(RENDER.ConfigError, match="chutes_ingress_slot_tcp"):
        _render(tee_type=tee, shapes=rows, ingress_slot_tcp=ports)


def test_the_role_checks_the_ingress_slot_ports_and_each_inventory_matches_its_shapes():
    """The role passes the ingress role's chutes_ingress_slot_tcp to the renderer, and every
    sandbox inventory's value matches its rows: the class inventories carry the
    isolated and the shared row with the shared shape's range (TDX 8100-8116, SEV-SNP 8100-8180),
    and the vms site's carry the same rows and ranges.
    """
    tasks = yaml.safe_load((ROLE / "tasks/main.yml").read_text("utf-8"))
    render = next(t for t in tasks if t["name"].startswith("Render and check"))
    argv = render["ansible.builtin.command"]["argv"]
    assert argv[argv.index("--ingress-slot-tcp") + 1] == (
        "{{ chutes_ingress_slot_tcp | default('') }}"
    )
    ingress = yaml.safe_load(
        (
            REPO / "ansible/guest/roles/chutes-ingress-policy/defaults/main.yml"
        ).read_text("utf-8")
    )
    assert ingress["chutes_ingress_slot_tcp"] == ""
    for path in sorted((REPO / "ansible/guest").glob("inventory.sandbox-*.yml")):
        variables = yaml.safe_load(path.read_text("utf-8"))["all"]["vars"]
        rows = variables["gcp_prediction_rows"]
        tee = variables["tee_type"]
        value = variables.get(
            "chutes_ingress_slot_tcp", ingress["chutes_ingress_slot_tcp"]
        )
        assert value == RENDER.slot_tcp(tee, rows), path.name
        shapes = RENDER.platform_shapes(tee, rows)
        expected = {
            "inventory.sandbox-tdx-gcp.yml": ["c3-standard-4", "c3-standard-8"],
            "inventory.sandbox-snp-gcp.yml": ["n2d-standard-4", "n2d-standard-32"],
            "inventory.sandbox-tdx-gcp-vms.yml": ["c3-standard-4", "c3-standard-8"],
            "inventory.sandbox-snp-gcp-vms.yml": ["n2d-standard-4", "n2d-standard-32"],
            # The OpenShell variant: the isolated shape only (no slot ports).
            "inventory.sandbox-openshell-tdx-gcp-vms.yml": ["c3-standard-4"],
        }[path.name]
        assert [shape["machine_type"] for shape in shapes] == expected, path.name


@pytest.mark.parametrize("missing", ["--tee-type", "--shapes", "--ingress-slot-tcp"])
def test_the_shape_arguments_are_required(tmp_path, capsys, missing):
    argv = [
        "--out", str(tmp_path), "--source-root", str(REPO / "src"),
        "--names", json.dumps(NAMES), "--cidrs", json.dumps(CIDRS),
        "--upstreams", json.dumps(UPSTREAMS), "--mirror", "10.16.0.10:5002",
        "--required", json.dumps(REQUIRED), "--api-endpoint", API,
        "--tee-type", "tdx", "--shapes", json.dumps(["4=c3-standard-4", "8=c3-standard-8:pd1"]),
        "--ingress-slot-tcp", "8100-8116",
    ]  # fmt: skip
    assert RENDER.main(list(argv)) == 0
    assert (tmp_path / "platform-shapes.json").read_bytes() == ss.canonical(
        [C3_4, C3_8]
    )
    index = argv.index(missing)
    with pytest.raises(SystemExit):
        RENDER.main(argv[:index] + argv[index + 2 :])
    assert missing in capsys.readouterr().err


@pytest.mark.parametrize(
    "content",
    [
        b'[{"machine_type":"c3-standard-4","provider":"gcp","tee_type":"tdx"}]',
        b'[{"machine_type":"c3-standard-4","provider":"gcp","tee_type":"tdx","vcpus":"4"}]',
        b'[{"tee_type":"tdx","machine_type":"c3-standard-4","provider":"gcp","vcpus":4}]',
        b'[{"machine_type":"n2d-standard-4","provider":"gcp","tee_type":"tdx","vcpus":4}]',
        b'{"machine_type":"c3-standard-4","provider":"gcp","tee_type":"tdx","vcpus":4}',
        b"[]",
    ],
)
def test_a_bad_measured_platform_shapes_file_fails_the_load(tmp_path, content):
    from chutes_sandbox.errors import SessionFailed

    etc = _loaded(tmp_path)
    (etc / "platform-shapes.json").write_bytes(content)
    with pytest.raises(SessionFailed):
        load_measured(etc, tmp_path / "certs.d")


def test_the_role_renders_installs_and_requires_the_platform_shapes():
    """The role's single-row assertion is the shape table's: one or more prediction rows, each
    ``VCPUS=MACHINE_TYPE[:TOPOLOGY]``, all of them rendered.
    """
    tasks = yaml.safe_load((ROLE / "tasks/main.yml").read_text("utf-8"))
    by_name = {task["name"]: task for task in tasks}
    gate = next(t for t in tasks if t["name"].startswith("Require the sandbox class"))
    that = gate["ansible.builtin.assert"]["that"]
    assert "gcp_prediction_rows | length >= 1" in that
    assert not any("length == 1" in condition for condition in that)
    render = next(t for t in tasks if t["name"].startswith("Render and check"))
    argv = render["ansible.builtin.command"]["argv"]
    assert argv[argv.index("--tee-type") + 1] == "{{ tee_type }}"
    shapes = argv[argv.index("--shapes") + 1]
    assert "--machine-type" not in argv and "--vcpus" not in argv
    install = by_name["Install the measured configuration rendered on the build host"]
    assert "platform-shapes.json" in install["loop"]
    assert "platform-shape.json" not in install["loop"]
    jinja2 = pytest.importorskip("jinja2")
    environment = jinja2.Environment()
    environment.filters["to_json"] = json.dumps  # ansible's to_json, its default form
    conditions = [
        condition
        for condition in that
        if "gcp_prediction_rows" in condition and " is " not in condition
    ]

    def holds(condition: str, variables: dict) -> bool:
        return environment.compile_expression(condition)(**variables) is True

    for path in ("inventory.sandbox-tdx-gcp.yml", "inventory.sandbox-snp-gcp.yml"):
        inventory = yaml.safe_load((REPO / "ansible/guest" / path).read_text("utf-8"))[
            "all"
        ]["vars"]
        rows = {"gcp_prediction_rows": inventory["gcp_prediction_rows"]}
        rendered = json.loads(environment.from_string(shapes).render(rows))
        assert rendered == inventory["gcp_prediction_rows"]
        RENDER.platform_shapes(inventory["tee_type"], rendered)
        assert all(holds(condition, rows) for condition in conditions)
    # The two-row form passes the role's gate; no row does not, and the renderer refuses a
    # row that is no member shape.
    two = {"gcp_prediction_rows": ["4=c3-standard-4", "8=c3-standard-8:pd1"]}
    assert all(holds(condition, two) for condition in conditions)
    assert not all(
        holds(condition, {"gcp_prediction_rows": []}) for condition in conditions
    )
    with pytest.raises(RENDER.ConfigError):
        RENDER.platform_shapes("tdx", ["4=c3-standard-4", "c3-standard-8"])
