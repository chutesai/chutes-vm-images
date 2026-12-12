"""The stage-0 root drops its per-build files: the NVMe host identity and the order of xml-core's
root-catalog entries, the five files two builds of one commit otherwise differ in.

The fixtures are real (``fixtures/xml-core-0.19build1/``): xml-core 0.19build1's catalog header and footer
and an Ubuntu 26.04 root's three catalog files, copied byte for byte, plus a build guest's
``/var/lib/xml-core/catalog`` (543 B, four lines, not in sorted order). ``/var/lib/xml-core/catalog`` is
xml-core's line-format catalog data, not XML.
"""

import hashlib
import importlib.util
import os
import random

import pytest
import yaml

from .conftest import REPO_ROOT

GUEST = REPO_ROOT / "ansible/guest"
ROLE = GUEST / "roles/owner-vm-stage0"
TOOL_PATH = ROLE / "files/owner-vm-stage0-reproducible.py"
_spec = importlib.util.spec_from_file_location("ovm_stage0_reproducible", TOOL_PATH)
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)

FIXTURES = REPO_ROOT / "tests/owner_vm_stage0/fixtures/xml-core-0.19build1"
HEADER = (FIXTURES / "catalog.header").read_bytes()
FOOTER = (FIXTURES / "catalog.footer").read_bytes()
HOST_CATALOG = (FIXTURES / "etc-xml-catalog.ubuntu-26.04").read_bytes()
HOST_CATALOG_OLD = (FIXTURES / "etc-xml-catalog.old.ubuntu-26.04").read_bytes()
HOST_DATA = (FIXTURES / "var-lib-xml-core-catalog.ubuntu-26.04").read_bytes()
BUILD_DATA = (FIXTURES / "var-lib-xml-core-catalog.ext-ovms07-2a").read_bytes()

# What the stage-0 root holds after the step: the build guest's four entries sorted, in both formats.
EXPECTED_DATA_SHA256 = (
    "8f21b38d8d32443ae5171c6cd1496c36016dd6e69293b4fe2282e8f491dda840"
)
EXPECTED_CATALOG_SHA256 = (
    "99af692ca81837eaa5967caec71f5f4ecad82c07e089f6debeee6bd054c0633a"
)


def data_lines(data: bytes) -> list[str]:
    return data.decode().splitlines()


def as_xml(data: bytes) -> bytes:
    """The XML root catalog update-xmlcatalog writes for the same entries: "<KEY><ENTRY>" -> "<KEY ENTRY/>"."""
    entries = [line[:-1].replace("><", " ", 1) + "/>" for line in data_lines(data)]
    return HEADER + "".join(entry + "\n" for entry in entries).encode() + FOOTER


def build_root(path, *, catalog=None, catalog_old=None, data=BUILD_DATA, header=True):
    files = {
        "etc/nvme/hostid": os.urandom(16).hex().encode() + b"\n",
        "etc/nvme/hostnqn": b"nqn.2014-08.org.nvmexpress:uuid:"
        + os.urandom(8).hex().encode(),
        "etc/nvme/discovery.conf": b"# kept\n",
        "etc/xml/catalog": as_xml(BUILD_DATA) if catalog is None else catalog,
        "etc/xml/catalog.old": HOST_CATALOG_OLD if catalog_old is None else catalog_old,
        "var/lib/xml-core/catalog": data,
        "etc/xml/xml-core.xml": b"<!-- a package catalog: not touched -->\n",
    }
    if header:
        files["usr/share/xml-core/catalog.header"] = HEADER
        files["usr/share/xml-core/catalog.footer"] = FOOTER
    for relative, content in files.items():
        (path / relative).parent.mkdir(parents=True, exist_ok=True)
        (path / relative).write_bytes(content)
    os.chmod(path / "etc/xml/catalog", 0o644)
    return path


def shuffled(data: bytes, seed: int) -> bytes:
    lines = data_lines(data)
    random.Random(seed).shuffle(lines)
    return "".join(line + "\n" for line in lines).encode()


def test_the_fixtures_are_xml_cores_real_shapes():
    """xml-core 0.19build1 on Ubuntu 26.04: the catalog data is update-xmlcatalog's "<KEY><ENTRY>" lines (not
    XML), the root catalog is header + "<KEY ENTRY/>" lines + footer; the build guest's data file is 543 B.
    """
    assert HEADER.startswith(b'<?xml version="1.0"?>\n<!DOCTYPE catalog PUBLIC')
    assert HEADER.endswith(
        b'<catalog xmlns="urn:oasis:names:tc:entity:xmlns:xml:catalog">\n'
    )
    assert FOOTER == b"</catalog>\n"
    assert len(BUILD_DATA) == 543 and len(data_lines(BUILD_DATA)) == 4
    for data in (BUILD_DATA, HOST_DATA):
        assert all(tool.DATA_ENTRY.fullmatch(line) for line in data_lines(data))
    assert HOST_CATALOG == as_xml(HOST_DATA)  # the two formats carry the same entries
    for catalog in (HOST_CATALOG, HOST_CATALOG_OLD):
        assert catalog.startswith(HEADER) and catalog.endswith(FOOTER)


def test_the_build_guests_catalogs_end_as_update_xmlcatalog_sort_writes_them(tmp_path):
    """The build guest's data file and its root catalog are rewritten with their entry lines sorted,
    header and footer byte for byte."""
    root = build_root(tmp_path)
    assert tool.run(root) == [
        "removed /etc/nvme/hostid",
        "removed /etc/nvme/hostnqn",
        "normalized /etc/xml/catalog",
        "normalized /var/lib/xml-core/catalog",
    ]  # this host's catalog.old is already sorted: kept byte for byte
    data = (root / "var/lib/xml-core/catalog").read_bytes()
    assert data_lines(data) == sorted(data_lines(BUILD_DATA))
    assert len(data) == 543 and data.endswith(b"\n")
    catalog = (root / "etc/xml/catalog").read_bytes()
    assert catalog == as_xml(data)
    assert hashlib.sha256(data).hexdigest() == EXPECTED_DATA_SHA256
    assert hashlib.sha256(catalog).hexdigest() == EXPECTED_CATALOG_SHA256
    assert (root / "etc/xml/catalog.old").read_bytes() == HOST_CATALOG_OLD
    assert (root / "etc/nvme/discovery.conf").read_bytes() == b"# kept\n"
    assert (root / "etc/xml/xml-core.xml").read_bytes().startswith(b"<!-- a package")
    assert oct((root / "etc/xml/catalog").stat().st_mode & 0o777) == "0o644"
    assert tool.run(root) == []  # idempotent
    assert tool.main(["--root", str(root)]) == 0


def test_two_builds_that_differ_only_in_hash_order_end_byte_identical(tmp_path):
    roots = []
    for seed in (1, 2, 3):
        data = shuffled(HOST_DATA, seed)
        roots.append(
            build_root(
                tmp_path / str(seed),
                data=data,
                catalog=as_xml(shuffled(HOST_DATA, seed + 10)),
                catalog_old=as_xml(shuffled(BUILD_DATA, seed + 20)),
            )
        )
        tool.run(roots[-1])
    for relative in (
        "etc/xml/catalog",
        "etc/xml/catalog.old",
        "var/lib/xml-core/catalog",
    ):
        assert len({(root / relative).read_bytes() for root in roots}) == 1, relative
    # The six-entry result is this Ubuntu host's own (sorted) files, byte for byte.
    assert (roots[0] / "etc/xml/catalog").read_bytes() == HOST_CATALOG
    assert (roots[0] / "var/lib/xml-core/catalog").read_bytes() == HOST_DATA


def test_absent_or_empty_catalogs_are_nothing_to_do(tmp_path):
    assert tool.run(tmp_path) == []
    (tmp_path / "var/lib/xml-core").mkdir(parents=True)
    (tmp_path / "var/lib/xml-core/catalog").write_bytes(b"")
    assert tool.run(tmp_path) == []


@pytest.mark.parametrize(
    "relative, content, message",
    [
        # The catalog data in another shape: an XML entry line, an unknown key, an entry outside /etc/xml.
        (
            "var/lib/xml-core/catalog",
            as_xml(BUILD_DATA),
            "/var/lib/xml-core/catalog: line 1 is not an xml-core catalog-data entry",
        ),
        (
            "var/lib/xml-core/catalog",
            BUILD_DATA + b'<nextCatalog catalog="file:///etc/xml/x.xml">\n',
            "/var/lib/xml-core/catalog: line 5 is not an xml-core catalog-data entry",
        ),
        (
            "var/lib/xml-core/catalog",
            BUILD_DATA.replace(b"file:///etc/xml/", b"file:///tmp/", 1),
            "/var/lib/xml-core/catalog: line 1 is not",
        ),
        ("var/lib/xml-core/catalog", BUILD_DATA[:-1], "does not end with a newline"),
        ("var/lib/xml-core/catalog", b"\xff\xfe\n", "is not UTF-8 text"),
        (
            "var/lib/xml-core/catalog",
            BUILD_DATA + BUILD_DATA.split(b"\n")[0] + b"\n",
            "repeats an entry",
        ),
        # The XML root catalog: another header, no footer, a data-format line, an entry over two lines.
        (
            "etc/xml/catalog",
            HEADER.replace(b'\n  "file:', b' "file:') + b"</catalog>\n",
            "does not start with xml-core's catalog header",
        ),
        ("etc/xml/catalog", HEADER, "does not end with xml-core's catalog footer"),
        (
            "etc/xml/catalog",
            HEADER + BUILD_DATA + FOOTER,
            "/etc/xml/catalog: line 5 is not an xml-core root-catalog entry",
        ),
        (
            "etc/xml/catalog",
            as_xml(BUILD_DATA).replace(b'" catalog=', b'"\n  catalog=', 1),
            "/etc/xml/catalog: line 5 is not an xml-core root-catalog entry",
        ),
    ],
    ids=[
        "data-as-xml",
        "data-unknown-key",
        "data-outside-etc-xml",
        "data-no-final-newline",
        "data-not-utf8",
        "data-repeated",
        "xml-other-header",
        "xml-no-footer",
        "xml-data-line",
        "xml-entry-over-two-lines",
    ],
)
def test_genuinely_unexpected_catalog_content_stops_the_build_with_the_file_and_line(
    tmp_path, capsys, relative, content, message
):
    root = build_root(tmp_path)
    (root / relative).write_bytes(content)
    with pytest.raises(tool.NotReproducible, match=message.replace(".", r"\.")):
        tool.run(root)
    assert tool.main(["--root", str(root)]) == 1
    assert capsys.readouterr().err.startswith("owner-vm-stage0-reproducible: ")


def test_an_xml_catalog_without_xml_cores_header_files_stops_the_build(tmp_path):
    root = build_root(tmp_path, header=False)
    with pytest.raises(
        tool.NotReproducible, match="xml-core's /usr/share/xml-core/catalog.header"
    ):
        tool.run(root)


def test_a_link_in_place_of_a_named_file_stops_the_build(tmp_path):
    (tmp_path / "etc/nvme").mkdir(parents=True)
    (tmp_path / "target").write_text("x")
    os.symlink(tmp_path / "target", tmp_path / "etc/nvme/hostid")
    with pytest.raises(tool.NotReproducible):
        tool.run(tmp_path)
    assert (tmp_path / "target").exists()


def test_the_five_paths_are_the_manifest_diffs_non_reproducible_rows():
    """Exactly the five files two builds of one commit otherwise differ in."""
    assert sorted(tool.NVME_HOST_FILES + tool.XML_CATALOGS + tool.CATALOG_DATA) == [
        "etc/nvme/hostid",
        "etc/nvme/hostnqn",
        "etc/xml/catalog",
        "etc/xml/catalog.old",
        "var/lib/xml-core/catalog",
    ]


def test_the_tool_runs_after_the_cleanup_and_before_the_allowlist():
    plays = yaml.safe_load((GUEST / "playbooks/owner-vm-stage0.yml").read_text())
    (play,) = [
        p for p in plays if p["name"].startswith("Clean up the build and assert")
    ]
    steps = [
        (
            t["ansible.builtin.include_role"]["name"],
            t["ansible.builtin.include_role"].get("tasks_from"),
        )
        for t in play["tasks"]
    ]
    assert steps == [
        ("cleanup-build-vm", None),
        ("owner-vm-stage0", "reproducible.yml"),
        ("owner-vm-stage0", "allowlist.yml"),
    ]
    tasks = yaml.safe_load((ROLE / "tasks/reproducible.yml").read_text())
    assert [list(t)[1] for t in tasks] == [
        "ansible.builtin.copy",
        "ansible.builtin.command",
        "ansible.builtin.file",
        "ansible.builtin.raw",
    ]
    assert tasks[1]["ansible.builtin.command"]["argv"] == [
        "/usr/bin/python3",
        "/usr/local/sbin/owner-vm-stage0-reproducible",
        "--root",
        "/",
    ]
    assert tasks[2]["ansible.builtin.file"] == {
        "path": "/usr/local/sbin/owner-vm-stage0-reproducible",
        "state": "absent",
    }
    assert not any(
        "register" in t for t in tasks
    )  # no gate compares a value an extra-var could set


# Modules whose action plugin transfers a file and so stages it through Ansible's remote tmp even with
# pipelining (ansible.cfg), recreating /root/.ansible/tmp after the build-guest cleanup removed it.
_REMOTE_TMP_MODULES = {
    "ansible.builtin.copy",
    "ansible.builtin.template",
    "ansible.builtin.script",
    "ansible.builtin.unarchive",
    "ansible.posix.synchronize",
}


def test_no_ansible_remote_tmp_is_left_in_the_stage0_root():
    """reproducible.yml's copy recreates its remote tmp after the cleanup removed /root/.ansible, which would
    leave root/.ansible and root/.ansible/tmp (both empty) in the stage-0 root. Every
    guest task after the cleanup is pipelined (no remote tmp) except that copy, which a raw rm (no module)
    follows; the last task inside the guest refuses a /root/.ansible."""
    config = (GUEST / "ansible.cfg").read_text().splitlines()
    assert "pipelining = True" in config
    assert "remote_tmp = $HOME/.ansible/tmp" in config
    after_cleanup = [
        *yaml.safe_load((ROLE / "tasks/reproducible.yml").read_text()),
        *yaml.safe_load((ROLE / "tasks/allowlist.yml").read_text()),
    ]
    modules = [
        next(key for key in task if key.startswith(("ansible.", "community.")))
        for task in after_cleanup
    ]
    (raw,) = [index for index, module in enumerate(modules) if module == "ansible.builtin.raw"]
    assert after_cleanup[raw]["ansible.builtin.raw"] == "rm -rf /root/.ansible"
    transfers = [index for index, module in enumerate(modules) if module in _REMOTE_TMP_MODULES]
    assert transfers == [0] and max(transfers) < raw
    assert after_cleanup[-1] == {
        "name": "Require no Ansible remote tmp in the stage-0 root",
        "ansible.builtin.command": {"argv": ["/bin/sh", "-c", "test ! -e /root/.ansible"]},
        "changed_when": False,
    }
    # The cleanup it repeats is the shared role's own (every guest build removes /root/.ansible there).
    cleanup = yaml.safe_load(
        (GUEST / "roles/cleanup-build-vm/tasks/cleanup-build.yml").read_text()
    )
    (facts,) = [t for t in cleanup if t["name"] == "Remove Ansible build-time facts cache"]
    assert "/root/.ansible" in facts["loop"]
