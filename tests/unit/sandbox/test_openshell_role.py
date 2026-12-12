"""The variant's part of the sandbox-node role, its unit templates and its build checks."""

from __future__ import annotations

import configparser
import importlib
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
ROLE = REPO / "ansible" / "guest" / "roles" / "sandbox-node"


def _unit(name: str) -> dict:
    parser = configparser.ConfigParser(strict=False, interpolation=None)
    parser.optionxform = str
    parser.read_string((ROLE / "files" / name).read_text("utf-8"))
    return {section: dict(parser[section]) for section in parser.sections()}


COMMAND_MODULES = (
    "ansible.builtin.command",
    "ansible.builtin.shell",
    "ansible.builtin.raw",
    "ansible.builtin.script",
    "command",
    "shell",
    "raw",
    "script",
)


def _tasks(name: str) -> list:
    return yaml.safe_load((ROLE / "tasks" / name).read_text("utf-8"))


def test_the_variant_is_a_guarded_part_of_the_sandbox_node_role():
    main = _tasks("main.yml")
    (include,) = [
        task
        for task in main
        if task.get("ansible.builtin.include_tasks") == "openshell.yml"
    ]
    assert include["when"] == "sandbox_openshell | default(false) | bool"
    names = [task["name"] for task in main]
    assert names.index(include["name"]) > names.index(
        "Import check, the agent's environment with the sandbox drop-in"
    )
    tasks = _tasks("openshell.yml")
    first = tasks[0]["ansible.builtin.assert"]["that"]
    assert "tee_type == 'tdx'" in first
    assert "(gcp_prediction_rows | first) == '4=c3-standard-4'" in first
    assert "(chutes_ingress_slot_tcp | default('')) == ''" in first
    assert any("telemetry" not in item and "denied_names" in item for item in first)
    assert any("-os[0-9]+$" in item for item in first)  # its own release label
    assert not any(
        "ansible.builtin.systemd" in task for task in tasks
    ), "nothing is enabled"


def test_the_build_blocks_the_metadata_source_at_the_image():
    """No Google guest or network name-service package, and the name service checked on the image
    itself by the same code the agent runs before every variant start."""
    defaults = yaml.safe_load((ROLE / "defaults" / "main.yml").read_text("utf-8"))
    assert {
        "google-compute-engine-oslogin",
        "google-guest-agent",
        "google-compute-engine",
    } <= set(defaults["sandbox_openshell_forbidden_packages"])
    tasks = _tasks("openshell.yml")
    names = [task["name"] for task in tasks]
    check = tasks[
        names.index(
            "Check the image's name service (files and systemd only; no network NSS module)"
        )
    ]
    assert (
        "from chutes_sandbox.openshell import nss; nss.check()"
        in check["ansible.builtin.command"]["argv"]
    )
    refuse = tasks[names.index("Refuse an image holding any of them")]
    assert refuse["ansible.builtin.assert"]["that"] == [
        "item.stdout is not search(' ii')"
    ]
    assert (
        refuse["ansible.builtin.assert"]["fail_msg"]
        == "{{ item.item }} is installed: its lookups could leave the TD"
    )
    # Swap is refused (the credential helper's plaintext never reaches a disk).
    assert "Refuse an image with swap" in names


def test_the_assets_are_downloaded_with_their_digests_and_the_images_written_as_archives():
    """The role writes one archive per image at a measured path and runs no podman, so the image has
    no podman store and no blob-info cache."""
    tasks = _tasks("openshell.yml")
    names = [task["name"] for task in tasks]
    download = tasks[
        names.index(
            "Download the pinned release assets, each checked against NVIDIA's digest"
        )
    ]
    assert download["ansible.builtin.get_url"]["checksum"] == "sha256:{{ item.sha256 }}"
    install = tasks[
        names.index(
            "Install the pinned binaries and write the offline image archives"
            " (each checked against the pin)"
        )
    ]
    argv = install["ansible.builtin.command"]["argv"]
    assert argv[argv.index("--archive-dir") + 1] == (
        "{{ sandbox_openshell_image_archives }}"
    )
    assert "--archive" not in argv
    directories = tasks[names.index("Create the measured OpenShell directories")]
    assert "{{ sandbox_openshell_image_archives }}" in directories["loop"]
    # No task runs podman, however it is called.
    for task in tasks:
        for module in COMMAND_MODULES:
            value = task.get(module)
            if value is None:
                continue
            words = (
                [value]
                if isinstance(value, str)
                else [
                    *value.get("argv", []),
                    value.get("cmd", ""),
                    value.get("_raw_params", ""),
                ]
            )
            assert not any("podman" in str(word) for word in words), task["name"]
    assert "/var/lib" not in str(tasks) and "image_store" not in str(tasks)
    assert names[-1] == "Remove the staging directory (the downloads and the tool)"
    defaults = yaml.safe_load((ROLE / "defaults" / "main.yml").read_text("utf-8"))
    assert defaults["sandbox_openshell_staging"].startswith("/run/")
    archives = defaults["sandbox_openshell_image_archives"]
    assert archives == "/opt/chutes-openshell/images"
    for module in (
        defaults["sandbox_import_check_openshell"].replace("import ", "").split(",")
    ):
        importlib.import_module(module.strip())


def test_the_build_runs_the_starts_archive_check_on_the_paths_the_agent_reads():
    """After the install the role runs the start's own archive check
    (``lifecycle.check_image_archives``, on ``layout``'s paths), and the paths the role writes are
    those paths."""
    from chutes_sandbox.openshell import layout, lifecycle

    tasks = _tasks("openshell.yml")
    names = [task["name"] for task in tasks]
    install = names.index(
        "Install the pinned binaries and write the offline image archives"
        " (each checked against the pin)"
    )
    check = names.index(
        "Check the written image archives against the image record (the start's own check)"
    )
    assert check == install + 1
    argv = tasks[check]["ansible.builtin.command"]["argv"]
    assert argv[:2] == ["env", "-i"] and "{{ sandbox_python }}" in argv
    assert argv[-1] == (
        "from chutes_sandbox.openshell import lifecycle; lifecycle.check_image_archives()"
    )
    assert lifecycle.check_image_archives.__defaults__ == (
        None,
        layout.IMAGE_ARCHIVES,
        layout.IMAGES_RECORD,
    )
    defaults = yaml.safe_load((ROLE / "defaults" / "main.yml").read_text("utf-8"))
    written = tasks[install]["ansible.builtin.command"]["argv"]

    def rendered(flag):
        value = written[written.index(flag) + 1]
        for key in ("sandbox_etc", "sandbox_openshell_image_archives"):
            value = value.replace("{{ %s }}" % key, defaults[key])
        return value

    assert rendered("--images-record") == str(layout.IMAGES_RECORD)
    assert rendered("--archive-dir") == str(layout.IMAGE_ARCHIVES)


def test_the_variant_tasks_make_the_clis_own_user_and_check_it_with_setpriv():
    """Every OpenShell CLI process runs as ``layout.CLI_USER``; the variant's tasks refuse an image
    where another account holds its pinned ids, make it (a system user of its own system group,
    ``layout.CLI_UID`` and ``CLI_GID``, no login shell, no home in the image) and check, by the code
    the start runs, that it resolves to those ids and that ``setpriv`` is there."""
    from chutes_sandbox.openshell import gateway, layout

    tasks = _tasks("openshell.yml")
    names = [task["name"] for task in tasks]
    defaults = yaml.safe_load((ROLE / "defaults" / "main.yml").read_text("utf-8"))
    assert defaults["sandbox_openshell_cli_uid"] == layout.CLI_UID
    assert defaults["sandbox_openshell_cli_gid"] == layout.CLI_GID
    assert 100 <= layout.CLI_UID < 1000 and 100 <= layout.CLI_GID < 1000
    collision_name = "Refuse an image where another account holds the OpenShell CLI's pinned uid or gid"
    collision = tasks[names.index(collision_name)]["ansible.builtin.command"]["argv"]
    assert collision[:2] == ["env", "-i"] and "{{ sandbox_python }}" in collision
    assert collision[-1] == (
        "from chutes_sandbox.openshell import layout; layout.check_cli_ids()"
    )
    group = tasks[names.index("Create the OpenShell CLI's own group")]
    assert group["ansible.builtin.group"] == {
        "name": layout.CLI_USER,
        "gid": "{{ sandbox_openshell_cli_gid }}",
        "system": True,
        "state": "present",
    }
    user = tasks[
        names.index(
            "Create the OpenShell CLI's own user (system, no login shell, no home)"
        )
    ]
    assert user["ansible.builtin.user"] == {
        "name": layout.CLI_USER,
        "uid": "{{ sandbox_openshell_cli_uid }}",
        "group": layout.CLI_USER,
        "system": True,
        "shell": "/usr/sbin/nologin",
        "home": "/nonexistent",
        "create_home": False,
        "state": "present",
    }
    check_name = "Check the CLI's user and group (non-root, its own) and setpriv, as the start reads them"
    check = tasks[names.index(check_name)]
    argv = check["ansible.builtin.command"]["argv"]
    assert argv[:2] == ["env", "-i"] and "{{ sandbox_python }}" in argv
    assert "layout.cli_identity();" in argv[-1] and "gateway.SETPRIV" in argv[-1]
    compile(argv[-1], "check", "exec")
    assert (
        names.index(collision_name)
        < names.index(group["name"])
        < names.index(user["name"])
        < names.index(check_name)
    )
    assert names.index(check_name) < names.index(
        "Import check, the variant's modules in sandboxd's unit environment"
    )
    assert gateway.SETPRIV == "/usr/bin/setpriv"


def test_the_podman_service_unit_runs_in_the_egress_netns_without_a_mount_namespace():
    unit = _unit("chutes-sandbox-openshell-podman@.service")["Service"]
    assert unit["NetworkNamespacePath"] == "/run/netns/sbx-%i"
    assert unit["ExecStart"] == (
        "/usr/bin/podman system service --time=0 unix:///run/chutes-sandbox/%i/openshell/podman.sock"
    )
    assert unit["LimitCORE"] == "0" and unit["Delegate"] == "yes"
    assert (
        "CONTAINERS_CONF_OVERRIDE=/run/chutes-sandbox/%i/openshell/containers.conf"
        in (ROLE / "files" / "chutes-sandbox-openshell-podman@.service").read_text()
    )
    for key in (
        "PrivateDevices",
        "PrivateTmp",
        "ProtectSystem",
        "InaccessiblePaths",
        "PrivateMounts",
    ):
        assert key not in unit, key


def test_the_gateway_unit_sets_telemetry_off_in_the_egress_netns():
    unit = _unit("chutes-sandbox-openshell-gateway@.service")
    service = unit["Service"]
    text = (ROLE / "files" / "chutes-sandbox-openshell-gateway@.service").read_text()
    assert "Environment=OPENSHELL_TELEMETRY_ENABLED=false" in text
    assert service["NetworkNamespacePath"] == "/run/netns/sbx-%i"
    assert service["ExecStart"].startswith(
        "/opt/chutes-openshell/bin/openshell-gateway --config /run/chutes-sandbox/%i/"
    )
    assert (
        "--db-url sqlite:/run/chutes-sandbox/%i/openshell/gateway/gateway.db"
        in service["ExecStart"]
    )
    assert service["LimitCORE"] == "0" and service["PrivateDevices"] == "yes"
    assert unit["Unit"]["Requires"] == "chutes-sandbox-openshell-podman@%i.service"
    # Exec, so `systemctl start` returns after the gateway's execve and the agent's telemetry check
    # reads the gateway's own environ (simple raced the forked child).
    assert service["Type"] == "exec"
    # The unit itself names no XDG_DATA_HOME (the agent's per-sandbox drop-in does); its HOME stays
    # the gateway's state directory on /run.
    assert "XDG_DATA_HOME" not in text
    from chutes_sandbox.openshell import layout

    # The sandbox's OpenShell image store is hidden from the gateway: it drives the Podman service
    # by its socket only.
    hidden = service["InaccessiblePaths"].split()
    store = str(layout.Layout("%i").image_dir)
    assert store in hidden and store == "/run/chutes-sandbox/%i/openshell/images"

    assert (
        layout.PODMAN_UNIT.format(key="%i")
        == "chutes-sandbox-openshell-podman@%i.service"
    )
    assert (
        layout.GATEWAY_UNIT.format(key="%i")
        == "chutes-sandbox-openshell-gateway@%i.service"
    )
