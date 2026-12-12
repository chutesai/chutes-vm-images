"""The GCE vTPM quoter source (``chutes-vtpm-quote``).

The quoter signs quotes and prints the AK certificate with ``client.GceAttestationKeyRSA`` only (the
key whose certificate chains to Google's AK CA), quotes PCR0-9, and resets the dictionary-attack
lockout only in its ``--reset-lockout`` mode. The Go module is not built here; its ``go test``
covers the command bytes against a fake TPM.
"""

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
QUOTER = (
    REPO_ROOT / "ansible/guest/roles/vtpm-quoter/files/vtpm-quote/main.go"
).read_text(encoding="utf-8")
AGENT_REGISTRATION = (
    REPO_ROOT / "src/chutes-agent/chutes_agent/registration.py"
).read_text(encoding="utf-8")
QUOTER_TEST = (
    REPO_ROOT / "ansible/guest/roles/vtpm-quoter/files/vtpm-quote/main_test.go"
).read_text(encoding="utf-8")


def _func_body(name: str) -> str:
    start = QUOTER.index(f"func {name}(")
    brace = QUOTER.index("{", start)
    depth = 0
    for index in range(brace, len(QUOTER)):
        if QUOTER[index] == "{":
            depth += 1
        elif QUOTER[index] == "}":
            depth -= 1
            if depth == 0:
                return QUOTER[brace : index + 1]
    raise AssertionError(f"unterminated func {name}")


def test_the_quoter_loads_only_the_gce_rsa_attestation_key():
    constructors = re.findall(r"\bclient\.(\w+)\(", QUOTER)
    key_constructors = {name for name in constructors if "Key" in name}
    assert key_constructors == {"GceAttestationKeyRSA"}
    assert QUOTER.count("client.GceAttestationKeyRSA(rwc)") == 2  # quote + print paths
    assert "EndorsementKey" not in QUOTER and "NewKey" not in QUOTER


def test_print_ak_cert_prints_the_certificate_der_without_quoting():
    body = _func_body("printGceAKCert")
    assert "client.GceAttestationKeyRSA(rwc)" in body
    assert "ak.Cert()" in body
    assert "base64.StdEncoding.EncodeToString(c.Raw)" in body
    assert ".Quote(" not in body and "ReadPCRs" not in body
    assert "GCE AK has no certificate" in body  # a missing certificate is a failure


def test_main_dispatches_print_ak_cert_before_any_quote():
    body = _func_body("main")
    assert 'flag.Bool("print-ak-cert", false,' in body
    dispatch = body.index("printGceAKCert(rwc, os.Stdout, os.Stderr)")
    assert dispatch < body.index("hex.DecodeString(*nonceHex)")
    assert dispatch < body.index("quote(rwc, nonce, *nonceHex, os.Stdout, os.Stderr)")
    assert "ak.Quote(sel, nonce)" in _func_body("quote")


def test_the_quote_covers_pcr0_to_pcr9_so_the_pinned_set_is_quoted():
    assert "PCRs: []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}" in QUOTER


def test_the_agent_invokes_exactly_the_print_ak_cert_flag():
    assert '"--print-ak-cert"' in AGENT_REGISTRATION
    assert AGENT_REGISTRATION.count('"--print-ak-cert"') == 1


def test_the_quoter_role_header_names_the_pinned_pcr_set():
    """The role header describes the quote as covering PCR0-9, of which a GCP SNP pin carries
    exactly PCR4/PCR7/PCR8/PCR9, and not a PCR8/PCR9-only identity.
    """
    tasks = (REPO_ROOT / "ansible/guest/roles/vtpm-quoter/tasks/main.yml").read_text(
        encoding="utf-8"
    )
    header = " ".join(
        line.lstrip("#").strip() for line in tasks.splitlines() if line.startswith("#")
    )
    for needle in ("PCR0-9", "PCR4 (", "PCR7 (", "PCR8 (", "PCR9 ("):
        assert needle in header, needle
    assert "(PCR8 = grub cmdline" not in header


def test_the_quoter_go_commands_keep_go_telemetry_out_of_the_image():
    """Go writes local telemetry to os.UserConfigDir()/go/telemetry and reads no GOTELEMETRY from
    the environment, so every go command of the role runs with XDG_CONFIG_HOME in the build
    scratch, telemetry is turned off there before the build, and the cleanup removes it.
    """
    import yaml  # type: ignore[import-untyped]

    tasks = yaml.safe_load(
        (REPO_ROOT / "ansible/guest/roles/vtpm-quoter/tasks/main.yml").read_text(
            encoding="utf-8"
        )
    )
    names = [task["name"] for task in tasks]

    def command(task):
        value = task.get("ansible.builtin.command") or ""
        return value.get("cmd", "") if isinstance(value, dict) else value

    go_tasks = [
        task for task in tasks if command(task).startswith("/usr/local/go/bin/go ")
    ]
    assert [command(task).split()[1:3] for task in go_tasks] == [
        ["telemetry", "off"],
        ["build", "-trimpath"],
    ]
    telemetry_off, build = go_tasks
    assert build["name"] == "Build the static vTPM quoter binary"
    config_home = telemetry_off["environment"]["XDG_CONFIG_HOME"]
    assert config_home == "/usr/local/src/go-config"
    # The same environment for both go commands (one YAML anchor), so the build reads the
    # off mode the first command wrote.
    assert build["environment"] == telemetry_off["environment"]
    assert build["environment"]["GOTOOLCHAIN"] == "local"
    assert not config_home.startswith("/root")
    cleanup_name = (
        "Remove the Go toolchain + build caches + source (keep the image minimal)"
    )
    cleanup = tasks[names.index(cleanup_name)]
    assert cleanup["ansible.builtin.file"]["state"] == "absent"
    assert config_home in cleanup["loop"]
    assert (
        names.index(telemetry_off["name"])
        < names.index(build["name"])
        < names.index(cleanup_name)
    )
    # No go command runs outside these two tasks (the toolchain is removed by the cleanup).
    role = (REPO_ROOT / "ansible/guest/roles/vtpm-quoter/tasks/main.yml").read_text(
        encoding="utf-8"
    )
    code = "\n".join(
        line for line in role.splitlines() if not line.lstrip().startswith("#")
    )
    assert code.count("/usr/local/go/bin/go ") == 2


def test_only_the_reset_mode_resets_the_lockout():
    """TPM2_DictionaryAttackLockReset is sent only by ``resetLockout``, which only main's
    ``--reset-lockout`` branch calls (refusing any other argument, before the certificate and
    quote modes). The quote and certificate modes, which the quote routes and the agent run, never
    reference it."""
    assert QUOTER.count("DictionaryAttackLockReset(") == 1
    reset = _func_body("resetLockout")
    assert "tpm2.DictionaryAttackLockReset(rwc, emptyLockoutAuth)" in reset
    assert QUOTER.count("resetLockout(") == 2  # the definition and main's one call
    main = _func_body("main")
    assert 'flag.Bool("reset-lockout", false,' in main
    branch = main[main.index("if *resetDALockout {") : main.index("if *printAKCert {")]
    assert '*printAKCert || *nonceHex != "" || flag.NArg() != 0' in branch
    assert "os.Exit(2)" in branch
    assert "return resetLockout(rwc, os.Stderr)" in branch
    for name in ("quote", "printGceAKCert", "withTPM"):
        body = _func_body(name)
        for word in ("resetLockout", "DictionaryAttackLockReset", "emptyLockoutAuth"):
            assert word not in body, (name, word)
    start = QUOTER.index("var emptyLockoutAuth = tpm2.AuthCommand{")
    auth = QUOTER[start : QUOTER.index("}", start)]
    assert "Session:    tpm2.HandlePasswordSession," in auth
    assert "Auth:       tpm2.EmptyAuth," in auth


def test_a_failed_reset_exits_nonzero_with_one_bounded_line():
    """The reset's caller (the boot unit's journal, stage 0's logger) gets an exit status
    and at most one line of maxResetMessage bytes, never a quote."""
    reset = _func_body("resetLockout")
    assert (
        reset.index('boundedLine("reset DA lockout failed: "+err.Error())')
        < reset.index("return 1")
        < reset.index("return 0")
    )
    assert "const maxResetMessage = 200" in QUOTER
    assert "os.Exit" not in reset and "panic(" not in reset


def test_the_reset_is_tested_against_a_fake_tpm():
    """The Go test pins the command (TPM_CC 0x139 on TPM_RH_LOCKOUT, one TPM_RS_PW session with an
    empty auth), the three failures, the bounded line and that the quote paths never send it.
    """
    assert '"00000139" + "4000000a"' in QUOTER_TEST
    assert '"00000009" + "40000009" + "0000" + "01" + "0000"' in QUOTER_TEST
    for failure in ("0000098e", "00000921", "device gone"):
        assert failure in QUOTER_TEST, failure
    for name in (
        "TestResetLockoutSendsTheResetOnceAndExitsZero",
        "TestAFailedResetExitsNonzeroWithOneBoundedLine",
        "TestTheResetMessageIsOneBoundedLine",
        "TestTheQuoteAndCertModesNeverResetTheLockout",
    ):
        assert f"func {name}(t *testing.T)" in QUOTER_TEST, name
