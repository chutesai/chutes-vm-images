package main

// The lockout reset and the quote paths against a fake TPM transport.

import (
	"bytes"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"strings"
	"testing"
)

type fakeTPM struct {
	commands  [][]byte
	responses [][]byte
	failAll   bool
	writeErr  error
}

func (f *fakeTPM) Write(p []byte) (int, error) {
	if f.writeErr != nil {
		return 0, f.writeErr
	}
	f.commands = append(f.commands, append([]byte(nil), p...))
	return len(p), nil
}

func (f *fakeTPM) Read(p []byte) (int, error) {
	if f.failAll {
		return copy(p, unhex(tpmFailure)), nil
	}
	if len(f.responses) == 0 {
		return 0, errors.New("no response queued")
	}
	n := copy(p, f.responses[0])
	f.responses = f.responses[1:]
	return n, nil
}

// codes are the command codes (bytes 6-9 of each command header) the fake received.
func (f *fakeTPM) codes() []uint32 {
	var codes []uint32
	for _, c := range f.commands {
		codes = append(codes, binary.BigEndian.Uint32(c[6:10]))
	}
	return codes
}

func unhex(s string) []byte {
	b, err := hex.DecodeString(s)
	if err != nil {
		panic(err)
	}
	return b
}

const ccDictionaryAttackLockReset = 0x139

// TPM2_DictionaryAttackLockReset: TPM_ST_SESSIONS, 27 bytes, TPM_CC 0x139, the handle
// TPM_RH_LOCKOUT, a 9-byte authorization area holding one password session (TPM_RS_PW) with an
// empty nonce, continueSession and an empty authorization value.
const lockResetCommand = "8002" + "0000001b" + "00000139" + "4000000a" +
	"00000009" + "40000009" + "0000" + "01" + "0000"

// TPM_RC_SUCCESS with an empty parameter area and the password session's empty response.
const lockResetSuccess = "8002" + "00000013" + "00000000" + "00000000" + "0000" + "01" + "0000"

// TPM_RC_FAILURE, the fake's answer to every command when failAll is set.
const tpmFailure = "8001" + "0000000a" + "00000101"

func TestResetLockoutSendsTheResetOnceAndExitsZero(t *testing.T) {
	tpm := &fakeTPM{responses: [][]byte{unhex(lockResetSuccess)}}
	var errOut bytes.Buffer
	if code := resetLockout(tpm, &errOut); code != 0 {
		t.Fatalf("exit %d, want 0", code)
	}
	if len(tpm.commands) != 1 {
		t.Fatalf("sent %d commands, want exactly one", len(tpm.commands))
	}
	if got := hex.EncodeToString(tpm.commands[0]); got != lockResetCommand {
		t.Fatalf("command %s, want %s", got, lockResetCommand)
	}
	if errOut.Len() != 0 {
		t.Fatalf("a successful reset reported %q", errOut.String())
	}
}

func TestAFailedResetExitsNonzeroWithOneBoundedLine(t *testing.T) {
	cases := map[string]struct {
		tpm  *fakeTPM
		want string
	}{
		// A lockout auth was set (only the owner of the VM could): TPM_RC_AUTH_FAIL, session 1.
		"auth fail": {&fakeTPM{responses: [][]byte{unhex("8001" + "0000000a" + "0000098e")}}, "session 1"},
		// lockoutAuth is in its own recovery interval: TPM_RC_LOCKOUT (warning 0x21).
		"lockout": {&fakeTPM{responses: [][]byte{unhex("8001" + "0000000a" + "00000921")}}, "lockout"},
		// The device refused the write.
		"transport": {&fakeTPM{writeErr: errors.New("device gone")}, "device gone"},
	}
	for name, c := range cases {
		var errOut bytes.Buffer
		if code := resetLockout(c.tpm, &errOut); code != 1 {
			t.Fatalf("%s: exit %d, want 1", name, code)
		}
		report := errOut.String()
		if !strings.HasPrefix(report, "reset DA lockout failed: ") ||
			!strings.Contains(strings.ToLower(report), c.want) ||
			strings.Count(report, "\n") != 1 || !strings.HasSuffix(report, "\n") ||
			len(report) > maxResetMessage+1 {
			t.Fatalf("%s: reported %q", name, report)
		}
	}
}

func TestTheResetMessageIsOneBoundedLine(t *testing.T) {
	if got := boundedLine("a\nb\rc\td\x7f"); got != "a b c d " {
		t.Fatalf("control characters: %q", got)
	}
	long := strings.Repeat("x", maxResetMessage-1) + "é" + strings.Repeat("y", 50)
	got := boundedLine(long)
	if len(got) != maxResetMessage-1 || got != strings.Repeat("x", maxResetMessage-1) {
		t.Fatalf("cut %d bytes %q, want the %d before the split rune", len(got), got, maxResetMessage-1)
	}
	if short := boundedLine("short"); short != "short" {
		t.Fatalf("short: %q", short)
	}
}

func TestTheQuoteAndCertModesNeverResetTheLockout(t *testing.T) {
	// A quote request (the public /vtpm/quote route) and a certificate read run only these
	// modes. Each talks to the TPM and fails on the fake's TPM_RC_FAILURE, and neither sends
	// TPM2_DictionaryAttackLockReset, before or after its first command.
	modes := map[string]func(*fakeTPM, *bytes.Buffer) int{
		"quote": func(tpm *fakeTPM, errOut *bytes.Buffer) int {
			return quote(tpm, []byte{0xab}, "ab", &bytes.Buffer{}, errOut)
		},
		"print-ak-cert": func(tpm *fakeTPM, errOut *bytes.Buffer) int {
			return printGceAKCert(tpm, &bytes.Buffer{}, errOut)
		},
	}
	for name, run := range modes {
		tpm := &fakeTPM{failAll: true}
		var errOut bytes.Buffer
		if code := run(tpm, &errOut); code != 1 {
			t.Fatalf("%s: exit %d, want 1 on a failing TPM", name, code)
		}
		if len(tpm.commands) == 0 {
			t.Fatalf("%s: sent no command", name)
		}
		for _, code := range tpm.codes() {
			if code == ccDictionaryAttackLockReset {
				t.Fatalf("%s sent TPM2_DictionaryAttackLockReset (commands %x)", name, tpm.codes())
			}
		}
		if !strings.HasPrefix(errOut.String(), "load GCE AK: ") {
			t.Fatalf("%s: reported %q", name, errOut.String())
		}
	}
}
