// chutes-vtpm-quote: emit a GCE vTPM attestation quote for the Chutes validator.
//
// Quotes PCR0-9 with the GCE Attestation Key over --nonce (the channel binding) and prints
// {ak_cert, quote_msg, quote_sig, pcrs} as base64 JSON. --print-ak-cert prints the AK certificate
// (base64 DER) without quoting. --reset-lockout only resets the dictionary-attack lockout; a
// privileged boot step runs it once per boot, so no quote caller can.
package main

import (
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"
	"unicode/utf8"

	"github.com/google/go-tpm-tools/client"
	"github.com/google/go-tpm/legacy/tpm2"
)

type out struct {
	AKCert   string            `json:"ak_cert"`   // base64 DER
	QuoteMsg string            `json:"quote_msg"` // base64 TPMS_ATTEST
	QuoteSig string            `json:"quote_sig"` // base64 TPMT_SIGNATURE
	PCRs     map[string]string `json:"pcrs"`      // index -> hex sha256 PCR value
	Nonce    string            `json:"nonce"`     // hex nonce echoed
}

// emptyLockoutAuth is a password session with the lockout hierarchy's empty authorization value,
// which the Google vTPM keeps (it sets no lockout auth).
var emptyLockoutAuth = tpm2.AuthCommand{
	Session:    tpm2.HandlePasswordSession,
	Attributes: tpm2.AttrContinueSession,
	Auth:       tpm2.EmptyAuth,
}

// maxResetMessage bounds the one stderr line of a failed --reset-lockout (its caller logs it).
const maxResetMessage = 200

// boundedLine is s on one line (control characters as spaces), cut to maxResetMessage bytes on a
// rune boundary.
func boundedLine(s string) string {
	s = strings.Map(func(r rune) rune {
		if r < 0x20 || r == 0x7f {
			return ' '
		}
		return r
	}, s)
	if len(s) <= maxResetMessage {
		return s
	}
	cut := maxResetMessage
	for cut > 0 && !utf8.RuneStart(s[cut]) {
		cut--
	}
	return s[:cut]
}

// resetLockout (--reset-lockout) runs TPM2_DictionaryAttackLockReset with the empty lockout auth: the
// Google vTPM locks out after 3 non-orderly resets and the GCE AK has no noDA. It answers 0, or 1
// after one bounded line on errOut.
func resetLockout(rwc io.ReadWriter, errOut io.Writer) int {
	if err := tpm2.DictionaryAttackLockReset(rwc, emptyLockoutAuth); err != nil {
		fmt.Fprintln(errOut, boundedLine("reset DA lockout failed: "+err.Error()))
		return 1
	}
	return 0
}

// withTPM runs one mode against /dev/tpmrm0 and answers its exit code.
func withTPM(errOut io.Writer, mode func(io.ReadWriter) int) int {
	rwc, err := tpm2.OpenTPM("/dev/tpmrm0")
	if err != nil {
		fmt.Fprintln(errOut, boundedLine("open tpm: "+err.Error()))
		return 1
	}
	defer rwc.Close()
	return mode(rwc)
}

// printGceAKCert prints the GCE AK leaf certificate (base64 DER, one line) without quoting.
func printGceAKCert(rwc io.ReadWriter, stdout, stderr io.Writer) int {
	ak, err := client.GceAttestationKeyRSA(rwc)
	if err != nil {
		fmt.Fprintf(stderr, "load GCE AK: %v\n", err)
		return 1
	}
	defer ak.Close()

	c := ak.Cert()
	if c == nil || len(c.Raw) == 0 {
		fmt.Fprintln(stderr, "GCE AK has no certificate")
		return 1
	}
	fmt.Fprintln(stdout, base64.StdEncoding.EncodeToString(c.Raw))
	return 0
}

// quote quotes PCR0-9 with the GCE AK over nonce and prints the JSON document.
func quote(rwc io.ReadWriter, nonce []byte, nonceHex string, stdout, stderr io.Writer) int {
	ak, err := client.GceAttestationKeyRSA(rwc)
	if err != nil {
		fmt.Fprintf(stderr, "load GCE AK: %v\n", err)
		return 1
	}
	defer ak.Close()

	sel := tpm2.PCRSelection{Hash: tpm2.AlgSHA256, PCRs: []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}}
	quoted, err := ak.Quote(sel, nonce)
	if err != nil {
		fmt.Fprintf(stderr, "quote: %v\n", err)
		return 1
	}

	// Read PCR values too (the validator checks the quote digest == hash(these)).
	pcrs, err := client.ReadPCRs(rwc, sel)
	if err != nil {
		fmt.Fprintf(stderr, "readpcrs: %v\n", err)
		return 1
	}
	pcrMap := map[string]string{}
	for idx, val := range pcrs.GetPcrs() {
		pcrMap[fmt.Sprintf("%d", idx)] = hex.EncodeToString(val)
	}

	akCertDER := []byte{}
	if c := ak.Cert(); c != nil {
		akCertDER = c.Raw
	}
	o := out{
		AKCert:   base64.StdEncoding.EncodeToString(akCertDER),
		QuoteMsg: base64.StdEncoding.EncodeToString(quoted.GetQuote()),
		QuoteSig: base64.StdEncoding.EncodeToString(quoted.GetRawSig()),
		PCRs:     pcrMap,
		Nonce:    nonceHex,
	}
	_ = sha256.New
	json.NewEncoder(stdout).Encode(o)
	return 0
}

func main() {
	nonceHex := flag.String("nonce", "", "hex nonce (qualifying data)")
	printAKCert := flag.Bool("print-ak-cert", false, "print the GCE AK certificate (base64 DER) and exit without quoting")
	resetDALockout := flag.Bool("reset-lockout", false, "reset the vTPM's dictionary-attack lockout and exit (a privileged boot step; never part of a quote)")
	flag.Parse()
	if *resetDALockout {
		if *printAKCert || *nonceHex != "" || flag.NArg() != 0 {
			fmt.Fprintln(os.Stderr, "--reset-lockout takes no other arguments")
			os.Exit(2)
		}
		os.Exit(withTPM(os.Stderr, func(rwc io.ReadWriter) int { return resetLockout(rwc, os.Stderr) }))
	}
	if *printAKCert {
		if *nonceHex != "" || flag.NArg() != 0 {
			fmt.Fprintln(os.Stderr, "--print-ak-cert takes no other arguments")
			os.Exit(2)
		}
		os.Exit(withTPM(os.Stderr, func(rwc io.ReadWriter) int { return printGceAKCert(rwc, os.Stdout, os.Stderr) }))
	}
	nonce, err := hex.DecodeString(*nonceHex)
	if err != nil || len(nonce) == 0 {
		fmt.Fprintln(os.Stderr, "need --nonce <hex>")
		os.Exit(2)
	}
	os.Exit(withTPM(os.Stderr, func(rwc io.ReadWriter) int { return quote(rwc, nonce, *nonceHex, os.Stdout, os.Stderr) }))
}
