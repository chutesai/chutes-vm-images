VALIDATOR_HEADER = "X-Chutes-Validator"
HOTKEY_HEADER = "X-Chutes-Hotkey"
MINER_HEADER = "X-Chutes-Miner"
NONCE_HEADER = "X-Chutes-Nonce"
SIGNATURE_HEADER = "X-Chutes-Signature"
NONCE_MAX_AGE_SECONDS = 30

# Request-signature format version (sig.py); absent or "1" is v1.
SIG_VERSION_HEADER = "X-Chutes-Sig-Version"
SIG_VERSION_V2 = "2"
# Instance-bound v3 signatures. The message signs the body digest without carrying it, so the
# signer sends the digest in a header and the ingress gate can verify from the head alone.
SIG_VERSION_V3 = "3"
V3_BODY_SHA256_HEADER = "X-Chutes-Body-Sha256"
