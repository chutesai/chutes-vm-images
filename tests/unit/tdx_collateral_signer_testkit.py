"""A synthetic Intel collateral-signing PKI for chutes-attest tests.

``tdx_verify.check_collateral_signers`` requires DCAP collateral signed by Intel's TCB Signing
certificate under the pinned Intel SGX Root CA, so a test that stubs dcap-qvl gives its collateral
genuine-shaped chains under a throwaway root pinned for the test (``signed(monkeypatch,
collateral)``). Every key is generated here; nothing in this module is Intel material.
"""

import functools
from datetime import datetime, timezone

from chutes_attest import tdx_verify
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

ROOT_CN = "Intel SGX Root CA"
TCB_SIGNING_CN = "Intel SGX TCB Signing"
PCK_PLATFORM_CA_CN = "Intel SGX PCK Platform CA"
PCK_CERTIFICATE_CN = "Intel SGX PCK Certificate"
NOT_BEFORE = datetime(2018, 5, 21, tzinfo=timezone.utc)
NOT_AFTER = datetime(2049, 12, 31, tzinfo=timezone.utc)
ISSUER_CHAINS = ("tcb_info_issuer_chain", "qe_identity_issuer_chain")


def name(common_name: str) -> x509.Name:
    return x509.Name(
        [
            x509.NameAttribute(NameOID.COMMON_NAME, common_name),
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Intel Corporation"),
            x509.NameAttribute(NameOID.LOCALITY_NAME, "Santa Clara"),
            x509.NameAttribute(NameOID.STATE_OR_PROVINCE_NAME, "CA"),
            x509.NameAttribute(NameOID.COUNTRY_NAME, "US"),
        ]
    )


def new_key() -> ec.EllipticCurvePrivateKey:
    return ec.generate_private_key(ec.SECP256R1())


def certificate(
    common_name: str,
    key,
    issuer_name: x509.Name,
    issuer_key,
    *,
    ca: bool,
    not_before: datetime = NOT_BEFORE,
    not_after: datetime = NOT_AFTER,
) -> x509.Certificate:
    """``common_name``'s certificate over ``key``, issued as ``issuer_name`` by ``issuer_key``."""
    return (
        x509.CertificateBuilder()
        .subject_name(name(common_name))
        .issuer_name(issuer_name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(not_before)
        .not_valid_after(not_after)
        .add_extension(x509.BasicConstraints(ca=ca, path_length=None), critical=True)
        .sign(issuer_key, hashes.SHA256())
    )


def der(value: x509.Certificate) -> bytes:
    return value.public_bytes(serialization.Encoding.DER)


def pem(*certificates: x509.Certificate) -> str:
    """The certificates as one PEM chain, in the order given (leaf first)."""
    return "".join(
        value.public_bytes(serialization.Encoding.PEM).decode("ascii")
        for value in certificates
    )


class SignerPki:
    """A root named as Intel's, the TCB Signing certificate it issues, and a PCK-style branch
    (a PCK Platform CA and a PCK certificate) under the same root."""

    def __init__(self):
        self.root_key = new_key()
        self.root = certificate(
            ROOT_CN, self.root_key, name(ROOT_CN), self.root_key, ca=True
        )
        self.tcb_signing_key = new_key()
        self.tcb_signing = self.issue(TCB_SIGNING_CN, self.tcb_signing_key)
        self.pck_ca_key = new_key()
        self.pck_ca = self.issue(PCK_PLATFORM_CA_CN, self.pck_ca_key, ca=True)
        self.pck_key = new_key()
        self.pck = certificate(
            PCK_CERTIFICATE_CN,
            self.pck_key,
            self.pck_ca.subject,
            self.pck_ca_key,
            ca=False,
        )

    def issue(self, common_name: str, key, *, ca: bool = False, **validity):
        """A certificate issued directly by this root."""
        return certificate(
            common_name, key, self.root.subject, self.root_key, ca=ca, **validity
        )

    @property
    def root_der(self) -> bytes:
        return der(self.root)

    @property
    def signer_chain(self) -> str:
        """The genuine shape: the TCB Signing certificate, then the root."""
        return pem(self.tcb_signing, self.root)

    @property
    def pck_chain(self) -> str:
        """What a platform holds a key for: its PCK certificate, the PCK CA, the root."""
        return pem(self.pck, self.pck_ca, self.root)


@functools.lru_cache(maxsize=1)
def pki() -> SignerPki:
    """One PKI for the whole run (key generation is the slow part)."""
    return SignerPki()


def pin(monkeypatch, chosen: SignerPki) -> SignerPki:
    """Pin ``chosen``'s root as the Intel SGX Root CA of ``tdx_verify`` for this test."""
    monkeypatch.setattr(tdx_verify, "INTEL_SGX_ROOT_CA_DER", chosen.root_der)
    return chosen


def signed(monkeypatch, collateral):
    """``collateral`` (a test double) with genuine-shaped issuer chains under the synthetic
    root, which is pinned for this test. A chain the double already carries is left as it is.
    """
    chosen = pin(monkeypatch, pki())
    for attribute in ISSUER_CHAINS:
        if not hasattr(collateral, attribute):
            setattr(collateral, attribute, chosen.signer_chain)
    return collateral
