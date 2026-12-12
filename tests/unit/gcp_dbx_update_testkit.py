"""The committed signed dbx update and its CertData mutants, shared by the dbx, predictor and
exporter tests.

Every mutant changes the ``CertData`` only, at fixed offsets (``LAYOUT``) whose bytes are asserted
before the change, so ``EFI_TIME``, ``dwLength`` (re-encoded when the ``CertData``'s length
changes) and the payload stay the real ones.
"""

from __future__ import annotations

import functools
import struct
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
DBX_UPDATE = REPO_ROOT / "tests/fixtures/gcp_dbx/dbxupdate_x64.bin"
WIN_CERTIFICATE_LENGTH = 3318
CERTDATA_LENGTH = 3294

# DER OBJECT IDENTIFIER contents: id-data, id-signedData, id-sha256, id-sha384,
# ecdsa-with-SHA256, pkcs-9 contentType.
ID_DATA = bytes.fromhex("2a864886f70d010701")
ID_SIGNED_DATA = bytes.fromhex("2a864886f70d010702")
ID_SHA256 = bytes.fromhex("608648016503040201")
ID_SHA384 = bytes.fromhex("608648016503040202")
ECDSA_WITH_SHA256 = bytes.fromhex("2a8648ce3d040302")
SHA256_WITH_RSA = bytes.fromhex("2a864886f70d01010b")
CONTENT_TYPE_ATTRIBUTE = bytes.fromhex("2a864886f70d010903")

# Canonical's CertData, by offset (openssl asn1parse): the SignedData SEQUENCE,
# version 1, digestAlgorithms {sha256, NULL}, contentInfo {id-data}; certificates [0]: the
# leaf "Microsoft Windows UEFI Key Exchange Key" at 41 (TBSCertificate at 45, [0] version 2, its
# serial at 54, issuer "Microsoft Corporation KEK CA 2011" at 90, validity at 221, subject at
# 253 with C=US at 256, its key's BIT STRING at 409, extensions [3] at 684, BasicConstraints'
# critical TRUE at 1039, signatureAlgorithm at 1046), then the CA's certificate at 1322; no
# CRLs; signerInfos at 2838 with one SignerInfo at 2842: version 1, issuerAndSerialNumber at
# 2849 (the leaf's issuer and serial, 2983), sha256 at 3004, rsaEncryption at 3019, a 256-byte
# signature at 3034.
LAYOUT = {
    0: "30820cda",
    4: "020101",
    7: "310f300d06096086480165030402010500",
    24: "300b06092a864886f70d010701",
    37: "a0820aed",
    41: "308204fd308203e5a003020102",
    54: "0213330000002dee64f7364b19011100000000002d",
    90: "30818031",
    221: "301e170d" + b"230216202044Z".hex(),
    253: "308186310b",
    256: "310b3009060355040613025553",
    409: "0382010f00",
    684: "a3820166308201623014",
    1039: "0101ff",
    1046: "300d06092a864886f70d01010b0500",
    1322: "308205e8",
    2838: "318201c4",
    2842: "308201c0020101",
    2849: "308198308180310b",
    2983: "0213330000002dee64f7364b19011100000000002d",
    3004: "300d06096086480165030402010500",
    3019: "300d06092a864886f70d0101010500",
    3034: "04820100",
}
# The containers enclosing an offset, by their header offsets (their lengths follow a splice).
SIGNED_DATA = (0,)
CERTIFICATES = (0, 37)
LEAF_TBS = (0, 37, 41, 45)
LEAF_COUNTRY = (0, 37, 41, 45, 253, 256, 258)
SIGNER_INFO = (0, 2838, 2842)


def update() -> bytes:
    data = DBX_UPDATE.read_bytes()
    assert struct.unpack_from("<I", data, 16)[0] == WIN_CERTIFICATE_LENGTH
    return data


def certdata() -> bytes:
    """Canonical's CertData, its layout asserted."""
    certificate = update()[40 : 16 + WIN_CERTIFICATE_LENGTH]
    assert len(certificate) == CERTDATA_LENGTH
    for offset, encoded in LAYOUT.items():
        assert certificate[offset:].startswith(bytes.fromhex(encoded)), offset
    # The SignerInfo names the leaf: its issuer and serial, byte for byte.
    assert certificate[90:221] == certificate[2852:2983]
    assert certificate[54:75] == certificate[2983:3004]
    return certificate


def with_certdata(certificate: bytes) -> bytes:
    """The committed update with ``certificate`` as its CertData (``dwLength`` follows it)."""
    authenticated = update()
    return (
        authenticated[:16]
        + struct.pack("<I", 24 + len(certificate))
        + authenticated[20:40]
        + certificate
        + authenticated[16 + WIN_CERTIFICATE_LENGTH :]
    )


def payload() -> bytes:
    return update()[16 + WIN_CERTIFICATE_LENGTH :]


def der_length(length: int) -> bytes:
    if length < 0x80:
        return bytes([length])
    encoded = length.to_bytes((length.bit_length() + 7) // 8, "big")
    return bytes([0x80 | len(encoded)]) + encoded


def tlv(tag: int, content: bytes) -> bytes:
    return bytes([tag]) + der_length(len(content)) + content


def content_info_wrapped() -> bytes:
    """The update with its SignedData inside a ContentInfo (id-signedData, [0] EXPLICIT): the
    other form the UEFI specification gives; the same payload."""
    return with_certdata(tlv(0x30, tlv(0x06, ID_SIGNED_DATA) + tlv(0xA0, certdata())))


def with_bytes(offset: int, before: str, after: str) -> bytes:
    """Canonical's CertData with ``before`` (hex, asserted) at ``offset`` replaced by ``after``."""
    certificate = certdata()
    old, new = bytes.fromhex(before), bytes.fromhex(after)
    assert len(old) == len(new)
    assert certificate[offset : offset + len(old)] == old, offset
    return certificate[:offset] + new + certificate[offset + len(old) :]


def splice(
    start: int,
    end: int,
    replacement: bytes,
    enclosing: Sequence[int],
    certificate: bytes | None = None,
) -> bytes:
    """``certificate[start:end]`` replaced by ``replacement``; each enclosing container's length
    (at its header offset; every one precedes ``start``) moves by the difference, in its own
    length form (asserted unchanged)."""
    data = bytearray(certdata() if certificate is None else certificate)
    delta = len(replacement) - (end - start)
    for header in enclosing:
        assert header < start
        first = data[header + 1]
        if first & 0x80:
            at, count = header + 2, first & 0x7F
            length = int.from_bytes(data[at : at + count], "big") + delta
            assert der_length(length) == bytes([first]) + length.to_bytes(count, "big")
            data[at : at + count] = length.to_bytes(count, "big")
        else:
            assert 0 <= first + delta < 0x80, header
            data[header + 1] = first + delta
    data[start:end] = replacement
    return bytes(data)


def _algorithm(oid: bytes, null: bool = True) -> bytes:
    return tlv(0x30, tlv(0x06, oid) + (b"\x05\x00" if null else b""))


def _attributes(tag: int) -> bytes:
    """``[tag] IMPLICIT SET OF Attribute``: one contentType attribute naming id-data."""
    attribute = tlv(
        0x30, tlv(0x06, CONTENT_TYPE_ATTRIBUTE) + tlv(0x31, tlv(0x06, ID_DATA))
    )
    return tlv(tag, attribute)


@functools.lru_cache(maxsize=1)
def _mutant_certdatas() -> dict[str, bytes]:
    certificate = certdata()
    leaf = certificate[41:1322]
    leaf_issuer = certificate[90:221]
    # A CertificateList (RFC 5280 5.1): tbsCertList {signature, issuer, thisUpdate}, its
    # signatureAlgorithm and an empty signature.
    crl = tlv(
        0x30,
        tlv(
            0x30,
            _algorithm(SHA256_WITH_RSA) + leaf_issuer + tlv(0x17, b"230216202044Z"),
        )
        + _algorithm(SHA256_WITH_RSA)
        + b"\x03\x01\x00",
    )
    # An RFC 2315 ExtendedCertificate ([0] IMPLICIT; PKCS #6): {version 0, the leaf, no
    # attributes}, its signatureAlgorithm and an empty signature.
    extended = tlv(
        0xA0,
        tlv(0x30, b"\x02\x01\x00" + leaf + b"\x31\x00")
        + _algorithm(SHA256_WITH_RSA)
        + b"\x03\x01\x00",
    )
    return {
        # Byte mutants of Canonical's CertData and a SignedData without certificates.
        "digest-oid-sub-identifier-not-minimal": with_bytes(13, "60", "80"),
        "digest-oid-unterminated": with_bytes(21, "01", "80"),
        "digest-sha384": with_bytes(21, "01", "02"),
        "digest-null-as-empty-integer": with_bytes(22, "05", "02"),
        "certificate-tagged-set": with_bytes(41, "30", "31"),
        "certificate-tagged-octet-string": with_bytes(41, "30", "04"),
        "signer-serial-not-minimal": with_bytes(2985, "33", "00"),
        "signer-digest-oid-unterminated": with_bytes(3016, "01", "81"),
        "signer-signature-null-as-empty-integer": with_bytes(3032, "0500", "0200"),
        "not-before-not-a-time": with_bytes(
            225, b"230216202044Z".hex(), b"2302162020XXZ".hex()
        ),
        "no-certificates": splice(37, 2838, b"", SIGNED_DATA),
        # The DER profile's structural rules, one synthetic refusal each.
        "two-digest-algorithms": splice(
            7, 24, tlv(0x31, _algorithm(ID_SHA256) + _algorithm(ID_SHA384)), SIGNED_DATA
        ),
        "crl": splice(2838, 2838, tlv(0xA1, crl), SIGNED_DATA),
        "extended-certificate": splice(2838, 2838, extended, CERTIFICATES),
        "authenticated-attributes": splice(3019, 3019, _attributes(0xA0), SIGNER_INFO),
        "unauthenticated-attributes": splice(
            3294, 3294, _attributes(0xA1), SIGNER_INFO
        ),
        "signer-names-no-certificate": with_bytes(3003, "2d", "2e"),
        "signer-ecdsa": splice(
            3019, 3034, _algorithm(ECDSA_WITH_SHA256, null=False), SIGNER_INFO
        ),
    }


# Each mutant and the refusal it meets (a fragment of authenticated_update_payload's message).
CERTDATA_REFUSALS = {
    "digest-oid-sub-identifier-not-minimal": "CertData has a DER OBJECT IDENTIFIER",
    "digest-oid-unterminated": "CertData has a DER OBJECT IDENTIFIER",
    "digest-sha384": r"\(digestAlgorithms: ",
    "digest-null-as-empty-integer": "CertData has a DER INTEGER",
    "certificate-tagged-set": r"\(certificate 1: not SEQUENCE",
    "certificate-tagged-octet-string": r"\(certificate 1: not SEQUENCE",
    "signer-serial-not-minimal": "CertData has a DER INTEGER",
    "signer-digest-oid-unterminated": "CertData has a DER OBJECT IDENTIFIER",
    "signer-signature-null-as-empty-integer": "CertData has a DER INTEGER",
    "not-before-not-a-time": "CertData has a DER UTCTime",
    "no-certificates": r"\(certificates \[0\]: absent\)",
    "two-digest-algorithms": r"\(digestAlgorithms: exactly one AlgorithmIdentifier\)",
    "crl": r"\(crls \[1\]: present\)",
    "extended-certificate": r"\(certificates \[0\]: member 3 is an ExtendedCertificate\)",
    "authenticated-attributes": r"\(SignerInfo 1: authenticatedAttributes\)",
    "unauthenticated-attributes": r"\(SignerInfo 1: unauthenticatedAttributes\)",
    "signer-names-no-certificate": r"\(SignerInfo 1: issuerAndSerialNumber names no carried",
    "signer-ecdsa": r"\(SignerInfo 1: digestEncryptionAlgorithm: ",
}
CERTDATA_MUTANTS = tuple(CERTDATA_REFUSALS)


def mutant_certdata(name: str) -> bytes:
    return _mutant_certdatas()[name]


def mutant_update(name: str) -> bytes:
    """The committed update with the mutant ``name`` as its CertData (the real payload)."""
    return with_certdata(mutant_certdata(name))
