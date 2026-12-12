"""The signed-URL image fetch against a local fake HTTPS store.

Stage 0 GETs the owner's ciphertext outbound from a V4 signed URL over public TLS only (the system CA
bundle; no store CA in any build), with no redirect and no proxy environment, and resumes a dropped
connection with ``Range`` from the next byte of the same object, at most three times. The fake store
serves a real image container (the Chutes SDK's format, ``test_ovm_image.encode``) under a GCS-shaped signed
path and can drop the connection, change the object's ETag, skew a ``Content-Range``, ignore ``Range``
or redirect.
"""

from __future__ import annotations

import datetime as dt
import ipaddress
import os
import re
import socket
import ssl
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from chutes_owner_vm_stage0 import image, service
from chutes_owner_vm_stage0.protocol import Refusal
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from .conftest import REPO_ROOT
from .test_ovm_image import CHUNK, encode

SIGNED_PATH = (
    "/example-ovm-images/chutes-owner-vm/v1/images/u-1/i-1/image.ciphertext"
    "?generation=1730000000000001&X-Goog-Algorithm=GOOG4-RSA-SHA256"
    "&X-Goog-Credential=images%40example.iam.gserviceaccount.com%2F20250101%2Fauto%2Fstorage"
    "%2Fgoog4_request&X-Goog-Date=20250101T000000Z&X-Goog-Expires=900&X-Goog-SignedHeaders=host"
    "&X-Goog-Signature=" + "ab" * 256
)


def _certificates(directory: Path) -> tuple[Path, Path, Path]:
    """A private CA (the kind of store CA no stage 0 bakes) and its server certificate for
    127.0.0.1."""
    now = dt.datetime.now(dt.timezone.utc)
    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "fake store CA")])
    ca = (
        x509.CertificateBuilder()
        .subject_name(ca_name)
        .issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(1)
        .not_valid_before(now - dt.timedelta(minutes=1))
        .not_valid_after(now + dt.timedelta(days=1))
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .sign(ca_key, hashes.SHA256())
    )
    key = ec.generate_private_key(ec.SECP256R1())
    leaf = (
        x509.CertificateBuilder()
        .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")]))
        .issuer_name(ca_name)
        .public_key(key.public_key())
        .serial_number(2)
        .not_valid_before(now - dt.timedelta(minutes=1))
        .not_valid_after(now + dt.timedelta(days=1))
        .add_extension(
            x509.SubjectAlternativeName(
                [x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
            ),
            critical=False,
        )
        .sign(ca_key, hashes.SHA256())
    )
    ca_path, cert_path, key_path = (
        directory / "ca.pem",
        directory / "server.pem",
        directory / "server.key",
    )
    ca_path.write_bytes(ca.public_bytes(serialization.Encoding.PEM))
    cert_path.write_bytes(leaf.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return ca_path, cert_path, key_path


class Store(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, data: bytes):
        super().__init__(("127.0.0.1", 0), Handler)
        self.data = data
        self.etag = '"0123456789abcdef0123456789abcdef"'
        self.drops: list[int] = (
            []
        )  # per answer: send this many body bytes, then drop the connection
        self.requests: list[dict] = []
        self.change_etag_on_resume = False
        self.skew = 0  # added to a 206's Content-Range start
        self.ignore_range = False
        self.redirect = False


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: Store

    def log_message(self, *args):  # quiet
        return None

    def do_GET(self):
        store = self.server
        requested = self.headers.get("Range")
        store.requests.append({"path": self.path, "range": requested})
        if store.redirect:
            self.send_response(302)
            self.send_header("Location", "https://127.0.0.1:9/elsewhere")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        data, start = store.data, 0
        etag = store.etag
        if requested and not store.ignore_range:
            match = re.fullmatch(r"bytes=([0-9]+)-", requested)
            assert match, requested
            start = int(match.group(1))
            self.send_response(206)
            shown = start + store.skew
            self.send_header(
                "Content-Range", f"bytes {shown}-{len(data) - 1}/{len(data)}"
            )
            if store.change_etag_on_resume:
                etag = '"ffffffffffffffffffffffffffffffff"'
        else:
            self.send_response(200)
        body = data[start:]
        self.send_header("Content-Length", str(len(body)))
        self.send_header("ETag", etag)
        self.send_header("x-goog-generation", "1730000000000001")
        self.end_headers()
        if store.drops:
            cut = store.drops.pop(0)
            self.wfile.write(body[:cut])
            self.wfile.flush()
            self.close_connection = True
            self.connection.shutdown(socket.SHUT_RDWR)
            return
        self.wfile.write(body)


@pytest.fixture(scope="module")
def tls(tmp_path_factory):
    return _certificates(tmp_path_factory.mktemp("store-tls"))


@pytest.fixture(scope="module")
def container():
    plaintext = os.urandom(2 * CHUNK + 12345)
    key = os.urandom(32)
    stream, source = encode(plaintext, key)
    return plaintext, stream, source


@pytest.fixture
def store(tls, container):
    ca, cert, key = tls
    _plaintext, stream, _source = container
    server = Store(stream)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def _url(store: Store) -> str:
    return f"https://127.0.0.1:{store.server_address[1]}{SIGNED_PATH}"


def _decrypt(store: Store, source, context) -> bytes:
    out = bytearray()
    image.decrypt(
        image.fetch(_url(store), context=context, timeout=10),
        source,
        capacity=1 << 40,
        write=out.extend,
    )
    return bytes(out)


def test_the_signed_get_streams_the_image_and_it_decrypts(store, tls, container):
    plaintext, _stream, source = container
    assert _decrypt(store, source, image.tls_context(str(tls[0]))) == plaintext
    (request,) = store.requests
    assert request == {
        "path": SIGNED_PATH,
        "range": None,
    }  # the signed query reached the store intact


def test_a_dropped_connection_resumes_from_the_next_byte(store, tls, container):
    """Two drops mid-body: two Range resumes, each from exactly the bytes stage 0 had, and the whole
    stream still decrypts under the running ciphertext digest and the AEAD."""
    plaintext, stream, source = container
    store.drops = [3_000_000, 2_500_000]
    assert _decrypt(store, source, image.tls_context(str(tls[0]))) == plaintext
    assert [r["range"] for r in store.requests][0] is None
    starts = [int(r["range"][6:-1]) for r in store.requests[1:]]
    assert len(starts) == 2 and 0 < starts[0] < starts[1] < len(stream)
    assert all(r["path"] == SIGNED_PATH for r in store.requests)


def test_more_drops_than_resumes_is_image_fetch_failed(store, tls, container):
    _plaintext, _stream, source = container
    store.drops = [1_500_000] * (image.FETCH_RESUMES + 1)
    with pytest.raises(Refusal) as refused:
        _decrypt(store, source, image.tls_context(str(tls[0])))
    assert refused.value.code == "image_fetch_failed"
    assert len(store.requests) == 1 + image.FETCH_RESUMES
    assert [r["range"] is None for r in store.requests] == [True, False, False, False]


def test_a_drop_before_the_first_read_restarts_the_plain_get(store, tls, container):
    """Nothing reached the decrypter yet (stage 0 reads 1 MiB at a time): the retry is the plain GET from
    byte 0, answered 200, not a Range."""
    plaintext, _stream, source = container
    store.drops = [100_000]
    assert _decrypt(store, source, image.tls_context(str(tls[0]))) == plaintext
    assert [r["range"] for r in store.requests] == [None, None]


@pytest.mark.parametrize(
    "change",
    [
        {"change_etag_on_resume": True},  # another object version
        {"skew": 1},  # not the next byte
        {"skew": -1},
        {"ignore_range": True},  # a 200 from the start again
    ],
    ids=["another-etag", "skipped-byte", "repeated-byte", "range-ignored"],
)
def test_a_resume_is_the_next_byte_of_the_same_object(store, tls, container, change):
    _plaintext, _stream, source = container
    store.drops = [
        3_000_000
    ]  # past the first 1 MiB read, so stage 0 resumes with Range
    for name, value in change.items():
        setattr(store, name, value)
    with pytest.raises(Refusal) as refused:
        _decrypt(store, source, image.tls_context(str(tls[0])))
    assert refused.value.code == "image_fetch_failed"
    assert len(store.requests) == 2


def test_no_redirect_is_followed(store, tls, container):
    _plaintext, _stream, source = container
    store.redirect = True
    with pytest.raises(Refusal) as refused:
        _decrypt(store, source, image.tls_context(str(tls[0])))
    assert refused.value.code == "image_fetch_failed"
    assert len(store.requests) == 1


def test_the_proxy_environment_is_ignored(store, tls, container, monkeypatch):
    plaintext, _stream, source = container
    for name in ("HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")  # nothing listens there
    assert _decrypt(store, source, image.tls_context(str(tls[0]))) == plaintext


@pytest.mark.skipif(
    not Path(image.SYSTEM_CA_BUNDLE).is_file(), reason="no system CA bundle here"
)
def test_stage0_trusts_the_public_cas_only(store, tls, container, monkeypatch):
    """The fetch's context is the system CA bundle, loaded by path: a store behind a private CA is
    refused before any byte, and SSL_CERT_FILE/SSL_CERT_DIR cannot add one.
    """
    _plaintext, _stream, source = container
    monkeypatch.setenv("SSL_CERT_FILE", str(tls[0]))
    monkeypatch.setenv("SSL_CERT_DIR", str(tls[0].parent))
    with pytest.raises(Refusal) as refused:
        _decrypt(store, source, image.tls_context())
    assert refused.value.code == "image_fetch_failed"
    assert store.requests == []


def test_no_stage0_build_or_setting_names_a_store_ca():
    """The service builds the fetch context with no argument (the system bundle), the settings carry no
    image CA, and the image root requires the bundle the fetch trusts."""
    import inspect

    import yaml

    assert service.Hooks().tls_context is image.tls_context
    assert inspect.signature(image.tls_context).parameters["cafile"].default == (
        "/etc/ssl/certs/ca-certificates.crt"
    )
    assert "self.hooks.tls_context()" in inspect.getsource(service.Stage0._populate)
    assert "image_ca_path" not in service.SETTINGS_KEYS
    role = REPO_ROOT / "ansible/guest/roles/owner-vm-stage0"
    tasks = yaml.safe_load((role / "tasks/main.yml").read_text())
    (policy,) = [t for t in tasks if t["name"] == "Write the stage-0 allowlist policy"]
    assert (
        image.SYSTEM_CA_BUNDLE
        in policy["vars"]["owner_vm_stage0_policy"]["required_files"]
    )
    defaults = yaml.safe_load((role / "defaults/main.yml").read_text())
    assert "ca-certificates" in defaults["owner_vm_stage0_packages"]
    for path in (
        REPO_ROOT / "ansible/guest/playbooks/owner-vm-stage0.yml",
        role / "tasks/main.yml",
        REPO_ROOT / "guest-tools/scripts/cpu-build-identity.py",
        REPO_ROOT / "guest-tools/scripts/owner-vm-stage0-gcp-predict.py",
    ):
        text = path.read_text()
        assert "owner_vm_image_ca_src" not in text and "image-ca.pem" not in text, path


def test_a_fetch_logs_no_url_or_query_string(store, tls, container, caplog):
    """httpx logs each request's full URL at INFO, which would put the signed image URL
    (X-Goog-Signature) in stage 0's journal on every GET and Range resume. Stage 0's logging configuration keeps httpx and httpcore at
    WARNING: a fetch with a resume then logs nothing that names the URL, its path or its query string. The
    control shows the line httpx writes without it."""
    import logging

    plaintext, _stream, source = container
    query = SIGNED_PATH.split("?", 1)[1]
    loggers = [logging.getLogger(name) for name in service.QUIET_LOGGERS]
    saved = [logger.level for logger in loggers]
    try:
        for logger in loggers:
            logger.setLevel(logging.NOTSET)
        with caplog.at_level(logging.INFO):
            _decrypt(store, source, image.tls_context(str(tls[0])))
        assert any("X-Goog-Signature" in r.getMessage() for r in caplog.records)
        caplog.clear()
        store.requests.clear()
        service.configure_logging()  # what main() runs first
        assert all(logger.level == logging.WARNING for logger in loggers)
        store.drops = [3_000_000]  # a Range resume too
        with caplog.at_level(logging.DEBUG):
            assert _decrypt(store, source, image.tls_context(str(tls[0]))) == plaintext
        assert len(store.requests) == 2 and store.requests[1]["range"] is not None
        logged = "\n".join(
            f"{record.name} {record.getMessage()}" for record in caplog.records
        )
        for secret in ("X-Goog-", query, "image.ciphertext", "127.0.0.1"):
            assert secret not in logged, secret
    finally:
        for logger, level in zip(loggers, saved):
            logger.setLevel(level)


def test_main_configures_the_quiet_loggers_before_anything_runs():
    import inspect

    source = inspect.getsource(service.main)
    assert source.count("configure_logging()") == 1
    assert "basicConfig" not in source
    assert source.index("configure_logging()") < source.index("relocate_main")
    assert service.QUIET_LOGGERS == ("httpx", "httpcore")
