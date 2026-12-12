"""Pinned TLS for ChuteFS peers: clients authenticate the storage node; the node authorises callers
by validator artefacts, never by a TLS client certificate.

There is no shared CA: every guest's serving certificate is self-issued and bound into its quote,
and the validator vouches for it (GET /storage/peers/cert/{server_id}). Clients pin that
certificate, so the host can deny service but not intercept.

  - peer_client_ssl_context(peer_cert_pem): trust exactly the peer's vouched certificate. It also
    loads this guest's certificate, but storage nodes request no client certificate and authorize
    callers by validator grants and capabilities (router.py).
  - validator_client_ssl_context(): present this guest's certificate and pin the validator CA.
"""

from __future__ import annotations

import ssl
from typing import Optional


def peer_client_ssl_context(
    cert_path: str, key_path: str, peer_cert_pem: str
) -> ssl.SSLContext:
    """Client context: present our attested cert and trust exactly the peer's, as vouched by the
    validator (GET /storage/peers/cert/{id})."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    # The attested certs are self-issued and have no SAN matching the host IP; pin by cert, not name.
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.load_verify_locations(cadata=peer_cert_pem)
    ctx.load_cert_chain(certfile=cert_path, keyfile=key_path)
    return ctx


def validator_client_ssl_context(
    cert_path: str, key_path: str, ca_path: Optional[str]
) -> Optional[ssl.SSLContext]:
    """Client context for calls to the validator: present our attested cert, pin the validator CA.

    Returns None when no CA is pinned; the caller then uses a default (system-trust) connection.
    """
    if not ca_path:
        return None
    ctx = ssl.create_default_context(cafile=ca_path)
    ctx.load_cert_chain(certfile=cert_path, keyfile=key_path)
    return ctx
