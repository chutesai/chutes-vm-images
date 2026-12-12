"""ChuteFS sealing-uniqueness grammar shared by every sealer.

Every sealing attempt draws a fresh 32-byte ``attempt_salt``, stores it immediately after the
container magic, binds it into every frame's associated data and derives the per-attempt HKDF salt
as ``sha256(ATTEMPT_SALT_DOMAIN || placement_salt || attempt_salt)``. Two attempts of one object
generation (one placement salt, which the Chutes validator records) therefore never share an
AES-GCM (subkey, nonce) pair, even for equal-length differing plaintexts, while the placement salt
still binds the generation. The mixed salt is 32 bytes, like the placement salt.

``CONTAINER_MAGICS`` allocates the ChuteFS container magics: ``CFS6`` is the node-sealed container,
``CFS7`` the client-sealed one (``chutefs_v5``). A magic in ``RETIRED_MAGICS`` stays allocated --
it is never re-used for a new format -- but no reader accepts it and no sealer emits it.

Standard library only, so the module stays byte-copyable.
"""

import hashlib
import os

ATTEMPT_SALT_BYTES = 32
ATTEMPT_SALT_DOMAIN = b"chutefs-attempt-salt-v1"

CONTAINER_MAGICS = {
    b"CFS2": "td-v2",
    b"CFS3": "td-v3",
    b"CFS4": "td-v4",
    b"CFS5": "client-v5",
    b"CFS6": "td-v6",
    b"CFS7": "client-v7",
}
# CFS7 is the only format-5 (client-sealed) container.
RETIRED_MAGICS = frozenset({b"CFS2", b"CFS3", b"CFS4", b"CFS5"})


def new_attempt_salt() -> bytes:
    """A fresh random attempt salt; one per sealing attempt, never reused."""
    return os.urandom(ATTEMPT_SALT_BYTES)


def mix_attempt_salt(placement_salt: bytes, attempt_salt: bytes) -> bytes:
    """The per-attempt HKDF salt: ``sha256(ATTEMPT_SALT_DOMAIN || placement || attempt)``."""
    for name, value in (("placement", placement_salt), ("attempt", attempt_salt)):
        if not isinstance(value, bytes) or len(value) != ATTEMPT_SALT_BYTES:
            raise ValueError(f"{name} salt must be exactly {ATTEMPT_SALT_BYTES} bytes")
    return hashlib.sha256(ATTEMPT_SALT_DOMAIN + placement_salt + attempt_salt).digest()
