"""ChuteFS storage node: the storage service of the storage guest.

It:
  - serves model files and objects over TLS with its attested certificate (clients pin it against
    the certificate the validator recorded for this node; callers are authorised by validator
    grants and capabilities),
  - stores everything on a persistent, attestation-keyed LUKS data volume the host sees only as
    ciphertext (opened by chutes_storage_node.volume_setup before this service starts),
  - seals format-4 objects at rest with a per-volume key released only after a fresh quote
    (chutes_storage_node.crypto, container CFS6); format-5 objects arrive sealed by the client (CFS7)
    and are stored and served as they are,
  - announces its holdings and free disk to the validator (chutes_storage_node.tracker).
"""
