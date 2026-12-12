"""chutes-provision: the owner-access provisioning service of Chutes confidential guests.

After the owner's client verifies the guest's attestation (for example with chutes-attest) and pins
its TLS key, it sends the owner's SSH public key (and optional secrets) to this service over that
attested channel. TLS terminates with the guest's attestation key, so the host cannot intercept the
exchange. The service accepts a request only with a provisioning token signed by the Chutes
validator and bound to this guest. One provision per boot unless the image enables re-provisioning.
"""

__all__ = ["ProvisionConfig", "verify_provision_token", "TokenError"]

from chutes_provision.config import ProvisionConfig
from chutes_provision.token import TokenError, verify_provision_token
