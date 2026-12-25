"""The measured owner integration of BYOVM images, CPU and GPU (no Podman workload)."""

# The integration contract with the Chutes validator, signed in the artifact's provenance
# (``guest_integration_version``): from 1.1.0 the guest keeps running while the validator does not
# answer, until the heartbeat deadline the validator names.
INTEGRATION_VERSION = "1.1.0"
