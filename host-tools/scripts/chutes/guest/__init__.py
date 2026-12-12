"""Guest launcher for Chutes TEE hosts.

Terms used across this package: the L0 is the Chutes host image; the host agent is the L0 service
that starts guests (not in this repository); a lease is the set of GPUs the Chutes validator
reserved for one guest; the launch claims are the launch parameters the validator signs into the
launch reservation; CC is NVIDIA Confidential Computing mode and PPCIe is Protected PCIe mode.
"""
