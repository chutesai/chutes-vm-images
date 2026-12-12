"""chutes-agent: the in-guest agent of the Chutes confidential guests.

The CPU, storage, metadata and GPU guests run it as ``chutes-agent.service``. On boot the agent
attests the guest to the Chutes validator (a TDX quote or SEV-SNP report bound to the guest's TLS
key, plus a CPU benchmark) and registers it. A Model A guest (a Google Cloud Confidential VM)
registers with the one-use enrollment voucher from its instance metadata; a Model B guest (started
by the host launcher on a miner's L0 host) registers with its one-use launch reservation; GPU
guests register through the measured GPU registrar (gpu_registrar.py). The agent then holds an
agent-initiated control channel (channel.py) over which the validator dispatches deploy and stop
commands that the container runner (runner.py) executes, and re-attests on a fixed interval.

The BYOVM images carry the package with that service masked: their guest service
(``src/chutes-vm-guest``) imports some of its modules (registration, the network-policy checks
and, on the GPU image, the GPU boot gate, device checks and owner evidence).
"""

__version__ = "0.1.0"
