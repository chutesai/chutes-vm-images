# Reference owner GPU VM application

A minimal application for a GPU owner image. It uses Python's standard library and the image's
CUDA driver; it installs no CUDA toolkit, Torch or CuPy. A real application ships its own runtime
in its application directory.

## Build

Give the GPU owner image build (`gpu-artifact-workflow.py build --owner-vm`, described in
[docs/building-images.md](../../docs/building-images.md#gpu-owner-image) and [docs/cpu-byovm.md](../../docs/cpu-byovm.md))
these two options; it imports `gpu/` into `/opt/application`:

```bash
--application-dir "$PWD/examples/byovm/gpu" --application-entrypoint /opt/application/owner-demo
```

Then measure, sign, register, upload and publish it as an owner VM artifact
([docs/cpu-byovm.md](../../docs/cpu-byovm.md)), and launch it on a GPU profile and shape the platform
contract publishes. It is an owner artifact and never replaces the managed GPU image.

## Use

`owner-demo` serves `/healthz` on port 8080, which the owner reaches over the VM's WireGuard
interface (`wg0`). Over the owner's SSH connection, run:

```sh
timeout 30 python3 /opt/application/gpu_probe.py
```

The probe allocates four bytes on the GPU, runs a CUDA kernel that adds one to 41 and checks that
the result copied back is 42. It does not reset the GPU or verify attestation: the TDX, NVIDIA
evidence and placement checks run before the owner gets access.
