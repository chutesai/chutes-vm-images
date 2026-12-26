# gpu-ready

The ready-made container image for rented NVIDIA GPUs on [vms.chutes.ai](https://vms.chutes.ai): Ubuntu 24.04 with
Python 3.12, PyTorch and CUDA.

- **PyTorch** 2.16.0 for CUDA 13.2, NumPy, and the Hugging Face client with its `hf` command
- **Tools:** compilers, CMake, git and git-lfs, tmux, htop, nvtop, rsync, curl, wget, jq, nano, vi and ffmpeg
- **`gpu-check`:** a short PyTorch test on every GPU

The machine brings NVIDIA's driver and `nvidia-smi`.

## Use it

```
vms run pytorch --gpu h200 --ttl 3h --egress
```

Connect with `vms ssh` and the container's ID, then check the GPUs:

```
nvidia-smi
gpu-check
```

Models and datasets from Hugging Face go to `/cache`, the machine's large disk (`HF_HOME`). `pip install` works without a
virtual environment. Without a command of its own, the container stays up until the rental ends.

Install vLLM with pip in a virtual environment, because it brings its own version of PyTorch. The image sets
`VLLM_CONFIDENTIAL_COMPUTE=1`, which vLLM needs on a GPU in confidential mode. vLLM's default port, 8000, is taken in a
container on vms.chutes.ai, so give it another one, for example `--port 18080`.

The image also runs elsewhere, with Docker and NVIDIA's container toolkit:

```
docker run --rm --gpus all ghcr.io/chutesai/gpu-ready:torch2.16.0-cuda13.2-1 gpu-check
```

## Build it

```
docker build --tag gpu-ready gpu-ready
gpu-ready/test.sh gpu-ready
```

The second command tries the image and needs no GPU.

Every input is pinned: the base image by its digest, Ubuntu's packages by a date of the snapshot archive (`SNAPSHOT` in the
Dockerfile) and the checksums of its three index files, and Python's packages by their checksums in `requirements.txt`. To
update them, set a new base digest, a new snapshot date and the index files' new checksums. For each of `noble`,
`noble-updates` and `noble-security`, this prints one:

```
curl -fsS https://snapshot.ubuntu.com/ubuntu/DATE/dists/noble/InRelease | sha256sum
```

Then change `requirements.in`, and run in `gpu-ready/`

```
uv pip compile --upgrade --python-version 3.12 --python-platform x86_64-manylinux_2_39 --generate-hashes \
  --only-binary :all: -o requirements.txt requirements.in
```

`.github/workflows/gpu-ready.yml` builds and tries the image for every pull request from a branch of this repository
that changes this directory. A tag `gpu-ready-<version>` on a commit of `main` publishes it as `ghcr.io/chutesai/gpu-ready:<version>`. A published
version never changes.
