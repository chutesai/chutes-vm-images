# The ready-made GPU container image of vms.chutes.ai: Ubuntu 24.04 with Python 3.12, PyTorch, CUDA, the usual tools and
# gpu-check. NVIDIA's driver, nvidia-smi and libcuda come from the machine when the container starts.
#
# Every input is pinned: the base by its digest, Ubuntu's packages by the date of the snapshot archive and the checksums of
# its three index files, and Python's packages by the checksums in requirements.txt (made from requirements.in with uv, see
# README.md).
FROM docker.io/library/ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09

ARG SNAPSHOT=20261225T000000Z

# snapshot.ubuntu.com answers over https only, and the base has no CA certificates, so this step reads it without checking
# the server's certificate. The checksums below fix the three index files, Ubuntu's archive key signs them, and they lead to
# every package's checksum. The image keeps the normal archive as its package source.
RUN set -eu; \
    mkdir /tmp/apt; \
    printf 'Types: deb\nURIs: https://snapshot.ubuntu.com/ubuntu/%s\nSuites: noble noble-updates noble-security\nComponents: main universe multiverse\nSigned-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg\n' \
        "$SNAPSHOT" > /tmp/apt/snapshot.sources; \
    printf 'Dir::Etc::SourceList "/dev/null";\nDir::Etc::SourceParts "/tmp/apt";\nAcquire::https::snapshot.ubuntu.com::Verify-Peer "false";\nAcquire::https::snapshot.ubuntu.com::Verify-Host "false";\n' \
        > /tmp/apt/apt.conf; \
    export APT_CONFIG=/tmp/apt/apt.conf DEBIAN_FRONTEND=noninteractive; \
    apt-get update; \
    printf '%s  /var/lib/apt/lists/snapshot.ubuntu.com_ubuntu_%s_dists_%s_InRelease\n' \
        cdb2f31d809f589719a53c6ad15f255b27569c4059542ada282aaa21b8e164b0 "$SNAPSHOT" noble \
        7e74bb8d8c8cd8aafa9cf95eee1da1b02eaa97a0c242208139b8c8652ccf074f "$SNAPSHOT" noble-updates \
        b6cae57879dd21426c2dd043ea73cb9ac21b9987d345f4ea60cfdda8eb5eac2f "$SNAPSHOT" noble-security \
        | sha256sum --check --strict; \
    apt-get install --yes --no-install-recommends \
        ca-certificates curl wget git git-lfs openssh-client openssh-server rsync \
        tmux htop nvtop procps less nano vim-tiny jq unzip zip \
        build-essential cmake ninja-build pkg-config \
        python-is-python3 python3 python3-dev python3-pip python3-venv \
        ffmpeg libgl1 libglib2.0-0t64; \
    apt-get clean; \
    rm -rf /var/lib/apt/lists/* /tmp/apt /etc/ssh/ssh_host_*

# pip may install into the image's own Python, without a virtual environment.
COPY pip.conf /etc/pip.conf
COPY requirements.txt /usr/local/share/gpu-ready/requirements.txt
RUN pip install --no-cache-dir --require-hashes --no-deps --only-binary :all: --ignore-installed \
        -r /usr/local/share/gpu-ready/requirements.txt

# Models and datasets from Hugging Face go to /cache, the machine's large disk. vLLM gives wrong answers on a GPU in
# confidential mode unless it is told of the mode. An SSH session gets PATH from the image and no other variable, so
# shells read both from a file.
COPY gpu-ready.sh /etc/profile.d/gpu-ready.sh
RUN sed -i '1i . /etc/profile.d/gpu-ready.sh' /etc/bash.bashrc && mkdir -p /cache && chmod 1777 /cache
ENV HF_HOME=/cache VLLM_CONFIDENTIAL_COMPUTE=1
# The last two are pip's folder for commands installed without root: over SSH the user is chutes, and user 1000 is ubuntu.
ENV PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/home/chutes/.local/bin:/home/ubuntu/.local/bin

COPY --chmod=0755 gpu-check /usr/local/bin/gpu-check

LABEL org.opencontainers.image.title="gpu-ready" \
      org.opencontainers.image.description="Ubuntu 24.04 with Python 3.12, PyTorch, CUDA and the usual tools, for a GPU container on vms.chutes.ai." \
      org.opencontainers.image.source="https://github.com/chutesai/chutes-vm-images"

# Without a command of its own, the container stays up and is reached over SSH.
CMD ["sleep", "infinity"]
