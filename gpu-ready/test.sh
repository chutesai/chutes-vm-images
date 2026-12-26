#!/usr/bin/env bash
# Tries a built image on a machine without a GPU: test.sh IMAGE
set -euo pipefail
image=$1
run() { docker run --rm --network none "$image" "$@"; }

run python -c 'import torch; assert torch.version.cuda == "13.2", torch.version.cuda; print(torch.__version__)'
run pip check
run bash -ec 'for tool in git tmux htop nvtop rsync jq cmake ninja ffmpeg gcc g++ hf; do command -v "$tool"; done'
# A process started by the image and a shell over SSH both have the two settings.
run python -c 'import os; assert (os.environ["HF_HOME"], os.environ["VLLM_CONFIDENTIAL_COMPUTE"]) == ("/cache", "1")'
run env -i bash -c '. /etc/bash.bashrc; test "$HF_HOME $VLLM_CONFIDENTIAL_COMPUTE" = "/cache 1"'
# Without a GPU the check has to say so and fail.
if run gpu-check --count 1; then
  echo "gpu-check passed without a GPU"
  exit 1
fi
docker image inspect "$image" --format 'uncompressed {{.Size}} bytes'
