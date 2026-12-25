# Models and datasets from Hugging Face go to the large disk.
export HF_HOME="${HF_HOME:-/cache}"
# vLLM has to be told that the GPU runs in confidential mode.
export VLLM_CONFIDENTIAL_COMPUTE="${VLLM_CONFIDENTIAL_COMPUTE:-1}"
