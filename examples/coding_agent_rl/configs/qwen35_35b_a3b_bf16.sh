# Sourced by run_qwen35_35b_a3b_fully_async_8xPro6000.sh: BF16 training and rollout.
BF16_HF_CKPT=${BF16_HF_CKPT:-/workspace/hf_models/Qwen3.5-35B-A3B-FP8-Dequant}
HF_CHECKPOINT=${HF_CHECKPOINT:-$BF16_HF_CKPT}
LOAD_CHECKPOINT=${LOAD_CHECKPOINT:-$BF16_HF_CKPT}
PRECISION_ARGS=(--bf16 --transformer-impl transformer_engine)
PRECISION_SGLANG_ARGS=()
