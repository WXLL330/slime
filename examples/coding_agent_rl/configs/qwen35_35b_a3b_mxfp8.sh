# Sourced by run_qwen35_35b_a3b_fully_async_8xPro6000.sh: MXFP8 W8A8 training and rollout.
# Prepare the rollout checkpoint once before launching (no automatic conversion):
# python tools/convert_hf_to_fp8.py --strategy mxfp8 \
#   --model-dir /workspace/hf_models/Qwen3.5-35B-A3B-FP8-Dequant \
#   --save-dir /workspace/hf_models/Qwen3.5-35B-A3B-FP8-Dequant-MXFP8
BF16_HF_CKPT=${BF16_HF_CKPT:-/workspace/hf_models/Qwen3.5-35B-A3B-FP8-Dequant}
MXFP8_HF_CKPT=${MXFP8_HF_CKPT:-/workspace/hf_models/Qwen3.5-35B-A3B-FP8-Dequant-MXFP8}
HF_CHECKPOINT=${HF_CHECKPOINT:-$MXFP8_HF_CKPT}
LOAD_CHECKPOINT=${LOAD_CHECKPOINT:-$BF16_HF_CKPT}
# Full recompute re-quantizes weights during backward; retaining every layer's
# row/column MXFP8 weight cache exhausts 96 GiB GPUs on long agent sequences.
PRECISION_ARGS=(--bf16 --transformer-impl transformer_engine --fp8-format e4m3 --fp8-recipe mxfp8
    --custom-config-path "$SLIME_DIR/examples/coding_agent_rl/configs/qwen35_35b_a3b_mxfp8.yaml")
# Checkpoint quantization_config drives SGLang loading and MXFP8 weight synchronization.
PRECISION_SGLANG_ARGS=(--sglang-fp8-gemm-backend flashinfer_cutlass --sglang-moe-runner-backend triton)
