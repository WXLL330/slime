#!/usr/bin/env bash
# Disaggregated 4+4 GPU MiniCPM5 GRPO. See MiniCPM5.md for the patched runtime.
set -euo pipefail
umask 077
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export RUN_ROOT=${RUN_ROOT:-$here/../../output/minicpm5-mxfp8-$(date -u +%Y%m%d-%H%M%S)-$$}
mkdir -p "$RUN_ROOT"
RUN_ROOT=$(realpath "$RUN_ROOT")
export SLIME_MXFP8_AUDIT="$RUN_ROOT/precision"
mkdir "$SLIME_MXFP8_AUDIT"
for fix in "$here/../../docker/patch/latest/sglang-paused-post-process.patch" "$here/minicpm5-mxfp8-audit.patch"; do
    if ! patch -d "${SGLANG_PYTHON_DIR:?}/.." -s --force -p1 -R --dry-run < "$fix"; then
        echo "Apply $fix to the private SGLang runtime before launching" >&2
        exit 1
    fi
done
export HF_CHECKPOINT=${HF_CHECKPOINT:-/workspace/hf_models/MiniCPM5-15B-A2.5B-MXFP8}
export LOAD_CHECKPOINT=${LOAD_CHECKPOINT:-/workspace/hf_models/MiniCPM5-15B-A2.5B}
export NUM_ROLLOUT=${NUM_ROLLOUT:-3}
export ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-4}
export SAMPLES_PER_PROMPT=${SAMPLES_PER_PROMPT:-8}
export SWE_BOOT_RETRIES=${SWE_BOOT_RETRIES:-8}
export WANDB_PROJECT=${WANDB_PROJECT-}
export SAVE_INTERVAL=${SAVE_INTERVAL:-0}
source_data=${PROMPT_DATA:-${DATA_ROOT:-/share/datasets/coding_agent_rl_data/mini}/train-ready.jsonl}
export PROMPT_DATA="$RUN_ROOT/train-no-000818.jsonl"
python - "$source_data" <<'PY'
import json
import os
import sys
from pathlib import Path

cfg = json.loads((Path(os.environ["HF_CHECKPOINT"]) / "config.json").read_text())
quant = cfg.get("quantization_config", {})
if quant.get("quant_method") != "mxfp8" or quant.get("weight_block_size") != [1, 32]:
    raise ValueError("Expected an MXFP8 1x32 rollout checkpoint")
lines = Path(sys.argv[1]).read_text().splitlines()
kept = [line for line in lines if line and not json.loads(line)["metadata"]["instance_id"].endswith("000818")]
Path(os.environ["PROMPT_DATA"]).write_text("\n".join(kept) + "\n")
print(f"Training tasks: {len(kept)} of {len(lines)} after excluding 000818")
PY
# Ray allocates half this budget to the manager. Allow its 30s drain plus sandbox cleanup.
bash "$here/run_minicpm5_15b_fully_async_8gpu.sh" \
    --rollout-cleanup-timeout 120 \
    --bf16 --transformer-impl transformer_engine --fp8-format e4m3 --fp8-recipe mxfp8 \
    --custom-config-path "$here/configs/minicpm5_15b_mxfp8.yaml" \
    --sglang-fp8-gemm-backend flashinfer_cutlass "$@"
python "$here/mxfp8_audit.py"
