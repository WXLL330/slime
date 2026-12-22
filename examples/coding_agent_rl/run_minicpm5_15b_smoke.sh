#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/models/minicpm5-15B-A2.5B.sh
HF_CHECKPOINT=${HF_CHECKPOINT:-/workspace/hf_models/MiniCPM5-15B-A2.5B}
export CUDA_DEVICE_MAX_CONNECTIONS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NCCL_SOCKET_IFNAME=eth0 GLOO_SOCKET_IFNAME=eth0
export PYTHONPATH="${SGLANG_PYTHON_DIR:?Set the patched SGLang python directory}:$PWD:${MEGATRON_DIR:-/root/Megatron-LM}"
if [[ -n ${REPLAY:-} ]]; then
    ROLLOUT_ARGS=(--rollout-function-path slime.rollout.forge_load.generate_rollout --load-forge-rollout-data "$REPLAY")
else
    : "${E2B_API_URL:?}" "${E2B_SANDBOX_URL:?}" "${E2B_API_KEY:?}" "${SLIME_AGENT_CC_NATIVE_TARBALL:?}"
    export SWE_SANDBOX_PROVIDER=e2b SWE_AGENT=claude_code SWE_BOOT_CONCURRENCY=1
    export SWE_E2B_PREPULL_TIMEOUT_SEC=${SWE_E2B_PREPULL_TIMEOUT_SEC:-900}
    export SLIME_AGENT_SANDBOX_IMAGE_METADATA_KEY=df-sandbox/image SLIME_AGENT_E2B_SANDBOX_SIZE=2
    export ADAPTER_PUBLIC_HOST=${ADAPTER_PUBLIC_HOST:-$(hostname -I | awk '{print $1}')} ADAPTER_PORT=0
    export SWE_AGENT_TIME_BUDGET_SEC=240 SWE_EVAL_TIMEOUT_SEC=180
    export SLIME_AGENT_CC_EXTRA_ARGS='--tools Bash,Read,Edit,Write,Glob,Grep --disable-slash-commands'
    export SLIME_AGENT_CC_EXTRA_ENVS='{"CLAUDE_CODE_MAX_CONTEXT_TOKENS":"32768","CLAUDE_CODE_MAX_OUTPUT_TOKENS":"8192"}'
    ROLLOUT_ARGS=(--custom-generate-function-path examples.coding_agent_rl.generate.generate
        --data-source-path examples.coding_agent_rl.e2b_data_source.E2BDataSource
        --apply-chat-template-kwargs '{"enable_thinking":false}')
fi

# Local Ray workers inherit the environment. Keep credentials out of CLI arguments and HTTP request logs.
python -u -c '
import logging, ray, runpy

def quiet_http():
    logging.getLogger("httpx").setLevel(logging.WARNING)

ray.init(address="local", num_cpus=16, object_store_memory=3 * 1024**3, include_dashboard=False,
         runtime_env={"worker_process_setup_hook": quiet_http})
runpy.run_path("train.py", run_name="__main__")
' "${MODEL_ARGS[@]}" "${ROLLOUT_ARGS[@]}" \
    --actor-num-nodes 1 --actor-num-gpus-per-node 4 --num-gpus-per-node 8 \
    --rollout-num-gpus 2 --rollout-num-gpus-per-engine 2 \
    --hf-checkpoint "$HF_CHECKPOINT" --load "$HF_CHECKPOINT" \
    --prompt-data "${PROMPT_DATA:?Set the task JSONL}" --input-key prompt --label-key label --metadata-key metadata \
    --num-rollout 1 --rollout-batch-size 1 --n-samples-per-prompt 2 \
    --global-batch-size 2 --num-steps-per-rollout 1 --micro-batch-size 1 \
    --rollout-max-context-len 32768 --rollout-max-response-len 8192 \
    --rollout-temperature 1 --rollout-top-p 0.95 --rollout-stop-token-ids 1 130073 \
    --tensor-model-parallel-size 2 --pipeline-model-parallel-size 1 --sequence-parallel \
    --expert-model-parallel-size 4 --expert-tensor-parallel-size 1 \
    --recompute-granularity full --recompute-method uniform --recompute-num-layers 1 \
    --use-dynamic-batch-size --max-tokens-per-gpu 16384 --log-probs-chunk-size 1024 \
    --pg-loss-type reinforce --disable-grpo-std-normalization --calculate-per-token-loss \
    --advantage-estimator grpo --kl-loss-coef 0 --kl-coef 0 --entropy-coef 0 \
    --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98 \
    --optimizer-cpu-offload --optimizer-offload-fraction 1 --overlap-cpu-optimizer-d2h-h2d \
    --use-precision-aware-optimizer --use-stateless-adam --no-save-optim \
    --sglang-server-concurrency 2 --sglang-max-running-requests 2 --sglang-mem-fraction-static 0.65 \
    --sglang-context-length 32768 --sglang-attention-backend triton --sglang-moe-runner-backend triton \
    --sglang-disable-shared-experts-fusion --sglang-cuda-graph-max-bs-decode 2 --sglang-chunked-prefill-size 4096 \
    --sglang-tool-call-parser minicpm5 --sglang-reasoning-parser qwen3 \
    --attention-dropout 0 --hidden-dropout 0 --accumulate-allreduce-grads-in-fp32 \
    --attention-softmax-in-fp32 --attention-backend flash "$@"
