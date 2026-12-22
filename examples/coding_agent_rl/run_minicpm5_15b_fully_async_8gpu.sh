#!/usr/bin/env bash
# Single node, BF16 GRPO. Four Megatron ranks and two TP2 SGLang engines.
set -euo pipefail

# Paths and rollout schedule
SLIME_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$SLIME_DIR"
HF_CHECKPOINT=${HF_CHECKPOINT:-/workspace/hf_models/MiniCPM5-15B-A2.5B}
DATA_ROOT=${DATA_ROOT:-/share/datasets/coding_agent_rl_data/mini}
RUN_ROOT=${RUN_ROOT:-$SLIME_DIR/output/minicpm5-$(date -u +%Y%m%d-%H%M%S)-$$}
LOG_ROOT=${LOG_ROOT:-$RUN_ROOT}
PROMPT_DATA=${PROMPT_DATA:-$DATA_ROOT/train-ready.jsonl}
NUM_ROLLOUT=${NUM_ROLLOUT:-100}
ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-4}
SAMPLES_PER_PROMPT=${SAMPLES_PER_PROMPT:-8}
GLOBAL_BATCH_SIZE=$((ROLLOUT_BATCH_SIZE * SAMPLES_PER_PROMPT))

# Single-node GPU allocation and generation limits
ACTOR_NUM_NODES=1
ACTOR_GPUS_PER_NODE=${ACTOR_GPUS_PER_NODE:-4}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
ROLLOUT_NUM_GPUS=${ROLLOUT_NUM_GPUS:-4}
ROLLOUT_GPUS_PER_ENGINE=${ROLLOUT_GPUS_PER_ENGINE:-2}
SERVER_CONCURRENCY=${SERVER_CONCURRENCY:-16}
MAX_CONTEXT_LEN=${MAX_CONTEXT_LEN:-147456}
MAX_RESPONSE_LEN=${MAX_RESPONSE_LEN:-65536}
FLUSH_CACHE_INTERVAL=${FLUSH_CACHE_INTERVAL:-3}
SAVE_INTERVAL=${SAVE_INTERVAL:-5}
WANDB_PROJECT=${WANDB_PROJECT-coding-agent-rl}

# Local Ray and worker environment
export WANDB_HTTPS_PROXY=${WANDB_HTTPS_PROXY:-${https_proxy:-${HTTPS_PROXY:-}}}
export WANDB_CONSOLE=off
unset http_proxy HTTP_PROXY https_proxy HTTPS_PROXY ALL_PROXY all_proxy RAY_ADDRESS
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="${SGLANG_PYTHON_DIR:?Set the patched SGLang python directory}:$SLIME_DIR:${MEGATRON_DIR:-/root/Megatron-LM}"
export CUDA_DEVICE_MAX_CONNECTIONS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export GOMAXPROCS=${GOMAXPROCS:-2}
SOCKET_IFNAME=${SOCKET_IFNAME:-eth0}
export GLOO_SOCKET_IFNAME=$SOCKET_IFNAME NCCL_SOCKET_IFNAME=$SOCKET_IFNAME TP_SOCKET_IFNAME=$SOCKET_IFNAME

# E2B sandbox and task budgets
: "${E2B_API_URL:?}" "${E2B_SANDBOX_URL:?}" "${E2B_API_KEY:?}"
export SWE_SANDBOX_PROVIDER=e2b SWE_AGENT=${SWE_AGENT:-claude_code} SWE_TRAIN_PROTOCOL=${SWE_TRAIN_PROTOCOL:-scaleswe}
export SWE_TRACE_DIR=${SWE_TRACE_DIR-$LOG_ROOT/traces}
export SWE_E2B_PREPULL_TIMEOUT_SEC=${SWE_E2B_PREPULL_TIMEOUT_SEC:-900}
export SLIME_AGENT_SANDBOX_IMAGE_METADATA_KEY=${SLIME_AGENT_SANDBOX_IMAGE_METADATA_KEY:-df-sandbox/image}
export SLIME_AGENT_E2B_SANDBOX_SIZE=${SLIME_AGENT_E2B_SANDBOX_SIZE:-2}
export SWE_BOOT_CONCURRENCY=${SWE_BOOT_CONCURRENCY:-8}
export SWE_AGENT_TIME_BUDGET_SEC=${SWE_AGENT_TIME_BUDGET_SEC:-1800}
export SWE_EVAL_TIMEOUT_SEC=${SWE_EVAL_TIMEOUT_SEC:-600}
export SWE_ROLLOUT_GUARD_SEC=${SWE_ROLLOUT_GUARD_SEC:-0}
export SLIME_FORK_MERGE_MAX_RESPONSE_TOKENS=${SLIME_FORK_MERGE_MAX_RESPONSE_TOKENS:-0}

# Agent CLIs and adapter
export SLIME_AGENT_CC_NATIVE_TARBALL=${SLIME_AGENT_CC_NATIVE_TARBALL-/workspace/misc/anthropic-ai-claude-code-linux-x64-2.1.295.tgz}
export SLIME_AGENT_CC_MAX_COMPACTIONS=${SLIME_AGENT_CC_MAX_COMPACTIONS:-2}
export SLIME_AGENT_CC_COMPACT_PCT=${SLIME_AGENT_CC_COMPACT_PCT:-80}
export SLIME_AGENT_CODEX_MAX_COMPACTIONS=${SLIME_AGENT_CODEX_MAX_COMPACTIONS:--3}
export SLIME_AGENT_CODEX_CONTEXT_WINDOW=${SLIME_AGENT_CODEX_CONTEXT_WINDOW:-$MAX_CONTEXT_LEN}
export SLIME_AGENT_CODEX_COMPACT_TOKEN_LIMIT=${SLIME_AGENT_CODEX_COMPACT_TOKEN_LIMIT:-$((MAX_CONTEXT_LEN * 70 / 100))}
export ADAPTER_BIND_HOST=0.0.0.0 ADAPTER_PUBLIC_HOST=${ADAPTER_PUBLIC_HOST:-$(hostname -I | awk '{print $1}')}
# Each distributed rollout worker can bind independently, including after recovery.
export ADAPTER_PORT=${ADAPTER_PORT:-0}
export SLIME_AGENT_CC_EXTRA_ARGS=${SLIME_AGENT_CC_EXTRA_ARGS:-'--tools Bash,Read,Edit,Write,Glob,Grep --disable-slash-commands'}
# Leave SWE_CC_PROMPT unset to use the default in swe.py.
export SWE_CC_PROMPT
export MAX_CONTEXT_LEN MAX_RESPONSE_LEN
SLIME_AGENT_CC_EXTRA_ENVS=$(python - <<'PY'
import json, os
settings = {
    "CLAUDE_CODE_MAX_OUTPUT_TOKENS": os.environ["MAX_RESPONSE_LEN"],
    "CLAUDE_CODE_MAX_CONTEXT_TOKENS": os.environ["MAX_CONTEXT_LEN"],
}
if pct := os.environ["SLIME_AGENT_CC_COMPACT_PCT"]:
    settings["CLAUDE_AUTOCOMPACT_PCT_OVERRIDE"] = pct
if limit := os.environ.get("SLIME_AGENT_CC_MAX_COMPACTIONS"):
    settings["CLAUDE_AUTOCOMPACT_MAX_OVERRIDE"] = limit
settings.update(json.loads(os.environ.get("SLIME_AGENT_CC_EXTRA_ENVS", "{}")))
print(json.dumps(settings))
PY
)
export SLIME_AGENT_CC_EXTRA_ENVS

# Check the CLI archives required by the selected dataset.
test -s "$PROMPT_DATA"
AGENTS=$(python - "$PROMPT_DATA" <<'PY'
import json, os, sys
with open(sys.argv[1]) as stream:
    agents = {json.loads(line).get("metadata", {}).get("agent", os.environ["SWE_AGENT"]) for line in stream if line.strip()}
if not agents or agents - {"codex", "claude_code"}:
    raise ValueError(f"Invalid coding-agent selection: {agents}")
print(" ".join(sorted(agents)))
PY
)
for agent in $AGENTS; do
    if [[ $agent == claude_code ]]; then
        if [[ -n ${SLIME_AGENT_CC_NATIVE_TARBALL:-} ]]; then
            test -s "$SLIME_AGENT_CC_NATIVE_TARBALL"
        else
            test -s "${SLIME_AGENT_NODE_TARBALL:?Set the Node runtime archive or use a native CLI archive}"
            test -s "${SLIME_AGENT_CC_TARBALL:?Set the Claude Code npm archive or use a native CLI archive}"
        fi
    else
        if [[ -n ${SLIME_AGENT_CODEX_NATIVE_TARBALL:-} ]]; then
            test -s "$SLIME_AGENT_CODEX_NATIVE_TARBALL"
        else
            test -s "${SLIME_AGENT_NODE_TARBALL:?Set the Node runtime archive or use a native CLI archive}"
            test -s "${SLIME_AGENT_CODEX_TARBALL:?Set the Codex npm archive or use a native CLI archive}"
        fi
    fi
done

umask 077
mkdir -p "$RUN_ROOT" "$LOG_ROOT"

# Model and optional training arguments
source "$SLIME_DIR/scripts/models/minicpm5-15B-A2.5B.sh"
DURATION_ARGS=(--num-epoch 1)
if [[ -n $NUM_ROLLOUT ]]; then
    DURATION_ARGS=(--num-rollout "$NUM_ROLLOUT")
fi
MAX_RUNNING_REQUESTS=${MAX_RUNNING_REQUESTS-8}
SGLANG_CAPACITY_ARGS=()
if [[ -n ${MAX_RUNNING_REQUESTS:-} ]]; then
    SGLANG_CAPACITY_ARGS+=(--sglang-max-running-requests "$MAX_RUNNING_REQUESTS")
fi
if [[ ${ENABLE_HICACHE:-0} == 1 ]]; then
    SGLANG_CAPACITY_ARGS+=(--sglang-enable-hierarchical-cache --sglang-hicache-ratio "${HICACHE_RATIO:-2}"
        --sglang-hicache-mem-layout page_first_direct --sglang-hicache-io-backend direct)
fi
TRACKING_ARGS=()
CHECKPOINT_ARGS=()
if (( SAVE_INTERVAL > 0 )); then
    CHECKPOINT_ARGS=(--save "$RUN_ROOT/checkpoints" --save-interval "$SAVE_INTERVAL")
fi
if [[ -n ${WANDB_PROJECT:-} ]]; then
    TRACKING_ARGS=(--use-wandb --wandb-mode online --wandb-project "$WANDB_PROJECT"
        --wandb-group "${WANDB_NAME:-minicpm5-15b-grpo-144k-64k}" --disable-wandb-random-suffix --wandb-dir "$LOG_ROOT")
    if [[ -n ${WANDB_ENTITY:-} ]]; then
        TRACKING_ARGS+=(--wandb-team "$WANDB_ENTITY")
    fi
fi
STORAGE_ARGS=(--rollout-data-transport "${ROLLOUT_DATA_TRANSPORT:-object-store}")
if [[ ${ROLLOUT_DATA_TRANSPORT:-object-store} == straw ]]; then
    STORAGE_ARGS+=(--rollout-data-dir "$RUN_ROOT/rollout_data" --rollout-queue-online-gc
        --rollout-storage-profile "${ROLLOUT_STORAGE_PROFILE:-local}")
    if [[ -n ${ROLLOUT_STORAGE_DECLARATION:-} ]]; then
        STORAGE_ARGS+=(--rollout-storage-declaration "$ROLLOUT_STORAGE_DECLARATION")
    fi
fi

# Local Ray workers inherit the environment. Keep credentials out of CLI arguments and HTTP request logs.
python -u -c '
import logging, ray, runpy

def quiet_http():
    logging.getLogger("httpx").setLevel(logging.WARNING)

ray.init(address="local", num_cpus=16, object_store_memory=3 * 1024**3, include_dashboard=False,
         runtime_env={"worker_process_setup_hook": quiet_http})
runpy.run_path("train.py", run_name="__main__")
' \
    --actor-num-nodes "$ACTOR_NUM_NODES" --actor-num-gpus-per-node "$ACTOR_GPUS_PER_NODE" \
    --num-gpus-per-node "$GPUS_PER_NODE" --rollout-num-gpus "$ROLLOUT_NUM_GPUS" \
    "${MODEL_ARGS[@]}" \
    --hf-checkpoint "$HF_CHECKPOINT" --load "${LOAD_CHECKPOINT:-$HF_CHECKPOINT}" \
    "${CHECKPOINT_ARGS[@]}" \
    --rollout-function-path slime.rollout.fully_async_rollout.generate_rollout_fully_async \
    --fully-async-group-prefetch-factor "${GROUP_PREFETCH_FACTOR:-1}" \
    --custom-generate-function-path examples.coding_agent_rl.generate.generate \
    --data-source-path examples.coding_agent_rl.e2b_data_source.E2BDataSource \
    --prompt-data "$PROMPT_DATA" --input-key prompt --label-key label --metadata-key metadata \
    --rollout-shuffle --apply-chat-template-kwargs '{"enable_thinking":false}' \
    "${DURATION_ARGS[@]}" --rollout-batch-size "$ROLLOUT_BATCH_SIZE" --n-samples-per-prompt "$SAMPLES_PER_PROMPT" \
    --global-batch-size "$GLOBAL_BATCH_SIZE" --num-steps-per-rollout 1 --micro-batch-size 1 \
    --rollout-max-context-len "$MAX_CONTEXT_LEN" --rollout-max-response-len "$MAX_RESPONSE_LEN" \
    --rollout-temperature 1 --rollout-top-p 0.95 --rollout-stop-token-ids 1 130073 \
    --use-tis --tis-clip 2 --tis-clip-low 0 \
    --partial-rollout --flush-cache-interval "$FLUSH_CACHE_INTERVAL" \
    --tensor-model-parallel-size "${TP_SIZE:-2}" --pipeline-model-parallel-size 1 \
    --context-parallel-size "${CP_SIZE:-2}" --sequence-parallel \
    --expert-model-parallel-size 4 --expert-tensor-parallel-size 1 \
    --recompute-granularity full --recompute-method uniform --recompute-num-layers 1 \
    --use-dynamic-batch-size --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU:-16384}" --log-probs-chunk-size 1024 \
    --pg-loss-type reinforce --disable-grpo-std-normalization --calculate-per-token-loss \
    --advantage-estimator grpo --kl-loss-coef 0 --kl-coef 0 --entropy-coef 0 \
    --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98 \
    --optimizer-cpu-offload --optimizer-offload-fraction 1 --overlap-cpu-optimizer-d2h-h2d \
    --use-precision-aware-optimizer --use-stateless-adam --no-save-optim \
    --rollout-num-gpus-per-engine "$ROLLOUT_GPUS_PER_ENGINE" \
    --router-policy "${ROUTER_POLICY:-cache_aware}" \
    --sglang-server-concurrency "$SERVER_CONCURRENCY" "${SGLANG_CAPACITY_ARGS[@]}" \
    --sglang-mem-fraction-static "${SGLANG_MEM_FRACTION:-0.65}" --sglang-context-length "$MAX_CONTEXT_LEN" \
    --sglang-attention-backend triton --sglang-moe-runner-backend triton \
    --sglang-disable-shared-experts-fusion --sglang-cuda-graph-max-bs-decode 8 --sglang-chunked-prefill-size 4096 \
    --sglang-tool-call-parser minicpm5 --sglang-reasoning-parser qwen3 \
    --attention-dropout 0 --hidden-dropout 0 --accumulate-allreduce-grads-in-fp32 \
    --attention-softmax-in-fp32 --attention-backend flash \
    "${STORAGE_ARGS[@]}" "${TRACKING_ARGS[@]}" "$@"
