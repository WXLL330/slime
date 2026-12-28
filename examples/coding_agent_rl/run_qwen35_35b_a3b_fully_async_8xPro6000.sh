#!/usr/bin/env bash
# Single-Pod Qwen3.5-35B-A3B on 8 RTX PRO 6000 GPUs: 4 training + 4 rollout.
# Training TP=2, CP=2, DP=1, EP=4, expert TP=1; rollout has 2 engines with TP=2.
# PRECISION=bf16 (default) or PRECISION=mxfp8 selects training AND rollout precision.
# Usage: PRECISION=bf16 bash examples/coding_agent_rl/run_qwen35_35b_a3b_fully_async_8xPro6000.sh
#        PRECISION=mxfp8 bash examples/coding_agent_rl/run_qwen35_35b_a3b_fully_async_8xPro6000.sh
set -euo pipefail

SLIME_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
PRECISION=${PRECISION:-bf16}
case "$PRECISION" in
    bf16|mxfp8) source "$SLIME_DIR/examples/coding_agent_rl/configs/qwen35_35b_a3b_${PRECISION}.sh" ;;
    *) echo "PRECISION must be bf16 or mxfp8" >&2; exit 1 ;;
esac
WORK_ROOT=${WORK_ROOT:-/workspace/rl-project/slime_dev/coding_agent_rl_work}
DATA_ROOT=${DATA_ROOT:-/workspace/rl-project/slime_dev/coding_agent_rl_data}
RUN_ROOT=${RUN_ROOT:-$DATA_ROOT/runs/train-35b-a3b-${PRECISION}-8xPro6000-$(date +%Y%m%d-%H%M%S)}
LOG_ROOT=${LOG_ROOT:-$RUN_ROOT}
NODE_IP=$(hostname -I | awk '{print $1}')
# SGLang health checks target the node IP and must bypass the HTTP proxy.
export no_proxy="${no_proxy:-localhost,127.0.0.1},$NODE_IP" NO_PROXY="${no_proxy:-localhost,127.0.0.1},$NODE_IP"
export RAY_ADDRESS=${RAY_ADDRESS:-$NODE_IP:6379}
RAY_DASHBOARD_ADDRESS=${RAY_DASHBOARD_ADDRESS:-http://$NODE_IP:8265}
PROMPT_DATA=${PROMPT_DATA:-$DATA_ROOT/mini/train-ready-exclude-000195-000237.jsonl}
NUM_ROLLOUT=${NUM_ROLLOUT:-40}
ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-4}
SAMPLES_PER_PROMPT=${SAMPLES_PER_PROMPT:-8}
GLOBAL_BATCH_SIZE=$((ROLLOUT_BATCH_SIZE * SAMPLES_PER_PROMPT))
ACTOR_NUM_NODES=${ACTOR_NUM_NODES:-1}
ACTOR_GPUS_PER_NODE=${ACTOR_GPUS_PER_NODE:-4}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
ROLLOUT_NUM_GPUS=${ROLLOUT_NUM_GPUS:-4}
ROLLOUT_GPUS_PER_ENGINE=${ROLLOUT_GPUS_PER_ENGINE:-2}
SERVER_CONCURRENCY=${SERVER_CONCURRENCY:-4}
# Preserve the original 35B coding-agent context/output budgets.
MAX_CONTEXT_LEN=${MAX_CONTEXT_LEN:-262144}
MAX_RESPONSE_LEN=${MAX_RESPONSE_LEN:-128000}
# System SGLang includes both SM120 MXFP8 and top-p score-centering patches.
# Megatron Core 0.19.2 provides native GDN with tensor/context parallelism.
SGLANG_PYTHON_DIR=${SGLANG_PYTHON_DIR:-/sgl-workspace/sglang/python}
ROLLOUT_DATA_DIR=${ROLLOUT_DATA_DIR:-/var/lib/slime-rollout-data/$(basename "$RUN_ROOT")}
FLUSH_CACHE_INTERVAL=${FLUSH_CACHE_INTERVAL:-3}
SAVE_INTERVAL=${SAVE_INTERVAL:-20}
export WANDB_PROJECT=${WANDB_PROJECT:-coding-agent-rl}
export WANDB_NAME=${WANDB_NAME:-$(basename "$RUN_ROOT")}
export WANDB_MODE=${WANDB_MODE:-online}

export PYTHONUNBUFFERED=1
export PYTHONPATH="$SGLANG_PYTHON_DIR:$SLIME_DIR:${MEGATRON_DIR:-/root/Megatron-LM}${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_DEVICE_MAX_CONNECTIONS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export GOMAXPROCS=${GOMAXPROCS:-2}
SOCKET_IFNAME=${SOCKET_IFNAME:-eth0}
export GLOO_SOCKET_IFNAME=$SOCKET_IFNAME
export NCCL_SOCKET_IFNAME=$SOCKET_IFNAME TP_SOCKET_IFNAME=$SOCKET_IFNAME
export SWE_SANDBOX_PROVIDER=sunabako SWE_AGENT=${SWE_AGENT:-claude_code} SWE_TRAIN_PROTOCOL=scaleswe
export SWE_TRACE_DIR=${SWE_TRACE_DIR-$LOG_ROOT/traces}
export SUNABAKO_CLUSTER=${SUNABAKO_CLUSTER:-$WORK_ROOT/sandbox-cluster.json}
export SUNABAKO_IMAGES=${SUNABAKO_IMAGES:-$DATA_ROOT/mini/images.json}
export SUNABAKO_ARTIFACTS="$LOG_ROOT/sandboxes"
export SUNABAKO_MEMORY_MB=${SUNABAKO_MEMORY_MB:-8192}
export SUNABAKO_PIDS_MAX=${SUNABAKO_PIDS_MAX:-1024}
# Require sandbox cgroup enforcement, as in the original 35B launcher.
export SUNABAKO_ALLOW_TEST_MEMORY=0
export SUNABAKO_DEFER_ROOTFS_DELETE=${SUNABAKO_DEFER_ROOTFS_DELETE:-1}
export SWE_BOOT_CONCURRENCY=${SWE_BOOT_CONCURRENCY:-0}
export SWE_AGENT_TIME_BUDGET_SEC=${SWE_AGENT_TIME_BUDGET_SEC:-3600}
export SWE_EVAL_TIMEOUT_SEC=${SWE_EVAL_TIMEOUT_SEC:-600}
export SWE_ROLLOUT_GUARD_SEC=${SWE_ROLLOUT_GUARD_SEC:-7200}
export SLIME_FORK_MERGE_MAX_RESPONSE_TOKENS=${SLIME_FORK_MERGE_MAX_RESPONSE_TOKENS:-0}
export SLIME_AGENT_CC_MAX_COMPACTIONS=${SLIME_AGENT_CC_MAX_COMPACTIONS:-3}
export SLIME_AGENT_CC_COMPACT_PCT=${SLIME_AGENT_CC_COMPACT_PCT:-85}
export SLIME_AGENT_CODEX_MAX_COMPACTIONS=${SLIME_AGENT_CODEX_MAX_COMPACTIONS:-2}
export SLIME_AGENT_CODEX_CONTEXT_WINDOW=${SLIME_AGENT_CODEX_CONTEXT_WINDOW:-$MAX_CONTEXT_LEN}
export SLIME_AGENT_CODEX_COMPACT_TOKEN_LIMIT=${SLIME_AGENT_CODEX_COMPACT_TOKEN_LIMIT:-$((MAX_CONTEXT_LEN * 70 / 100))}
export ADAPTER_BIND_HOST=0.0.0.0 ADAPTER_PUBLIC_HOST=${ADAPTER_PUBLIC_HOST:-$NODE_IP}
# Each distributed rollout worker can bind independently, including after recovery.
export ADAPTER_PORT=${ADAPTER_PORT:-0}
export SLIME_AGENT_CC_EXTRA_ARGS=${SLIME_AGENT_CC_EXTRA_ARGS:-'--tools Bash,Read,Edit,Write,Glob,Grep --disable-slash-commands'}
export SWE_CC_PROMPT=${SWE_CC_PROMPT:-'Read PROBLEM_STATEMENT.md in the current directory and resolve the issue. Edit source files only; do not modify tests or PROBLEM_STATEMENT.md. The .harness directory contains your own live execution logs, so exclude it from searches. Implement the fix, run the relevant tests, then print a one-line summary and exit. Do not commit.'}
export SLIME_AGENT_CC_NATIVE_TARBALL=${SLIME_AGENT_CC_NATIVE_TARBALL:-/workspace/misc/anthropic-ai-claude-code-linux-x64-2.1.295.tgz}
export MAX_CONTEXT_LEN MAX_RESPONSE_LEN
SLIME_AGENT_CC_EXTRA_ENVS=$(python - <<'PY'
import json, os
settings = {
    "MAX_THINKING_TOKENS": "4096",
    "CLAUDE_CODE_MAX_OUTPUT_TOKENS": os.environ["MAX_RESPONSE_LEN"],
    "CLAUDE_CODE_MAX_CONTEXT_TOKENS": os.environ["MAX_CONTEXT_LEN"],
    "CLAUDE_AUTOCOMPACT_PCT_OVERRIDE": os.environ["SLIME_AGENT_CC_COMPACT_PCT"],
}
settings.update(json.loads(os.environ.get("SLIME_AGENT_CC_EXTRA_ENVS", "{}")))
print(json.dumps(settings))
PY
)
export SLIME_AGENT_CC_EXTRA_ENVS

# Catch a mismatched rollout checkpoint before starting Ray or sandbox workers.
python - "$PRECISION" "$HF_CHECKPOINT" "$BF16_HF_CKPT" <<'PY_CONFIG'
import json, sys
from pathlib import Path
precision, rollout, training = sys.argv[1:]
with (Path(training) / "config.json").open() as stream:
    if json.load(stream).get("quantization_config"):
        raise ValueError("BF16_HF_CKPT must point to an unquantized BF16 checkpoint")
with (Path(rollout) / "config.json").open() as stream:
    quant = json.load(stream).get("quantization_config") or {}
if precision == "mxfp8":
    if quant.get("quant_method") != "mxfp8" or quant.get("weight_block_size") != [1, 32]:
        raise ValueError("MXFP8 rollout requires a checkpoint converted with tools/convert_hf_to_fp8.py --strategy mxfp8")
elif quant:
    raise ValueError("BF16 rollout requires an unquantized checkpoint")
PY_CONFIG

# Refuse a stale cgroup parent after Pod recreation or a node without hard limits.
python - "$SUNABAKO_CLUSTER" <<'PY'
import sys
from pathlib import Path

from sunabako import Cluster

scope = Path('/sys/fs/cgroup') / Path('/proc/self/cgroup').read_text().strip().split('::', 1)[1].lstrip('/')
pod = scope.parent
if not pod.name.startswith('kubepods-pod') or not pod.name.endswith('.slice'):
    raise RuntimeError('Cannot identify the current Kubernetes Pod cgroup')
cluster = Cluster.from_file(sys.argv[1])
for node in cluster.nodes:
    if node.host:
        raise RuntimeError('This single-Pod launcher requires local sandbox nodes')
    capacity = node.call('capacity')
    config = capacity['config']
    parent = Path(config['cgroup_parent']).resolve() if config['cgroup_parent'] else None
    if parent is None or parent == pod or not parent.is_relative_to(pod):
        raise RuntimeError('Sunabako cgroup_parent must be inside the current Pod subtree')
    if config['allow_unbounded_memory_for_tests'] or not capacity['hard_aggregate_memory_limit']:
        raise RuntimeError('Sunabako must enforce cgroup memory limits')
PY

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
test -s "$SUNABAKO_CLUSTER"
test -s "$SUNABAKO_IMAGES"
if [[ -e "$LOG_ROOT/run.log" ]]; then
    echo 'LOG_ROOT/run.log already exists; choose a new attempt log directory.' >&2
    exit 1
fi
mkdir -p "$RUN_ROOT" "$LOG_ROOT"
if ! ray status --address "$RAY_ADDRESS" >/dev/null 2>&1; then
    ray start --head --node-ip-address "$NODE_IP" --port "${RAY_ADDRESS##*:}" --num-gpus "$GPUS_PER_NODE" --num-cpus 64 \
        --disable-usage-stats --dashboard-host 0.0.0.0 --dashboard-port "${RAY_DASHBOARD_ADDRESS##*:}"
fi

source "$SLIME_DIR/scripts/models/qwen3.5-35B-A3B.sh"
SGLANG_CAPACITY_ARGS=()
SGLANG_CAPACITY_ARGS+=(--sglang-max-running-requests "${MAX_RUNNING_REQUESTS:-4}")
if [[ ${ENABLE_HICACHE:-0} == 1 ]]; then
    SGLANG_CAPACITY_ARGS+=(--sglang-enable-hierarchical-cache --sglang-hicache-ratio "${HICACHE_RATIO:-2}"
        --sglang-hicache-mem-layout page_first_direct --sglang-hicache-io-backend direct)
fi
FILTER_ARGS=(--dynamic-sampling-filter-path slime.rollout.filter_hub.dynamic_sampling_filters.check_reward_nonzero_std)
if [[ ${DISABLE_DYNAMIC_FILTER:-0} == 1 ]]; then
    FILTER_ARGS=()
fi
TRACKING_ARGS=()
CHECKPOINT_ARGS=()
if (( SAVE_INTERVAL > 0 )); then
    CHECKPOINT_ARGS=(--save "$RUN_ROOT/checkpoints" --save-interval "$SAVE_INTERVAL")
fi
if [[ -n ${WANDB_PROJECT:-} ]]; then
    TRACKING_ARGS=(--use-wandb --wandb-project "$WANDB_PROJECT"
        --wandb-group "${WANDB_NAME:-qwen-agent-rl}" --disable-wandb-random-suffix --wandb-dir "$LOG_ROOT")
    if [[ -n ${WANDB_ENTITY:-} ]]; then
        TRACKING_ARGS+=(--wandb-team "$WANDB_ENTITY")
    fi
fi
STORAGE_ARGS=(--rollout-data-transport "${ROLLOUT_DATA_TRANSPORT:-straw}")
if [[ ${ROLLOUT_DATA_TRANSPORT:-straw} == straw ]]; then
    STORAGE_ARGS+=(--rollout-data-dir "$ROLLOUT_DATA_DIR" --rollout-queue-online-gc
        --rollout-storage-profile "${ROLLOUT_STORAGE_PROFILE:-local}")
    if [[ -n ${ROLLOUT_STORAGE_DECLARATION:-} ]]; then
        STORAGE_ARGS+=(--rollout-storage-declaration "$ROLLOUT_STORAGE_DECLARATION")
    fi
fi

# Runtime credentials belong in a private file, never in argv or shell tracing.
umask 077
RUNTIME_ENV=$(mktemp "$RUN_ROOT/runtime-env.XXXXXX.json")
trap 'rm -f -- "$RUNTIME_ENV"' EXIT
python - "$RUNTIME_ENV" <<'PY'
import json, os, sys
keys = {
    "PYTHONPATH", "PYTHONUNBUFFERED", "CUDA_DEVICE_MAX_CONNECTIONS",
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "GOMAXPROCS", "GLOO_SOCKET_IFNAME",
    "NCCL_SOCKET_IFNAME", "TP_SOCKET_IFNAME", "NCCL_IB_HCA", "NCCL_IB_GID_INDEX",
    "NCCL_NVLS_ENABLE", "SLIME_FORK_MERGE_MAX_RESPONSE_TOKENS",
    "http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "no_proxy", "NO_PROXY",
}
keys.update(k for k in os.environ if k.startswith(("SUNABAKO_", "SWE_", "SLIME_AGENT_", "ADAPTER_", "WANDB_")))
with open(sys.argv[1], "w") as stream:
    json.dump({"env_vars": {k: os.environ[k] for k in keys if k in os.environ}}, stream)
PY

cd "$SLIME_DIR"
ray job submit --address="$RAY_DASHBOARD_ADDRESS" --runtime-env="$RUNTIME_ENV" -- \
    python -u "$SLIME_DIR/train.py" \
    --actor-num-nodes "$ACTOR_NUM_NODES" --actor-num-gpus-per-node "$ACTOR_GPUS_PER_NODE" \
    --num-gpus-per-node "$GPUS_PER_NODE" --rollout-num-gpus "$ROLLOUT_NUM_GPUS" \
    "${MODEL_ARGS[@]}" \
    --hf-checkpoint "$HF_CHECKPOINT" --load "$LOAD_CHECKPOINT" \
    --ref-load "${REF_CHECKPOINT:-$BF16_HF_CKPT}" \
    "${PRECISION_ARGS[@]}" \
    "${CHECKPOINT_ARGS[@]}" \
    --rollout-function-path slime.rollout.fully_async_rollout.generate_rollout_fully_async \
    --fully-async-group-prefetch-factor "${GROUP_PREFETCH_FACTOR:-2}" \
    --custom-generate-function-path examples.coding_agent_rl.generate.generate \
    "${FILTER_ARGS[@]}" \
    --prompt-data "$PROMPT_DATA" --input-key prompt --label-key label --metadata-key metadata \
    --rollout-shuffle --apply-chat-template-kwargs '{"enable_thinking": true, "reasoning_effort": "medium"}' \
    --num-rollout "$NUM_ROLLOUT" --rollout-batch-size "$ROLLOUT_BATCH_SIZE" --n-samples-per-prompt "$SAMPLES_PER_PROMPT" \
    --global-batch-size "$GLOBAL_BATCH_SIZE" --num-steps-per-rollout 1 --micro-batch-size 1 \
    --rollout-max-context-len "$MAX_CONTEXT_LEN" --rollout-max-response-len "$MAX_RESPONSE_LEN" \
    --rollout-temperature 1 --rollout-top-p 0.95 --rollout-stop-token-ids 248046 248044 \
    --use-score-centering --use-tis --tis-clip 2 --tis-clip-low 0 \
    --partial-rollout --flush-cache-interval "$FLUSH_CACHE_INTERVAL" \
    --tensor-model-parallel-size "${TP_SIZE:-2}" --pipeline-model-parallel-size 1 \
    --context-parallel-size "${CP_SIZE:-2}" --sequence-parallel \
    --expert-model-parallel-size "${EP_SIZE:-4}" --expert-tensor-parallel-size 1 \
    --qwen-gdn-implementation "${QWEN_GDN_IMPLEMENTATION:-megatron}" \
    --recompute-granularity full --recompute-method uniform --recompute-num-layers 1 \
    --use-dynamic-batch-size --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU:-16384}" \
    --log-probs-chunk-size 1024 --balance-data --use-distributed-optimizer \
    --pg-loss-type reinforce --disable-grpo-std-normalization --calculate-per-token-loss \
    --advantage-estimator grpo --kl-loss-coef 0 --kl-coef 0 --entropy-coef 0 \
    --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98 \
    --optimizer-cpu-offload --optimizer-offload-fraction 1 --overlap-cpu-optimizer-d2h-h2d \
    --use-precision-aware-optimizer --use-stateless-adam --no-save-optim \
    --rollout-num-gpus-per-engine "$ROLLOUT_GPUS_PER_ENGINE" \
    --router-policy "${ROUTER_POLICY:-consistent_hashing}" \
    --sglang-server-concurrency "$SERVER_CONCURRENCY" "${SGLANG_CAPACITY_ARGS[@]}" \
    --sglang-mem-fraction-static "${SGLANG_MEM_FRACTION:-0.8}" --sglang-context-length "$MAX_CONTEXT_LEN" \
    --sglang-speculative-algorithm EAGLE --sglang-speculative-num-steps "${SPECULATIVE_STEPS:-3}" \
    --sglang-speculative-eagle-topk 1 --sglang-speculative-num-draft-tokens "${SPECULATIVE_DRAFT_TOKENS:-4}" \
    --sglang-mamba-radix-cache-strategy extra_buffer --sglang-mamba-full-memory-ratio 0.5 \
    --sglang-tool-call-parser qwen3_coder --sglang-reasoning-parser qwen3 \
    --attention-dropout 0 --hidden-dropout 0 --accumulate-allreduce-grads-in-fp32 \
    --attention-softmax-in-fp32 --attention-backend "${ATTENTION_BACKEND:-flash}" \
    "${PRECISION_SGLANG_ARGS[@]}" \
    --save-hf "$RUN_ROOT/hf/iter_{rollout_id}" \
    "${STORAGE_ARGS[@]}" "${TRACKING_ARGS[@]}" "$@" \
    2>&1 | tee "$LOG_ROOT/run.log"
