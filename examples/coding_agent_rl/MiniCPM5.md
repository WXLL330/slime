# MiniCPM5-15B-A2.5B single-step training

This smoke test uses one 8-GPU host with eth0, four Megatron GPUs (TP2, EP4)
and one two-GPU SGLang engine (TP2). Two GPUs remain free. The 32K rollout
limit leaves the checkpoint's 524288-position model configuration intact.

Use the cluster's Slime-patched SGLang 0.5.15.post1 (0b3bb0cbe),
Megatron-LM (1dcf0dafa) and E2B 2.67.1. See the [validation checklist](MiniCPM5-validation.md).
If starting with unpatched sources, follow the [pinned patch instructions](../../docker/patch/v0.5.15.post1-sm120/README.md) first.
From the Slime root, create a private copy of the installed Python package.
The helper accepts a base with the native MiniCPM5 patch already installed
and rejects the earlier GLM subclass.

```bash
SGLANG_PYTHON_DIR=$(bash examples/coding_agent_rl/prepare_minicpm5_runtime.sh bf16)
export SGLANG_PYTHON_DIR
```

Export E2B_API_URL, E2B_SANDBOX_URL and E2B_API_KEY through the platform.
Set PROMPT_DATA to an absolute JSONL path with prompt, label and metadata
including metadata.image (a fully qualified image with a tag or digest).
Slime forwards it as df-sandbox/image. The sandbox must reach the host adapter.

The online launcher uses E2BDataSource with the default object-store transport.
It starts /prepull for the first batch during data source initialization.
Fetching batch N schedules batch N+1 in the background without advancing the
dataset cursor. A one-step run only pre-pulls the first batch. Samples sharing
an image reuse the same result while it is in the current or next batch.
Each sample waits for its own image before acquiring a boot slot or starting
the rollout timer. Slime repeats the POST every
5 seconds until succeeded. Failure or timeout aborts the affected samples before
sandbox creation. SWE_E2B_PREPULL_TIMEOUT_SEC defaults to 900 in this launcher.
Set it to 0 to disable pre-pulling. The SDK create timeout is unchanged.

```bash
unset http_proxy HTTP_PROXY HTTPS_PROXY https_proxy ALL_PROXY all_proxy RAY_ADDRESS
export HF_HUB_OFFLINE=1
export SLIME_AGENT_CC_NATIVE_TARBALL=/workspace/misc/anthropic-ai-claude-code-linux-x64-2.1.295.tgz
bash examples/coding_agent_rl/run_minicpm5_15b_smoke.sh
```

For offline replay, keep PROMPT_DATA and set REPLAY to a Slime forge rollout
file with one pair of samples. This skips E2B and Claude Code. Check the
training metrics and both weight synchronizations. Equal rewards can give
zero GRPO gradients. This test does not establish numerical parity.

## Fully asynchronous BF16 GRPO on eight GPUs

Use the patched SGLang directory and E2B credentials above. Run from the
Slime root on one host with eight visible GPUs. PROMPT_DATA defaults to
`/share/datasets/coding_agent_rl_data/mini/train-ready.jsonl`. One shuffled
epoch covers all 420 training tasks in 105 updates (3,360 trajectories).
The 40 validation tasks remain separate. Once all prompts are issued, the
worker only retries interrupted groups while waiting for the last results.

```bash
bash examples/coding_agent_rl/run_minicpm5_15b_fully_async_8gpu.sh
```

Four GPUs run Megatron with TP2, CP2, PP1, DP1, EP4 and expert TP1.
The other four GPUs run two TP2 SGLang engines. The background worker
collects four prompts with eight samples each per update. The prefetch pool holds
four groups (32 trajectories). The generation semaphore admits up to 32
trajectories at once, including time spent waiting for pre-pulled images,
running the agent and grading its work. Each TP2 engine still runs at most
eight model requests at once. The boot limit of
eight only covers creation and CLI installation. Other jobs share the
platform quota. The worker checks each image before creating a sandbox and
pre-pulls the next four prompts as it admits groups one by one.

The launcher logs online to the W&B project `coding-agent-rl`. Set WANDB_PROJECT
or WANDB_NAME to override the defaults. Use a logged-in account or WANDB_API_KEY.

This launcher enables truncated importance sampling (clip range 0 to 2)
and uses the Ray object store. The context limit is 147,456 tokens including
the response. Each generation can use up to 65,536 new tokens within that limit. Checkpoint saving is off by default. Pass --save and --save-interval
to save weights. The launcher uses --no-save-optim.

## MXFP8 W8A8 on eight SM120 GPUs

Use the same E2B environment and Slime-patched SGLang 0.5.15.post1 base.
The helper applies the native model, SM120 MoE, paused weight postprocessing
and audit patches to a private copy. The default Docker build targets a
different SGLang version. Use the pinned environment above for these tests.

```bash
root=$PWD
SGLANG_PYTHON_DIR=$(bash examples/coding_agent_rl/prepare_minicpm5_runtime.sh mxfp8)
export SGLANG_PYTHON_DIR
export LOAD_CHECKPOINT=/workspace/hf_models/MiniCPM5-15B-A2.5B
export HF_CHECKPOINT=$LOAD_CHECKPOINT-MXFP8
# Convert once, before the first launch.
PYTHONPATH="$SGLANG_PYTHON_DIR:$root:/root/Megatron-LM" python tools/convert_hf_to_fp8.py \
    --model-dir "$LOAD_CHECKPOINT" --save-dir "$HF_CHECKPOINT" --strategy mxfp8
export RUN_ROOT="$root/output/minicpm5-mxfp8-$(date -u +%Y%m%d-%H%M%S)"
bash examples/coding_agent_rl/run_minicpm5_15b_mxfp8_fully_async_8gpu.sh
```

For colocate, use the same prepared runtime and checkpoints. Set a fresh
run directory for each invocation. On eight GPUs the same eight ranks
alternate between training and four TP2 rollout engines.

```bash
export RUN_ROOT="$PWD/output/minicpm5-colocate-mxfp8-$(date -u +%Y%m%d-%H%M%S)"
COLOCATE=1 bash examples/coding_agent_rl/run_minicpm5_15b_mxfp8_fully_async_8gpu.sh
```

The default disaggregated launcher reuses the BF16 launcher for the cluster and agent setup.
The defaults are three optimizer steps, four prompts per step and eight samples
per prompt. It excludes task 000818 before shuffling or prefetching and writes
the filtered dataset to the run directory. Tracking and checkpoint saves default
to off. The trainer loads BF16 parameters and runs Transformer Engine MXFP8
linear and grouped GEMMs. Two TP2 rollout engines load the converted model
and receive online MXFP8 updates. Router, norms, attention softmax and optimizer
keep their usual precision.

Each process samples successful GEMM calls in `$RUN_ROOT/precision/*.jsonl`.
TE stores FP8 values as bytes. The TE dtype is recorded in the operation name,
and the layout is the original TN (forward), NN (input gradient) or NT (weight
gradient) before the SM120 transpose. Rollout records FlashInfer CUTLASS and
Triton operand and scale dtypes. CUDA graph replay reuses the captured kernels
without calling the Python probe again. These samples are evidence of precision,
not counts of every kernel launch.

Driver `step=` lines measure wall time from requesting the next batch through
weight synchronization and resume. With asynchronous generation, rollout wait
only includes time exposed to the trainer. Actor `perf` lines provide log-prob
and optimizer-training times and unpadded training tokens per second across
the trainer, including repeated prompt tokens in separate segments.
