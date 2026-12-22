# MiniCPM5-15B-A2.5B single-step training

This smoke test uses one 8-GPU host with eth0, four Megatron GPUs (TP2, EP4)
and one two-GPU SGLang engine (TP2). Two GPUs remain free. The 32K rollout
limit leaves the checkpoint's 524288-position model configuration intact.

Use the cluster's Slime-patched SGLang 0.5.15.post1 (0b3bb0cbe),
Megatron-LM (1dcf0dafa) and E2B 2.67.1. The SGLang patch is manual.
From the Slime root, copy the Python package outside both repositories.

```bash
runtime=$(mktemp -d)
mkdir "$runtime/python"
cp -a /sgl-workspace/sglang/python/sglang "$runtime/python/"
patch_file="$PWD/docker/patch/v0.5.15.post1/sglang-minicpm5.patch"
(cd "$runtime" && git apply --check "$patch_file" && git apply "$patch_file")
export SGLANG_PYTHON_DIR="$runtime/python"
```

Export E2B_API_URL, E2B_SANDBOX_URL and E2B_API_KEY through the platform.
Set PROMPT_DATA to an absolute JSONL path with prompt, label and metadata
including the df-sandbox/image key. The sandbox must reach the host adapter.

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
