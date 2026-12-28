# MiniCPM5 and Qwen3.5 on SM120

This directory contains the complete patch set for two Git checkouts. It works
without the Slime Git history or files from other patch directories.

| Repository | Required HEAD | Default source root |
| --- | --- | --- |
| SGLang 0.5.15.post1 | `0b3bb0cbe31873994c9f989fddfe2f87ca839fdd` | `/sgl-workspace/sglang` |
| Megatron-LM | `1dcf0dafa884ad52ffb243625717a3471643e087` | `/root/Megatron-LM` |

## Apply from the Slime root

Use clean checkouts at the commits above. Stop processes using the target
sources before writing. The default Dockerfile targets SGLang 0.5.21 and
a different Megatron commit. Changing only PATCH_VERSION does not select
the required base environment.

```bash
set -e
export SGLANG_DIR=/sgl-workspace/sglang
export MEGATRON_DIR=/root/Megatron-LM
patcher=docker/patch/v0.5.15.post1-sm120/apply_patches.sh
bash "$patcher" --check
bash "$patcher"
bash "$patcher" --check
```

Alternatively pass `--sglang DIR --megatron DIR` to the script. Both paths
must be repository roots. The last check should report `already applied`
for both. A check reports pending updates without writing them.

The script builds both target states using temporary Git indexes. It accepts
files matching the baseline or an intermediate patch stage, leaves unrelated
edits alone, and stops on conflicts before writing either tree. For an older
GLM-based MiniCPM5 patch, use a clean checkout. No automatic reset, commit,
installation or service restart is performed. New source files are untracked.
Changes are written sequentially, so keep other writers stopped during application.

## Run with the patched sources

Use a compatible Slime environment with SGLang kernels and Transformer Engine
already installed. The original SM120 environment used CUDA 12.9 and TE 2.16.1.
Set the following paths in the shell that launches the job.

```bash
export SGLANG_PYTHON_DIR="$SGLANG_DIR/python"
export PYTHONPATH="$SGLANG_PYTHON_DIR:$PWD:$MEGATRON_DIR${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import sglang, megatron.core; print(sglang.__file__, megatron.core.__file__)'
```

Follow [MiniCPM5 training](../../../examples/coding_agent_rl/MiniCPM5.md)
for the private runtime, checkpoint conversion, dataset and E2B setup.
The optional GEMM audit patch belongs only in the private training copy.
See the [validation checklist](../../../examples/coding_agent_rl/MiniCPM5-validation.md)
for hardware coverage.

## Provenance and order

The base patches come from Slime commit `f06af3b2`, directory
`docker/patch/latest`. The paused postprocessing fix comes from `bf1e1ab6`
and native MiniCPM5 from `29361434`. Empty context lines are normalized for
Git. The script specifies the order for overlapping patches.

1. SGLang uses the base, top-p, HiCache release, pull weights, deterministic,
   SM120 MXFP8, paused postprocessing and native MiniCPM5 patches.
2. Megatron uses the base and SGLang-aligned patches. The latter includes
   the optional residual RMSNorm alignment code.
