#!/usr/bin/env bash
# Copy a Slime-patched SGLang 0.5.15.post1 without modifying the installed runtime.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
patches="$here/../../docker/patch"
src=${SGLANG_PYTHON_DIR:-/sgl-workspace/sglang/python}
fixes=("$patches/v0.5.15.post1/sglang-minicpm5.patch")
case ${1:-bf16} in
    bf16) ;;
    mxfp8) fixes+=("$patches/latest/sglang-sm120-mxfp8.patch"
                   "$patches/latest/sglang-paused-post-process.patch"
                   "$here/minicpm5-mxfp8-audit.patch") ;;
    *) echo "Usage: $0 [bf16|mxfp8]" >&2; exit 2 ;;
esac
if grep -q 'class MiniCPM5ForCausalLM' "$src/sglang/srt/models/glm4_moe.py"; then
    echo "Old GLM-based MiniCPM5 runtime detected. Start from a Slime base image." >&2
    exit 1
fi
runtime=$(mktemp -d /tmp/minicpm5.XXXXXXXX)
mkdir "$runtime/python"
cp -a "$src/sglang" "$runtime/python/"
for fix in "${fixes[@]}"; do
    if ! git -C "$runtime" apply --reverse --check "$fix" 2>/dev/null; then
        git -C "$runtime" apply "$fix"
    fi
done
echo "$runtime/python"
