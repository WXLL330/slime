#!/usr/bin/env bash
# Apply the pinned SM120 stack without modifying either repository's Git index.
set -euo pipefail
export LC_ALL=C
patch_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
sglang=${SGLANG_DIR:-/sgl-workspace/sglang}
megatron=${MEGATRON_DIR:-/root/Megatron-LM}
usage="Usage: $0 [--check] [--sglang DIR] [--megatron DIR]"
check=0
while (($#)); do
    case $1 in
        --check) check=1; shift ;;
        --sglang) sglang=${2:?Missing SGLang path}; shift 2 ;;
        --megatron) megatron=${2:?Missing Megatron path}; shift 2 ;;
        -h|--help) echo "$usage"; exit 0 ;;
        *) echo "$usage" >&2; exit 2 ;;
    esac
done

tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT

# Accept a file only if it matches the baseline or a known stage of the stack.
# This handles overlapping patches and newly created, untracked source files.
differences() {
    {
        git diff --no-renames --name-only -- "${paths[@]}"
        git ls-files --others -- "${paths[@]}"
    } | sort -u
}

prepare() (
    local project=$1 repo=$2 revision=$3
    shift 3
    cd "$repo"
    if [[ $(git rev-parse --show-toplevel) != "$(pwd -P)" || $(git rev-parse HEAD) != "$revision" ]]; then
        echo "$project: expected repository root at $revision, got $PWD" >&2
        exit 1
    fi
    local patch
    local -a patches=() paths
    for patch in "$@"; do
        patches+=("$patch_dir/$patch.patch")
    done
    git apply --numstat "${patches[@]}" | cut -f3 | sort -u > "$tmp/paths"
    mapfile -t paths < "$tmp/paths"
    local objects
    objects=$(git rev-parse --path-format=absolute --git-path objects)
    export GIT_ALTERNATE_OBJECT_DIRECTORIES="$objects"
    export GIT_INDEX_FILE="$tmp/$project.index" GIT_OBJECT_DIRECTORY="$tmp/$project.objects"
    mkdir "$GIT_OBJECT_DIRECTORY"
    git read-tree HEAD
    differences > "$tmp/unknown"
    for patch in "${patches[@]}"; do
        git apply --cached "$patch"
        differences > "$tmp/diff"
        comm -12 "$tmp/unknown" "$tmp/diff" > "$tmp/next"
        mv "$tmp/next" "$tmp/unknown"
    done
    if [[ -s "$tmp/unknown" ]]; then
        echo "$project: conflicting local changes; no files applied:" >&2
        cat "$tmp/unknown" >&2
        exit 1
    fi
    git diff -R --binary --no-renames --no-ext-diff --no-textconv -- "${paths[@]}" > "$tmp/$project.patch"
    if [[ -s "$tmp/$project.patch" ]]; then
        git apply --check "$tmp/$project.patch"
        echo "$project: ready to update $(wc -l < "$tmp/diff") files"
    else
        echo "$project: already applied"
    fi
)

prepare sglang "$sglang" 0b3bb0cbe31873994c9f989fddfe2f87ca839fdd \
    sglang sglang-top_p sglang-release_hicache sglang-pull_weights sglang-deterministic \
    sglang-sm120-mxfp8 sglang-paused-post-process sglang-minicpm5
prepare megatron "$megatron" 1dcf0dafa884ad52ffb243625717a3471643e087 \
    megatron megatron-sglang-aligned

if ((check)); then
    echo "Preflight passed; no files changed."
    exit 0
fi
for project in sglang megatron; do
    if [[ -s "$tmp/$project.patch" ]]; then
        git -C "${!project}" apply "$tmp/$project.patch"
        echo "$project: applied"
    fi
done
