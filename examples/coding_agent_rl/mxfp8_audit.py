"""Sample the operands of successful SM120 GEMM calls without synchronizing CUDA."""

import json
import os
import time
from pathlib import Path

import torch

_last = {}


def record(kind, a, b, a_scale, b_scale, *, layout="", top_k=None):
    if not os.environ.get("SLIME_MXFP8_AUDIT"):
        return
    now = time.time()
    key = kind, layout, b.shape[-1]
    if now - _last.get(key, 0) < 30:
        return
    _last[key] = now
    entry = dict(
        timestamp=now,
        gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
        kind=kind,
        layout=layout,
        top_k=top_k,
        shapes=[list(t.shape) for t in (a, b, a_scale, b_scale)],
        dtypes=[str(t.dtype) for t in (a, b, a_scale, b_scale)],
    )
    path = Path(os.environ["SLIME_MXFP8_AUDIT"]) / f"{os.getpid()}.jsonl"
    with path.open("a") as stream:
        print(json.dumps(entry), file=stream)
    if kind.startswith("rollout") and (a.dtype != torch.float8_e4m3fn or b.dtype != torch.float8_e4m3fn):
        raise RuntimeError(f"Expected E4M3 operands: {entry}")


def verify(directory):
    workers = {"train": 0, "rollout": 0}
    for path in Path(directory).glob("*.jsonl"):
        seen = set()
        for line in path.read_text().splitlines():
            event = json.loads(line)
            op, *formats = event["kind"].split("/")
            if op.startswith("train."):
                expected = ["torch.uint8"] * 4
                if formats != ["DType.kFloat8E4M3"] * 2:
                    raise ValueError(f"{path}: unexpected TE operand types {formats}")
            else:
                expected = ["torch.float8_e4m3fn"] * 2 + ["torch.uint8"] * 2
            if event["dtypes"] != expected:
                raise ValueError(f"{path}: unexpected GEMM storage {event}")
            seen.add((op, event["layout"], event["top_k"]))
        if ("rollout.cutlass", "", None) in seen:
            role = "rollout"
            required = {("rollout.triton_moe", "", 16)}
        else:
            role = "train"
            required = {(op, layout, None) for op in ("train.dense", "train.grouped") for layout in ("TN", "NN", "NT")}
        if missing := required - seen:
            raise ValueError(f"{path}: no MXFP8 evidence for {missing}")
        workers[role] += 1
    if os.environ.get("COLOCATE") == "1":
        train = rollout = int(os.environ.get("GPUS_PER_NODE", 8))
    else:
        train = int(os.environ.get("ACTOR_GPUS_PER_NODE", 4))
        rollout = int(os.environ.get("ROLLOUT_NUM_GPUS", 4))
    if workers != {"train": train, "rollout": rollout}:
        raise ValueError(f"Expected {train} trainer and {rollout} rollout processes, found {workers}")
    print(f"Verified MXFP8 W8A8 dense and MoE GEMM samples: {workers}")


if __name__ == "__main__":
    verify(os.environ["SLIME_MXFP8_AUDIT"])
