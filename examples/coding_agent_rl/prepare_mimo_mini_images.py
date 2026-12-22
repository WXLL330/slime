"""Download OCI images for the mimo-code-mini splits, a bounded number per run.

--limit counts new downloads. Bundles already complete under --root are always
included, so rerunning continues where the previous run stopped. The dataset is
read in split order and rows are written unchanged, one <split>-ready.jsonl per
split, covering only tasks whose image is in the written image map.
"""

import argparse
import fcntl
import json
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from prepare_sunabako_images import prepare

RETRY_WAIT_SECONDS = 60


def select(dataset: Path, splits: list[str], root: Path, limit: int | None) -> dict[str, list[str]]:
    selected = {}
    images = set()
    new = 0
    for split in splits:
        selected[split] = []
        for line in (dataset / f"{split}.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            image = json.loads(line)["metadata"]["image"]
            if image not in images:
                complete = (root / image.rsplit(":", 1)[-1] / "image.json").is_file()
                if not complete and limit is not None and new >= limit:
                    continue
                images.add(image)
                new += not complete
            selected[split].append(line)
    return selected


def download_images(images: list[str], root: Path, workers: int, retries: int) -> list[str]:
    """Download each image with its own retries, so one failure leaves the others running. Return the failures."""
    from sunabako.images import download

    def fetch(image):
        bundle = root / image.rsplit(":", 1)[-1]
        # Same lock as prepare(), which later reads these bundles.
        with (root / f".{bundle.name}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            for attempt in range(retries + 1):
                try:
                    download(image, bundle)
                    return True
                except subprocess.CalledProcessError as error:
                    print(f"{image} attempt {attempt + 1}/{retries + 1} failed: {error}", flush=True)
                    for partial in bundle.glob("oci-put-blob*"):
                        partial.unlink(missing_ok=True)
                    if attempt < retries:
                        time.sleep(RETRY_WAIT_SECONDS)
        return False

    root.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return [image for image, ok in zip(images, pool.map(fetch, images)) if not ok]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("/workspace/datasets/mimo-code-mini"))
    parser.add_argument("--splits", nargs="+", default=["train", "val"], help="Splits to read, in download order")
    parser.add_argument("--root", type=Path, required=True, help="OCI bundle directory, shared with earlier downloads")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for images.json and *-ready.jsonl")
    parser.add_argument("--limit", type=int, help="Maximum new images to download; omit to download all")
    parser.add_argument("--workers", type=int, default=4, help="Number of concurrent image downloads")
    parser.add_argument("--retries", type=int, default=3, help="Extra attempts after a failed download")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 0:
        parser.error("--limit must be nonnegative")
    if args.retries < 0:
        parser.error("--retries must be nonnegative")

    root = args.root.resolve()
    selected = select(args.dataset, args.splits, root, args.limit)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_lines = [line for lines in selected.values() for line in lines]
    images = list(dict.fromkeys(json.loads(line)["metadata"]["image"] for line in all_lines))
    failed = download_images(images, root, args.workers, args.retries)
    if failed:
        raise SystemExit(f"{len(failed)}/{len(images)} images failed; rerun to resume: {failed}")
    # Every bundle now exists, so prepare() only validates them and builds the image map.
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", dir=args.output_dir) as rows:
        rows.write("".join(f"{line}\n" for line in all_lines))
        rows.flush()
        images = prepare(Path(rows.name), root, args.workers, "oci")

    (args.output_dir / "images.json").write_text(json.dumps(images, indent=2) + "\n")
    for split, lines in selected.items():
        (args.output_dir / f"{split}-ready.jsonl").write_text("".join(f"{line}\n" for line in lines))
    print(json.dumps({"images": len(images), **{split: len(lines) for split, lines in selected.items()}}))


if __name__ == "__main__":
    main()
