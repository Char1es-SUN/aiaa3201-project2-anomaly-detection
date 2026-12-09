"""Controlled latency benchmark for the feature-bank compression ablation.

Timings taken from separate `project2.anomalydino` runs are wall-clock and drift
with machine load, so they cannot be compared across bank sizes. This script
loads the backbone once and measures every bank size back to back on the same
images, which is the only fair way to report the accuracy/latency trade-off.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from .anomalydino import (
    DEFAULT_WEIGHTS,
    MASKING_THRESHOLD,
    RESOLUTION,
    add_vendor_path,
    build_index,
    limit_cpu_threads,
    load_model,
    load_score_function,
    read_rgb,
    resolve_search_backend,
)
from .data import DATA_ROOT, read_json, test_image_ids

RATIOS = (None, 0.50, 0.25, 0.10)


def measure_parts(model, index, image_path, masking, mean_top1p):
    """Split one inference into backbone (preprocess + forward + mask) and search."""
    import faiss
    import torch

    image = read_rgb(image_path)
    start = time.perf_counter()
    tensor, grid_size = model.prepare_image(image)
    features = model.extract_features(tensor)
    mask = model.compute_background_mask(features, grid_size,
                                         threshold=MASKING_THRESHOLD, masking_type=masking)
    mask = np.asarray(mask, dtype=bool)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    forward_ms = 1000 * (time.perf_counter() - start)

    queries = np.ascontiguousarray(features[mask].astype(np.float32))
    faiss.normalize_L2(queries)
    start = time.perf_counter()
    index.search(queries, k=1)
    search_ms = 1000 * (time.perf_counter() - start)
    return forward_ms, search_ms


def benchmark_ratio(model, root, references, images, ratio, masking, rotation, seed,
                    warmup, mean_top1p, search_backend="cpu", gpu_id=0):
    start = time.perf_counter()
    index, bank_size, full_size = build_index(
        model, [root / image_id for image_id in references],
        masking, rotation, ratio, seed,
        search_backend=search_backend, gpu_id=gpu_id)
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    bank_ms = 1000 * (time.perf_counter() - start)

    for image_id in images[:warmup]:
        measure_parts(model, index, root / image_id, masking, mean_top1p)

    forwards, searches = [], []
    for image_id in images:
        forward_ms, search_ms = measure_parts(model, index, root / image_id, masking, mean_top1p)
        forwards.append(forward_ms)
        searches.append(search_ms)
    return {
        "ratio": ratio,
        "bank_size": bank_size,
        "full_bank_size": full_size,
        "bank_ms": bank_ms,
        "forward_ms": float(np.mean(forwards)),
        "search_ms": float(np.mean(searches)),
        "total_ms": float(np.mean(forwards) + np.mean(searches)),
    }


def write_outputs(output, rows):
    output.parent.mkdir(parents=True, exist_ok=True)
    columns = ["shots", "keep_ratio", "bank_size", "full_bank_size", "bank_ms",
               "forward_ms", "search_ms", "total_ms"]
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {output}")


def main():
    parser = argparse.ArgumentParser(
        description="Measure bank build and per-image latency for each compression ratio.")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--manifest", type=Path, default=Path("experiments/visa_references.json"))
    parser.add_argument("--category", default="capsules")
    parser.add_argument("--shots", nargs="+", default=["1", "8"])
    parser.add_argument("--seed", default="0")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-threads", type=int, default=4,
                        help="CPU threads per library (0 = one per core).")
    parser.add_argument("--cpu-threads", type=int, default=None,
                        help="Alias of --num-threads, kept in line with project2.anomalydino.")
    parser.add_argument("--faiss-threads", type=int, default=0,
                        help="CPU threads for the search when --search-backend cpu.")
    parser.add_argument("--search-backend", choices=("cpu", "cuda"), default=None,
                        help="Where the search runs; default cuda when faiss-gpu is available.")
    parser.add_argument("--faiss-gpu-id", type=int, default=0)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--images", type=int, default=80,
                        help="Test images per measurement, in dataset order.")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=1,
                        help="Measure each ratio several times and keep the minimum.")
    parser.add_argument("--output", type=Path,
                        default=Path("experiments/compression_latency.csv"))
    args = parser.parse_args()

    manifest = read_json(args.manifest)
    if args.category not in manifest:
        parser.error(f"{args.category} is not in {args.manifest}")
    limit_cpu_threads(args.cpu_threads or args.num_threads, args.faiss_threads)
    search_backend = resolve_search_backend(args.search_backend)
    add_vendor_path()
    split = manifest[args.category]
    images = test_image_ids(args.data_root, args.category)[:args.images]
    mean_top1p = load_score_function()
    model = load_model(args.device, args.weights)

    rows = []
    for shot in args.shots:
        references = split["references"][str(shot)][str(args.seed)]
        for ratio in RATIOS:
            best = None
            for _ in range(max(1, args.repeats)):
                result = benchmark_ratio(
                    model, args.data_root, references, images, ratio,
                    masking=True, rotation=True, seed=int(args.seed),
                    warmup=args.warmup, mean_top1p=mean_top1p,
                    search_backend=search_backend, gpu_id=args.faiss_gpu_id)
                if best is None or result["total_ms"] < best["total_ms"]:
                    best = result
            best["shots"] = shot
            rows.append(best)
            label = "full" if ratio is None else f"{ratio:.0%}"
            print(f"  {shot}-shot bank {label:<5} {best['bank_size']:>6} vectors  "
                  f"build {best['bank_ms'] / 1000:6.1f}s  forward {best['forward_ms']:6.1f}ms  "
                  f"search {best['search_ms']:6.1f}ms  total {best['total_ms']:6.1f}ms",
                  flush=True)

    write_outputs(args.output, rows)
    print(json.dumps({"resolution": RESOLUTION, "category": args.category,
                      "images": len(images), "device": args.device,
                      "search_backend": search_backend}, indent=2))


if __name__ == "__main__":
    main()