"""Run compressed banks serially and evaluate completed predictions on the CPU."""

import argparse
import multiprocessing
import platform
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from . import anomalydino
from .data import DATA_ROOT, read_json, run_directory, test_image_ids, write_json
from .evaluate import evaluate_run, summarize_runs


def evaluate_completed(root, output, image_ids):
    import cv2
    from threadpoolctl import threadpool_limits

    cv2.setNumThreads(1)
    threadpool_limits(1)
    metrics = evaluate_run(root, output, image_ids)
    write_json(output / "evaluation.json", metrics)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--manifest", type=Path, default=Path("experiments/visa_references.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/server"))
    parser.add_argument("--ratios", type=float, nargs="+", default=[0.25, 0.5])
    parser.add_argument("--categories", nargs="+")
    parser.add_argument("--shots", nargs="+")
    parser.add_argument("--seeds", nargs="+")
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--search-backend", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--skip-evaluation", action="store_true",
                        help="Export predictions for evaluation on another machine.")
    args = parser.parse_args()
    if any(not 0 < ratio <= 1 for ratio in args.ratios):
        parser.error("Ratios must be in (0, 1]")

    import cv2
    import faiss
    import torch
    from threadpoolctl import threadpool_limits

    cv2.setNumThreads(args.cpu_threads)
    faiss.omp_set_num_threads(args.cpu_threads)
    torch.set_num_threads(args.cpu_threads)
    threadpool_limits(args.cpu_threads)
    torch.backends.cuda.matmul.allow_tf32 = False

    manifest = read_json(args.manifest)
    categories = args.categories or list(manifest)
    if set(categories) - set(manifest):
        parser.error("Requested category is absent from the manifest")
    model = anomalydino.load_model("cuda:0")
    by_ratio = {ratio: defaultdict(dict) for ratio in args.ratios}
    jobs = []
    write_json(args.output / "environment.json", {
        "python": platform.python_version(), "torch": torch.__version__,
        "opencv": cv2.__version__, "numpy": np.__version__,
        "gpu": torch.cuda.get_device_name(), "cpu_threads": args.cpu_threads,
        "reference_masking": False, "test_masking": True, "rotation": True,
        "coreset_metric": "squared L2 on unnormalized features",
        "pixel_protocol": "bilinear resize of raw patch map, no per-image normalization",
        "search_backend": args.search_backend,
    })

    evaluation_pool = (nullcontext() if args.skip_evaluation else
                       ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context("spawn")))
    with evaluation_pool as pool:
        for category in categories:
            split = manifest[category]
            image_ids = test_image_ids(args.data_root, category)
            for shot, seed, references in anomalydino.selected_runs(split, args.shots, args.seeds):
                for ratio in args.ratios:
                    output = run_directory(args.output / f"compress{ratio * 100:g}", category, shot, seed)
                    checkpoint = output / "evaluation.json"
                    if checkpoint.is_file():
                        by_ratio[ratio][shot, seed][category] = read_json(checkpoint)
                        continue
                    prediction_file = output / "predictions.json"
                    if not prediction_file.is_file():
                        options = argparse.Namespace(
                            masking=True, rotation=True, device="cuda:0",
                            keep_ratio=ratio, seed=int(seed), warmup=3,
                            search_backend=args.search_backend,
                        )
                        np.random.seed(int(seed))
                        torch.manual_seed(int(seed))
                        print(f"RUN {category} shot={shot} seed={seed} keep={ratio}", flush=True)
                        anomalydino.run(model, args.data_root, references,
                                        split["calibration"], image_ids, output, options)
                    prediction = read_json(prediction_file)
                    if (prediction["references"] != references
                            or prediction["preprocess"].get("reference_masking") is not False
                            or prediction["coreset"]["keep_ratio"] != ratio
                            or prediction["search_backend"] != args.search_backend):
                        raise ValueError(f"Existing run configuration differs at {output}")
                    print(f"PREDICTED {output}", flush=True)
                    if pool is not None:
                        jobs.append((ratio, shot, seed, category,
                                     pool.submit(evaluate_completed, args.data_root, output, image_ids)))
        for ratio, shot, seed, category, future in jobs:
            by_ratio[ratio][shot, seed][category] = future.result()
            print(f"EVALUATED {category} shot={shot} seed={seed} keep={ratio}", flush=True)

    if args.skip_evaluation:
        print("PREDICTIONS_COMPLETE", flush=True)
        return
    for ratio, runs in by_ratio.items():
        write_json(args.output / f"compress{ratio * 100:g}" / "metrics.json", summarize_runs(runs))
    print("SWEEP_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
