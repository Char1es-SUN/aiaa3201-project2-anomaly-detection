import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score

from .data import (
    DATA_ROOT, anomaly_map_path, read_json, run_directory, test_image_ids, write_json,
)


def read_mask(root, image_id):
    category, _, label, name = Path(image_id).parts
    if label == "bad":
        path = root / category / "ground_truth" / "bad" / Path(name).with_suffix(".png")
    else:
        path = root / image_id
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Cannot read {path}")
    return image > 0 if label == "bad" else np.zeros(image.shape, dtype=bool)


def read_anomaly_map(output, image_id, shape):
    scores = np.load(anomaly_map_path(output, image_id), allow_pickle=False)
    if scores.ndim != 2 or not np.issubdtype(scores.dtype, np.floating):
        raise ValueError(f"Expected a floating-point 2D anomaly map for {image_id}")
    if not np.isfinite(scores).all():
        raise ValueError(f"Non-finite pixel scores for {image_id}")
    if scores.shape != shape:
        height, width = shape
        scores = cv2.resize(scores, (width, height), interpolation=cv2.INTER_LINEAR)
    return scores


def pixel_auroc(root, output, image_ids):
    positive_scores = []
    for image_id in image_ids:
        if Path(image_id).parent.name == "bad":
            mask = read_mask(root, image_id)
            positive_scores.append(read_anomaly_map(output, image_id, mask.shape)[mask])
    positives = np.sort(np.concatenate(positive_scores))
    if not positives.size:
        raise ValueError(f"No positive pixels for {output}")

    # Compare negatives with sorted positives. This gives exact AUROC with half
    # credit for ties and avoids concatenating the much larger negative class.
    wins = 0
    ties = 0
    negative_count = 0
    for image_id in image_ids:
        mask = read_mask(root, image_id)
        # Sorted queries improve binary-search locality without changing pair counts.
        negative_scores = np.sort(read_anomaly_map(output, image_id, mask.shape)[~mask])
        lower = np.searchsorted(positives, negative_scores, side="left")
        upper = np.searchsorted(positives, negative_scores, side="right")
        wins += int(np.sum(positives.size - upper))
        ties += int(np.sum(upper - lower))
        negative_count += negative_scores.size
    if not negative_count:
        raise ValueError(f"No negative pixels for {output}")
    return (wins + 0.5 * ties) / (positives.size * negative_count)


def evaluate_run(root, output, image_ids):
    prediction = read_json(output / "predictions.json")
    scores = prediction["scores"]
    if set(scores) != set(image_ids):
        missing = sorted(set(image_ids) - set(scores))
        extra = sorted(set(scores) - set(image_ids))
        raise ValueError(f"{output}: missing {missing[:5]}, unexpected {extra[:5]}")
    labels = [Path(image_id).parent.name == "bad" for image_id in image_ids]
    return {
        "image_auroc": float(roc_auc_score(labels, [scores[image_id] for image_id in image_ids])),
        "pixel_auroc": pixel_auroc(root, output, image_ids),
    }


def evaluate(root, manifest, predictions):
    by_run = defaultdict(dict)
    for category, split in manifest.items():
        image_ids = test_image_ids(root, category)
        for shots, seeds in split["references"].items():
            for seed in seeds:
                output = run_directory(predictions, category, shots, seed)
                print(f"Evaluating {category}, {shots}-shot, seed {seed}", flush=True)
                by_run[shots, seed][category] = evaluate_run(root, output, image_ids)

    return summarize_runs(by_run)


def summarize_runs(by_run):
    results = {}
    for (shots, seed), categories in by_run.items():
        seed_results = results.setdefault(shots, {"seeds": {}})["seeds"]
        seed_results[seed] = {
            "categories": categories,
            "category_mean": {
                metric: float(np.mean([row[metric] for row in categories.values()]))
                for metric in ("image_auroc", "pixel_auroc")
            },
        }
    for shot_result in results.values():
        seed_means = [row["category_mean"] for row in shot_result["seeds"].values()]
        for metric in ("image_auroc", "pixel_auroc"):
            values = [row[metric] for row in seed_means]
            shot_result[metric] = {"mean": float(np.mean(values)), "std": float(np.std(values))}
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate VisA image and pixel AUROC.")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--manifest", type=Path, default=Path("outputs/references.json"))
    parser.add_argument("--predictions", type=Path, default=Path("outputs/template"))
    parser.add_argument("--output", type=Path, default=Path("outputs/template/metrics.json"))
    args = parser.parse_args()

    results = evaluate(args.data_root, read_json(args.manifest), args.predictions)
    write_json(args.output, results)
    print(f"Wrote metrics to {args.output}")


if __name__ == "__main__":
    main()
