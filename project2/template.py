import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .data import (
    DATA_ROOT, anomaly_map_path, read_json, run_directory, test_image_ids, write_json,
)

RESOLUTION = 448


def read_color(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read image {path}")
    return image


def resize_short_edge(image):
    height, width = image.shape[:2]
    scale = RESOLUTION / min(height, width)
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=interpolation)


def predict(image, references):
    height, width = image.shape[:2]
    best_difference = None
    best_distance = float("inf")
    for reference in references:
        if reference.shape != image.shape:
            reference = cv2.resize(reference, (width, height))
        difference = cv2.absdiff(image, reference).mean(axis=2, dtype=np.float32)
        distance = difference.mean()
        if distance < best_distance:
            best_distance = distance
            best_difference = difference
    anomaly_map = cv2.GaussianBlur(best_difference, (0, 0), sigmaX=2)
    pixels = anomaly_map.ravel()
    count = max(1, pixels.size // 100)
    score = np.partition(pixels, pixels.size - count)[-count:].mean()
    return float(score), anomaly_map


def run(root, reference_ids, calibration_ids, test_ids, output):
    references = [resize_short_edge(read_color(root / image_id)) for image_id in reference_ids]
    calibration_scores = [
        predict(resize_short_edge(read_color(root / image_id)), references)[0]
        for image_id in calibration_ids
    ]
    scores = {}
    elapsed = 0.0
    for image_id in test_ids:
        start = perf_counter()
        image = resize_short_edge(read_color(root / image_id))
        score, anomaly_map = predict(image, references)
        elapsed += perf_counter() - start
        scores[image_id] = score
        map_path = anomaly_map_path(output, image_id)
        map_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(map_path, anomaly_map, allow_pickle=False)
    write_json(output / "predictions.json", {
        "scores": scores,
        "threshold": float(np.percentile(calibration_scores, 95)),
        "resolution": RESOLUTION,
        "mean_inference_ms": 1000 * elapsed / len(scores),
        "peak_gpu_memory_mib": 0,
        "device": "cpu",
    })


def main():
    parser = argparse.ArgumentParser(description="Run the VisA template difference baseline.")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--manifest", type=Path, default=Path("outputs/references.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/template"))
    args = parser.parse_args()

    for category, split in read_json(args.manifest).items():
        test_ids = test_image_ids(args.data_root, category)
        for shots, seeds in split["references"].items():
            for seed, references in seeds.items():
                output = run_directory(args.output, category, shots, seed)
                print(f"Running template difference for {category}, {shots}-shot, seed {seed}", flush=True)
                run(args.data_root, references, split["calibration"], test_ids, output)


if __name__ == "__main__":
    main()
