"""Render a qualitative comparison grid across methods.

Columns are declared on the command line, so adding the compressed bank later is
a one-flag change:

    python -m project2.figure --category capsules --shots 1 \
      --method Template outputs/template-full auto \
      --method AnomalyDINO outputs/anomalydino-full auto \
      --method "AnomalyDINO 10%" outputs/compressed10 auto

Each heatmap uses its own display range because the image scores live on
different scales: the template baseline reports pixel colour differences in
0-255 while AnomalyDINO reports cosine distances around 0.1-0.5. Sharing one
range would make the template panels look saturated and the distance panels
look blank, so every method is normalised separately and the range is printed.
"""

import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import DATA_ROOT, read_json, run_directory, test_image_ids
from .evaluate import read_anomaly_map, read_mask


def parse_methods(specs):
    methods = []
    for label, root, display_max in specs:
        value = None if display_max.lower() in ("auto", "none") else float(display_max)
        methods.append({"label": label, "root": Path(root), "max": value})
    return methods


def run_dir(method, category, shot, seed):
    return run_directory(method["root"], category, shot, seed)


def decisions(method, category, shot, seed):
    prediction = read_json(run_dir(method, category, shot, seed) / "predictions.json")
    threshold = float(prediction["threshold"])
    return prediction["scores"], threshold


def is_defect(image_id):
    return Path(image_id).parent.name == "bad"


def select_images(rule, count, category, shot, seed, methods, data_root):
    ids = test_image_ids(data_root, category)
    if rule == "first":
        return [image_id for image_id in ids if is_defect(image_id)][:count]

    correctness = []
    for method in methods:
        scores, threshold = decisions(method, category, shot, seed)
        correctness.append({image_id: (scores[image_id] > threshold) == is_defect(image_id)
                            for image_id in ids})

    def rank(image_id):
        if rule == "all-wrong":
            return (is_defect(image_id), not any(correct[image_id] for correct in correctness))
        baseline_ok = correctness[0][image_id]
        others_ok = sum(correct[image_id] for correct in correctness[1:])
        # Defect images first: their annotation is non-empty, so the annotation
        # column carries information instead of showing an all-black mask.
        return (is_defect(image_id), not baseline_ok, others_ok)

    return sorted(ids, key=rank, reverse=True)[:count]


def display_range(method, images, category, shot, seed, data_root):
    if method["max"] is not None:
        return method["max"]
    peaks = []
    for image_id in images:
        image = cv2.imread(str(data_root / image_id), cv2.IMREAD_COLOR)
        anomaly_map = read_anomaly_map(run_dir(method, category, shot, seed), image_id,
                                       image.shape[:2])
        peaks.append(float(np.percentile(anomaly_map, 99.5)))
    return max(float(np.max(peaks)), 1e-6)


def render(args, methods, images, limits):
    columns = ["Input"] + ([] if args.no_mask else ["Annotation"]) + [m["label"] for m in methods]
    figure, axes = plt.subplots(len(images), len(columns),
                                figsize=(args.width * len(columns), args.width * len(images)),
                                squeeze=False)

    for row, image_id in enumerate(images):
        image = cv2.imread(str(args.data_root / image_id), cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        shape = image.shape[:2]

        column = 0
        axes[row, column].imshow(image)
        axes[row, column].set_ylabel(Path(image_id).parent.name + "/" + Path(image_id).stem,
                                     fontsize=9)
        column += 1

        if not args.no_mask:
            mask = read_mask(args.data_root, image_id)
            axes[row, column].imshow(mask, cmap="gray", vmin=0, vmax=1)
            column += 1

        for method, limit in zip(methods, limits):
            anomaly_map = read_anomaly_map(run_dir(method, args.category, args.shots, args.seed),
                                           image_id, shape)
            panel = anomaly_map / limit
            if args.overlay:
                heat = cv2.applyColorMap(np.rint(np.clip(panel, 0, 1) * 255).astype(np.uint8),
                                         cv2.COLORMAP_INFERNO)
                heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
                axes[row, column].imshow(cv2.addWeighted(image, 0.52, heat, 0.48, 0))
            else:
                axes[row, column].imshow(panel, cmap="inferno", vmin=0, vmax=1)
            column += 1

        for column in range(len(columns)):
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])
            if row == 0:
                axes[row, column].set_title(columns[column], fontsize=11)

    figure.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
    plt.close(figure)
    print(f"Wrote {args.output}")
    print("Display ranges (each column is normalised on its own scale):")
    for method, limit in zip(methods, limits):
        print(f"  {method['label']:<18} 0 - {limit:.4g}")


def main():
    parser = argparse.ArgumentParser(
        description="Render a qualitative method-comparison grid.")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--manifest", type=Path, default=Path("experiments/visa_references.json"))
    parser.add_argument("--category", required=True)
    parser.add_argument("--shots", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--method", nargs=3, action="append", required=True,
                        metavar=("LABEL", "PREDICTIONS_ROOT", "DISPLAY_MAX"),
                        help="Add a column. DISPLAY_MAX is a number or 'auto'.")
    parser.add_argument("--images", nargs="+",
                        help="Explicit dataset-relative image IDs, instead of automatic selection.")
    parser.add_argument("--rule", choices=["baseline-wrong", "all-wrong", "first"],
                        default="baseline-wrong",
                        help="Automatic selection rule. 'baseline-wrong' prefers images the "
                             "first method gets wrong and later methods get right.")
    parser.add_argument("--count", type=int, default=3, help="Number of samples when selecting.")
    parser.add_argument("--no-mask", action="store_true", help="Omit the annotation column.")
    parser.add_argument("--overlay", action="store_true", help="Blend heatmaps over the input.")
    parser.add_argument("--width", type=float, default=2.6, help="Panel width in inches.")
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--output", type=Path, default=Path("outputs/figures/comparison.png"))
    args = parser.parse_args()

    manifest = read_json(args.manifest)
    if args.category not in manifest and args.images is None:
        parser.error(f"{args.category} is not in {args.manifest}")
    methods = parse_methods(args.method)

    images = args.images or select_images(args.rule, args.count, args.category,
                                         args.shots, args.seed, methods, args.data_root)
    if not images:
        parser.error("No images selected")
    limits = [display_range(method, images, args.category, args.shots, args.seed, args.data_root)
              for method in methods]
    render(args, methods, images, limits)
    print("Samples:")
    for image_id in images:
        print(f"  {image_id}")


if __name__ == "__main__":
    main()