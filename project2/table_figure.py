"""Render the two-method AUROC comparison as an image.

The CSV is awkward to show on a slide, so this draws the same numbers as a
formatted table: 1/2/4/8 references by row, template and AnomalyDINO side by
side, with the per-row gain on the right.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROWS = ("1", "2", "4", "8")
HEADER = (
    "References",
    "Template\nImage AUROC",
    "Template\nPixel AUROC",
    "AnomalyDINO\nImage AUROC",
    "AnomalyDINO\nPixel AUROC",
    "Image\nGain",
    "Pixel\nGain",
)
# Column boundaries in axes coordinates, then derived centres and bands.
EDGES = (0.008, 0.108, 0.283, 0.458, 0.633, 0.808, 0.900, 0.992)
CENTRES = tuple((left + right) / 2 for left, right in zip(EDGES, EDGES[1:]))
BASE_BAND = (EDGES[1], EDGES[3])
OURS_BAND = (EDGES[3], EDGES[5])
GAIN_BAND = (EDGES[5], EDGES[7])

HEADER_FILL = "#22303f"
BAND_FILL = "#f2f5f8"
BASE_FILL = "#dbe5f1"
OURS_FILL = "#dff0e4"
GAIN_FILL = "#f0e6d8"
RULE = "#9aa5b1"


def load(path, shot):
    metrics = json.loads(Path(path).read_text(encoding="utf-8"))
    summary = metrics[str(shot)]
    return summary["image_auroc"]["mean"], summary["pixel_auroc"]["mean"]


def render(template_path, method_path, method_label, output, dpi):
    rows = []
    for shot in ROWS:
        template_image, template_pixel = load(template_path, shot)
        ours_image, ours_pixel = load(method_path, shot)
        rows.append({
            "shot": shot,
            "template": (template_image, template_pixel),
            "ours": (ours_image, ours_pixel),
            "gain": (ours_image - template_image, ours_pixel - template_pixel),
        })

    figure, axes = plt.subplots(figsize=(12.4, 4.0))
    axes.set_xlim(0, 1)
    axes.set_ylim(0, 1)
    axes.axis("off")

    header = list(HEADER)
    header[3] = f"{method_label}\nImage AUROC"
    header[4] = f"{method_label}\nPixel AUROC"

    top = 0.92
    row_height = 0.145
    header_height = 0.24

    axes.add_patch(plt.Rectangle((0.008, top - header_height), 0.984, header_height,
                                 facecolor=HEADER_FILL, edgecolor="none"))
    for x, text in zip(CENTRES, header):
        axes.text(x, top - header_height / 2, text, ha="center", va="center",
                  color="white", fontsize=9.5, fontweight="bold", linespacing=1.35)

    for index, row in enumerate(rows):
        y = top - header_height - index * row_height
        if index % 2:
            axes.add_patch(plt.Rectangle((0.008, y - row_height), 0.984, row_height,
                                         facecolor=BAND_FILL, edgecolor="none"))
        for (left, right), fill in ((BASE_BAND, BASE_FILL), (OURS_BAND, OURS_FILL),
                                    (GAIN_BAND, GAIN_FILL)):
            axes.add_patch(plt.Rectangle((left, y - row_height), right - left, row_height,
                                         facecolor=fill, edgecolor="none", alpha=0.6))

        baseline = y - row_height / 2
        axes.text(CENTRES[0], baseline, row["shot"], ha="center", va="center",
                  fontsize=11.5, fontweight="bold")
        axes.text(CENTRES[1], baseline, f"{row['template'][0]:.4f}", ha="center",
                  va="center", fontsize=11, color="#5a6672")
        axes.text(CENTRES[2], baseline, f"{row['template'][1]:.4f}", ha="center",
                  va="center", fontsize=11, color="#5a6672")
        axes.text(CENTRES[3], baseline, f"{row['ours'][0]:.4f}", ha="center",
                  va="center", fontsize=11.5, fontweight="bold", color="#1f5c34")
        axes.text(CENTRES[4], baseline, f"{row['ours'][1]:.4f}", ha="center",
                  va="center", fontsize=11.5, fontweight="bold", color="#1f5c34")
        axes.text(CENTRES[5], baseline, f"{row['gain'][0]:+.4f}", ha="center",
                  va="center", fontsize=11, color="#8a5a12")
        axes.text(CENTRES[6], baseline, f"{row['gain'][1]:+.4f}", ha="center",
                  va="center", fontsize=11, color="#8a5a12")

        axes.plot([0.008, 0.992], [y - row_height, y - row_height],
                  color=RULE, linewidth=0.6, alpha=0.7)

    axes.text(0.008, 0.965, "AUROC on six VisA categories, mean over three reference selections",
              fontsize=11.5, fontweight="bold", ha="left", va="bottom", color="#22303f")
    axes.text(0.008, 0.02,
              "Higher is better. Gain is the method minus the template baseline. "
              "Image AUROC is the primary metric; pixel AUROC covers all test pixels.",
              fontsize=8.5, color="#5a6672", ha="left", va="bottom")

    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(f"Wrote {output}")


def main():
    parser = argparse.ArgumentParser(description="Render the AUROC comparison as an image.")
    parser.add_argument("--template", type=Path, default=Path("experiments/template_metrics.json"))
    parser.add_argument("--method", type=Path, default=Path("outputs/anomalydino-full/metrics.json"))
    parser.add_argument("--method-label", default="AnomalyDINO")
    parser.add_argument("--output", type=Path, default=Path("outputs/figures/comparison-table.png"))
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args()
    render(args.template, args.method, args.method_label, args.output, args.dpi)


if __name__ == "__main__":
    main()