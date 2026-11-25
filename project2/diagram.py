"""Draw the AnomalyDINO pipeline diagram used in the presentation video."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

STEM_COLOR = "#e9f5ec"
MERGE_COLOR = "#f7efe4"
INPUT_COLOR = "#eeeeee"

BOX_WIDTH = 2.45
BOX_HEIGHT = 1.7
BOX_FONTSIZE = 13.5
LANE_X = (4.55, 7.35, 10.15, 12.95)
MERGE_X = 16.2
MERGE_WIDTH = 2.6
INPUT_X = 1.55
INPUT_WIDTH = 2.9

STEPS = (
    "Frozen DINOv2\nViT-S/14 @ 448",
    "32x32 patch features\n(384-d each)",
    "Memory bank\n(our compression\nreplaces this)",
    "1-NN cosine distance\nthen mean of top 1%",
)


def box(axes, x, y, text, width=BOX_WIDTH, height=BOX_HEIGHT, color=INPUT_COLOR,
        dashed=False, fontsize=BOX_FONTSIZE):
    style = "round,pad=0.02,rounding_size=0.12"
    patch = FancyBboxPatch((x - width / 2, y - height / 2), width, height,
                           boxstyle=style, linewidth=1.2,
                           edgecolor="#444444", facecolor=color,
                           linestyle="--" if dashed else "-")
    axes.add_patch(patch)
    axes.text(x, y, text, ha="center", va="center", fontsize=fontsize, color="#111111",
              linespacing=1.35)


def arrow(axes, start, end, color="#444444"):
    axes.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=15,
                                   linewidth=1.3, color=color,
                                   shrinkA=2, shrinkB=2))


def render(path, dpi):
    figure, axes = plt.subplots(figsize=(17.0, 6.2))
    axes.set_xlim(0, 17.6)
    axes.set_ylim(0, 7.4)
    axes.axis("off")

    lane_y = 5.0

    axes.text(0.15, 7.0, "AnomalyDINO: few-shot anomaly detection",
              fontsize=16, fontweight="bold", ha="left")
    axes.text(LANE_X[0] - BOX_WIDTH / 2, 6.15,
              "Frozen backbone, no training — only the memory bank is built from data",
              fontsize=12, color="#2f6b40", ha="left", style="italic")

    box(axes, INPUT_X, lane_y, "Inputs\n1/2/4/8 normal\nreferences + test image",
        width=INPUT_WIDTH, height=1.9, color=INPUT_COLOR)
    input_right = INPUT_X + INPUT_WIDTH / 2
    lane_left = LANE_X[0] - BOX_WIDTH / 2

    for index, text in enumerate(STEPS):
        dashed = index == 2
        box(axes, LANE_X[index], lane_y, text, color=STEM_COLOR, dashed=dashed)
        if index:
            arrow(axes, (LANE_X[index - 1] + BOX_WIDTH / 2, lane_y),
                  (LANE_X[index] - BOX_WIDTH / 2, lane_y))
    arrow(axes, (input_right, lane_y), (lane_left, lane_y))

    box(axes, MERGE_X, lane_y, "Anomaly map\n+ image score",
        width=MERGE_WIDTH, color=MERGE_COLOR)
    box(axes, MERGE_X, 2.9, "Calibrated threshold\n95th percentile of\nheld-out normals",
        width=MERGE_WIDTH, height=1.9, color=MERGE_COLOR)
    box(axes, MERGE_X, 1.0, "OK / NG",
        width=MERGE_WIDTH, height=1.1, color=MERGE_COLOR, fontsize=15)

    arrow(axes, (LANE_X[3] + BOX_WIDTH / 2, lane_y), (MERGE_X - MERGE_WIDTH / 2, lane_y))
    arrow(axes, (MERGE_X, lane_y - BOX_HEIGHT / 2), (MERGE_X, 2.9 + 0.95))
    arrow(axes, (MERGE_X, 2.9 - 0.95), (MERGE_X, 1.0 + 0.55))

    axes.text(8.8, 0.25,
              "Every reference patch enters the bank; a test patch is scored by its "
              "distance to the closest normal patch.",
              fontsize=11.5, color="#555555", ha="center", style="italic")

    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(f"Wrote {path}")


def main():
    parser = argparse.ArgumentParser(description="Draw the AnomalyDINO pipeline diagram.")
    parser.add_argument("--output", type=Path, default=Path("outputs/figures/pipeline.png"))
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args()
    render(args.output, args.dpi)


if __name__ == "__main__":
    main()