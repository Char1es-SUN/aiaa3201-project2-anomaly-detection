"""Render the reference-cost table as a slide image.

Values are computed from the finished AnomalyDINO runs, so the figure stays in
sync with the predictions instead of being typed in by hand.
"""

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SHOTS = ("1", "2", "4", "8")
CENTRES = (0.14, 0.47, 0.82)

FEATURE_DIM = 384
HEADER = ("References", "Bank vectors", "Bank memory (float32)")

HEADER_FILL = "#22303f"
BAND_FILL = "#f2f5f8"
HIGHLIGHT_FILL = "#f7efe4"
ACCENT = "#8a5a12"


def collect(prediction_root):
    bank, latency = defaultdict(list), defaultdict(list)
    # The prediction root is outputs/<run>/shot-<n>/seed-<s>/<category>/.
    depth = len(Path(prediction_root).parts)
    for path in glob.glob(str(Path(prediction_root) / "shot-*" / "seed-*" / "*" / "predictions.json")):
        shot = Path(path).parts[depth].split("-")[1]
        prediction = json.loads(Path(path).read_text(encoding="utf-8"))
        bank[shot].append(prediction["coreset"]["bank_size"])
        latency[shot].append(prediction["mean_inference_ms"])
    rows = []
    for shot in SHOTS:
        if shot not in bank:
            continue
        rows.append({
            "shot": shot,
            "bank": sum(bank[shot]) / len(bank[shot]),
            "bank_max": max(bank[shot]),
            "latency": sum(latency[shot]) / len(latency[shot]),
            "latency_max": max(latency[shot]),
        })
    return rows


def render(rows, output, dpi):
    if not rows:
        raise SystemExit("No predictions found")

    figure, axes = plt.subplots(figsize=(10.2, 4.6))
    axes.set_xlim(0, 1)
    axes.set_ylim(0, 1)
    axes.axis("off")

    axes.text(0.02, 0.955, "Cost grows with the number of references",
              fontsize=15, fontweight="bold", ha="left", va="bottom", color="#22303f")

    top, header_height, row_height = 0.86, 0.115, 0.135
    axes.add_patch(plt.Rectangle((0.02, top - header_height), 0.96, header_height,
                                 facecolor=HEADER_FILL, edgecolor="none"))
    for x, text in zip(CENTRES, HEADER):
        axes.text(x, top - header_height / 2, text, ha="center", va="center",
                  color="white", fontsize=11, fontweight="bold")

    for index, row in enumerate(rows):
        y = top - header_height - index * row_height
        last = index == len(rows) - 1
        if last:
            axes.add_patch(plt.Rectangle((0.02, y - row_height), 0.96, row_height,
                                         facecolor=HIGHLIGHT_FILL, edgecolor="none"))
        elif index % 2:
            axes.add_patch(plt.Rectangle((0.02, y - row_height), 0.96, row_height,
                                         facecolor=BAND_FILL, edgecolor="none"))
        middle = y - row_height / 2
        weight = "bold" if last else "normal"
        colour = ACCENT if last else "#1b2733"
        axes.text(CENTRES[0], middle, row["shot"], ha="center", va="center",
                  fontsize=13, fontweight=weight, color=colour)
        axes.text(CENTRES[1], middle, f"{row['bank'] / 1000:.1f}k", ha="center",
                  va="center", fontsize=13, fontweight=weight, color=colour)
        axes.text(CENTRES[2], middle, f"{row['bank'] * FEATURE_DIM * 4 / 1024 ** 2:.0f} MiB",
                  ha="center", va="center", fontsize=13, fontweight=weight, color=colour)
        axes.plot([0.02, 0.98], [y - row_height, y - row_height],
                  color="#9aa5b1", linewidth=0.6, alpha=0.7)

    first, final = rows[0], rows[-1]
    bank_ratio = final["bank"] / first["bank"]
    axes.text(0.02, 0.128,
              f"{bank_ratio:.1f}x the vectors and {bank_ratio:.1f}x the memory",
              fontsize=12.5, fontweight="bold", color=ACCENT, ha="left")
    axes.text(0.02, 0.068,
              "Per category, 384-d float32, mean over 72 runs. Worst case: "
              f"{final['bank_max'] / 1000:.0f}k vectors, "
              f"{final['bank_max'] * FEATURE_DIM * 4 / 1024 ** 2:.0f} MiB.",
              fontsize=9, color="#5a6672", ha="left")

    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(f"Wrote {output}")
    for row in rows:
        print(f"  {row['shot']}-shot  bank {row['bank']:.0f}  latency {row['latency']:.0f} ms")


def main():
    parser = argparse.ArgumentParser(description="Render the reference-cost table image.")
    parser.add_argument("--predictions", type=Path, default=Path("outputs/anomalydino-full"))
    parser.add_argument("--output", type=Path, default=Path("outputs/figures/cost-table.png"))
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args()
    render(collect(args.predictions), args.output, args.dpi)


if __name__ == "__main__":
    main()