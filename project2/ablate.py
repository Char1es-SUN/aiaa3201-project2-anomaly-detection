"""Build the feature-bank compression ablation tables.

Accuracy numbers come from the shared evaluator's `metrics.json` files.
Efficiency numbers come from `project2.benchmark`, which measures every bank
size back to back in one process: per-run wall-clock times drift with machine
load and cannot be compared across separately launched runs.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from .data import read_json

# (label, prediction root, retention ratio)
METHODS = (
    ("AnomalyDINO", Path("outputs/anomalydino-full"), None),
    ("Compressed-50", Path("outputs/compressed50"), 0.50),
    ("Compressed-25", Path("outputs/compressed25"), 0.25),
    ("Compressed-10", Path("outputs/compressed10"), 0.10),
)

RATIO_ORDER = {None: 0, 0.50: 1, 0.25: 2, 0.10: 3}
FEATURE_DIM = 384


def shot_order(shots):
    return sorted(shots, key=int)


def ratio_label(ratio):
    return "full" if ratio is None else f"{round(100 * ratio)}%"


def accuracy_rows(name, results, ratio):
    rows = []
    for shot in shot_order(results):
        summary = results[shot]
        rows.append({
            "method": name,
            "keep_ratio": "" if ratio is None else ratio,
            "shots": shot,
            "image_auroc_mean": summary["image_auroc"]["mean"],
            "image_auroc_std": summary["image_auroc"]["std"],
            "pixel_auroc_mean": summary["pixel_auroc"]["mean"],
            "pixel_auroc_std": summary["pixel_auroc"]["std"],
        })
    return rows


def category_rows(name, results, category):
    rows = []
    for shot in shot_order(results):
        values = [seed["categories"][category] for seed in results[shot]["seeds"].values()]
        rows.append({
            "method": name,
            "shots": shot,
            "category": category,
            "image_auroc": float(np.mean([row["image_auroc"] for row in values])),
            "pixel_auroc": float(np.mean([row["pixel_auroc"] for row in values])),
        })
    return rows


def read_latency(path):
    rows = []
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            ratio = row["keep_ratio"]
            rows.append({
                "shots": row["shots"],
                "ratio": None if ratio == "" else float(ratio),
                "bank_size": float(row["bank_size"]),
                "bank_ms": float(row["bank_ms"]),
                "forward_ms": float(row["forward_ms"]),
                "search_ms": float(row["search_ms"]),
                "total_ms": float(row["total_ms"]),
            })
    return rows


def write_csv(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {path}")


def format_metric(row, metric):
    return f"${row[metric + '_mean']:.4f} \\pm {row[metric + '_std']:.4f}$"


def write_tex(path, ablation, latency, full_label):
    baseline = {row["shots"]: row for row in ablation if row["method"] == full_label}
    lines = [
        "\\subsection{Feature-bank compression}",
        "\\label{sec:compression}",
        "We compress the AnomalyDINO normal-feature bank with greedy $k$-center",
        "coreset selection, keeping a fixed fraction of the reference patches.",
        "Backbone, preprocessing, scoring, and reference selections are unchanged,",
        "so any difference is attributable to bank size alone.",
        "",
        "\\begin{table}[t]",
        "  \\centering",
        "  \\caption{Compression ablation on the six VisA categories. Entries are",
        "  mean and standard deviation across three reference selections. Differences",
        "  are measured against the full bank at the same reference budget.}",
        "  \\label{tab:compression}",
        "  \\begin{tabular}{rrccrr}",
        "    \\toprule",
        "    Bank & References & Image AUROC & Pixel AUROC & $\\Delta$Image & $\\Delta$Pixel \\\\",
        "    \\midrule",
    ]
    for row in ablation:
        reference = baseline[row["shots"]]
        delta_image = row["image_auroc_mean"] - reference["image_auroc_mean"]
        delta_pixel = row["pixel_auroc_mean"] - reference["pixel_auroc_mean"]
        if row["method"] == full_label:
            deltas = "-- & --"
        else:
            deltas = f"${delta_image:+.4f}$ & ${delta_pixel:+.4f}$"
        lines.append(
            f"    {ratio_label(_row_ratio(row))} & {row['shots']} & "
            f"{format_metric(row, 'image_auroc')} & "
            f"{format_metric(row, 'pixel_auroc')} & {deltas} \\\\")
    lines += [
        "    \\bottomrule",
        "  \\end{tabular}",
        "\\end{table}",
        "",
    ]

    if latency:
        lines += [
            "\\begin{table}[t]",
            "  \\centering",
            "  \\caption{Bank size and latency on one device, measured back to back in a",
            "  single process on the same test images ($448$ pixel short edge, NVIDIA",
            "  MX450). Forward covers preprocessing, the frozen backbone, and masking;",
            "  search is the nearest-neighbour lookup over the bank.}",
            "  \\label{tab:efficiency}",
            "  \\begin{tabular}{rrrrrrr}",
            "    \\toprule",
            "    Bank & References & Vectors & Build (s) & Forward (ms) & Search (ms) & Total (ms) \\\\",
            "    \\midrule",
        ]
        for row in sorted(latency, key=lambda r: (int(r["shots"]), RATIO_ORDER[r["ratio"]])):
            lines.append(
                f"    {ratio_label(row['ratio'])} & {row['shots']} & "
                f"{row['bank_size']:.0f} & {row['bank_ms'] / 1000:.1f} & "
                f"{row['forward_ms']:.0f} & {row['search_ms']:.1f} & "
                f"{row['total_ms']:.0f} \\\\")
        lines += [
            "    \\bottomrule",
            "  \\end{tabular}",
            "\\end{table}",
            "",
        ]

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {path}")


def _row_ratio(row):
    ratio = row.get("keep_ratio", row.get("ratio"))
    if ratio is None or ratio == "":
        return None
    return float(ratio)


def main():
    parser = argparse.ArgumentParser(
        description="Build compression ablation tables from evaluated predictions.")
    parser.add_argument("--output-dir", type=Path, default=Path("experiments"))
    parser.add_argument("--tex", type=Path, default=Path("report/compression-tables.tex"))
    parser.add_argument("--latency", type=Path,
                        default=Path("experiments/compression_latency.csv"),
                        help="Output of project2.benchmark; omitted from the report if missing.")
    parser.add_argument("--categories-file", type=Path,
                        default=Path("experiments/visa_references.json"))
    args = parser.parse_args()

    categories = list(read_json(args.categories_file))
    ablation, by_category = [], []
    for name, root, ratio in METHODS:
        metrics = root / "metrics.json"
        if not metrics.is_file():
            print(f"Skipping {name}: {metrics} is missing")
            continue
        results = read_json(metrics)
        ablation.extend(accuracy_rows(name, results, ratio))
        for category in categories:
            by_category.extend(category_rows(name, results, category))

    if not ablation:
        raise SystemExit("No evaluated methods found; run project2.evaluate first.")

    write_csv(args.output_dir / "compression_ablation.csv",
              ["method", "keep_ratio", "shots", "image_auroc_mean", "image_auroc_std",
               "pixel_auroc_mean", "pixel_auroc_std"], ablation)
    write_csv(args.output_dir / "anomalydino_by_category.csv",
              ["method", "shots", "category", "image_auroc", "pixel_auroc"], by_category)

    latency = []
    if args.latency.is_file():
        latency = read_latency(args.latency)
        write_csv(args.output_dir / "compression_efficiency.csv",
                  ["shots", "keep_ratio", "bank_size", "bank_ms", "forward_ms",
                   "search_ms", "total_ms"],
                  [{"shots": row["shots"],
                    "keep_ratio": "" if row["ratio"] is None else row["ratio"],
                    "bank_size": row["bank_size"], "bank_ms": row["bank_ms"],
                    "forward_ms": row["forward_ms"], "search_ms": row["search_ms"],
                    "total_ms": row["total_ms"]} for row in latency])
    else:
        print(f"No latency file at {args.latency}; run project2.benchmark to add the efficiency table")

    write_tex(args.tex, ablation, latency, full_label="AnomalyDINO")

    print()
    header = f"{'method':<16}{'shots':>6}{'image':>22}{'pixel':>22}"
    print(header)
    print("-" * len(header))
    for row in ablation:
        print(f"{row['method']:<16}{row['shots']:>6}"
              f"{format_metric(row, 'image_auroc'):>22}"
              f"{format_metric(row, 'pixel_auroc'):>22}")


if __name__ == "__main__":
    main()