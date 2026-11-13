import argparse
import csv
from pathlib import Path

from .data import read_json

METRICS = ("image_auroc", "pixel_auroc")


def coverage(results):
    return {
        (shot, seed, category)
        for shot, summary in results.items()
        for seed, run in summary["seeds"].items()
        for category in run["categories"]
    }


def main():
    parser = argparse.ArgumentParser(description="Compare methods evaluated on the same VisA runs.")
    parser.add_argument("--method", nargs=2, action="append", required=True,
                        metavar=("NAME", "METRICS_JSON"))
    parser.add_argument("--output", type=Path, default=Path("outputs/comparison.csv"))
    args = parser.parse_args()
    methods = {}
    expected_runs = None
    for name, path in args.method:
        if name in methods:
            parser.error(f"Duplicate method name: {name}")
        results = read_json(Path(path))
        runs = coverage(results)
        if not runs:
            parser.error(f"No evaluated runs in {path}")
        if expected_runs is None:
            expected_runs = runs
        if runs != expected_runs:
            missing = sorted(expected_runs - runs)
            extra = sorted(runs - expected_runs)
            parser.error(f"{name}: missing runs {missing[:5]}, unexpected runs {extra[:5]}")
        methods[name] = results

    args.output.parent.mkdir(parents=True, exist_ok=True)
    columns = ["method", "shots"] + [
        f"{metric}_{stat}" for metric in METRICS for stat in ("mean", "std")
    ]
    with args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(columns)
        for name, results in methods.items():
            for shots, summary in sorted(results.items(), key=lambda item: int(item[0])):
                writer.writerow([name, shots] + [
                    summary[metric][stat] for metric in METRICS for stat in ("mean", "std")
                ])
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
