import argparse
from pathlib import Path

from .data import CALIBRATION_COUNT, CATEGORIES, DATA_ROOT, SEEDS, SHOTS, image_ids, write_json


def build_manifest(root, categories, shots, seeds):
    manifest = {}
    for category in categories:
        normal_images = image_ids(root, Path(category) / "train" / "good")
        calibration = normal_images[:CALIBRATION_COUNT]
        pool = normal_images[CALIBRATION_COUNT:]
        if len(pool) < max(shots) * (max(seeds) + 1):
            raise ValueError(f"{category} has too few normal images for the requested runs")
        references = {
            str(shot): {
                str(seed): pool[seed * shot:(seed + 1) * shot]
                for seed in seeds
            }
            for shot in shots
        }
        manifest[category] = {"calibration": calibration, "references": references}
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Record VisA calibration and reference images.")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output", type=Path, default=Path("outputs/references.json"))
    parser.add_argument("--categories", nargs="+", choices=CATEGORIES, default=CATEGORIES)
    parser.add_argument("--shots", nargs="+", type=int, choices=SHOTS, default=SHOTS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    args = parser.parse_args()

    manifest = build_manifest(args.data_root, args.categories, args.shots, args.seeds)
    write_json(args.output, manifest)
    print(f"Wrote reference selections for {len(manifest)} categories to {args.output}")


if __name__ == "__main__":
    main()
