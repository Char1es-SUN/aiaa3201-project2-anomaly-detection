# Few-Shot Industrial Visual Anomaly Detection

AIAA 3201 · Project 2

Given a few defect-free reference images per product, the system will score a test image, localize suspected defects in a heatmap, and make an OK/NG decision. This repository currently contains the experiment plan. Implementation and results are pending.

## Methods

1. **Template difference.** Compare each test image with the closest normal reference and use the pixel differences to produce an anomaly map.
2. **AnomalyDINO.** Reproduce the official DINOv2 ViT-S/14 configuration with resolution 448 and agnostic preprocessing.
3. **Compressed feature bank.** Compare the full AnomalyDINO bank with a coreset of normal patch features using the same frozen backbone, preprocessing, and scoring.

## Experiment protocol

- Use the official VisA `1cls` split for `candle`, `capsules`, `cashew`, `chewinggum`, `fryum`, and `pipe_fryum`.
- Per category, reserve the first 20 sorted normal training images for demo calibration. Exclude them before selecting references. Record the reference filenames for each combination of 1, 2, 4, or 8 shots and seed 0, 1, or 2. Reuse those files across methods.
- Report image AUROC as the primary metric and pixel AUROC over all test images, with zero masks for normal images. Compute metrics per category, average categories equally, and report mean and standard deviation across seeds for each shot count.
- Evaluate with raw scores and maps. Set each demo threshold using the 95th percentile of the corresponding calibration scores.
- Measure per-image runtime and peak GPU memory on the same device. For the compression experiment, also report feature-bank size and nearest-neighbor search time.

## Data and local files

Prepare the dataset following the official VisA instructions. Use `data/VisA_pytorch/1cls/` as the shared dataset path relative to the repository root. Keep downloaded weights in `checkpoints/`, cached features in `cache/`, and generated predictions in `outputs/`. These directories are ignored by Git.

## Team plan

See [team assignments and first integration milestone](docs/team-plan.md).

## References

- [VisA and official split preparation](https://github.com/amazon-science/spot-diff)
- [Official AnomalyDINO code](https://github.com/dammsi/AnomalyDINO)
