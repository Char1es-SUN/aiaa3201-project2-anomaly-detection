# Few-Shot Industrial Visual Anomaly Detection

AIAA 3201 · Project 2

Given a few defect-free reference images per product, the system scores a test image, localizes suspected defects in a heatmap, and makes an OK/NG decision. The reference manifest, template baseline, and shared evaluator are implemented. AnomalyDINO reproduction, feature-bank compression, and the final demo are pending.

## Methods

1. **Template difference.** Resize to a 448-pixel short edge. Select the closest normal reference by mean absolute color difference, smooth the resulting difference map with a Gaussian, and average its highest-scoring 1% of pixels for the image score.
2. **AnomalyDINO.** Reproduce the official DINOv2 ViT-S/14 configuration with resolution 448 and agnostic preprocessing.
3. **Compressed feature bank.** Compare the full AnomalyDINO bank with a coreset of normal patch features using the same frozen backbone, preprocessing, and scoring.

## Experiment protocol

- Use the official VisA `1cls` split for `candle`, `capsules`, `cashew`, `chewinggum`, `fryum`, and `pipe_fryum`.
- Per category, reserve the first 20 sorted normal training images for demo calibration. Exclude them before selecting references. Record the reference filenames for each combination of 1, 2, 4, or 8 shots and seed 0, 1, or 2. Reuse those files across methods.
- Report image AUROC as the primary metric and pixel AUROC over all test images, with zero masks for normal images. Compute metrics per category, average categories equally, and report mean and standard deviation across seeds for each shot count.
- Evaluate with raw scores and maps. Set each demo threshold using the 95th percentile of the corresponding calibration scores.
- Measure per-image runtime and peak GPU memory on the same device. For the compression experiment, also report feature-bank size and nearest-neighbor search time.

## Setup

Run from the repository root with Python 3.10 or later.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt pillow

mkdir -p data/VisA
curl -L --fail -o data/VisA_20220922.tar \
  https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar
tar -xf data/VisA_20220922.tar -C data/VisA
git clone https://github.com/amazon-science/spot-diff.git data/spot-diff
python data/spot-diff/utils/prepare_data.py --split-type 1cls \
  --data-folder data/VisA --save-folder data/VisA_pytorch \
  --split-file data/spot-diff/split_csv/1cls.csv
```

The data archive is about 1.9 GB. The preparation script uses Pillow and writes the official split to `data/VisA_pytorch/1cls/`. The scripts accept `--data-root` if your prepared split is elsewhere. Keep downloaded weights in `checkpoints/`, cached features in `cache/`, and generated predictions in `outputs/`. Git ignores those directories and `data/`.

## First run

Run the template baseline for `capsules`, 1-shot, seed 0.

```sh
python -m project2.manifest --categories capsules --shots 1 --seeds 0
python -m project2.template
python -m project2.evaluate
```

Read the results in `outputs/template/metrics.json`. The pilot covered all 160 capsules test images and produced image AUROC **0.5610** and pixel AUROC **0.7318**. These numbers describe one reference selection.

To run all 72 category, shot, and seed combinations, regenerate the manifest with `python -m project2.manifest` and rerun the last two commands. To preserve the pilot results, use separate manifest and prediction paths with `--output`, `--manifest`, and `--predictions`.

## Prediction format

The shared evaluator accepts any method with the following outputs under its prediction root. A run for capsules, 1-shot, seed 0 uses `shot-1/seed-0/capsules/`.

- `predictions.json` has a `scores` object mapping dataset-relative test image IDs, such as `capsules/test/bad/001.JPG`, to raw floating-point image scores. A method may also store its calibration `threshold` and efficiency measurements in this file.
- `maps/test/bad/001.JPG.npy` contains the raw 2D float anomaly map for the same image. The evaluator resizes a map to the mask or image dimensions with bilinear interpolation when needed. Export model-specific smoothing before saving the map.

For AnomalyDINO, pass the exact `references[shot][seed]` list under each category in `outputs/references.json` to the reference loader. The manifest reserves the calibration images first, then follows upstream's deterministic contiguous slices. Export the model's image scores and pixel maps using the paths above. Then run `python -m project2.evaluate --predictions outputs/anomalydino --output outputs/anomalydino/metrics.json`.

## Team plan

See [team assignments and first integration milestone](docs/team-plan.md).

## References

- [VisA and official split preparation](https://github.com/amazon-science/spot-diff)
- [Official AnomalyDINO code](https://github.com/dammsi/AnomalyDINO)
