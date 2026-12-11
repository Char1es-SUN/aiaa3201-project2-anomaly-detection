# Few-Shot Industrial Visual Anomaly Detection

AIAA 3201 · Project 2

Given a few defect-free reference images per product, the system scores a test image, localizes suspected defects in a heatmap, and makes an OK/NG decision. This repository includes the template baseline, full and compressed AnomalyDINO banks, shared VisA evaluation, and a demo.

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

## Full baseline evaluation

Use the checked-in [reference manifest](experiments/visa_references.json) for all 72 category, shot, and seed combinations. The full baseline writes about 11 GiB of floating-point maps.

```sh
python -m project2.template --manifest experiments/visa_references.json \
  --output outputs/template-full
python -m project2.evaluate --manifest experiments/visa_references.json \
  --predictions outputs/template-full --output outputs/template-full/metrics.json
```

[Baseline metrics](experiments/template_metrics.json) include all category and seed results. See the [summary](experiments/template_summary.csv), [category breakdown](experiments/template_by_category.csv), and [CPU timings](experiments/template_timing.json). The [report section](report/zhicheng.tex) can be included from the team's CVPR main file with `\input{report/zhicheng}`. Merge [the VisA reference](report/visa.bib) into the team's bibliography.

## AnomalyDINO

[AnomalyDINO](https://github.com/dammsi/AnomalyDINO) is reproduced from the official implementation using the shared reference selections. DINOv2 ViT-S/14 stays frozen, reference patch features form a memory bank, and a test image is scored by the mean of its highest 1% nearest-neighbor distances. The [vendored code](vendor/AnomalyDINO) is unmodified apart from the coreset helper.

### Setup

**Create a Python 3.11 environment.** The shared `.venv` targets Python 3.14, where neither `faiss` nor the CUDA PyTorch build has a wheel. Install Python 3.11 first if `py -3.11` is not available (`winget install Python.Python.3.11`).

Windows
```sh
py -3.11 -m venv .venv-anomalydino
.venv-anomalydino\Scripts\activate
```
Linux/macOS
```sh
python3.11 -m venv .venv-anomalydino
source .venv-anomalydino/bin/activate
```

**Install the official code and its requirements.**

```sh
git clone https://github.com/dammsi/AnomalyDINO.git vendor/AnomalyDINO
```

`faiss-gpu-cu12` has no Windows wheel. On Windows, replace that line in `vendor/AnomalyDINO/requirements.txt`:

```
faiss-gpu-cu12 # GPU similarity search (CUDA 12, Python 3.10-3.13), or faiss-cpu (use --faiss_on_cpu)
```

with:

```
faiss-cpu
```

On Linux leave the file unchanged. The requirements do not pin PyTorch, so install the CUDA build first for GPU inference, then the rest:

```sh
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r vendor/AnomalyDINO/requirements.txt
```

Upstream falls back to CPU search with `--faiss_on_cpu`, and `project2.anomalydino` searches on the GPU whenever faiss-gpu is importable, so `faiss-cpu` is the right choice on Windows. On Linux, `faiss-gpu-cu12` installs from the same requirements file and enables `--search-backend cuda`. The requirements pin `opencv-python==4.11.0.86`; keep that pin, because OpenCV 5 changes the rotation interpolation, so the eight rotated reference views no longer match upstream.

**Download the backbone weights.** Place the official DINOv2 ViT-S/14 checkpoint at `checkpoints/dinov2_vits14_pretrain.pth` (about 84 MB):

```
https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth
```

`project2.anomalydino` builds the architecture with `timm` and loads this checkpoint directly, so a run needs no download.

### Pilot run

Evaluate a pilot against a matching manifest. The full 72-run manifest would expect the other 71 runs and fail.

```sh
python -m project2.anomalydino --manifest experiments/visa_references.json \
  --categories capsules --shots 1 --seeds 0 --output outputs/anomalydino
python -m project2.manifest --categories capsules --shots 1 --seeds 0 \
  --output outputs/pilot.json
python -m project2.evaluate --manifest outputs/pilot.json \
  --predictions outputs/anomalydino --output outputs/anomalydino/metrics.json
```


### Full evaluation

```sh
python -m project2.anomalydino --manifest experiments/visa_references.json \
  --output outputs/anomalydino
python -m project2.evaluate --manifest experiments/visa_references.json \
  --predictions outputs/anomalydino --output outputs/anomalydino/metrics.json
```

All 72 runs take roughly 50 minutes on the MX450 and write about 130 MB of maps. Finished runs are skipped unless `--overwrite` is given, so an interrupted sweep can resume.

On a shared server the default thread count matters more than the backbone. Every library starts one thread per core, so passes that take milliseconds spend their time synchronising. `--cpu-threads` (default 2) caps the preprocessing, forward, and masking pools, and `--faiss-threads` sets the CPU search separately because the exact search is the one step that keeps scaling with threads. The 8-shot bank searches 60–80k vectors per image, which costs close to a second per image on CPU alone, so the search defaults to the GPU whenever `faiss-gpu` is importable:

```sh
python -m project2.anomalydino --manifest experiments/visa_references.json \
  --cpu-threads 2 --search-backend cuda --output outputs/anomalydino
```

`--search-backend cpu` forces the CPU search, and `--faiss-on-cpu` is kept as an alias for it. The scores are unchanged, because the flat L2 search is exact either way. Only `mean_inference_ms` and the bank timings then describe GPU search; measure CPU search latency separately with `project2.benchmark` if the report needs it, passing the same `--search-backend`.

Pixel AUROC is not directly comparable with the AnomalyDINO paper. Upstream scores segmentation on a full-resolution map smoothed with a Gaussian of sigma 4, while this pipeline stores the raw patch grid, which is exactly what upstream's own `.npy` files hold and what the shared evaluator resizes. Image AUROC is unaffected by that difference.

### Compressed feature bank

`--keep-ratio` replaces the full bank with a greedy k-center coreset of the normal patch features. The backbone, preprocessing, scoring, and calibration stay fixed, so the ablation isolates bank size. Write each ratio to its own prediction root.

```sh
python -m project2.anomalydino --manifest experiments/visa_references.json \
  --keep-ratio 0.25 --output outputs/compressed25
python -m project2.evaluate --manifest experiments/visa_references.json \
  --predictions outputs/compressed25 --output outputs/compressed25/metrics.json
```

`predictions.json` records `bank_size` and `full_bank_size` for each run. Retention ratios compose when repeated in one call, but a separate root per ratio keeps the evaluator and the comparison script simple.

### Server sweep

Run 25% and 50% retention on a CUDA machine with the prepared six-category
split, backbone checkpoint, and upstream repository installed as above.
The sweep uses `faiss-gpu-cu12` for exact GPU search by default. With
`faiss-cpu` installed, pass `--search-backend cpu`.

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
python -m project2.sweep --output outputs/server --ratios 0.25 0.5
```

The sweep runs one GPU inference job at a time and evaluates completed runs
with three CPU workers. Each method gets 72 configurations. It records
calibration scores, reference filenames, feature-bank size, coreset selection
time, nearest-neighbor search time, inference time, and inference GPU memory.
Completed predictions and evaluations support resuming an interrupted sweep.
Use `--skip-evaluation` to export predictions for the same evaluator on another
machine. Keep the complete prediction directory structure when transferring.

Reference images contribute all patches, matching the upstream default.
Foreground masking applies to calibration and test images. On CUDA, greedy
k-center selection uses full-dimensional squared L2 distances on the original
features, followed by L2 normalization for cosine-distance retrieval. The CPU
implementation remains available through `sample_coreset(..., device="cpu")`.
The two backends can resolve numerical ties differently.

Inference time includes decoding, feature extraction, foreground masking and
FAISS search. Each result records its search backend. Timing comparisons
require the same backend. Inference time excludes reference-bank construction and output writing.
`peak_gpu_memory_mib` is the PyTorch allocator peak during inference.
GPU FAISS allocations are outside that allocator. Feature-bank storage is
reported separately as `feature_bank_mib`. Shared GPU and CPU load can affect timings.

The [A6000 sweep summary](experiments/a6000_20261120_compression_summary.csv)
contains all four shot counts for both retention ratios. Each ratio covers
72 runs using the shared manifest. AUROC values average categories equally
and report variation across the three reference selections in the
[25% metrics](experiments/a6000_20261120_compress25_metrics.json) and
[50% metrics](experiments/a6000_20261120_compress50_metrics.json).
The [environment record](experiments/a6000_20261120_environment.json)
includes package versions and source/checkpoint hashes.

| References | 25% image AUROC | 25% pixel AUROC | 50% image AUROC | 50% pixel AUROC |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.9453 | 0.9755 | 0.9466 | 0.9764 |
| 2 | 0.9538 | 0.9776 | 0.9539 | 0.9781 |
| 4 | 0.9618 | 0.9796 | 0.9609 | 0.9799 |
| 8 | 0.9668 | 0.9810 | 0.9670 | 0.9812 |

Both runs use exact GPU FAISS search and CUDA greedy selection. The shared
local evaluator computes pixel AUROC from the exported raw maps. Timing
columns average category/run measurements at each shot count. At eight
references, average feature-bank storage is 29.875 MiB for 25% retention
and 59.75 MiB for 50% retention.

### Combined VisA results

The [comparison CSV](experiments/visa_comparison.csv) includes the template
baseline, the full AnomalyDINO bank, and 10%, 25%, and 50% retention at
1, 2, 4, and 8 shots. The AUROC columns give the mean and population standard
deviation over three reference selections, with equal weight for each category.

| Method, 8-shot | Image AUROC | Pixel AUROC | Mean float32 feature bank (MiB) |
| --- | ---: | ---: | ---: |
| Template difference | 0.6100 | 0.7787 | — |
| AnomalyDINO (full) | 0.9664 | 0.9811 | 119.50 |
| AnomalyDINO (10%) | 0.9671 | 0.9801 | 11.95 |
| AnomalyDINO (25%) | 0.9668 | 0.9810 | 29.88 |
| AnomalyDINO (50%) | 0.9670 | 0.9812 | 59.75 |

At 8 shots, the 25% bank used 75% less feature storage than the full bank
and its mean Image AUROC was within 0.0004. The 10% bank had lower mean
Pixel AUROC than the full bank at all four shot counts.

The [full-bank metrics](experiments/meixuan_20261210_anomalydino_metrics.json)
and [10% metrics](experiments/meixuan_20261210_compressed10_metrics.json)
were recomputed from the December 10 reruns. The archives supplied valid
maps and image scores for all 144 configurations. The
[validation record](experiments/meixuan_20261210_validation.json) records
coverage, archive hashes, metric differences, and the recorded runtimes.
All four AnomalyDINO configurations in this comparison used exact CUDA FAISS. The rerun archives
record the CUDA device index. Comparing timing across sweeps requires
verifying the GPU model and accounting for shared load.

The five-case comparison shows inputs, annotations, and per-method decisions
under the same 8-shot reference selection. The AnomalyDINO overlays share a
display scale.

![Five VisA cases with annotations, heatmaps, and OK/NG decisions](report/figures/compression-five-cases.png)

### Single-image inference

The demo renderer already reads an exported run, so no separate entry point is needed. AnomalyDINO distances are cosine distances around 0.1–0.5, not template 0–255 differences, so pass a fixed `--heatmap-max` near the top of the observed range.

```sh
python -m project2.demo --category capsules --shots 1 --seed 0 \
  --predictions outputs/anomalydino --method AnomalyDINO \
  --images capsules/test/bad/092.JPG capsules/test/good/010.JPG \
  --heatmap-max 0.5 --video outputs/demo/anomalydino.mp4
```

## Prediction format

The shared evaluator accepts any method with the following outputs under its prediction root. A run for capsules, 1-shot, seed 0 uses `shot-1/seed-0/capsules/`.

- `predictions.json` has a `scores` object mapping dataset-relative test image IDs, such as `capsules/test/bad/001.JPG`, to raw floating-point image scores. A method may also store its calibration `threshold` and efficiency measurements in this file.
- `maps/test/bad/001.JPG.npy` contains the raw 2D float anomaly map for the same image. The evaluator resizes a map to the mask or image dimensions with bilinear interpolation when needed. Export model-specific smoothing before saving the map.

For AnomalyDINO, pass the exact `references[shot][seed]` list under each category in `experiments/visa_references.json` to the reference loader. The manifest reserves the calibration images first, then follows upstream's deterministic contiguous slices. Export each method to a separate prediction directory, then evaluate and compare all three methods.

```sh
python -m project2.evaluate --manifest experiments/visa_references.json \
  --predictions outputs/anomalydino --output outputs/anomalydino/metrics.json
python -m project2.evaluate --manifest experiments/visa_references.json \
  --predictions outputs/compressed --output outputs/compressed/metrics.json
python -m project2.compare \
  --method Template experiments/template_metrics.json \
  --method AnomalyDINO outputs/anomalydino/metrics.json \
  --method Compressed outputs/compressed/metrics.json \
  --output outputs/comparison.csv
```

The comparison command checks category, shot, and seed coverage. The inference runs must all use the same reference manifest.

## Demo

The template demo accepts a new input image for a known product category. It displays the input, a heatmap overlay, the score, and the calibrated decision.
### Interactive demo

`demo/` is a local single-page UI: pick a product image and it shows the anomaly
score, the OK/NG decision and the heatmap for the template baseline, AnomalyDINO
or the compressed bank. All three run live on the selected image (AnomalyDINO
needs the `.venv-anomalydino` environment; without it the UI falls back to the
exported runs). See [demo/README.md](demo/README.md).

```sh
python -m demo.app --open
```

### Offline renderer

```sh
python -m project2.demo --category capsules \
  --template-image data/VisA_pytorch/1cls/capsules/test/bad/092.JPG
```

For a recorded presentation, use `--images` with dataset-relative image IDs and `--video outputs/demo/demo.mp4`. The renderer can also read AnomalyDINO exports with `--predictions`, `--method`, and a fixed `--heatmap-max` for that model's score range. Each prediction run must provide its calibration threshold in `predictions.json`.

## Team plan

See [team assignments and first integration milestone](docs/team-plan.md).

## References

- [VisA and official split preparation](https://github.com/amazon-science/spot-diff)
- [Official AnomalyDINO code](https://github.com/dammsi/AnomalyDINO)
