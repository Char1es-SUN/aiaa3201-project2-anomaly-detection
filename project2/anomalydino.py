import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from .data import (
    CALIBRATION_COUNT,
    DATA_ROOT,
    anomaly_map_path,
    read_json,
    run_directory,
    test_image_ids,
    write_json,
)

# Official AnomalyDINO defaults for VisA: DINOv2 ViT-S/14 at a 448 pixel short
# edge with "agnostic" preprocessing (background masking + rotated references).
RESOLUTION = 448
MODEL_NAME = "dinov2_vits14"
MASKING_THRESHOLD = 10
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS = PROJECT_ROOT / "checkpoints" / "dinov2_vits14_pretrain.pth"
TIMM_MODEL = "vit_small_patch14_dinov2"

# faiss GPU contexts must outlive the index that uses them; keyed by device id.
_FAISS_GPU_RESOURCES = {}


def add_vendor_path():
    """Import the vendored official AnomalyDINO implementation."""
    vendor = PROJECT_ROOT / "vendor" / "AnomalyDINO"
    if not vendor.is_dir():
        raise SystemExit(
            f"Vendored AnomalyDINO not found at {vendor}. Run:\n"
            f"  git clone https://github.com/dammsi/AnomalyDINO.git vendor/AnomalyDINO"
        )
    if str(vendor) not in sys.path:
        sys.path.insert(0, str(vendor))


def load_model(device, weights=DEFAULT_WEIGHTS):
    """Load DINOv2 ViT-S/14 from a local checkpoint.

    Upstream resolves the architecture through `torch.hub`, which needs GitHub.
    This loader builds the identical timm architecture and loads the same
    official weights, so the features match without network access.
    """
    add_vendor_path()
    import timm
    import torch
    from src.backbones import DINOv2Wrapper

    weights = Path(weights)
    if not weights.is_file():
        raise SystemExit(
            f"DINOv2 weights not found at {weights}.\n"
            f"Download them in a browser from:\n"
            f"  https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/"
            f"dinov2_vits14_pretrain.pth"
        )

    class LocalDINOv2Wrapper(DINOv2Wrapper):
        def load_model(self):
            model = timm.create_model(TIMM_MODEL, pretrained=False,
                                      dynamic_img_size=True, num_classes=0)
            state = torch.load(weights, map_location="cpu", weights_only=True)
            # `mask_token` belongs to the iBOT pretraining objective and is
            # unused at inference, so dropping it keeps the load lossless.
            state.pop("mask_token", None)
            model.load_state_dict(state, strict=True)
            model.eval()
            self.patch_size = model.patch_embed.patch_size[0]
            self.transform = self._dino_transform()
            return model.to(self.device)

        def extract_features(self, image_tensor):
            if self.layers is not None:
                raise NotImplementedError(
                    "The local loader only supports the last transformer block.")
            with torch.inference_mode():
                batch = image_tensor.unsqueeze(0).to(self.device)
                tokens = self.model.forward_intermediates(
                    batch, indices=[-1], norm=True, output_fmt="NLC",
                    intermediates_only=True)[0]
            return tokens[0].float().cpu().numpy()

    return LocalDINOv2Wrapper(MODEL_NAME, device, smaller_edge_size=RESOLUTION)


def load_coreset():
    from .coreset import sample_coreset

    return sample_coreset


def load_score_function():
    from src.post_eval import mean_top1p

    return mean_top1p


def load_rotation():
    from src.utils import augment_image

    return augment_image


def read_rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read image {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _faiss_gpu_available():
    try:
        import faiss
    except ImportError:
        return False
    return hasattr(faiss, "StandardGpuResources") and faiss.get_num_gpus() > 0


def resolve_search_backend(requested):
    """Concrete "cpu"/"cuda"; None means cuda when faiss sees a GPU."""
    if requested in ("cpu", "cuda"):
        return requested
    return "cuda" if _faiss_gpu_available() else "cpu"


def limit_cpu_threads(cpu_threads, faiss_threads=0):
    """Cap the CPU thread pools each library starts by default.

    Every library picks one thread per core unless told otherwise, and the
    per-image work here is small enough that the pools spend their time
    synchronising. `sweep.py` applies the same limits inline.
    """
    if not cpu_threads or cpu_threads <= 0:
        return
    import cv2
    import faiss
    import torch

    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        pass
    else:
        threadpool_limits(cpu_threads)      # BLAS + OpenMP pools (NumPy, SciPy, sklearn)
    torch.set_num_threads(cpu_threads)
    cv2.setNumThreads(cpu_threads)
    # The exact search is the one step that keeps scaling with threads, so it
    # can be given more than the rest of the pipeline.
    faiss.omp_set_num_threads(faiss_threads or cpu_threads)
    # Keep the GPU search numerically equal to the CPU one.
    torch.backends.cuda.matmul.allow_tf32 = False


def masked_features(model, image, masking):
    """Patch features and the foreground mask for one image."""
    tensor, grid_size = model.prepare_image(image)
    features = model.extract_features(tensor)
    mask = model.compute_background_mask(
        features, grid_size, threshold=MASKING_THRESHOLD, masking_type=masking)
    return features, grid_size, np.asarray(mask, dtype=bool)


def build_index(model, reference_paths, masking, rotation, keep_ratio, seed,
                measurements=None, search_backend="cpu", gpu_id=0):
    import faiss

    sample_coreset = load_coreset()
    augment_image = load_rotation()
    banks = []
    for reference_path in reference_paths:
        image = read_rgb(reference_path)
        # Upstream "agnostic" preprocessing rotates each reference into eight
        # views, which is what makes a single reference usable in 1-shot.
        views = augment_image(image) if rotation else [image]
        for view in views:
            # Keep every reference patch, as in the upstream default.
            features, _, _ = masked_features(model, view, False)
            banks.append(features.astype(np.float32))
    features = np.concatenate(banks, axis=0).astype(np.float32)

    full_size = int(features.shape[0])
    coreset_start = _now()
    if keep_ratio is not None:
        features = sample_coreset(features, (keep_ratio,), seed=seed,
                                  device=str(model.device))
    coreset_ms = 1000 * (_now() - coreset_start)
    if measurements is not None:
        measurements["selection_ms"] = coreset_ms
    if features.shape[0] == 0:
        raise ValueError("The compressed feature bank is empty")

    faiss.normalize_L2(features)
    if search_backend == "cuda":
        if not hasattr(faiss, "StandardGpuResources"):
            raise ValueError("search_backend='cuda' needs faiss-gpu, which is not importable")
        if gpu_id >= faiss.get_num_gpus():
            raise ValueError(f"faiss-gpu id {gpu_id} is not available "
                             f"({faiss.get_num_gpus()} GPU(s) visible to faiss)")
        resources = faiss.StandardGpuResources()
        resources.setTempMemory(256 * 1024 ** 2)
        if hasattr(faiss, "GpuIndexFlatConfig"):
            config = faiss.GpuIndexFlatConfig()
            config.device = gpu_id
            config.useFloat16 = False
            index = faiss.GpuIndexFlatL2(resources, features.shape[1], config)
        else:
            index = faiss.GpuIndexFlatL2(resources, features.shape[1])
        _FAISS_GPU_RESOURCES[gpu_id] = resources   # keep the context alive
    else:
        index = faiss.IndexFlatL2(features.shape[1])
    index.add(features)
    return index, int(features.shape[0]), full_size


def score_one(model, index, image_path, masking, mean_top1p, measurements=None):
    """Raw patch-grid distances for one test image plus its image-level score."""
    import faiss

    image = read_rgb(image_path)
    features, grid_size, mask = masked_features(model, image, masking)
    queries = np.ascontiguousarray(features[mask].astype(np.float32))
    faiss.normalize_L2(queries)
    search_start = _now()
    distances, _ = index.search(queries, k=1)
    if measurements is not None:
        measurements.append(1000 * (_now() - search_start))
    # Dividing the squared L2 distance of unit vectors by two gives the
    # cosine distance, matching upstream `knn_metric="L2_normalized"`.
    distances = distances[:, 0] / 2

    patches = np.zeros(mask.shape[0], dtype=np.float64)
    patches[mask] = distances
    anomaly_map = patches.reshape(grid_size)
    return float(mean_top1p(patches)), anomaly_map


def run(model, root, reference_ids, calibration_ids, test_ids, output, options):
    import torch

    use_cuda = options.device.startswith("cuda")

    if use_cuda:
        torch.cuda.synchronize()
    bank_start = _now()
    bank_measurements = {}
    index, bank_size, full_bank_size = build_index(
        model,
        [root / image_id for image_id in reference_ids],
        options.masking,
        options.rotation,
        options.keep_ratio,
        options.seed,
        bank_measurements,
        getattr(options, "search_backend", "cpu"),
        getattr(options, "faiss_gpu_id", 0),
    )
    if use_cuda:
        torch.cuda.synchronize()
    bank_ms = 1000 * (_now() - bank_start)

    mean_top1p = load_score_function()
    for _ in range(options.warmup):
        score_one(model, index, root / test_ids[0], options.masking, mean_top1p)
    if use_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    calibration_scores = []
    for image_id in calibration_ids:
        score, _ = score_one(model, index, root / image_id, options.masking, mean_top1p)
        calibration_scores.append(score)
    if use_cuda:
        torch.cuda.synchronize()

    scores = {}
    elapsed = 0.0
    peak_gpu_memory_mib = 0
    search_times = []
    for image_id in test_ids:
        image_start = _now()
        score, anomaly_map = score_one(model, index, root / image_id, options.masking,
                                       mean_top1p, search_times)
        if use_cuda:
            torch.cuda.synchronize()
        elapsed += _now() - image_start
        scores[image_id] = score
        map_path = anomaly_map_path(output, image_id)
        map_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(map_path, anomaly_map, allow_pickle=False)
        if use_cuda:
            peak_gpu_memory_mib = max(
                peak_gpu_memory_mib,
                int(torch.cuda.max_memory_allocated() / (1024 ** 2)),
            )

    write_json(output / "predictions.json", {
        "scores": scores,
        "threshold": float(np.percentile(calibration_scores, 95)),
        "calibration_scores": calibration_scores,
        "calibration_images": list(calibration_ids),
        "references": list(reference_ids),
        "method": "AnomalyDINO",
        "model": MODEL_NAME,
        "resolution": RESOLUTION,
        "preprocess": {"masking": options.masking, "reference_masking": False,
                       "rotation": options.rotation,
                       "knn_metric": "L2_normalized", "k_neighbors": 1},
        "coreset": {"keep_ratio": options.keep_ratio, "bank_size": bank_size,
                    "full_bank_size": full_bank_size,
                    "selection_ms": bank_measurements["selection_ms"],
                    "device": str(model.device)},
        "mean_inference_ms": 1000 * elapsed / len(scores),
        "mean_search_ms": float(np.mean(search_times)),
        "feature_bank_mib": bank_size * index.d * 4 / (1024 ** 2),
        "memory_bank_ms": bank_ms,
        "peak_gpu_memory_mib": peak_gpu_memory_mib,
        "device": options.device,
        "search_backend": getattr(options, "search_backend", "cpu"),
    })


def _now():
    import time

    return time.perf_counter()


def selected_runs(split, shots, seeds):
    """Manifest reference slices restricted to the requested shots and seeds."""
    for shot, seed_map in split["references"].items():
        if shots is not None and shot not in shots:
            continue
        for seed, references in seed_map.items():
            if seeds is not None and seed not in seeds:
                continue
            yield shot, seed, references


def main():
    parser = argparse.ArgumentParser(
        description="Run official AnomalyDINO with the shared VisA reference selections.")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--manifest", type=Path, default=Path("outputs/references.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/anomalydino"))
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--categories", nargs="+", help="Limit to these categories.")
    parser.add_argument("--shots", nargs="+", help="Limit to these shot counts.")
    parser.add_argument("--seeds", nargs="+", help="Limit to these seeds.")
    parser.add_argument("--device", default="cuda:0" if _cuda_available() else "cpu")
    parser.add_argument("--search-backend", choices=("cpu", "cuda"), default=None,
                        help="Where the exact kNN search runs. Default: cuda when faiss-gpu "
                             "sees a GPU, otherwise cpu.")
    parser.add_argument("--faiss-gpu-id", type=int, default=0,
                        help="CUDA device used by the faiss search (default 0).")
    parser.add_argument("--cpu-threads", type=int, default=2,
                        help="CPU threads per library for preprocessing, forward and masking "
                             "(0 = one per core, which is slower on a shared machine).")
    parser.add_argument("--faiss-threads", type=int, default=0,
                        help="CPU threads for the search when --search-backend cpu "
                             "(0 = same as --cpu-threads).")
    parser.add_argument("--faiss-on-cpu", action=argparse.BooleanOptionalAction, default=None,
                        help="Deprecated alias: --faiss-on-cpu forces --search-backend cpu.")
    parser.add_argument("--no-masking", action="store_true",
                        help="Disable background masking (upstream agnostic enables it for VisA).")
    parser.add_argument("--no-rotation", action="store_true",
                        help="Disable the eight-view reference rotation augmentation.")
    parser.add_argument("--keep-ratio", type=float, default=None,
                        help="Coreset retention ratio in (0, 1] for the compressed bank. "
                             "Omit for the full feature bank.")
    parser.add_argument("--warmup", type=int, default=5,
                        help="Untimed warmup passes so CUDA startup does not skew the timing.")
    parser.add_argument("--overwrite", action="store_true", help="Rerun finished runs.")
    args = parser.parse_args()

    if args.keep_ratio is not None and not 0 < args.keep_ratio <= 1:
        parser.error(f"--keep-ratio must be in (0, 1], got {args.keep_ratio}")

    if args.faiss_on_cpu:
        args.search_backend = "cpu"
    if args.search_backend == "cuda" and not _faiss_gpu_available():
        parser.error("--search-backend cuda needs faiss-gpu: faiss.StandardGpuResources is "
                     "missing or no CUDA device is visible to faiss")
    args.search_backend = resolve_search_backend(args.search_backend)
    limit_cpu_threads(args.cpu_threads, args.faiss_threads)
    search_label = (f"cuda:{args.faiss_gpu_id}" if args.search_backend == "cuda"
                    else f"cpu/{args.faiss_threads or args.cpu_threads} threads")
    print(f"device={args.device}  cpu_threads={args.cpu_threads}  search={search_label}",
          flush=True)

    manifest = read_json(args.manifest)
    categories = args.categories or list(manifest)
    unknown = sorted(set(categories) - set(manifest))
    if unknown:
        parser.error(f"Categories not in manifest: {unknown}")
    shots = {str(shot) for shot in args.shots} if args.shots else None
    seeds = {str(seed) for seed in args.seeds} if args.seeds else None

    model = load_model(args.device, args.weights)
    for category in categories:
        split = manifest[category]
        test_ids = test_image_ids(args.data_root, category)
        calibration_ids = split["calibration"][:CALIBRATION_COUNT]
        for shot, seed, references in selected_runs(split, shots, seeds):
            output = run_directory(args.output, category, shot, seed)
            if (output / "predictions.json").exists() and not args.overwrite:
                print(f"Skipping finished run {output}", flush=True)
                continue
            options = argparse.Namespace(
                masking=not args.no_masking,
                rotation=not args.no_rotation,
                device=args.device,
                keep_ratio=args.keep_ratio,
                seed=int(seed),
                warmup=max(0, args.warmup),
                search_backend=args.search_backend,
                faiss_gpu_id=args.faiss_gpu_id,
            )
            label = "full" if args.keep_ratio is None else f"keep {args.keep_ratio:g}"
            print(f"AnomalyDINO {category}, {shot}-shot, seed {seed}, bank {label}",
                  flush=True)
            run(model, args.data_root, references, calibration_ids, test_ids, output, options)
            print(f"  wrote {output}", flush=True)


def _cuda_available():
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


if __name__ == "__main__":
    main()
