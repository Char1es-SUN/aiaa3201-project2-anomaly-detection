import json
from pathlib import Path

CATEGORIES = ("candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum")
SHOTS = (1, 2, 4, 8)
SEEDS = (0, 1, 2)
CALIBRATION_COUNT = 20
DATA_ROOT = Path("data/VisA_pytorch/1cls")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def image_ids(root, directory):
    paths = sorted(
        path for path in (root / directory).iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not paths:
        raise ValueError(f"No images found in {root / directory}")
    return [path.relative_to(root).as_posix() for path in paths]


def test_image_ids(root, category):
    return (
        image_ids(root, Path(category) / "test" / "good")
        + image_ids(root, Path(category) / "test" / "bad")
    )


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def run_directory(output, category, shots, seed):
    return output / f"shot-{shots}" / f"seed-{seed}" / category


def anomaly_map_path(run_dir, image_id):
    relative = Path(image_id).relative_to(Path(image_id).parts[0])
    return run_dir / "maps" / relative.with_suffix(relative.suffix + ".npy")
