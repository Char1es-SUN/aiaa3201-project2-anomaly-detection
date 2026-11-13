import argparse
import math
from pathlib import Path

import cv2
import numpy as np

from .data import CATEGORIES, DATA_ROOT, SEEDS, SHOTS, read_json, run_directory
from .evaluate import read_anomaly_map
from .template import predict, read_color, resize_short_edge

FRAME_SIZE = (1280, 720)
FPS = 15
FRAME_SECONDS = 4
INK = (240, 240, 240)
MUTED = (181, 178, 173)


def put_text(canvas, text, x, y, size=0.65, color=INK, thickness=1):
    cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size,
                color, thickness, cv2.LINE_AA)


def place_image(canvas, image, left, top, width, height):
    image_height, image_width = image.shape[:2]
    scale = min(width / image_width, height / image_height)
    size = (max(1, round(image_width * scale)), max(1, round(image_height * scale)))
    fitted = cv2.resize(image, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    x = left + (width - size[0]) // 2
    y = top + (height - size[1]) // 2
    canvas[y:y + size[1], x:x + size[0]] = fitted


def render_frame(image, anomaly_map, score, threshold, method, category, image_name, heatmap_max):
    width, height = FRAME_SIZE
    canvas = np.full((height, width, 3), (31, 28, 25), dtype=np.uint8)
    rejected = score > threshold
    decision = "NG" if rejected else "OK"
    color = (110, 119, 255) if rejected else (176, 233, 134)
    if anomaly_map.shape != image.shape[:2]:
        anomaly_map = cv2.resize(anomaly_map, (image.shape[1], image.shape[0]))
    heatmap = cv2.applyColorMap(
        np.rint(np.clip(anomaly_map / heatmap_max, 0, 1) * 255).astype(np.uint8),
        cv2.COLORMAP_INFERNO,
    )
    overlay = cv2.addWeighted(image, 0.52, heatmap, 0.48, 0)
    put_text(canvas, "VisA defect inspection", 48, 66, 1.25, thickness=2)
    put_text(canvas, f"{method}  /  {category}  /  {image_name}", 48, 105, color=MUTED)
    put_text(canvas, "Input image", 48, 157)
    put_text(canvas, "Anomaly heatmap", 656, 157)
    place_image(canvas, image, 48, 175, 576, 385)
    place_image(canvas, overlay, 656, 175, 576, 385)
    cv2.line(canvas, (48, 587), (1232, 587), (84, 79, 73), 1)
    put_text(canvas, f"Anomaly score  {score:.4f}", 48, 630, 0.85, thickness=2)
    put_text(canvas, f"Calibration threshold  {threshold:.4f}", 48, 667, color=MUTED)
    put_text(canvas, decision, 1110, 657, 1.6, color=color, thickness=3)
    return canvas


def write_video(path, frames):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, FRAME_SIZE)
    if not writer.isOpened():
        raise RuntimeError(f"Cannot write video to {path}")
    try:
        for frame in frames:
            for _ in range(FPS * FRAME_SECONDS):
                writer.write(frame)
    finally:
        writer.release()


def main():
    parser = argparse.ArgumentParser(description="Render an OK/NG demo from calibrated predictions.")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--predictions", type=Path, default=Path("outputs/template-full"))
    parser.add_argument("--manifest", type=Path, default=Path("experiments/visa_references.json"))
    parser.add_argument("--category", choices=CATEGORIES, required=True)
    parser.add_argument("--shots", choices=SHOTS, type=int, default=1)
    parser.add_argument("--seed", choices=SEEDS, type=int, default=0)
    parser.add_argument("--method", default="Template difference")
    parser.add_argument("--output", type=Path, default=Path("outputs/demo"))
    parser.add_argument("--heatmap-max", type=float, default=128.0,
                        help="Fixed display upper bound for all examples.")
    parser.add_argument("--video", type=Path, help="Optional MP4 output.")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--images", nargs="+", help="Dataset-relative IDs of saved predictions.")
    inputs.add_argument("--template-image", type=Path, help="Run template inference on one input image.")
    args = parser.parse_args()
    if not math.isfinite(args.heatmap_max) or args.heatmap_max <= 0:
        parser.error("--heatmap-max must be finite and positive")
    output = run_directory(args.predictions, args.category, args.shots, args.seed)

    if args.template_image:
        image = read_color(args.template_image)
        split = read_json(args.manifest)[args.category]
        references = [
            resize_short_edge(read_color(args.data_root / image_id))
            for image_id in split["references"][str(args.shots)][str(args.seed)]
        ]
        calibration_scores = [
            predict(resize_short_edge(read_color(args.data_root / image_id)), references)[0]
            for image_id in split["calibration"]
        ]
        threshold = float(np.percentile(calibration_scores, 95))
        score, anomaly_map = predict(resize_short_edge(image), references)
        examples = [(args.template_image.name, image, score, anomaly_map)]
    else:
        predictions = read_json(output / "predictions.json")
        threshold = float(predictions["threshold"])
        examples = []
        for image_id in args.images:
            score = float(predictions["scores"][image_id])
            image = read_color(args.data_root / image_id)
            anomaly_map = read_anomaly_map(output, image_id, image.shape[:2])
            examples.append((image_id, image, score, anomaly_map))

    args.output.mkdir(parents=True, exist_ok=True)
    frames = []
    for index, (image_id, image, score, anomaly_map) in enumerate(examples, start=1):
        frame = render_frame(image, anomaly_map, score, threshold, args.method, args.category,
                             Path(image_id).name, args.heatmap_max)
        path = args.output / f"{index:02d}-{Path(image_id).stem}.png"
        if not cv2.imwrite(str(path), frame):
            raise OSError(f"Cannot write {path}")
        decision = "NG" if score > threshold else "OK"
        print(f"{image_id}  score={score:.4f}  threshold={threshold:.4f}  {decision}  {path}")
        if args.video:
            frames.append(frame)
    if args.video:
        write_video(args.video, frames)


if __name__ == "__main__":
    main()
