"""Run lane detection on a single image or a folder of images.

Examples:
    python scripts/infer_image.py --weights weights/culane_18.pth --input some.jpg
    python scripts/infer_image.py --weights weights/tusimple_18.pth --dataset tusimple \
        --input ./pics --output ./out
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2

from ufld import LaneDetector, draw_lanes, pick_device


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True, help="Path to .pth checkpoint.")
    p.add_argument("--input", required=True, help="Image file or directory.")
    p.add_argument("--output", default="./out", help="Output directory.")
    p.add_argument("--dataset", default="culane", choices=["culane", "tusimple"])
    p.add_argument("--backbone", default="18", choices=["18", "34", "50", "101", "152"])
    p.add_argument("--device", default="auto", choices=["auto", "dml", "cuda", "cpu"])
    return p.parse_args()


def collect_images(path: Path):
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    raise FileNotFoundError(path)


def main():
    args = parse_args()

    device = pick_device(args.device)
    print(f"Using device: {device}")

    detector = LaneDetector(
        weights_path=args.weights,
        dataset=args.dataset,
        backbone=args.backbone,
        device=device,
    )

    images = collect_images(Path(args.input))
    if not images:
        print("No images found.")
        return

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    for img_path in images:
        frame = cv2.imread(str(img_path))
        if frame is None:
            print(f"Skipping unreadable file: {img_path}")
            continue
        result = detector(frame)
        vis = draw_lanes(frame, result)
        out_path = out_dir / img_path.name
        cv2.imwrite(str(out_path), vis)
        print(f"{img_path.name}: {len(result.lanes)} lane(s) -> {out_path}")


if __name__ == "__main__":
    main()
