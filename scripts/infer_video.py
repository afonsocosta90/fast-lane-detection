"""Run lane detection on a video file or live webcam feed.

Examples:
    python scripts/infer_video.py --weights weights/culane_18.pth --input drive.mp4 \
        --output drive_out.avi
    python scripts/infer_video.py --weights weights/culane_18.pth --input 0 --show
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2

from ufld import LaneDetector, draw_lanes, pick_device


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True, help="Path to .pth checkpoint.")
    p.add_argument(
        "--input",
        required=True,
        help="Video file path, or an integer (e.g. 0) for a webcam.",
    )
    p.add_argument("--output", default=None, help="Optional output .avi path.")
    p.add_argument("--dataset", default="culane", choices=["culane", "tusimple"])
    p.add_argument("--backbone", default="18", choices=["18", "34", "50", "101", "152"])
    p.add_argument("--device", default="auto", choices=["auto", "dml", "cuda", "cpu"])
    p.add_argument("--show", action="store_true", help="Display a preview window.")
    return p.parse_args()


def open_capture(spec: str):
    # Allow `--input 0` for default webcam, `--input 1` for the second, etc.
    if spec.isdigit():
        return cv2.VideoCapture(int(spec))
    return cv2.VideoCapture(spec)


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

    cap = open_capture(args.input)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open input: {args.input}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    writer = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        writer = cv2.VideoWriter(args.output, fourcc, fps, (width, height))

    frame_count = 0
    t0 = time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            result = detector(frame)
            vis = draw_lanes(frame, result)

            if writer is not None:
                writer.write(vis)
            if args.show:
                cv2.imshow("ufld", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_count += 1
            if frame_count % 30 == 0:
                elapsed = time.time() - t0
                print(f"{frame_count} frames, {frame_count / elapsed:.1f} fps")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
