"""Command-line interface for Yuhhhh."""

from __future__ import annotations

import argparse

from .tracker import analyze_video


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="yuhhhh",
        description="Offline AI object tracking and HUD renderer for video files.",
    )
    parser.add_argument("--source", required=True, help="Path to an input video file.")
    parser.add_argument(
        "--output",
        default="runs/Yuhhhh/annotated.mp4",
        help="Output MP4 path (default: runs/Yuhhhh/annotated.mp4).",
    )
    parser.add_argument(
        "--model",
        default="yolo26n.pt",
        help="Ultralytics-compatible model name or local .pt checkpoint.",
    )
    parser.add_argument(
        "--tracker",
        default="bytetrack.yaml",
        choices=("bytetrack.yaml", "botsort.yaml"),
        help="Tracking algorithm (default: bytetrack.yaml).",
    )
    parser.add_argument("--conf", type=float, default=0.20, help="Detection confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="Render the output without opening a preview window.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not 0.0 < args.conf < 1.0:
        raise SystemExit("--conf must be between 0 and 1.")
    if args.imgsz < 32:
        raise SystemExit("--imgsz must be at least 32.")

    output = analyze_video(
        source=args.source,
        output=args.output,
        model_name=args.model,
        tracker=args.tracker,
        confidence=args.conf,
        image_size=args.imgsz,
        preview=not args.no_preview,
    )
    print(f"Saved annotated video: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
