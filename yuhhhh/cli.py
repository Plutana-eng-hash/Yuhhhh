"""Command-line interface for Yuhhhh."""
from __future__ import annotations
import argparse
import sys
from .tracker import analyze_video


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="yuhhhh", description="Yuhhhh live screen and offline video vision viewer.")
    source = parser.add_mutually_exclusive_group(required=False)
    source.add_argument("--source", help="Analyze a local video file.")
    source.add_argument("--screen", action="store_true", help="Open the live desktop screen viewer.")
    parser.add_argument("--output", default="runs/Yuhhhh/annotated.mp4")
    parser.add_argument("--model", default="yolo26n-pose.pt", help="Ultralytics pose/detection model or local .pt checkpoint.")
    parser.add_argument("--tracker", default="bytetrack.yaml", choices=("bytetrack.yaml", "botsort.yaml"))
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=512, help="Inference image size; lower is faster.")
    parser.add_argument("--monitor", type=int, default=1, help="Screen index (1 is the primary monitor).")
    parser.add_argument("--fps", type=int, default=20, help="Maximum screen inference rate (1-60).")
    parser.add_argument("--classes", default="0", help="Optional comma-separated class IDs; default is person for the pretrained pose model.")
    parser.add_argument("--no-preview", action="store_true", help="Render video without a preview window.")
    return parser


def main() -> int:
    # A GUI executable launched by double-click has no command-line arguments.
    # Treat that normal launch path as a request to open the live screen viewer.
    argv = sys.argv[1:]
    args = build_parser().parse_args(argv)
    if not argv:
        args.screen = True
    if not args.screen and not args.source:
        raise SystemExit("Choose --screen or --source VIDEO. Double-click launches screen mode.")
    if not 0.0 < args.conf < 1.0:
        raise SystemExit("--conf must be between 0 and 1.")
    if args.imgsz < 32:
        raise SystemExit("--imgsz must be at least 32.")
    if args.screen:
        if not 1 <= args.fps <= 60:
            raise SystemExit("--fps must be between 1 and 60.")
        from .screen_app import run_screen_app
        classes = [int(x.strip()) for x in args.classes.split(",") if x.strip()] or None
        run_screen_app(args.model, args.conf, args.imgsz, args.monitor, args.fps, classes)
        return 0
    output = analyze_video(source=args.source, output=args.output, model_name=args.model,
                           tracker=args.tracker, confidence=args.conf,
                           image_size=args.imgsz, preview=not args.no_preview)
    print(f"Saved annotated video: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
