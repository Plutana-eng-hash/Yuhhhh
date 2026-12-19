from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune and export Yuhhhh's 17-keypoint human pose model.")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--data", default="coco-pose.yaml")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("A CUDA-capable NVIDIA GPU is required. Use a GPU-enabled self-hosted GitHub Actions runner.")
    if args.epochs < 1 or args.imgsz < 320 or args.batch < 1:
        raise SystemExit("Invalid training parameters.")
    out = Path("training-output")
    out.mkdir(exist_ok=True)
    model = YOLO("yolo26s-pose.pt")
    train_result = model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=args.device, workers=8, project=str(out / "runs"), name="yolo26s-pose", exist_ok=True, patience=20, close_mosaic=10, amp=True, cache=False, seed=42, deterministic=True, plots=True, save=True)
    best_pt = Path(train_result.save_dir) / "weights" / "best.pt"
    if not best_pt.is_file():
        raise SystemExit(f"Training did not produce best.pt: {best_pt}")
    tuned = YOLO(str(best_pt))
    validation = tuned.val(data=args.data, imgsz=args.imgsz, device=args.device, plots=True)
    export_path = Path(tuned.export(format="onnx", imgsz=args.imgsz, opset=17, dynamic=False, simplify=False, device=args.device))
    if not export_path.is_file() or export_path.stat().st_size < 1_000_000:
        raise SystemExit("ONNX export is missing or unexpectedly small.")
    shutil.copy2(export_path, out / "yolo26s-pose.onnx")
    shutil.copy2(best_pt, out / "yolo26s-pose-best.pt")
    metrics = {"model": "YOLO26s-pose fine-tuned on COCO Keypoints", "epochs_requested": args.epochs, "image_size": args.imgsz, "batch": args.batch, "device": args.device, "pose_map": float(validation.pose.map), "pose_map50": float(validation.pose.map50), "pose_map75": float(validation.pose.map75), "box_map": float(validation.box.map), "export": str(export_path)}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
