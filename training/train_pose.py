from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO


def choose_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    # torch-directml is Windows-only; keep it optional and fall back cleanly.
    if __import__("platform").system() == "Windows":
        try:
            import torch_directml
            return str(torch_directml.device())
        except Exception:
            pass
    return "cpu"


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune and export Yuhhhh's 17-keypoint human pose model.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--data", default="coco-pose.yaml")
    args = parser.parse_args()

    if args.epochs < 1 or args.imgsz < 320 or args.batch < 1 or args.workers < 0:
        raise SystemExit("Invalid training parameters.")
    device = choose_device(args.device)
    cpu_mode = device == "cpu"
    print(f"Training device: {device}; torch={torch.__version__}; CUDA={torch.cuda.is_available()}")
    if cpu_mode:
        print("CPU mode enabled: using conservative batch/workers and disabling mixed precision.")
        args.batch = min(args.batch, 4)
        args.workers = min(args.workers, 2)

    out = Path("training-output")
    out.mkdir(exist_ok=True)
    model = YOLO("yolo26s-pose.pt")
    train_result = model.train(
        data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        device=device, workers=args.workers, project=str(out / "runs"),
        name="yolo26s-pose", exist_ok=True, patience=max(5, args.epochs // 3),
        close_mosaic=min(10, max(0, args.epochs // 5)), amp=not cpu_mode,
        cache=False, seed=42, deterministic=True, plots=True, save=True,
        optimizer="AdamW", cos_lr=True, weight_decay=0.0005,
    )
    best_pt = Path(train_result.save_dir) / "weights" / "best.pt"
    if not best_pt.is_file():
        raise SystemExit(f"Training did not produce best.pt: {best_pt}")
    tuned = YOLO(str(best_pt))
    validation = tuned.val(data=args.data, imgsz=args.imgsz, device=device, plots=True)
    export_path = Path(tuned.export(format="onnx", imgsz=args.imgsz, opset=17, dynamic=False, simplify=False, device="cpu"))
    if not export_path.is_file() or export_path.stat().st_size < 1_000_000:
        raise SystemExit("ONNX export is missing or unexpectedly small.")
    shutil.copy2(export_path, out / "yolo26s-pose.onnx")
    shutil.copy2(best_pt, out / "yolo26s-pose-best.pt")
    metrics = {
        "model": "YOLO26s-pose fine-tuned on COCO Keypoints",
        "device": device, "epochs_requested": args.epochs, "image_size": args.imgsz,
        "batch": args.batch, "pose_map": float(validation.pose.map),
        "pose_map50": float(validation.pose.map50), "pose_map75": float(validation.pose.map75),
        "box_map": float(validation.box.map), "export": str(export_path),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
