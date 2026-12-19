from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from roboflow import Roboflow
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the 9,835-source-image Fortnite detector.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    if args.epochs < 1 or args.imgsz not in (512, 640) or args.batch < 1 or args.workers < 0:
        raise SystemExit("Invalid training settings.")

    api_key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("Missing ROBOFLOW_API_KEY Actions secret.")

    import torch
    device = args.device
    if device == "auto":
        device = "0" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        args.batch = min(args.batch, 4)
        args.workers = min(args.workers, 2)

    output = Path("fortnite-training-output")
    output.mkdir(parents=True, exist_ok=True)

    print("Downloading gh2stware x aimhub Fortnite dataset v1 (9,835 source images)...", flush=True)
    rf = Roboflow(api_key=api_key)
    project = rf.workspace("gh2stware-x-aimhub").project("fortnite-z7hzn")
    version = project.version(1)
    downloaded = Path(version.download("yolov11").location).resolve()
    data_yaml = downloaded / "data.yaml"
    if not data_yaml.is_file():
        raise RuntimeError(f"Roboflow YOLO export has no data.yaml: {data_yaml}")

    # Validate the export before spending hours training.
    from ultralytics.data.utils import check_det_dataset
    data = check_det_dataset(str(data_yaml))
    train_images = Path(data["train"])
    val_images = Path(data["val"])
    if not train_images.exists() or not val_images.exists():
        raise RuntimeError(f"Dataset train/val paths are missing: train={train_images}, val={val_images}")
    names = data.get("names", {})
    if not names:
        raise RuntimeError("Roboflow dataset has no class names.")
    print(f"Dataset ready: {len(names)} class(es); train={data['train']}; val={data['val']}", flush=True)

    # Small model is deliberately selected for the CPU-only GitHub-hosted runner.
    # It trains and exports substantially more reliably than YOLO11m under the job time limit.
    model = YOLO("yolo11s.pt")
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=args.workers,
        project=str(output / "runs"),
        name="fortnite-skin-9835",
        exist_ok=True,
        patience=max(5, args.epochs // 4),
        amp=(device != "cpu"),
        cache=False,
        seed=43,
        deterministic=True,
        plots=True,
        save=True,
        optimizer="AdamW",
        cos_lr=True,
        close_mosaic=min(10, args.epochs),
        verbose=True,
    )

    best = output / "runs" / "fortnite-skin-9835" / "weights" / "best.pt"
    if not best.is_file() or best.stat().st_size < 1_000_000:
        raise RuntimeError(f"Training did not produce a valid best checkpoint: {best}")

    trained = YOLO(str(best))
    metrics = trained.val(data=str(data_yaml), imgsz=args.imgsz, device=device)
    exported = Path(trained.export(format="onnx", imgsz=args.imgsz, opset=17, dynamic=False, simplify=False, device="cpu"))
    if not exported.is_file() or exported.stat().st_size < 1_000_000:
        raise RuntimeError(f"ONNX export missing or too small: {exported}")

    final_onnx = output / "fortnite-skin-detector.onnx"
    final_pt = output / "fortnite-skin-detector-best.pt"
    if exported.resolve() != final_onnx.resolve():
        final_onnx.write_bytes(exported.read_bytes())
    if best.resolve() != final_pt.resolve():
        final_pt.write_bytes(best.read_bytes())

    report = {
        "model": "YOLO11s",
        "dataset": "gh2stware-x-aimhub/fortnite-z7hzn",
        "dataset_version": 1,
        "source_images": 9835,
        "license": "CC BY 4.0",
        "classes": names,
        "training_device": str(device),
        "epochs_requested": args.epochs,
        "image_size": args.imgsz,
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
        "onnx_bytes": final_onnx.stat().st_size,
        "checkpoint_bytes": final_pt.stat().st_size,
        "task": "Fortnite object detection bounding boxes; not pose keypoints/skeletons",
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
