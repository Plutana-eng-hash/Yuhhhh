from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from roboflow import Roboflow
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a Fortnite detector from gh2stware x aimhub Roboflow YOLO26 dataset."
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    if args.epochs < 1 or args.imgsz != 640 or args.batch < 1 or args.workers < 0:
        raise SystemExit("Invalid training settings. This detector workflow uses 640x640 images.")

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

    print("Downloading gh2stware x aimhub Fortnite dataset v1 in YOLO26 format...", flush=True)
    rf = Roboflow(api_key=api_key)
    project = rf.workspace("gh2stware-x-aimhub").project("fortnite-z7hzn")
    version = project.version(1)
    downloaded = Path(version.download("yolo26").location).resolve()
    data_yaml = downloaded / "data.yaml"
    if not data_yaml.is_file():
        raise RuntimeError(f"Roboflow YOLO26 export has no data.yaml: {data_yaml}")

    # Validate the dataset paths, class map, and labels before spending time training.
    from ultralytics.data.utils import check_det_dataset

    data = check_det_dataset(str(data_yaml))
    train_images = Path(data["train"])
    val_images = Path(data["val"])
    if not train_images.exists() or not val_images.exists():
        raise RuntimeError(
            f"Dataset train/val paths are missing: train={train_images}, val={val_images}"
        )
    names = data.get("names", {})
    if not names:
        raise RuntimeError("Roboflow dataset has no class names.")
    print(
        f"YOLO26 dataset ready: {len(names)} class(es); "
        f"train={data['train']}; val={data['val']}",
        flush=True,
    )

    # Nano is selected for reliable training on GitHub-hosted CPU runners.
    # The raw one-to-many export is intentional: src/main.cpp's existing detector
    # parser expects [cx, cy, width, height, per-class scores], not YOLO26 end2end
    # [x1, y1, x2, y2, confidence, class_id] rows.
    model = YOLO("yolo26n.pt")
    train_result = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=args.workers,
        project=str(output / "runs"),
        name="fortnite-yolo26n",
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

    best = Path(train_result.save_dir) / "weights" / "best.pt"
    if not best.is_file() or best.stat().st_size < 1_000_000:
        raise RuntimeError(f"Training did not produce a valid best checkpoint: {best}")

    trained = YOLO(str(best))
    metrics = trained.val(data=str(data_yaml), imgsz=args.imgsz, device=device)
    exported = Path(
        trained.export(
            format="onnx",
            imgsz=args.imgsz,
            opset=17,
            dynamic=False,
            simplify=False,
            device="cpu",
            end2end=False,
        )
    )
    if not exported.is_file() or exported.stat().st_size < 1_000_000:
        raise RuntimeError(f"ONNX export missing or too small: {exported}")

    final_onnx = output / "fortnite-skin-detector.onnx"
    final_pt = output / "fortnite-skin-detector-best.pt"
    if exported.resolve() != final_onnx.resolve():
        final_onnx.write_bytes(exported.read_bytes())
    if best.resolve() != final_pt.resolve():
        final_pt.write_bytes(best.read_bytes())

    # Check the ONNX graph and actually execute it with ONNX Runtime on CPU.
    onnx.checker.check_model(str(final_onnx))
    session = ort.InferenceSession(
        str(final_onnx), providers=["CPUExecutionProvider"]
    )
    input_meta = session.get_inputs()[0]
    input_shape = [int(v) if isinstance(v, int) else 1 for v in input_meta.shape]
    if input_shape != [1, 3, 640, 640]:
        raise RuntimeError(f"Unexpected ONNX input shape: {input_shape}")
    outputs = session.run(
        None, {input_meta.name: np.zeros(input_shape, dtype=np.float32)}
    )
    if not outputs or not np.isfinite(outputs[0]).all():
        raise RuntimeError("ONNX Runtime CPU inference returned invalid output.")
    output_shape = list(outputs[0].shape)
    if len(output_shape) != 3 or output_shape[0] != 1 or output_shape[1] != 4 + len(names):
        raise RuntimeError(
            "ONNX output is not the raw YOLO detection layout expected by the EXE: "
            f"shape={output_shape}, classes={len(names)}"
        )

    report = {
        "model": "YOLO26n",
        "dataset": "gh2stware-x-aimhub/fortnite-z7hzn",
        "dataset_version": 1,
        "dataset_format": "yolo26",
        "license": "CC BY 4.0 (as shown by the dataset project)",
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
        "onnx_input_shape": input_shape,
        "onnx_output_shape": output_shape,
        "onnx_runtime_cpu_test": "passed",
        "onnx_output_layout": "raw YOLO xywh + per-class scores (end2end=False), compatible with src/main.cpp",
        "task": "Fortnite object detection bounding boxes; not pose keypoints/skeletons",
    }
    (output / "metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
