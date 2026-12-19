from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download
from datasets import load_dataset
from ultralytics import YOLO


def device_auto(requested: str) -> str:
    if requested != "auto":
        return requested
    import torch
    if torch.cuda.is_available():
        return "0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def prepare_character_rarity_dataset(destination: Path, seed: int = 42) -> dict:
    """Build a separate image-classification dataset from image + rarity text.
    This is NOT a player detector or a keypoint dataset.
    """
    ds = load_dataset("olly4/fortnite_characters", split="train")
    rows = []
    allowed = {"WHITE", "GREEN", "BLUE", "PURPLE", "PINK", "GOLD"}
    for index, row in enumerate(ds):
        description = str(row.get("description", ""))
        match = re.search(r"\|\|\s*([A-Z]+)\s*$", description)
        if not match or match.group(1) not in allowed or row.get("image") is None:
            continue
        rows.append((index, row["image"], match.group(1)))
    if len(rows) < 50:
        raise RuntimeError(f"Only {len(rows)} usable character/rarity rows; refusing to train a weak classifier.")
    rng = random.Random(seed)
    rng.shuffle(rows)
    split = max(1, int(len(rows) * 0.85))
    for subset, subset_rows in (("train", rows[:split]), ("val", rows[split:])):
        for index, image, rarity in subset_rows:
            folder = destination / subset / rarity.lower()
            folder.mkdir(parents=True, exist_ok=True)
            image.convert("RGB").save(folder / f"character_{index:05d}.jpg", quality=92)
    counts = {}
    for _, _, rarity in rows:
        counts[rarity] = counts.get(rarity, 0) + 1
    return {"rows_used": len(rows), "class_counts": counts, "train_rows": split, "validation_rows": len(rows) - split}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Fortnite detection and character-rarity sidecar models.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--classifier-epochs", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if min(args.epochs, args.classifier_epochs, args.batch) < 1 or args.imgsz < 320 or args.workers < 0:
        raise SystemExit("Invalid training parameters.")

    hf_token = os.environ.get("HF_TOKEN")
    rf_key = os.environ.get("ROBOFLOW_API_KEY")
    if not hf_token:
        raise SystemExit("Missing HF_TOKEN. Accept the gated model conditions on Hugging Face and add HF_TOKEN as a repository Actions secret.")
    if not rf_key:
        raise SystemExit("Missing ROBOFLOW_API_KEY. Add a Roboflow API key as a repository Actions secret.")
    device = device_auto(args.device)
    cpu = device == "cpu"
    if cpu:
        args.batch = min(args.batch, 4)
        args.workers = min(args.workers, 2)
    out = Path("fortnite-training-output")
    out.mkdir(exist_ok=True)

    print(f"Selected training device: {device}")
    print("Downloading gated YOLO11m Fortnite player/head checkpoint...")
    weights = hf_hub_download(
        repo_id="jparedesDS/fortnite-yolo11m",
        filename="fortnite-yolo11m.pt",
        token=hf_token,
    )

    print("Downloading Roboflow Fortnite dataset version 1 in YOLOv11 format...")
    from roboflow import Roboflow
    rf = Roboflow(api_key=rf_key)
    project = rf.workspace("horia-cobzaru-xwdeh").project("fortnite-dgx8o-7zljn")
    version = project.version(1)
    downloaded = Path(version.download("yolov11").location)
    data_yaml = downloaded / "data.yaml"
    if not data_yaml.is_file():
        raise RuntimeError(f"Roboflow export did not contain data.yaml: {downloaded}")
    print(f"Roboflow dataset config: {data_yaml}")

    detector = YOLO(weights)
    detector.train(
        data=str(data_yaml), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        device=device, workers=args.workers, project=str(out / "detect-runs"),
        name="fortnite-yolo11m", exist_ok=True, patience=max(3, args.epochs // 3),
        amp=not cpu, cache=False, seed=42, deterministic=True, plots=True,
        save=True, optimizer="AdamW", cos_lr=True, close_mosaic=min(10, args.epochs),
    )
    detect_best = out / "detect-runs" / "fortnite-yolo11m" / "weights" / "best.pt"
    if not detect_best.is_file():
        raise RuntimeError(f"Detector training did not produce {detect_best}")
    detector_best = YOLO(str(detect_best))
    detect_metrics = detector_best.val(data=str(data_yaml), imgsz=args.imgsz, device=device)
    detect_onnx = Path(detector_best.export(format="onnx", imgsz=args.imgsz, opset=17, dynamic=False, simplify=False, device="cpu"))
    if not detect_onnx.is_file() or detect_onnx.stat().st_size < 1_000_000:
        raise RuntimeError("Fortnite detector ONNX export is missing or unexpectedly small.")
    shutil.copy2(detect_onnx, out / "fortnite-yolo11m.onnx")
    shutil.copy2(detect_best, out / "fortnite-yolo11m-best.pt")

    # Train separately: this dataset has one skin class, unlike the head/player source.
    print("Downloading gh2stware x aimhub Fortnite dataset (9,835 source images)...")
    skin_project = rf.workspace("gh2stware-x-aimhub").project("fortnite-z7hzn")
    skin_version = skin_project.version(1)
    skin_downloaded = Path(skin_version.download("yolov11").location)
    skin_yaml = skin_downloaded / "data.yaml"
    if not skin_yaml.is_file():
        raise RuntimeError(f"Large Fortnite export missing data.yaml: {skin_downloaded}")
    skin_detector = YOLO(weights)
    skin_detector.train(data=str(skin_yaml), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        device=device, workers=args.workers, project=str(out / "skin-detect-runs"),
        name="fortnite-skin-9835", exist_ok=True, patience=max(3, args.epochs // 3),
        amp=not cpu, cache=False, seed=43, deterministic=True, plots=True,
        save=True, optimizer="AdamW", cos_lr=True, close_mosaic=min(10, args.epochs))
    skin_best = out / "skin-detect-runs" / "fortnite-skin-9835" / "weights" / "best.pt"
    if not skin_best.is_file():
        raise RuntimeError(f"Large Fortnite detector did not produce {skin_best}")
    skin_model = YOLO(str(skin_best))
    skin_metrics = skin_model.val(data=str(skin_yaml), imgsz=args.imgsz, device=device)
    skin_onnx = Path(skin_model.export(format="onnx", imgsz=args.imgsz, opset=17, dynamic=False, simplify=False, device="cpu"))
    if not skin_onnx.is_file() or skin_onnx.stat().st_size < 1000000:
        raise RuntimeError("Large Fortnite detector ONNX export missing or unexpectedly small.")
    shutil.copy2(skin_onnx, out / "fortnite-skin-detector.onnx")
    shutil.copy2(skin_best, out / "fortnite-skin-detector-best.pt")

    print("Preparing the separate Fortnite character-rarity classifier dataset...")
    classifier_data = out / "character-rarity-data"
    classifier_summary = prepare_character_rarity_dataset(classifier_data)
    classifier = YOLO("yolo11n-cls.pt")
    classifier.train(
        data=str(classifier_data), epochs=args.classifier_epochs, imgsz=384,
        batch=max(4, min(args.batch * 2, 16)), device=device, workers=args.workers,
        project=str(out / "classify-runs"), name="character-rarity", exist_ok=True,
        patience=max(5, args.classifier_epochs // 4), amp=not cpu, cache=False,
        seed=42, deterministic=True, plots=True, save=True, optimizer="AdamW", cos_lr=True,
    )
    cls_best = out / "classify-runs" / "character-rarity" / "weights" / "best.pt"
    if not cls_best.is_file():
        raise RuntimeError(f"Character classifier training did not produce {cls_best}")
    cls_model = YOLO(str(cls_best))
    cls_onnx = Path(cls_model.export(format="onnx", imgsz=384, opset=17, dynamic=False, simplify=False, device="cpu"))
    if not cls_onnx.is_file() or cls_onnx.stat().st_size < 100_000:
        raise RuntimeError("Character classifier ONNX export is missing or unexpectedly small.")
    shutil.copy2(cls_onnx, out / "fortnite-character-rarity.onnx")
    shutil.copy2(cls_best, out / "fortnite-character-rarity-best.pt")

    metrics = {
        "training_device": device,
        "detector": {
            "base": "jparedesDS/fortnite-yolo11m",
            "classes": ["head", "player"],
            "dataset": "horia-cobzaru-xwdeh/fortnite-dgx8o-7zljn version 1",
            "dataset_license": "CC BY 4.0",
            "images": {"train": 1174, "validation": 166, "test": 0},
            "precision": float(detect_metrics.box.mp),
            "recall": float(detect_metrics.box.mr),
            "map50": float(detect_metrics.box.map50),
            "map50_95": float(detect_metrics.box.map),
        },
        "character_rarity_classifier": {
            "dataset": "olly4/fortnite_characters",
            "dataset_rows": classifier_summary,
            "task": "image-level rarity classification only; not player detection or pose estimation",
        },
        "large_skin_detector": {
            "base": "jparedesDS/fortnite-yolo11m",
            "dataset": "gh2stware-x-aimhub/fortnite-z7hzn version 1",
            "dataset_license": "CC BY 4.0",
            "source_images": 9835,
            "export_split_counts": {"train": 20664, "validation": 1967, "test": 980},
            "precision": float(skin_metrics.box.mp),
            "recall": float(skin_metrics.box.mr),
            "map50": float(skin_metrics.box.map50),
            "map50_95": float(skin_metrics.box.map),
            "task": "single-class Fortnite skin/player-region boxes, separate label taxonomy",
        },
        "warning": "Detectors predict boxes, not skeleton joints. The rarity classifier predicts image-level rarity. Roboflow export split counts include augmented/exported samples, not unique source images.",
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
