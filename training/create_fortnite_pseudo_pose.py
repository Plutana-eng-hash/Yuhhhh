from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Create conservative teacher-generated COCO17 pose labels for Fortnite images.")
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", default=Path("fortnite-pseudo-pose"), type=Path)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--confidence", type=float, default=0.45)
    parser.add_argument("--joint-confidence", type=float, default=0.35)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    source = args.source.resolve()
    output = args.output.resolve()
    if not (source / "data.yaml").is_file():
        raise SystemExit(f"Roboflow data.yaml not found under {source}")
    images = sorted(p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if len(images) < 9000:
        raise SystemExit(f"Expected at least 9,000 images, found {len(images)}")

    model = YOLO("yolo26s-pose.pt")
    counts = {"train": 0, "val": 0, "test": 0}
    total_people = 0
    for split in counts:
        (output / "images" / split).mkdir(parents=True, exist_ok=True)
        (output / "labels" / split).mkdir(parents=True, exist_ok=True)

    for index, image in enumerate(images, 1):
        parts = {part.lower() for part in image.relative_to(source).parts}
        split = "val" if parts.intersection({"valid", "val", "validation"}) else ("test" if "test" in parts else "train")
        result = model.predict(
            source=str(image), imgsz=args.imgsz, conf=args.confidence,
            iou=0.55, max_det=20, device=args.device, verbose=False
        )[0]
        if result.boxes is None or result.keypoints is None or len(result.boxes) == 0:
            if index % 250 == 0:
                print(f"Processed {index}/{len(images)} images; accepted {total_people} people", flush=True)
            continue

        height, width = result.orig_shape
        rows = []
        for person_index in range(len(result.boxes)):
            box = result.boxes.xywhn[person_index].cpu().tolist()
            points = result.keypoints.data[person_index].cpu().tolist()
            if len(points) != 17:
                continue
            visible = sum(1 for point in points if len(point) >= 3 and point[2] >= args.joint_confidence)
            if visible < 6:
                continue
            row = [float(v) for v in box]
            for point in points:
                # Ultralytics keypoints.data stores x/y in ORIGINAL IMAGE PIXELS.
                # YOLO pose label files require normalized coordinates in [0, 1].
                x_px, y_px = float(point[0]), float(point[1])
                confidence = float(point[2]) if len(point) > 2 else 0.0
                x = x_px / max(float(width), 1.0)
                y = y_px / max(float(height), 1.0)
                in_frame = 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0
                visibility = 2 if confidence >= args.joint_confidence and in_frame else 0
                row.extend([x if visibility else 0.0, y if visibility else 0.0, visibility])
            rows.append("0 " + " ".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in row))
        if rows:
            rel = image.relative_to(source).as_posix()
            token = hashlib.sha1(rel.encode("utf-8")).hexdigest()[:10]
            name = f"{image.stem}_{token}{image.suffix.lower()}"
            shutil.copy2(image, output / "images" / split / name)
            (output / "labels" / split / f"{Path(name).stem}.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
            counts[split] += 1
            total_people += len(rows)
        if index % 250 == 0:
            print(f"Processed {index}/{len(images)} images; accepted {total_people} people", flush=True)

    if counts["train"] < 100 or counts["val"] < 30:
        raise SystemExit(f"Too few confident pseudo-labeled images for a useful run: {counts}")
    data = {
        "path": str(output),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "person"},
        "kpt_shape": [17, 3],
        "flip_idx": [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15],
    }
    (output / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    print({"pseudo_labeled_images": counts, "people_instances": total_people,
           "warning": "Teacher-generated pseudo-labels are noisy and are not human-verified ground truth."}, flush=True)


if __name__ == "__main__":
    main()
