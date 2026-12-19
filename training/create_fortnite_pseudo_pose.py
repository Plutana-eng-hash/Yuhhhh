from __future__ import annotations

import argparse
import hashlib
import random
import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
SPLIT_NAMES = {
    "train": {"train"},
    "val": {"valid", "val", "validation"},
    "test": {"test"},
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Create batched teacher-generated COCO17 pose labels for Fortnite images.")
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", default=Path("fortnite-pseudo-pose"), type=Path)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--confidence", type=float, default=0.45)
    parser.add_argument("--joint-confidence", type=float, default=0.35)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--max-train-images", type=int, default=3500)
    parser.add_argument("--max-val-images", type=int, default=800)
    args = parser.parse_args()

    source = args.source.resolve()
    output = args.output.resolve()
    if not (source / "data.yaml").is_file():
        raise SystemExit(f"Roboflow data.yaml not found under {source}")

    candidates = {name: [] for name in SPLIT_NAMES}
    for image in source.rglob("*"):
        if not image.is_file() or image.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        parts = {part.lower() for part in image.relative_to(source).parts}
        split = next((name for name, markers in SPLIT_NAMES.items() if parts.intersection(markers)), "train")
        candidates[split].append(image)

    rng = random.Random(71)
    limits = {"train": args.max_train_images, "val": args.max_val_images, "test": 300}
    images_by_split = {}
    for split, items in candidates.items():
        items.sort()
        limit = limits[split]
        if limit > 0 and len(items) > limit:
            items = sorted(rng.sample(items, limit))
        images_by_split[split] = items

    total_selected = sum(map(len, images_by_split.values()))
    if len(candidates["train"]) + len(candidates["val"]) < 9000:
        raise SystemExit(f"Expected at least 9,000 source images, found {sum(map(len, candidates.values()))}")
    if len(images_by_split["train"]) < 100 or len(images_by_split["val"]) < 30:
        raise SystemExit(f"Too few images after sampling: { {k: len(v) for k, v in images_by_split.items()} }")

    for split in SPLIT_NAMES:
        (output / "images" / split).mkdir(parents=True, exist_ok=True)
        (output / "labels" / split).mkdir(parents=True, exist_ok=True)

    model = YOLO("yolo26n-pose.pt")
    counts = {name: 0 for name in SPLIT_NAMES}
    total_people = 0

    for split, selected in images_by_split.items():
        if not selected:
            continue
        paths = [str(p) for p in selected]
        print(f"Running batched teacher inference for {{split}}: {{len(paths)}} images, batch={{args.batch}}", flush=True)
        results = model.predict(
            source=paths, imgsz=args.imgsz, conf=args.confidence,
            iou=0.55, max_det=10, device=args.device, batch=args.batch,
            workers=2, stream=True, verbose=False
        )
        for index, result in enumerate(results, 1):
            image = Path(result.path)
            if result.boxes is None or result.keypoints is None or len(result.boxes) == 0:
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
                    x_px, y_px = float(point[0]), float(point[1])
                    confidence = float(point[2]) if len(point) > 2 else 0.0
                    x = x_px / max(float(width), 1.0)
                    y = y_px / max(float(height), 1.0)
                    in_frame = 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0
                    visibility = 2 if confidence >= args.joint_confidence and in_frame else 0
                    row.extend([x if visibility else 0.0, y if visibility else 0.0, visibility])
                rows.append("0 " + " ".join(f"{v:.6f}" for v in row))

            if rows:
                rel = image.relative_to(source).as_posix()
                token = hashlib.sha1(rel.encode("utf-8")).hexdigest()[:10]
                name = f"{image.stem}_{token}{image.suffix.lower()}"
                shutil.copy2(image, output / "images" / split / name)
                (output / "labels" / split / f"{Path(name).stem}.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
                counts[split] += 1
                total_people += len(rows)

            if index % 250 == 0 or index == len(paths):
                print(f"{{split}}: inferred {{index}}/{{len(paths)}}; accepted {{counts[split]}} images / {{total_people}} people", flush=True)

    if counts["train"] < 100 or counts["val"] < 30:
        raise SystemExit(f"Too few confident pseudo-labeled images: {{counts}}")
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
    print({"source_images_selected": total_selected, "pseudo_labeled_images": counts,
           "people_instances": total_people,
           "warning": "Teacher-generated pseudo-labels are noisy and are not human-verified ground truth."}, flush=True)


if __name__ == "__main__":
    main()
