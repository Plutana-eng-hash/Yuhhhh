from __future__ import annotations
import argparse, json, shutil
from pathlib import Path
from PIL import Image

def locate(root: Path, name: str) -> Path:
    p = Path(name)
    candidates = [root / p, root / Path(*p.parts[1:])]
    for c in candidates:
        if c.is_file():
            return c
    matches = list(root.rglob(p.name))
    if len(matches) == 1:
        return matches[0]
    suffix = Path(*p.parts[-3:])
    matches = [m for m in matches if m.as_posix().endswith(suffix.as_posix())]
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(f"Could not uniquely locate {name} under {root}")

def split_for(path: Path) -> str:
    parts = {p.lower() for p in path.parts}
    if "valid" in parts or "val" in parts:
        return "val"
    if "test" in parts:
        return "test"
    return "train"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--output", default="fortnite-pose-yolo")
    args = ap.parse_args()
    root, out = Path(args.dataset_root).resolve(), Path(args.output).resolve()
    data = json.loads(Path(args.annotations).read_text(encoding="utf-8"))
    if data.get("format") != "yuhhhh-coco17-pose-v1":
        raise SystemExit("Unsupported annotation JSON; export it from tools/fortnite-pose-annotator.html")
    images = {int(x["id"]): x for x in data.get("images", [])}
    by_image = {}
    for ann in data.get("annotations", []):
        by_image.setdefault(int(ann["image_id"]), []).append(ann)
    if not by_image:
        raise SystemExit("No skeleton annotations found. Annotate images and export the JSON first.")
    for split in ("train", "val", "test"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    counts = {"train": 0, "val": 0, "test": 0}
    for image_id, anns in by_image.items():
        meta = images.get(image_id)
        if not meta:
            continue
        src = locate(root, meta["file_name"])
        with Image.open(src) as im:
            width, height = im.size
        split = split_for(src.relative_to(root))
        stem = src.stem
        dst_image = out / "images" / split / f"{stem}{src.suffix.lower()}"
        if dst_image.exists():
            stem = f"{stem}_{image_id}"
            dst_image = out / "images" / split / f"{stem}{src.suffix.lower()}"
        shutil.copy2(src, dst_image)
        rows = []
        for ann in anns:
            kp = ann.get("keypoints", [])
            if len(kp) != 51:
                continue
            points = [(float(kp[i*3]), float(kp[i*3+1]), int(kp[i*3+2])) for i in range(17)]
            visible = [(x, y) for x, y, v in points if v > 0]
            if len(visible) < 5:
                continue
            xs, ys = [p[0] for p in visible], [p[1] for p in visible]
            pad_x, pad_y = max(8.0, (max(xs)-min(xs))*0.08), max(8.0, (max(ys)-min(ys))*0.08)
            x1, x2 = max(0.0, min(xs)-pad_x), min(float(width), max(xs)+pad_x)
            y1, y2 = max(0.0, min(ys)-pad_y), min(float(height), max(ys)+pad_y)
            if x2 <= x1 or y2 <= y1:
                continue
            row = [(x1+x2)/(2*width), (y1+y2)/(2*height), (x2-x1)/width, (y2-y1)/height]
            for x, y, v in points:
                row.extend([x/width if v else 0.0, y/height if v else 0.0, v])
            rows.append("0 " + " ".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in row))
        if rows:
            (out / "labels" / split / f"{stem}.txt").write_text("\n".join(rows)+"\n", encoding="utf-8")
            counts[split] += 1
        else:
            dst_image.unlink(missing_ok=True)
    if counts["train"] == 0 or counts["val"] == 0:
        raise SystemExit(f"Need annotated images in both train and validation splits; got {counts}")
    yaml = (
        "path: .\ntrain: images/train\nval: images/val\n"
        "test: images/test\nnames:\n  0: person\n"
        "kpt_shape: [17, 3]\n"
        "flip_idx: [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]\n"
    )
    (out / "data.yaml").write_text(yaml, encoding="utf-8")
    print(json.dumps({"annotated_images": counts, "dataset_yaml": str(out / "data.yaml")}, indent=2))
if __name__ == "__main__":
    main()
