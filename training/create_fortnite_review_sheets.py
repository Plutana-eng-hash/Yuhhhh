from __future__ import annotations
import argparse, json, random
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

EXTS={".jpg",".jpeg",".png",".webp"}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--dataset-root",required=True)
    ap.add_argument("--output",default="fortnite-review-preview")
    ap.add_argument("--samples-per-split",type=int,default=32)
    ap.add_argument("--seed",type=int,default=71)
    a=ap.parse_args()
    root=Path(a.dataset_root).resolve()
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    rng=random.Random(a.seed)
    splits={}
    for split in ("train","valid","val","test"):
        d=root/split
        if d.is_dir():
            files=[p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in EXTS]
            if files: splits[split]=files
    if not splits:
        raise SystemExit(f"No split image folders found under {root}")
    manifest=[]
    tile_w,tile_h=480,300
    per_sheet=12
    for split,files in splits.items():
        chosen=sorted(rng.sample(files,min(a.samples_per_split,len(files))))
        for start in range(0,len(chosen),per_sheet):
            batch=chosen[start:start+per_sheet]
            sheet=Image.new("RGB",(tile_w*3,(tile_h+28)*4),(22,25,31))
            draw=ImageDraw.Draw(sheet)
            for slot,path in enumerate(batch):
                try:
                    with Image.open(path) as src:
                        im=src.convert("RGB")
                        iw,ih=im.size
                        im.thumbnail((tile_w,tile_h))
                    x=(slot%3)*tile_w
                    y=(slot//3)*(tile_h+28)
                    sheet.paste(im,(x,y+28))
                    draw.text((x+6,y+6),f"{split}: {path.name[:54]}",fill=(245,245,245))
                    parts=list(path.parts)
                    if "images" in parts:
                        parts[parts.index("images")]="labels"
                        label=Path(*parts).with_suffix(".txt")
                    else:
                        label=path.with_suffix(".txt")
                    if label.is_file():
                        for line in label.read_text(errors="ignore").splitlines():
                            v=line.split()
                            if len(v)<5: continue
                            try: _,cx,cy,bw,bh=map(float,v[:5])
                            except ValueError: continue
                            sx=im.width/iw; sy=im.height/ih
                            x1=x+(cx-bw/2)*iw*sx; x2=x+(cx+bw/2)*iw*sx
                            y1=y+28+(cy-bh/2)*ih*sy; y2=y+28+(cy+bh/2)*ih*sy
                            draw.rectangle((x1,y1,x2,y2),outline=(80,255,120),width=2)
                    manifest.append({"split":split,"file":str(path.relative_to(root)),"width":iw,"height":ih})
                except Exception as e:
                    print(f"Skipping unreadable image {path}: {e}")
            target=out/f"{split}-{start//per_sheet+1:03d}.jpg"
            sheet.save(target,"JPEG",quality=88,optimize=True)
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(f"Created {len(manifest)} review thumbnails across {len(list(out.glob('*.jpg')))} contact sheets")
if __name__=="__main__": main()
