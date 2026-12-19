from __future__ import annotations
import argparse, json, shutil
from pathlib import Path
import torch
from ultralytics import YOLO

def main():
    ap=argparse.ArgumentParser(description="Train a Fortnite-domain 17-keypoint pose model from manually corrected annotations.")
    ap.add_argument("--data",default="fortnite-pose-yolo/data.yaml")
    ap.add_argument("--epochs",type=int,default=50)
    ap.add_argument("--imgsz",type=int,default=640)
    ap.add_argument("--batch",type=int,default=4)
    ap.add_argument("--workers",type=int,default=2)
    ap.add_argument("--device",default="auto")
    a=ap.parse_args()
    if a.epochs<1 or a.imgsz<320 or a.batch<1 or a.workers<0: raise SystemExit("Invalid training settings.")
    device=a.device
    if device=="auto": device="0" if torch.cuda.is_available() else "cpu"
    if device=="cpu": a.batch=min(a.batch,4); a.workers=min(a.workers,2)
    data=Path(a.data)
    if not data.is_file(): raise SystemExit(f"Pose dataset YAML missing: {data}")
    out=Path("fortnite-pose-training-output"); out.mkdir(exist_ok=True)
    model=YOLO("yolo26s-pose.pt")
    result=model.train(data=str(data),epochs=a.epochs,imgsz=a.imgsz,batch=a.batch,device=device,
        workers=a.workers,project=str(out/"runs"),name="fortnite-yolo26s-pose",exist_ok=True,
        patience=max(10,a.epochs//5),amp=device!="cpu",cache=False,seed=71,deterministic=True,
        plots=True,save=True,optimizer="AdamW",cos_lr=True,close_mosaic=min(10,a.epochs))
    best=Path(result.save_dir)/"weights"/"best.pt"
    if not best.is_file(): raise SystemExit(f"Missing trained checkpoint: {best}")
    tuned=YOLO(str(best))
    metrics=tuned.val(data=str(data),imgsz=a.imgsz,device=device,plots=True)
    exported=Path(tuned.export(format="onnx",imgsz=a.imgsz,opset=17,dynamic=False,simplify=False,device="cpu"))
    if not exported.is_file() or exported.stat().st_size<1_000_000: raise SystemExit("Pose ONNX export missing or too small.")
    shutil.copy2(exported,out/"yolo26s-pose.onnx")
    shutil.copy2(best,out/"yolo26s-pose-best.pt")
    report={"model":"YOLO26s-pose","domain":"Fortnite game imagery","keypoints":17,"device":str(device),
        "epochs_requested":a.epochs,"imgsz":a.imgsz,"batch":a.batch,
        "pose_map":float(metrics.pose.map),"pose_map50":float(metrics.pose.map50),
        "pose_map75":float(metrics.pose.map75),"box_map":float(metrics.box.map),
        "onnx_bytes":(out/"yolo26s-pose.onnx").stat().st_size,
        "training_data":str(data),"note":"Only manually labeled/corrected 17-joint images are used; review validation metrics before deployment."}
    (out/"metrics.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
