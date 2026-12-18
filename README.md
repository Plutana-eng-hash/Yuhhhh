# Yuhhhh

Yuhhhh is a Windows desktop live-screen vision viewer with object tracking and pose overlays.

## Launching on Windows

1. Open the repository's **Actions** tab and select the latest **Build Windows EXE** run.
2. Download **Yuhhhh-Portable-Windows-x64** (recommended), extract the ZIP completely, and double-click `Yuhhhh.exe` inside the extracted `Yuhhhh` folder.
3. Keep the other extracted files beside the EXE. Do not move the EXE out of that folder.

The portable build is recommended because it does not unpack hundreds of megabytes from a one-file archive every time it starts. The single-file EXE is also provided, but PyInstaller one-file apps extract bundled libraries to a temporary directory on launch. A full or restricted TEMP drive, antivirus interference, or an incomplete/corrupt download can cause extraction failures. Make sure the download finishes and there is several GB of free space on the Windows system/temp drive.

Double-clicking the EXE opens the live screen viewer automatically. The first launch downloads the YOLO pose weights (`yolo26n-pose.pt`) from Ultralytics; internet is needed for that initial download. Later launches reuse the cached weights.

## Pose overlay

The default model is `yolo26n-pose.pt`, a pretrained COCO human-pose model. It draws yellow joint dots and green connecting lines for detected people, in addition to detection boxes. The model predicts 17 body keypoints. The overlay renderer also draws dots for custom pose models; the green bone connections use the COCO-17 layout.

For animals or other non-human subjects, use a pose checkpoint trained for that species and its matching keypoint layout. Ultralytics documents Dog-Pose and Tiger-Pose datasets, but those datasets are not universal pretrained animal models; a matching trained checkpoint is required. Pass it with `--model path/to/model.pt`. The current default model is human-only.

## Run from source

```powershell
python -m pip install -r requirements.txt
python main.py
```

Useful options:

- `--model yolo26n-pose.pt` — choose a model/checkpoint.
- `--classes 0` — select class IDs; default is person for the default pose model.
- `--fps 10` — reduce inference rate on slower computers.
- `--imgsz 384` — reduce inference resolution for better performance.
- `--monitor 1` — choose the display to capture.

The app is visual-only: it captures the selected desktop display and draws detections/keypoints. It does not read game memory, inject input, move the mouse, or automate gameplay.

## Build

GitHub Actions builds both a single-file EXE and a portable folder package on Windows x64. The portable package is the recommended way to avoid one-file runtime extraction failures.
