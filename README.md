# Yuhhhh

**Yuhhhh** is a live desktop computer-vision viewer inspired by the supplied gameplay clip. It opens a main screen-preview window and a separate debug-terminal window. The preview shows captured desktop frames with object-detection boxes, confidence labels, and tracker IDs drawn directly onto the displayed image.

## What it does

- Captures a selected monitor in real time with MSS.
- Runs a lightweight Ultralytics YOLO nano detector and ByteTrack IDs.
- Displays the captured screen and annotated detections in the **Yuhhhh | Live Screen Detection** window.
- Opens a separate **Yuhhhh | Debug Terminal** with model, capture, timing, detection, and error logs.
- Uses a latest-frame queue so slow inference does not build an ever-growing backlog.
- Uses GPU inference automatically when CUDA is available; otherwise runs on CPU.
- Keeps the earlier offline video-analysis mode.

> **Scope:** visual analysis only. Yuhhhh does not read game memory, hook into a game, inject input, move a mouse, or automate aiming. It is not an in-game cheat. The default COCO model detects general-purpose classes; it may not recognize stylized game characters reliably. For game-specific recognition, train or obtain a properly licensed model and dataset.

## Install

Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows
.venv\\Scripts\\activate
# macOS / Linux
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Start live screen detection

```bash
python main.py --screen
```

The first launch downloads the model weights automatically. The main preview and debug terminal are independent windows. Close the main preview to stop capture.

Useful options:

```bash
python main.py --screen --model yolo26n.pt --imgsz 512 --fps 20 --conf 0.25
python main.py --screen --monitor 2 --imgsz 416 --fps 12
python main.py --screen --classes 0,2,7
```

`--monitor` uses MSS monitor numbering: `1` is usually the primary display, `2` the next display. The default class `0` is the COCO person class; `--classes` overrides it with comma-separated COCO class IDs.

**Display note:** monitor capture includes all visible windows. Use a second display for the Yuhhhh preview/debug windows and capture the display showing the content you want analyzed. On a single display, the preview window itself can appear recursively in the captured image; this build does not yet exclude its own windows from desktop capture.

## Analyze a video file

```bash
python main.py --source path/to/clip.mp4
```

Output is saved to `runs/Yuhhhh/annotated.mp4`. The source video is not modified. Use `--no-preview` to render without a preview window.

## Performance

- `yolo26n.pt` is the default nano model.
- `--imgsz 416` or `512` can reduce inference time on slower hardware; smaller inputs can miss small objects.
- `--fps` limits capture/inference frequency and avoids wasting cycles on frames that cannot be processed in time.
- CUDA is selected automatically when available, with half precision enabled on CUDA.
- The display queue retains only the newest frame to avoid latency growth.
- Close other GPU-heavy applications for better throughput.

Actual FPS depends on the model, display resolution, CPU/GPU, and scene complexity. No fixed FPS is guaranteed.

## Public technical references

- [Ultralytics Predict mode](https://docs.ultralytics.com/modes/predict/) — live screen/video inputs, streaming inference, result boxes, and prediction arguments.
- [Ultralytics Track mode](https://docs.ultralytics.com/modes/track/) — persistent object IDs and tracker configuration.
- [MSS documentation](https://python-mss.readthedocs.io/) — fast cross-platform screenshots.
- [OpenCV documentation](https://docs.opencv.org/) — image conversion, drawing, and video output.

Review the applicable Ultralytics library and model licensing terms before distributing or using this project commercially.
