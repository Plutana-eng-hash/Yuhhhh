# Yuhhhh

**Yuhhhh** is a live desktop computer-vision viewer inspired by the supplied gameplay clip. It opens a main screen-preview window and a separate debug-terminal window. The preview shows captured desktop frames with object-detection boxes, confidence labels, and tracker IDs drawn directly onto the displayed image.

## Windows single-file EXE

Every push to `main` that changes application code or build dependencies automatically starts the **Build Windows EXE** GitHub Actions workflow. You can also start it manually from the repository's **Actions** tab.

1. Open [Yuhhhh Actions](https://github.com/Plutana-eng-hash/Yuhhhh/actions/workflows/build-windows-exe.yml).
2. Open the latest successful **Build Yuhhhh.exe (Windows x64)** run.
3. Download the `Yuhhhh-Windows-x64` artifact.
4. Extract `Yuhhhh.exe` and double-click it.

The workflow creates one Windows x64 executable named `Yuhhhh.exe`. Python and the application libraries are bundled; users do not need to install Python. The first launch needs internet access to download the default `yolo26n.pt` model weights. The model is cached in the user's Ultralytics cache after download, not re-downloaded on every start.

The executable is built with PyInstaller's one-file mode. It extracts bundled libraries to a temporary directory during startup, so first startup can take longer than subsequent application work. The model download is separate from the executable build.

## What it does

- Captures a selected monitor in real time with MSS.
- Runs a lightweight Ultralytics YOLO nano detector and ByteTrack IDs.
- Displays the captured screen and annotated detections in the **Yuhhhh | Live Screen Detection** window.
- Opens a separate **Yuhhhh | Debug Terminal** with model, capture, timing, detection, and error logs.
- Uses a latest-frame queue so slow inference does not build an ever-growing backlog.
- Uses GPU inference automatically when CUDA is available in a Python install; the distributed EXE is built with CPU PyTorch for broad Windows compatibility.
- Keeps the earlier offline video-analysis mode.

> **Scope:** visual analysis only. Yuhhhh does not read game memory, hook into a game, inject input, move a mouse, or automate aiming. It is not an in-game cheat. The default COCO model may not recognize stylized game characters reliably. Game-specific recognition requires a properly licensed model and dataset.

## Run from source

Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows
.venv\\Scripts\\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py --screen
```

Useful options:

```bash
python main.py --screen --model yolo26n.pt --imgsz 512 --fps 20 --conf 0.25
python main.py --screen --monitor 2 --imgsz 416 --fps 12
python main.py --screen --classes 0,2,7
```

`--monitor` uses MSS monitor numbering: `1` is usually the primary display, `2` the next display. The default class `0` is the COCO person class; `--classes` overrides it with comma-separated COCO class IDs.

**Display note:** monitor capture includes all visible windows. Use a second display for the Yuhhhh preview/debug windows and capture the display showing the content you want analyzed. On a single display, the preview window itself can appear recursively in the captured image; this version does not exclude its own windows from desktop capture.

## Analyze a video file

```bash
python main.py --source path/to/clip.mp4
```

Output is saved to `runs/Yuhhhh/annotated.mp4`. The source video is not modified. Use `--no-preview` to render without a preview window.

## Performance

- `yolo26n.pt` is the default nano model.
- `--imgsz 416` or `512` can reduce inference time on slower hardware; smaller inputs can miss small objects.
- `--fps` limits capture/inference frequency and avoids wasting cycles on frames that cannot be processed in time.
- The EXE ships with CPU PyTorch for compatibility; CUDA acceleration requires a separately built CUDA-enabled package.
- The display queue retains only the newest frame to avoid latency growth.

Actual FPS depends on the model, display resolution, CPU/GPU, and scene complexity. No fixed FPS is guaranteed.

## Public technical references

- [PyInstaller one-file mode](https://pyinstaller.org/en/latest/usage.html) — bundles the Python runtime and dependencies into one executable.
- [Ultralytics Predict mode](https://docs.ultralytics.com/modes/predict/) — live screen/video inputs, streaming inference, and prediction arguments.
- [Ultralytics Track mode](https://docs.ultralytics.com/modes/track/) — persistent object IDs and tracker configuration.
- [MSS documentation](https://python-mss.readthedocs.io/) — fast cross-platform screenshots.
- [OpenCV documentation](https://docs.opencv.org/) — image conversion, drawing, and video output.

Review the applicable Ultralytics library and model licensing terms before distributing or using this project commercially.
