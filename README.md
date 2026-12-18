# Yuhhhh

**Yuhhhh** is a video-based computer-vision tracking demo inspired by the visual style in the supplied gameplay clip.

It analyzes a video file, detects people with a pretrained YOLO model, assigns persistent track IDs with ByteTrack, and renders a blue HUD with detection boxes, a center reticle, a highlighted nearest-to-center track, confidence, FPS, and track information.

> **Scope:** this is an offline visual-analysis tool. It does not read game memory, hook into a game, inject input, move a mouse, or automate aiming. It is not an in-game cheat. The included general-purpose model may not reliably recognize characters rendered inside gameplay footage; game-specific accuracy requires a separately trained and properly licensed dataset/model.

## Preview output

The annotated MP4 is written to `runs/Yuhhhh/` by default. The original source video is never modified.

## Requirements

- Python 3.10+
- A video file readable by OpenCV
- CPU works; a supported NVIDIA GPU can accelerate inference

## Install

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run

```bash
python main.py --source path/to/clip.mp4
```

Choose a different model, output file, or tracker:

```bash
python main.py --source clip.mp4 --model yolo26n.pt --tracker bytetrack.yaml --output runs/Yuhhhh/annotated.mp4
```

Press `q` in the preview window to stop early. Use `--no-preview` to render without opening a window:

```bash
python main.py --source clip.mp4 --no-preview
```

The first run downloads the selected model weights through Ultralytics. You can pass a local compatible `.pt` checkpoint with `--model`.

## HUD

- **Blue boxes:** detected people
- **ID labels:** tracker identities when available
- **Highlighted box:** the visible detection whose center is closest to the frame reticle (display-only)
- **Center reticle / connector:** visual reference only
- **HUD stats:** current inference FPS, frame number, and visible track count

The nearest-to-center highlight is a visualization aid. It does not send any control signals.

## Performance tips

- Start with the nano model (`yolo26n.pt`).
- Lower `--imgsz` (for example, `640` or `512`) on slower hardware.
- Use a GPU-enabled PyTorch installation when supported by your system.
- For high-resolution footage, consider resizing a copy of the video before analysis.

## Project layout

```
Yuhhhh/
├── main.py
├── requirements.txt
├── yuhhhh/
│   ├── __init__.py
│   ├── cli.py
│   └── tracker.py
└── tests/
    └── test_tracker.py
```

## Public technical references

- [Ultralytics tracking mode](https://docs.ultralytics.com/modes/track/) — frame-by-frame object tracking, persistent IDs, and tracker selection.
- [Ultralytics tracking datasets overview](https://docs.ultralytics.com/datasets/track/) — using pretrained detection models with trackers.
- [OpenCV documentation](https://docs.opencv.org/) — video decoding, drawing, and video output.

Check the applicable Ultralytics licensing terms before using the library or its models in a distributed or commercial product. Model accuracy depends on the model, input footage, and environment.
