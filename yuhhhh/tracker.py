"""Offline video inference and HUD rendering for Yuhhhh."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import cv2
import numpy as np


@dataclass(frozen=True)
class Detection:
    """One detected object in pixel coordinates."""

    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    track_id: Optional[int] = None

    @property
    def center(self) -> tuple[int, int]:
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)


def choose_nearest_detection(
    detections: Iterable[Detection], frame_center: tuple[int, int]
) -> Optional[Detection]:
    """Return the detection nearest the frame center; this is display-only."""
    items = list(detections)
    if not items:
        return None
    cx, cy = frame_center
    return min(
        items,
        key=lambda d: (d.center[0] - cx) ** 2 + (d.center[1] - cy) ** 2,
    )


def _extract_detections(result) -> list[Detection]:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []

    coords = boxes.xyxy.cpu().numpy()
    confidences = boxes.conf.cpu().numpy()
    ids = None
    if boxes.is_track and boxes.id is not None:
        ids = boxes.id.int().cpu().tolist()

    detections: list[Detection] = []
    for index, (xyxy, confidence) in enumerate(zip(coords, confidences)):
        track_id = int(ids[index]) if ids is not None and index < len(ids) else None
        x1, y1, x2, y2 = (int(round(float(v))) for v in xyxy)
        detections.append(
            Detection(x1, y1, x2, y2, float(confidence), track_id)
        )
    return detections


def _draw_reticle(frame: np.ndarray, center: tuple[int, int]) -> None:
    cx, cy = center
    color = (255, 205, 40)  # BGR cyan-blue accent
    cv2.circle(frame, center, 13, color, 1, cv2.LINE_AA)
    cv2.circle(frame, center, 2, color, -1, cv2.LINE_AA)
    cv2.line(frame, (cx - 23, cy), (cx - 8, cy), color, 1, cv2.LINE_AA)
    cv2.line(frame, (cx + 8, cy), (cx + 23, cy), color, 1, cv2.LINE_AA)
    cv2.line(frame, (cx, cy - 23), (cx, cy - 8), color, 1, cv2.LINE_AA)
    cv2.line(frame, (cx, cy + 8), (cx, cy + 23), color, 1, cv2.LINE_AA)


def _draw_box(frame: np.ndarray, detection: Detection, highlighted: bool) -> None:
    color = (255, 205, 40) if highlighted else (220, 115, 35)
    thickness = 2 if highlighted else 1
    p1 = (detection.x1, detection.y1)
    p2 = (detection.x2, detection.y2)
    cv2.rectangle(frame, p1, p2, color, thickness, cv2.LINE_AA)

    # Corner accents make the boxes read like a lightweight tracking HUD.
    length = max(8, min(18, (detection.x2 - detection.x1) // 5))
    for x, sign_x in ((detection.x1, 1), (detection.x2, -1)):
        for y, sign_y in ((detection.y1, 1), (detection.y2, -1)):
            cv2.line(frame, (x, y), (x + sign_x * length, y), color, 2, cv2.LINE_AA)
            cv2.line(frame, (x, y), (x, y + sign_y * length), color, 2, cv2.LINE_AA)

    identity = f"TRACK {detection.track_id}" if detection.track_id is not None else "DETECTION"
    label = f"{identity}  {detection.confidence:.0%}"
    baseline = max(18, detection.y1 - 8)
    cv2.putText(
        frame, label, (detection.x1, baseline),
        cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA
    )


def _draw_hud(
    frame: np.ndarray,
    detections: list[Detection],
    selected: Optional[Detection],
    fps: float,
    frame_number: int,
) -> np.ndarray:
    height, width = frame.shape[:2]
    center = (width // 2, height // 2)
    _draw_reticle(frame, center)

    for detection in detections:
        is_selected = detection is selected
        _draw_box(frame, detection, is_selected)

    if selected is not None:
        cv2.line(frame, center, selected.center, (255, 205, 40), 1, cv2.LINE_AA)

    # Compact top-left status panel.
    overlay = frame.copy()
    panel_w = min(300, max(220, width // 2))
    cv2.rectangle(overlay, (12, 12), (12 + panel_w, 82), (18, 22, 28), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    cv2.putText(frame, "Y U H H H H   //   VISION", (24, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 205, 40), 1, cv2.LINE_AA)
    cv2.putText(frame, f"FPS {fps:5.1f}   OBJECTS {len(detections):02d}",
                (24, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.46,
                (230, 238, 245), 1, cv2.LINE_AA)
    track_text = (
        f"FRAME {frame_number:06d}   SELECTED "
        + (str(selected.track_id) if selected and selected.track_id is not None else "--")
    )
    cv2.putText(frame, track_text, (24, 74), cv2.FONT_HERSHEY_SIMPLEX,
                0.38, (175, 190, 205), 1, cv2.LINE_AA)

    # Minimal corner brackets.
    corner_color = (255, 205, 40)
    pad, arm = 12, 24
    for x, sx in ((pad, 1), (width - pad, -1)):
        for y, sy in ((pad, 1), (height - pad, -1)):
            cv2.line(frame, (x, y), (x + sx * arm, y), corner_color, 1, cv2.LINE_AA)
            cv2.line(frame, (x, y), (x, y + sy * arm), corner_color, 1, cv2.LINE_AA)
    return frame


def analyze_video(
    source: str,
    output: str,
    model_name: str = "yolo26n.pt",
    tracker: str = "bytetrack.yaml",
    confidence: float = 0.20,
    image_size: int = 640,
    preview: bool = True,
) -> Path:
    """Analyze a local video and save an annotated MP4."""
    source_path = Path(source).expanduser()
    if not source_path.is_file():
        raise FileNotFoundError(f"Video file not found: {source_path}")

    output_path = Path(output).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Import lazily so geometry helpers and unit tests do not require model dependencies.
    from ultralytics import YOLO

    capture = cv2.VideoCapture(str(source_path))
    source_fps = float(capture.get(cv2.CAP_PROP_FPS))
    capture.release()
    if not math.isfinite(source_fps) or source_fps <= 0:
        source_fps = 30.0

    model = YOLO(model_name)
    results = model.track(
        source=str(source_path),
        stream=True,
        persist=True,
        tracker=tracker,
        classes=[0],  # COCO person class
        conf=confidence,
        imgsz=image_size,
        verbose=False,
    )

    writer = None
    frame_number = 0
    smoothed_fps = 0.0
    last_time = time.perf_counter()
    try:
        for result in results:
            frame = result.orig_img.copy()
            height, width = frame.shape[:2]
            if writer is None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(
                    str(output_path), fourcc, source_fps, (width, height)
                )
                if not writer.isOpened():
                    raise RuntimeError(f"Could not create output video: {output_path}")

            now = time.perf_counter()
            elapsed = max(now - last_time, 1e-6)
            instant_fps = 1.0 / elapsed
            smoothed_fps = instant_fps if smoothed_fps == 0 else (
                0.85 * smoothed_fps + 0.15 * instant_fps
            )
            last_time = now

            detections = _extract_detections(result)
            selected = choose_nearest_detection(
                detections, (width // 2, height // 2)
            )
            rendered = _draw_hud(
                frame, detections, selected, smoothed_fps, frame_number
            )
            writer.write(rendered)
            frame_number += 1

            if preview:
                cv2.imshow("Yuhhhh | Offline Vision Tracker", rendered)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        if writer is not None:
            writer.release()
        if preview:
            cv2.destroyAllWindows()

    if frame_number == 0:
        raise RuntimeError("No frames were decoded from the input video.")
    return output_path
