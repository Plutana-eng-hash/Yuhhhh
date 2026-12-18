"""Live desktop capture, visual-only detection preview, and separate debug terminal."""
from __future__ import annotations
import queue
import threading
import time
import tkinter as tk
import traceback
import cv2
import numpy as np
from PIL import Image, ImageTk


# COCO-17 pose edges: each pair connects two predicted anatomical keypoints.
COCO_SKELETON = (
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15),
    (12, 14), (14, 16), (0, 1), (0, 2), (1, 3),
    (2, 4), (3, 5), (4, 6),
)
# Ultralytics Tiger-Pose 12-point layout: nose, head, withers, tail base,
# hind-leg joints/paws, then front-leg wrists/paws.
TIGER_SKELETON = (
    (0, 1), (1, 2), (2, 3), (3, 4), (4, 5),
    (3, 6), (6, 7), (2, 8), (8, 9), (2, 10), (10, 11),
)


def draw_pose_overlay(frame, result, confidence_threshold: float = 0.25):
    """Draw green bone connections and yellow joint dots when pose keypoints exist."""
    keypoints = getattr(result, "keypoints", None)
    if keypoints is None or keypoints.xy is None:
        return frame
    try:
        points = keypoints.xy.detach().cpu().numpy()
        scores = keypoints.conf
        scores = scores.detach().cpu().numpy() if scores is not None else None
    except Exception:
        return frame

    height, width = frame.shape[:2]
    for person_index, pose in enumerate(points):
        count = len(pose)
        # Select a known skeleton layout by keypoint count. Other custom models
        # still get joint dots; their edges require a matching index map.
        visible = []
        for joint_index, (x, y) in enumerate(pose):
            score = float(scores[person_index, joint_index]) if scores is not None else 1.0
            ok = score >= confidence_threshold and np.isfinite(x) and np.isfinite(y)
            visible.append(ok and 0 <= x < width and 0 <= y < height)
        skeleton = COCO_SKELETON if count == 17 else TIGER_SKELETON if count == 12 else ()
        if skeleton:
            for a, b in skeleton:
                if visible[a] and visible[b]:
                    pa = tuple(np.round(pose[a]).astype(int))
                    pb = tuple(np.round(pose[b]).astype(int))
                    cv2.line(frame, pa, pb, (0, 220, 0), 2, cv2.LINE_AA)
        for joint_index, (x, y) in enumerate(pose):
            if visible[joint_index]:
                cv2.circle(frame, (int(round(x)), int(round(y))), 4, (0, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, (int(round(x)), int(round(y))), 6, (0, 150, 255), 1, cv2.LINE_AA)
    return frame


class ScreenDetectionApp:
    def __init__(self, model_name: str, confidence: float, image_size: int,
                 monitor_index: int = 1, target_fps: int = 20, classes=None):
        self.model_name, self.confidence, self.image_size = model_name, confidence, image_size
        self.monitor_index, self.target_fps, self.classes = monitor_index, max(1, min(60, target_fps)), classes
        self.stop_event = threading.Event()
        self.frames, self.logs = queue.Queue(maxsize=1), queue.Queue(maxsize=500)
        self.root = tk.Tk()
        self.root.title("Yuhhhh | Live Screen Pose")
        self.root.geometry("1100x720")
        self.root.minsize(640, 420)
        self.root.configure(bg="#0b1118")
        self._build_preview()
        self._build_terminal()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.worker = threading.Thread(target=self._inference_loop, name="yuhhhh-inference", daemon=True)
        self.worker.start()
        self.root.after(25, self._refresh_ui)
        self._log("INFO", "Yuhhhh starting; visual-only screen pose analysis enabled")

    def _build_preview(self):
        header = tk.Frame(self.root, bg="#111d29", padx=14, pady=10)
        header.pack(fill="x")
        tk.Label(header, text="YUHHHH  /  LIVE POSE", fg="#62caff", bg="#111d29",
                 font=("Segoe UI", 13, "bold")).pack(side="left")
        self.status = tk.Label(header, text="INITIALIZING", fg="#f0c66a", bg="#111d29",
                               font=("Consolas", 10, "bold"))
        self.status.pack(side="right")
        self.canvas = tk.Label(self.root, bg="#05080c", text="Starting screen capture…",
                               fg="#8da9bc", font=("Consolas", 12))
        self.canvas.pack(fill="both", expand=True, padx=12, pady=12)
        footer = tk.Frame(self.root, bg="#111d29", padx=14, pady=8)
        footer.pack(fill="x")
        self.stats = tk.Label(footer, text="FPS --   |   INFERENCE -- ms   |   OBJECTS --",
                              fg="#b9cad7", bg="#111d29", font=("Consolas", 10))
        self.stats.pack(side="left")
        tk.Button(footer, text="Open Debug Terminal", command=self._show_terminal,
                  bg="#19354a", fg="white", activebackground="#24516e",
                  relief="flat", padx=10).pack(side="right")

    def _build_terminal(self):
        self.terminal = tk.Toplevel(self.root)
        self.terminal.title("Yuhhhh | Debug Terminal")
        self.terminal.geometry("760x300+80+100")
        self.terminal.configure(bg="#070b10")
        top = tk.Frame(self.terminal, bg="#111d29", padx=10, pady=7)
        top.pack(fill="x")
        tk.Label(top, text="DEBUG CONSOLE", fg="#62caff", bg="#111d29",
                 font=("Consolas", 10, "bold")).pack(side="left")
        tk.Button(top, text="Clear", command=self._clear_terminal, bg="#233342",
                  fg="white", relief="flat").pack(side="right")
        self.console = tk.Text(self.terminal, bg="#070b10", fg="#a9e8bd",
                               insertbackground="white", font=("Consolas", 9),
                               relief="flat", wrap="word", state="disabled")
        self.console.pack(fill="both", expand=True, padx=8, pady=8)
        self.terminal.protocol("WM_DELETE_WINDOW", self.terminal.withdraw)

    def _show_terminal(self):
        self.terminal.deiconify()
        self.terminal.lift()

    def _clear_terminal(self):
        self.console.configure(state="normal")
        self.console.delete("1.0", "end")
        self.console.configure(state="disabled")

    def _log(self, level: str, message: str):
        line = f"[{time.strftime('%H:%M:%S')}] [{level}] {message}"
        try:
            self.logs.put_nowait(line)
        except queue.Full:
            try:
                self.logs.get_nowait()
                self.logs.put_nowait(line)
            except queue.Empty:
                pass

    def _publish_frame(self, frame, stats):
        try:
            if self.frames.full():
                self.frames.get_nowait()
            self.frames.put_nowait((frame, stats))
        except queue.Empty:
            pass

    def _inference_loop(self):
        try:
            import mss
            import torch
            from ultralytics import YOLO
            self._log("INFO", f"Loading pose model: {self.model_name}")
            model = YOLO(self.model_name)
            device = 0 if torch.cuda.is_available() else "cpu"
            half = device != "cpu"
            self._log("INFO", f"Model ready | device={device} | half_precision={half}")
            frame_interval = 1.0 / self.target_fps
            frame_count, smoothed_fps = 0, 0.0
            with mss.mss() as capture:
                monitors = capture.monitors
                if self.monitor_index < 1 or self.monitor_index >= len(monitors):
                    raise ValueError(f"Monitor {self.monitor_index} unavailable; found {len(monitors)-1} display(s)")
                monitor = monitors[self.monitor_index]
                self._log("INFO", f"Capturing monitor {self.monitor_index}: {monitor['width']}x{monitor['height']}")
                while not self.stop_event.is_set():
                    started = time.perf_counter()
                    shot = np.asarray(capture.grab(monitor))
                    frame = cv2.cvtColor(shot, cv2.COLOR_BGRA2BGR)
                    result = model.track(frame, persist=True, tracker="bytetrack.yaml",
                        conf=self.confidence, imgsz=self.image_size, classes=self.classes,
                        max_det=40, device=device, half=half, verbose=False)[0]
                    annotated = result.plot(labels=True, conf=True, boxes=True)
                    annotated = draw_pose_overlay(annotated, result, self.confidence)
                    elapsed_ms = (time.perf_counter() - started) * 1000.0
                    instant_fps = 1000.0 / max(elapsed_ms, 0.01)
                    smoothed_fps = instant_fps if not smoothed_fps else smoothed_fps * 0.8 + instant_fps * 0.2
                    count = 0 if result.boxes is None else len(result.boxes)
                    frame_count += 1
                    self._publish_frame(annotated, (smoothed_fps, elapsed_ms, count, frame_count))
                    if frame_count == 1 or frame_count % 60 == 0:
                        self._log("SCAN", f"frame={frame_count} objects={count} capture+inference={elapsed_ms:.1f}ms")
                    wait = frame_interval - (time.perf_counter() - started)
                    if wait > 0:
                        self.stop_event.wait(wait)
            self._log("INFO", "Screen capture stopped")
        except Exception as exc:
            self._log("ERROR", f"{type(exc).__name__}: {exc}")
            self._log("TRACE", traceback.format_exc())

    def _refresh_ui(self):
        try:
            while True:
                line = self.logs.get_nowait()
                self.console.configure(state="normal")
                self.console.insert("end", line + "\n")
                self.console.see("end")
                self.console.configure(state="disabled")
        except queue.Empty:
            pass
        try:
            frame, stats = self.frames.get_nowait()
            fps, inference_ms, count, frame_count = stats
            h, w = frame.shape[:2]
            area_w, area_h = max(320, self.canvas.winfo_width()), max(240, self.canvas.winfo_height())
            scale = min(area_w / w, area_h / h)
            size = (max(1, int(w * scale)), max(1, int(h * scale)))
            rgb = cv2.cvtColor(cv2.resize(frame, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            image = ImageTk.PhotoImage(Image.fromarray(rgb))
            self.canvas.configure(image=image, text="")
            self.canvas.image = image
            self.stats.configure(text=f"FPS {fps:4.1f}   |   CAPTURE+INFERENCE {inference_ms:5.1f} ms   |   OBJECTS {count:02d}   |   FRAME {frame_count}")
            self.status.configure(text="LIVE", fg="#72e6a0")
        except queue.Empty:
            pass
        if not self.stop_event.is_set():
            self.root.after(25, self._refresh_ui)

    def close(self):
        self.stop_event.set()
        self.root.after(150, self.root.destroy)

    def run(self):
        self.root.mainloop()


def run_screen_app(model: str, confidence: float, image_size: int,
                   monitor: int = 1, fps: int = 20, classes=None):
    ScreenDetectionApp(model, confidence, image_size, monitor, fps, classes).run()
