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


# COCO-17 human body skeleton. Ultralytics pose keypoints are ordered:
# nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles.
COCO_SKELETON = (
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
)


def draw_pose_overlay(frame, result, confidence_threshold: float = 0.25):
    """Draw a recognizable full human figure: head, torso, limbs, and yellow joints."""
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
    green = (40, 235, 75)       # BGR bright green
    outline = (5, 55, 20)       # dark edge for contrast
    yellow = (0, 245, 255)      # BGR yellow
    for person_index, pose in enumerate(points):
        if len(pose) != 17:
            continue
        visible = []
        for joint_index, (x, y) in enumerate(pose):
            score = float(scores[person_index, joint_index]) if scores is not None else 1.0
            visible.append(score >= confidence_threshold and np.isfinite(x) and
                           np.isfinite(y) and 0 <= x < width and 0 <= y < height)

        def point(index):
            return tuple(np.round(pose[index]).astype(int))

        def segment(a, b, thickness):
            if visible[a] and visible[b]:
                cv2.line(frame, point(a), point(b), outline, thickness + 3, cv2.LINE_AA)
                cv2.line(frame, point(a), point(b), green, thickness, cv2.LINE_AA)

        # Estimate figure scale from the shoulder-to-hip span.
        body_height = 0
        if visible[5] and visible[6] and visible[11] and visible[12]:
            shoulder_mid = (np.asarray(pose[5]) + np.asarray(pose[6])) / 2
            hip_mid = (np.asarray(pose[11]) + np.asarray(pose[12])) / 2
            body_height = float(np.linalg.norm(hip_mid - shoulder_mid))
        limb_width = max(3, min(10, int(body_height * 0.075)))
        torso_width = max(3, limb_width)

        # Head: an oval around the predicted facial keypoints.
        head_ids = [i for i in (0, 1, 2, 3, 4) if visible[i]]
        if head_ids:
            head_points = np.asarray([pose[i] for i in head_ids], dtype=np.float32)
            center = tuple(np.round(head_points.mean(axis=0)).astype(int))
            spread = np.ptp(head_points, axis=0)
            shoulder_width = (float(np.linalg.norm(pose[5] - pose[6]))
                              if visible[5] and visible[6] else float(spread[0]) * 2.5)
            rx = max(8, int(max(spread[0] * 1.15, shoulder_width * 0.17)))
            ry = max(10, int(max(spread[1] * 1.65, shoulder_width * 0.22)))
            cv2.ellipse(frame, center, (rx, ry), 0, 0, 360, outline, limb_width + 3, cv2.LINE_AA)
            cv2.ellipse(frame, center, (rx, ry), 0, 0, 360, green, limb_width, cv2.LINE_AA)

        # Neck and torso silhouette: shoulders form the upper edge; hips form the waist.
        if visible[5] and visible[6]:
            shoulder_mid = tuple(np.round((pose[5] + pose[6]) / 2).astype(int))
            if visible[0]:
                cv2.line(frame, point(0), shoulder_mid, green, max(2, limb_width - 1), cv2.LINE_AA)
            if visible[11] and visible[12]:
                torso = np.asarray([pose[5], pose[6], pose[12], pose[11]], dtype=np.int32)
                cv2.polylines(frame, [torso], True, outline, torso_width + 4, cv2.LINE_AA)
                cv2.polylines(frame, [torso], True, green, torso_width, cv2.LINE_AA)
                cv2.line(frame, shoulder_mid, tuple(np.round((pose[11] + pose[12]) / 2).astype(int)),
                         green, max(2, torso_width - 1), cv2.LINE_AA)

        # Arms and legs as thick, continuous limb shapes.
        for a, b in ((5, 7), (7, 9), (6, 8), (8, 10),
                     (11, 13), (13, 15), (12, 14), (14, 16)):
            segment(a, b, limb_width)
        # Shoulder and hip crossbars make the full body silhouette readable.
        segment(5, 6, torso_width)
        segment(11, 12, torso_width)

        # Joints are drawn last so every joint remains visible over the bones.
        for joint_index in range(17):
            if visible[joint_index]:
                x, y = point(joint_index)
                radius = max(4, limb_width + 1)
                cv2.circle(frame, (x, y), radius + 2, outline, -1, cv2.LINE_AA)
                cv2.circle(frame, (x, y), radius, yellow, -1, cv2.LINE_AA)
                cv2.circle(frame, (x, y), radius + 2, (0, 165, 255), 1, cv2.LINE_AA)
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
