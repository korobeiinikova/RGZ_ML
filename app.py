from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from time import monotonic
from typing import Optional
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageOps, ImageTk

from face_pipeline import classify_faces


APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "fer2013_cnn_3conv_best_epoch.keras"
DETECTOR_PATH = APP_DIR / "face_detection_yunet_2023mar.onnx"
CLASS_NAMES = (
    "Злость",
    "Радость",
    "Грусть",
    "Удивление",
    "Нейтральное выражение",
)

BACKGROUND = "#f4f6f8"
TEXT = "#172b3b"
MUTED = "#465969"
VIEW_BACKGROUND = "#172532"
BOX_COLOR = "#57edaa"
START_MESSAGE = "Откройте фотографию, видеофайл или запустите камеру."


class FaceAnalyzer:

    def __init__(self):
        self.model = None
        self.detector = None

    def analyze(self, frame):
        if self.model is None:
            from tensorflow import keras

            model = keras.models.load_model(MODEL_PATH, compile=False)
            if model.input_shape[1:] != (48, 48, 1) or model.output_shape[-1] != len(CLASS_NAMES):
                raise ValueError("Ожидается модель с входом 48 × 48 × 1 и пятью выходами.")
            # Python читает файл и по путям с кириллицей в Windows.
            model_bytes = np.frombuffer(DETECTOR_PATH.read_bytes(), dtype=np.uint8)
            detector = cv2.FaceDetectorYN.create(
                "onnx", model_bytes, b"", (640, 640), 0.80
            )
            self.model = model
            self.detector = detector

        return classify_faces(frame, self.detector, self.model, CLASS_NAMES)


@dataclass
class VideoPlayback:
    fps: float
    frame_count: int
    position: int = -1
    pending_seek: Optional[int] = None
    paused: bool = False
    ended: bool = False

    def time_label(self, position):
        if not self.fps:
            return f"Кадр {position + 1} / {self.frame_count or '—'}"
        elapsed = (
            self.frame_count
            if self.ended and position == self.position and self.frame_count
            else position
        )
        current = self.format_time(elapsed / self.fps)
        total = self.format_time(self.frame_count / self.fps) if self.frame_count else "—"
        return f"{current} / {total}"

    @staticmethod
    def format_time(seconds):
        hours, remainder = divmod(int(seconds), 3600)
        minutes, seconds = divmod(remainder, 60)
        return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"


class ExpressionApp:
    def __init__(self, root):
        self.root = root
        self.analyzer = FaceAnalyzer()
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.job = None
        self.capture = None
        self.source_id = 0
        self.source_type = None
        self.video = None
        self.dragging_position = False
        self.next_frame_time = 0.0
        self.frame_period = 0.0
        self.pending_photo = None
        self.current_frame = None
        self.detections = ()
        self.display_image = None
        self.status = tk.StringVar(value=START_MESSAGE)
        self.video_position = tk.DoubleVar(value=0)
        self.video_time = tk.StringVar(value="")

        root.title("Распознавание выражений лица")
        root.configure(background=BACKGROUND)
        root.geometry("900x650")
        root.minsize(620, 420)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.build_window()
        self.timer = self.root.after(20, self.update_processing)

    def build_window(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("App.TButton", padding=(13, 8), font=("TkDefaultFont", 10))
        style.configure(
            "Primary.App.TButton",
            background="#23665a",
            foreground="white",
            bordercolor="#23665a",
        )
        style.map("Primary.App.TButton", background=[("active", "#1f554b")])

        outer = tk.Frame(self.root, bg=BACKGROUND, padx=24, pady=20)
        outer.pack(fill="both", expand=True)

        tk.Label(
            outer, text="Распознавание выражений лица", bg=BACKGROUND,
            fg=TEXT, font=("TkDefaultFont", 19, "bold"),
        ).pack(anchor="w", pady=(0, 13))

        controls = tk.Frame(outer, bg=BACKGROUND)
        controls.pack(fill="x", pady=(0, 12))
        ttk.Button(
            controls, text="Открыть фото", command=self.open_photo,
            style="Primary.App.TButton",
        ).pack(side="left", padx=(0, 7))
        ttk.Button(
            controls, text="Открыть видео", command=self.open_video, style="App.TButton",
        ).pack(side="left", padx=(0, 7))
        ttk.Button(
            controls, text="Включить камеру", command=self.open_camera, style="App.TButton",
        ).pack(side="left", padx=(0, 7))
        self.stop_button = ttk.Button(
            controls, text="Остановить", command=self.stop_stream, style="App.TButton",
            state="disabled",
        )
        self.stop_button.pack(side="left")

        self.canvas = tk.Canvas(outer, background=VIEW_BACKGROUND, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self.redraw)

        self.video_controls = tk.Frame(outer, bg=BACKGROUND)
        self.pause_button = ttk.Button(
            self.video_controls, text="Пауза", command=self.toggle_pause, style="App.TButton",
        )
        self.pause_button.pack(side="left", padx=(0, 12))
        tk.Label(
            self.video_controls, textvariable=self.video_time, bg=BACKGROUND,
            fg=MUTED, font=("TkDefaultFont", 10),
        ).pack(side="right", padx=(12, 0))
        self.timeline = ttk.Scale(
            self.video_controls, orient="horizontal", variable=self.video_position,
            command=self.change_video_position,
        )
        self.timeline.pack(side="left", fill="x", expand=True)
        self.timeline.bind("<ButtonPress-1>", self.drag_video_position)
        self.timeline.bind("<B1-Motion>", self.drag_video_position)
        self.timeline.bind("<ButtonRelease-1>", self.release_video_position)

        status_bar = tk.Label(
            outer, textvariable=self.status, bg=BACKGROUND, fg=MUTED, anchor="w",
            justify="left", font=("TkDefaultFont", 10),
        )
        status_bar.pack(fill="x", pady=(10, 0))
        status_bar.bind(
            "<Configure>", lambda event: status_bar.configure(wraplength=event.width - 4)
        )

    def check_files(self):
        for path, action in (
            (MODEL_PATH, "Положите файл сохранённой модели рядом с app.py."),
            (DETECTOR_PATH, "Распакуйте все файлы из архива в одну папку."),
        ):
            if not path.is_file():
                messagebox.showerror(
                    "Файл не найден", f"{action}\n\n{path.name}", parent=self.root,
                )
                return False
        return True

    def open_photo(self):
        if not self.check_files():
            return
        filename = filedialog.askopenfilename(
            title="Открыть фотографию", parent=self.root,
            filetypes=[("Изображения", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Все файлы", "*")],
        )
        if not filename:
            return
        try:
            with Image.open(filename) as photo:
                frame = np.array(ImageOps.exif_transpose(photo).convert("RGB"))
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            messagebox.showerror("Ошибка чтения фотографии", str(error), parent=self.root)
            return

        self.clear_source()
        self.source_type = "photo"
        self.pending_photo = frame
        self.show_frame(frame)
        self.status.set("Обработка фотографии…")

    def open_video(self):
        if not self.check_files():
            return
        filename = filedialog.askopenfilename(
            title="Открыть видео", parent=self.root,
            filetypes=[("Видеофайлы", "*.mp4 *.avi *.mov *.mkv"), ("Все файлы", "*")],
        )
        if filename:
            self.open_stream(filename, "video")

    def open_camera(self):
        if self.check_files():
            self.open_stream(0, "camera")

    def open_stream(self, source, source_type):
        self.clear_source()
        stream_title = "камера" if source_type == "camera" else "видео"
        try:
            capture = cv2.VideoCapture(source)
        except cv2.error:
            self.status.set(f"Не удалось открыть источник — {stream_title}.")
            return

        if not capture.isOpened():
            capture.release()
            self.status.set(f"Не удалось открыть источник — {stream_title}.")
            return

        self.capture = capture
        self.source_type = source_type
        fps = capture.get(cv2.CAP_PROP_FPS)
        self.frame_period = 1 / fps if source_type == "video" and 1 <= fps <= 120 else 0.0
        if source_type == "video":
            frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            self.video = VideoPlayback(
                fps if isfinite(fps) and fps > 0 else 0.0,
                max(0, int(frame_count)) if isfinite(frame_count) else 0,
            )
            self.timeline.configure(
                to=max(1, self.video.frame_count - 1),
                state="normal" if self.video.frame_count > 1 else "disabled",
            )
            self.pause_button.configure(text="Пауза")
            self.update_timeline(0)
            self.video_controls.pack(after=self.canvas, fill="x", pady=(10, 0))
        self.next_frame_time = monotonic()
        self.stop_button.configure(state="normal")
        self.show_frame(None)
        self.status.set("Обработка первого кадра…")

    def clear_source(self):
        self.source_id += 1
        self.source_type = None
        self.video = None
        self.dragging_position = False
        self.pending_photo = None
        if self.capture is not None:
            self.capture.release()
            self.capture = None
        self.stop_button.configure(state="disabled")
        self.video_controls.pack_forget()

    def stop_stream(self):
        source_type = self.source_type
        self.clear_source()
        self.status.set("Камера выключена." if source_type == "camera" else "Видео остановлено.")

    def toggle_pause(self):
        if self.video.ended:
            self.video.paused = False
            self.seek_video(0)
            return
        self.video.paused = not self.video.paused
        self.next_frame_time = monotonic()
        self.update_pause_button()
        if self.video.paused:
            self.status.set("Видео на паузе.")
        else:
            self.status.set("Воспроизведение видео…")

    def update_pause_button(self):
        if self.video.ended:
            text = "С начала"
        elif self.video.paused:
            text = "Продолжить"
        else:
            text = "Пауза"
        self.pause_button.configure(text=text)

    def update_timeline(self, position):
        self.video_position.set(position)
        self.video_time.set(self.video.time_label(position))

    def change_video_position(self, value):
        if self.video is None:
            return
        position = round(float(value))
        if self.dragging_position:
            self.video_time.set(self.video.time_label(position))
        else:
            self.seek_video(position)

    def drag_video_position(self, event):
        if not self.timeline.instate(["disabled"]):
            self.dragging_position = True
            self.timeline.focus_set()
            self.timeline.set(self.timeline.get(event.x, event.y))
        return "break"

    def release_video_position(self, event):
        if self.dragging_position:
            self.drag_video_position(event)
            self.dragging_position = False
            self.seek_video(round(self.video_position.get()))
        return "break"

    def seek_video(self, position):
        position = max(0, min(position, self.video.frame_count - 1))
        self.source_id += 1
        self.video.ended = False
        self.video.pending_seek = position
        self.next_frame_time = monotonic()
        self.update_pause_button()
        self.update_timeline(position)
        self.status.set("Перемотка…")

    def update_processing(self):
        self.collect_result()
        if self.job is None:
            self.submit_frame()
        self.timer = self.root.after(20, self.update_processing)

    def collect_result(self):
        if self.job is None:
            return
        future, source_id, frame, position = self.job
        if not future.done():
            return
        self.job = None
        if source_id != self.source_id:
            return
        try:
            detections = future.result()
        except Exception as error:
            self.clear_source()
            self.status.set("Не удалось выполнить распознавание.")
            messagebox.showerror("Ошибка распознавания", str(error), parent=self.root)
            return

        self.show_frame(frame, detections)
        if self.video is not None:
            self.video.position = position
            if not self.dragging_position:
                self.update_timeline(position)

        if self.video is not None and self.video.paused:
            self.status.set("Видео на паузе.")
        elif detections:
            if self.source_type == "photo":
                self.status.set(f"Фотография обработана. Найдено лиц — {len(detections)}.")
            else:
                self.status.set(f"Лиц в кадре — {len(detections)}.")
        else:
            self.status.set("Лица не обнаружены.")

    def submit_frame(self):
        position = None
        if self.pending_photo is not None:
            frame = self.pending_photo
            self.pending_photo = None
        else:
            result = self.read_stream_frame()
            if result is None:
                return
            frame, position = result

        future = self.executor.submit(self.analyzer.analyze, frame)
        self.job = (future, self.source_id, frame, position)

    def read_stream_frame(self):
        if self.capture is None or self.dragging_position or monotonic() < self.next_frame_time:
            return None

        seek_position = None
        if self.video is not None:
            seek_position = self.video.pending_seek
            if self.video.paused and seek_position is None:
                return None
            self.video.pending_seek = None

        try:
            if seek_position is not None:
                if not self.capture.set(cv2.CAP_PROP_POS_FRAMES, seek_position):
                    self.finish_stream(failed_seek=True)
                    return None
            success, bgr = self.capture.read()
        except cv2.error:
            success, bgr = False, None
        if not success or bgr is None:
            self.finish_stream(failed_seek=seek_position is not None)
            return None

        self.next_frame_time = monotonic() + self.frame_period
        position = None
        if self.video is not None:
            next_frame = self.capture.get(cv2.CAP_PROP_POS_FRAMES)
            if isfinite(next_frame) and next_frame >= 1:
                position = int(next_frame) - 1
            else:
                position = seek_position if seek_position is not None else self.video.position + 1
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), position

    def finish_stream(self, failed_seek):
        saw_frame = self.current_frame is not None
        if self.video is not None and saw_frame:
            self.video.paused = True
            self.video.ended = not failed_seek
            self.update_pause_button()
            self.update_timeline(max(0, self.video.position))
            self.status.set("Не удалось перейти к выбранному кадру." if failed_seek
                            else "Видео обработано.")
            return

        source_type = self.source_type
        self.clear_source()
        if source_type == "camera":
            self.status.set("Камера перестала передавать кадры." if saw_frame
                            else "Камера не передала кадр.")
        elif failed_seek:
            self.status.set("Не удалось перейти к выбранному кадру.")
        else:
            self.status.set("Не удалось прочитать кадры видео.")
        self.redraw()

    def show_frame(self, frame, detections=()):
        self.current_frame = frame
        self.detections = detections
        self.redraw()

    def redraw(self, _event=None):
        self.canvas.delete("all")
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()
        if self.current_frame is None:
            text = "Подготовка первого кадра…" if self.capture is not None else START_MESSAGE
            self.canvas.create_text(
                canvas_width / 2, canvas_height / 2, text=text, fill="#deebf4",
                font=("TkDefaultFont", 13), width=max(1, canvas_width - 30), justify="center",
            )
            return

        height, width = self.current_frame.shape[:2]
        scale = min(canvas_width / width, canvas_height / height)
        view_width, view_height = max(1, int(width * scale)), max(1, int(height * scale))
        left, top = (canvas_width - view_width) / 2, (canvas_height - view_height) / 2
        preview = Image.fromarray(self.current_frame).resize(
            (view_width, view_height), Image.Resampling.BILINEAR
        )
        self.display_image = ImageTk.PhotoImage(preview, master=self.root)
        self.canvas.create_image(left, top, image=self.display_image, anchor="nw")

        for (x, y, box_width, box_height), label, _crop in self.detections:
            x1 = left + max(0.0, float(x)) * view_width / width
            x2 = left + min(width, float(x + box_width)) * view_width / width
            y1 = top + max(0.0, float(y)) * view_height / height
            y2 = top + min(height, float(y + box_height)) * view_height / height
            if x2 > x1 and y2 > y1:
                self.draw_detection(x1, y1, x2, y2, label, canvas_width)

    def draw_detection(self, x1, y1, x2, y2, label, canvas_width):
        self.canvas.create_rectangle(x1, y1, x2, y2, outline=BOX_COLOR, width=2)
        text_id = self.canvas.create_text(
            x1 + 5, max(3, y1 - 24), text=label, anchor="nw",
            fill=TEXT, font=("TkDefaultFont", 10, "bold"),
        )
        left, top, right, bottom = self.canvas.bbox(text_id)
        shift = min(0, canvas_width - right - 5)
        self.canvas.move(text_id, shift, 0)
        background_id = self.canvas.create_rectangle(
            left + shift - 4, top - 2, right + shift + 4, bottom + 2,
            fill=BOX_COLOR, outline="",
        )
        self.canvas.tag_lower(background_id, text_id)

    def close(self):
        self.root.after_cancel(self.timer)
        self.clear_source()
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


if __name__ == "__main__":
    window = tk.Tk()
    ExpressionApp(window)
    window.mainloop()
