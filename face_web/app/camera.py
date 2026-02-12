from __future__ import annotations

import threading
import time
from typing import Callable

import cv2


class CameraStreamer:
    def __init__(self, source: str, fps: int, on_frame: Callable):
        self.source = int(source) if str(source).isdigit() else source
        self.fps = max(1, fps)
        self.on_frame = on_frame
        self._frame = None
        self._jpeg = None
        self._lock = threading.Lock()
        self._thread = None
        self._stop = threading.Event()
        self.error: str | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            self.error = f'Unable to open camera source: {self.source}'
            return
        wait = 1.0 / self.fps
        try:
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    time.sleep(wait)
                    continue
                try:
                    frame = self.on_frame(frame)
                except Exception:
                    pass
                ok2, jpg = cv2.imencode('.jpg', frame)
                if ok2:
                    with self._lock:
                        self._frame = frame
                        self._jpeg = jpg.tobytes()
                time.sleep(wait)
        finally:
            cap.release()

    def get_jpeg(self):
        with self._lock:
            return self._jpeg
