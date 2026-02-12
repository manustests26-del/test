from __future__ import annotations

from pathlib import Path
from threading import Lock
from typing import Any

import cv2
import numpy as np

from .settings import get_settings


class FaceEngine:
    def __init__(self) -> None:
        self._app: Any | None = None
        self._lock = Lock()

    def _load(self):
        if self._app is not None:
            return self._app

        with self._lock:
            if self._app is not None:
                return self._app

            from insightface.app import FaceAnalysis

            settings = get_settings()
            model_root = Path(settings.models_dir)
            model_dir = model_root / settings.insightface_model
            if not model_root.exists() or not model_dir.exists():
                raise RuntimeError(
                    f'InsightFace model directory is missing: {model_dir}. Place offline model files before using face endpoints.'
                )

            app = FaceAnalysis(
                name=settings.insightface_model,
                root=str(model_root),
                providers=['CPUExecutionProvider'],
            )
            app.prepare(ctx_id=0, det_size=(640, 640))
            self._app = app
            return app

    @staticmethod
    def _normalize(vec: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(vec)
        if norm == 0:
            return vec.astype(np.float32)
        return (vec / norm).astype(np.float32)

    def extract_faces_from_image(self, image: np.ndarray) -> list[dict[str, Any]]:
        app = self._load()
        faces = app.get(image)
        out: list[dict[str, Any]] = []
        for f in faces:
            emb = self._normalize(np.array(f.embedding, dtype=np.float32))
            bbox = [float(v) for v in f.bbox]
            out.append({
                'bbox': bbox,
                'det_score': float(getattr(f, 'det_score', 0.0)),
                'embedding': emb,
            })
        return out

    def extract_faces_from_path(self, path: Path) -> list[dict[str, Any]]:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f'Cannot read image file: {path}')
        return self.extract_faces_from_image(image)


engine = FaceEngine()
