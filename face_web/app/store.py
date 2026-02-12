from __future__ import annotations

from pathlib import Path
from threading import Lock

import faiss
import numpy as np

from .db import get_db
from .settings import get_settings


class FaceStore:
    def __init__(self) -> None:
        self._index: faiss.IndexIDMap2 | None = None
        self._dim: int | None = None
        self._lock = Lock()

    def _empty_index(self, dim: int) -> faiss.IndexIDMap2:
        return faiss.IndexIDMap2(faiss.IndexFlatIP(dim))

    def load_if_exists(self) -> bool:
        settings = get_settings()
        path = Path(settings.faiss_index_path)
        if not path.exists():
            return False
        try:
            idx = faiss.read_index(str(path))
        except Exception as exc:
            raise RuntimeError(f'Failed to load FAISS index (possibly corrupted): {exc}') from exc

        if not isinstance(idx, faiss.IndexIDMap2):
            wrapped = faiss.IndexIDMap2(idx)
            idx = wrapped

        with self._lock:
            self._index = idx
            self._dim = idx.d
        return True

    def ensure_loaded(self, dim: int) -> None:
        with self._lock:
            if self._index is not None:
                return
        loaded = self.load_if_exists()
        if loaded:
            return
        with self._lock:
            if self._index is None:
                self._index = self._empty_index(dim)
                self._dim = dim

    def add_embedding(self, face_id: int, emb: np.ndarray) -> None:
        emb = emb.astype(np.float32).reshape(1, -1)
        dim = emb.shape[1]
        self.ensure_loaded(dim)
        with self._lock:
            assert self._index is not None
            if self._dim != dim:
                raise RuntimeError(f'Embedding dimension mismatch. Expected {self._dim}, got {dim}.')
            ids = np.array([face_id], dtype=np.int64)
            self._index.add_with_ids(emb, ids)

    def search(self, query_emb: np.ndarray, top_k: int) -> list[tuple[int, float]]:
        q = query_emb.astype(np.float32).reshape(1, -1)
        dim = q.shape[1]
        self.ensure_loaded(dim)
        with self._lock:
            assert self._index is not None
            if self._index.ntotal == 0:
                return []
            scores, ids = self._index.search(q, top_k)
        results: list[tuple[int, float]] = []
        for fid, score in zip(ids[0], scores[0]):
            if fid == -1:
                continue
            results.append((int(fid), float(score)))
        return results

    def persist(self) -> None:
        settings = get_settings()
        path = Path(settings.faiss_index_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            if self._index is None:
                return
            faiss.write_index(self._index, str(path))

    def rebuild_from_db(self) -> dict:
        with get_db() as conn:
            rows = conn.execute('SELECT id, embedding FROM faces ORDER BY id').fetchall()

        if not rows:
            with self._lock:
                self._index = None
                self._dim = None
            self.persist()
            return {'count': 0, 'dim': None}

        emb_list = []
        id_list = []
        for row in rows:
            emb = np.frombuffer(row['embedding'], dtype=np.float32)
            emb_list.append(emb)
            id_list.append(row['id'])

        matrix = np.stack(emb_list).astype(np.float32)
        ids = np.array(id_list, dtype=np.int64)
        dim = matrix.shape[1]
        idx = self._empty_index(dim)
        idx.add_with_ids(matrix, ids)

        with self._lock:
            self._index = idx
            self._dim = dim
        self.persist()
        return {'count': int(idx.ntotal), 'dim': dim}


store = FaceStore()
