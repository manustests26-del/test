from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable


@dataclass
class JobState:
    id: str
    kind: str
    status: str = 'queued'
    progress: float = 0.0
    detail: str = ''
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def as_dict(self) -> dict:
        return {
            'id': self.id,
            'kind': self.kind,
            'status': self.status,
            'progress': round(self.progress, 4),
            'detail': self.detail,
            'created_at': self.created_at,
            'updated_at': self.updated_at,
        }


class JobManager:
    def __init__(self) -> None:
        self._jobs: dict[str, JobState] = {}
        self._lock = threading.Lock()

    def create(self, kind: str) -> JobState:
        job = JobState(id=str(uuid.uuid4()), kind=kind)
        with self._lock:
            self._jobs[job.id] = job
        return job

    def update(self, job_id: str, **kwargs) -> None:
        with self._lock:
            job = self._jobs[job_id]
            for key, value in kwargs.items():
                setattr(job, key, value)
            job.updated_at = time.time()

    def list_jobs(self) -> list[dict]:
        with self._lock:
            return [j.as_dict() for j in sorted(self._jobs.values(), key=lambda x: x.created_at, reverse=True)]

    def run_background(self, job: JobState, fn: Callable[[JobState], None]) -> None:
        def runner():
            self.update(job.id, status='running', progress=0.0)
            try:
                fn(job)
                self.update(job.id, status='done', progress=1.0)
            except Exception as exc:
                self.update(job.id, status='error', detail=str(exc))

        thread = threading.Thread(target=runner, daemon=True)
        thread.start()


jobs = JobManager()


def iter_media_files(folder: Path):
    for p in folder.iterdir():
        if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.mp4', '.avi', '.mov', '.mkv'}:
            yield p
