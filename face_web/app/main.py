from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from .camera import CameraStreamer
from .db import get_db, init_db
from .face import engine
from .jobs import iter_media_files, jobs
from .settings import get_settings
from .store import store

app = FastAPI(title='Offline Face Recognition System')
settings = get_settings()

base_dir = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(base_dir / 'templates'))
app.mount('/static', StaticFiles(directory=str(base_dir / 'static')), name='static')

camera_streamer: CameraStreamer | None = None


class PersonCreate(BaseModel):
    name: str


class PathPayload(BaseModel):
    path: str


class VideoPayload(BaseModel):
    path: str
    frame_stride: int | None = None


class FolderPayload(BaseModel):
    folder: str


class LinkPayload(BaseModel):
    face_id: int
    person_id: int


def safe_media_path(relative_path: str) -> Path:
    root = Path(settings.media_root).resolve()
    p = (root / relative_path).resolve()
    if not str(p).startswith(str(root)):
        raise HTTPException(status_code=400, detail='Invalid file path: outside MEDIA_ROOT.')
    if not p.exists() or not p.is_file():
        raise HTTPException(status_code=404, detail=f'File not found: {relative_path}')
    return p


def upsert_media(conn, path: str, media_type: str, source_media_id: int | None = None) -> int:
    row = conn.execute('SELECT id FROM media WHERE path=?', (path,)).fetchone()
    if row:
        return int(row['id'])
    cur = conn.execute(
        'INSERT INTO media(path, media_type, source_media_id) VALUES(?,?,?)',
        (path, media_type, source_media_id),
    )
    return int(cur.lastrowid)


def insert_face(conn, media_id: int, face: dict[str, Any]) -> int:
    emb_bytes = face['embedding'].astype(np.float32).tobytes()
    bbox = face['bbox']
    cur = conn.execute(
        'INSERT INTO faces(media_id, bbox_x1, bbox_y1, bbox_x2, bbox_y2, det_score, embedding) VALUES(?,?,?,?,?,?,?)',
        (media_id, bbox[0], bbox[1], bbox[2], bbox[3], face['det_score'], emb_bytes),
    )
    return int(cur.lastrowid)


def index_image_file(path: Path, media_type: str = 'image', source_media_id: int | None = None) -> int:
    faces = engine.extract_faces_from_path(path)
    if not faces:
        return 0
    rel = str(path.resolve().relative_to(Path(settings.media_root).resolve()))
    with get_db() as conn:
        media_id = upsert_media(conn, rel, media_type, source_media_id)
        inserted = 0
        for face in faces:
            face_id = insert_face(conn, media_id, face)
            store.add_embedding(face_id, face['embedding'])
            inserted += 1
    store.persist()
    return inserted


def process_video(job, path: Path, frame_stride: int):
    rel_video = str(path.resolve().relative_to(Path(settings.media_root).resolve()))
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f'Unable to open video file: {path}')

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    frame_idx = 0
    total_faces = 0
    with get_db() as conn:
        video_media_id = upsert_media(conn, rel_video, 'video')

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % frame_stride == 0:
                tmp_path = Path(settings.media_root) / f'.__tmp_frame_{job.id}_{frame_idx}.jpg'
                cv2.imwrite(str(tmp_path), frame)
                try:
                    count = index_image_file(tmp_path, media_type='frame', source_media_id=video_media_id)
                    total_faces += count
                finally:
                    if tmp_path.exists():
                        tmp_path.unlink()
            frame_idx += 1
            jobs.update(job.id, progress=min(frame_idx / total_frames, 0.99), detail=f'faces={total_faces}')
    finally:
        cap.release()
    jobs.update(job.id, detail=f'Completed. faces={total_faces}')


@app.on_event('startup')
def startup_event():
    init_db()
    if settings.camera_enable == 1:
        start_camera()


@app.get('/', response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse('index.html', {'request': request, 'settings': settings})


@app.post('/persons')
def create_person(payload: PersonCreate):
    with get_db() as conn:
        try:
            cur = conn.execute('INSERT INTO persons(name) VALUES(?)', (payload.name.strip(),))
            person_id = int(cur.lastrowid)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f'Could not create person: {exc}') from exc
    return {'id': person_id, 'name': payload.name}


@app.get('/search/name')
def search_name(q: str = Query(..., min_length=1)):
    with get_db() as conn:
        rows = conn.execute(
            """
            SELECT p.id AS person_id, p.name, f.id AS face_id, m.path, m.media_type
            FROM persons p
            LEFT JOIN person_faces pf ON pf.person_id = p.id
            LEFT JOIN faces f ON f.id = pf.face_id
            LEFT JOIN media m ON m.id = f.media_id
            WHERE p.name LIKE ?
            ORDER BY p.name ASC
            """,
            (f'%{q}%',),
        ).fetchall()

    grouped: dict[int, dict[str, Any]] = {}
    for r in rows:
        pid = int(r['person_id'])
        grouped.setdefault(pid, {'person_id': pid, 'name': r['name'], 'matches': []})
        if r['face_id'] is not None:
            grouped[pid]['matches'].append(
                {
                    'face_id': int(r['face_id']),
                    'path': r['path'],
                    'media_type': r['media_type'],
                }
            )
    return {'results': list(grouped.values())}


@app.post('/index/image')
def index_image(payload: PathPayload):
    try:
        path = safe_media_path(payload.path)
        count = index_image_file(path)
    except HTTPException:
        raise
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if count == 0:
        return JSONResponse({'message': 'No faces detected.', 'faces_indexed': 0}, status_code=200)
    return {'message': 'Indexed image.', 'faces_indexed': count}


@app.post('/index/video')
def index_video(payload: VideoPayload):
    path = safe_media_path(payload.path)
    stride = payload.frame_stride or settings.video_stride
    if stride <= 0:
        raise HTTPException(status_code=400, detail='frame_stride must be >= 1')

    job = jobs.create('index_video')
    jobs.run_background(job, lambda j: process_video(j, path, stride))
    return {'job_id': job.id, 'status': 'queued'}


@app.post('/index/folder')
def index_folder(payload: FolderPayload):
    root = Path(settings.media_root).resolve()
    folder = (root / payload.folder).resolve()
    if not str(folder).startswith(str(root)):
        raise HTTPException(status_code=400, detail='Invalid folder path.')
    if not folder.exists() or not folder.is_dir():
        raise HTTPException(status_code=404, detail='Folder does not exist.')

    files = list(iter_media_files(folder))
    if not files:
        return {'message': 'Folder is empty or no supported media found.', 'indexed_files': 0}

    job = jobs.create('index_folder')

    def worker(job_state):
        for i, fp in enumerate(files, start=1):
            ext = fp.suffix.lower()
            rel = str(fp.resolve().relative_to(root))
            if ext in {'.mp4', '.avi', '.mov', '.mkv'}:
                process_video(job_state, fp, settings.video_stride)
            else:
                try:
                    index_image_file(fp)
                except Exception:
                    pass
            jobs.update(job_state.id, progress=i / len(files), detail=f'processed={rel}')

    jobs.run_background(job, worker)
    return {'job_id': job.id, 'status': 'queued', 'total_files': len(files)}


@app.post('/search/face')
async def search_face(file: UploadFile = File(...)):
    raw = await file.read()
    np_data = np.frombuffer(raw, dtype=np.uint8)
    image = cv2.imdecode(np_data, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail='Invalid uploaded image.')

    faces = engine.extract_faces_from_image(image)
    if not faces:
        raise HTTPException(status_code=404, detail='No faces detected in query image.')

    query = faces[0]['embedding']
    raw_matches = store.search(query, settings.top_k)
    filtered = [(fid, score) for fid, score in raw_matches if score >= settings.min_score]

    if not filtered:
        return {'matches': []}

    face_ids = [fid for fid, _ in filtered]
    placeholders = ','.join('?' for _ in face_ids)
    with get_db() as conn:
        rows = conn.execute(
            f"""
            SELECT f.id AS face_id, m.path, m.media_type, p.id AS person_id, p.name
            FROM faces f
            JOIN media m ON m.id = f.media_id
            LEFT JOIN person_faces pf ON pf.face_id = f.id
            LEFT JOIN persons p ON p.id = pf.person_id
            WHERE f.id IN ({placeholders})
            """,
            tuple(face_ids),
        ).fetchall()

    by_id = {int(r['face_id']): r for r in rows}
    results = []
    for fid, score in filtered:
        rec = by_id.get(fid)
        if not rec:
            continue
        results.append(
            {
                'face_id': fid,
                'score': round(score, 4),
                'path': rec['path'],
                'media_type': rec['media_type'],
                'person_id': rec['person_id'],
                'person_name': rec['name'],
            }
        )
    return {'matches': results}


@app.post('/link')
def manual_link(payload: LinkPayload):
    with get_db() as conn:
        p = conn.execute('SELECT id FROM persons WHERE id=?', (payload.person_id,)).fetchone()
        f = conn.execute('SELECT id FROM faces WHERE id=?', (payload.face_id,)).fetchone()
        if not p or not f:
            raise HTTPException(status_code=404, detail='person_id or face_id not found')
        conn.execute(
            'INSERT OR REPLACE INTO person_faces(person_id, face_id) VALUES(?,?)',
            (payload.person_id, payload.face_id),
        )
    return {'message': 'Linked successfully.'}


@app.post('/rebuild')
def rebuild_faiss():
    result = store.rebuild_from_db()
    return {'message': 'FAISS rebuild complete.', **result}


@app.get('/jobs')
def get_jobs():
    return {'jobs': jobs.list_jobs()}


def annotate_frame(frame):
    if not settings.camera_enable:
        return frame
    faces = engine.extract_faces_from_image(frame)
    if not faces:
        return frame
    for face in faces:
        x1, y1, x2, y2 = [int(x) for x in face['bbox']]
        label = 'unknown'
        matches = store.search(face['embedding'], 1)
        if matches and matches[0][1] >= settings.min_score:
            face_id = matches[0][0]
            with get_db() as conn:
                row = conn.execute(
                    """
                    SELECT p.name FROM person_faces pf
                    JOIN persons p ON p.id = pf.person_id
                    WHERE pf.face_id=?
                    """,
                    (face_id,),
                ).fetchone()
            if row:
                label = row['name']
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, label, (x1, max(15, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    return frame


def start_camera():
    global camera_streamer
    camera_streamer = CameraStreamer(settings.camera_source, settings.camera_fps, annotate_frame)
    camera_streamer.start()


@app.get('/camera')
def camera_status():
    if settings.camera_enable != 1:
        return {'enabled': False, 'message': 'Camera mode disabled.'}
    if camera_streamer is None:
        return {'enabled': True, 'running': False, 'message': 'Camera not started.'}
    return {'enabled': True, 'running': True, 'error': camera_streamer.error}


@app.get('/camera/stream')
def camera_stream():
    if settings.camera_enable != 1:
        raise HTTPException(status_code=404, detail='Camera mode disabled.')
    if camera_streamer is None:
        raise HTTPException(status_code=503, detail='Camera is not initialized.')

    def gen():
        while True:
            chunk = camera_streamer.get_jpeg()
            if chunk is None:
                continue
            yield b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + chunk + b'\r\n'

    return StreamingResponse(gen(), media_type='multipart/x-mixed-replace; boundary=frame')
