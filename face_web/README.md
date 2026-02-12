# Offline Face Recognition Web System

FastAPI-based offline face indexing and search service using InsightFace + FAISS + SQLite.

## Features
- Index faces from images (`/index/image`)
- Index faces from videos in background (`/index/video`)
- Batch index folder (`/index/folder`)
- Search by name (`/search/name`)
- Search by face upload (`/search/face`)
- Manual face-person link (`/link`)
- Manual FAISS rebuild (`/rebuild`)
- Optional camera stream (`/camera`, `/camera/stream`)

## Folder layout
```
face_web/
├── app/
├── media/
├── models/
├── data/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env
```

## Model placement (offline)
This service does not auto-download models. Place InsightFace model files manually:

1. Download `buffalo_l` model package **outside** this runtime environment.
2. Extract so container sees:
   - `./models/buffalo_l/` containing ONNX model files.
3. Keep `.env` as `INSIGHTFACE_MODEL=buffalo_l`.

If models are missing, startup still works, but face endpoints return a readable error until models are present.

## Run
```bash
cd face_web
docker compose up -d --build
```

Open: `http://localhost:8000`

## API overview
- `GET /`
- `POST /persons` with `{ "name": "Alice" }`
- `GET /search/name?q=Alice`
- `POST /index/image` with `{ "path": "relative/path.jpg" }`
- `POST /index/video` with `{ "path": "videos/a.mp4", "frame_stride": 10 }`
- `POST /index/folder` with `{ "folder": "dataset" }`
- `POST /search/face` multipart image upload key `file`
- `POST /link` with `{ "face_id": 1, "person_id": 2 }`
- `POST /rebuild`
- `GET /jobs`
- `GET /camera`
- `GET /camera/stream`

## Notes
- FAISS index is persisted at `FAISS_INDEX_PATH` and is **not** auto-rebuilt on startup.
- Database schema is initialized on startup only.
- Heavy work runs in background threads.
