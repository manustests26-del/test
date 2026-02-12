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
```text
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

## Docker Desktop install (Windows / macOS / Linux)

### 1) Install Docker Desktop
- Download and install Docker Desktop from the official Docker website.
- Start Docker Desktop and wait until it shows **Engine running**.
- Verify in a terminal:

```bash
docker --version
docker compose version
```

### 2) Get this project locally
Clone or copy this repository, then open terminal inside the project root (`face_web` parent):

```bash
cd /path/to/your/project
```

### 3) Create required folders
```bash
mkdir -p face_web/media face_web/models face_web/data
```

### 4) Place InsightFace model files (offline requirement)
This service does **not** auto-download models at runtime.

1. Download `buffalo_l` model package **outside** the container.
2. Extract it so this path exists on your host:
   - `face_web/models/buffalo_l/`
3. Make sure ONNX files are inside that folder.

If model files are missing, app startup still works, but face endpoints will return a readable error until models are added.

### 5) Check `.env`
Default `.env` is already included. Keep these paths unless you intentionally change them:

```env
DB_PATH=/data/faces.db
FAISS_INDEX_PATH=/data/faiss.index
MEDIA_ROOT=/media
MODELS_DIR=/models
INSIGHTFACE_MODEL=buffalo_l
TOP_K=5
MIN_SCORE=0.45
CAMERA_ENABLE=0
CAMERA_SOURCE=0
CAMERA_FPS=10
```

### 6) Build and run
From `face_web/`:

```bash
cd face_web
docker compose up -d --build
```

### 7) Open the app
- Home: `http://localhost:8000`
- API docs: `http://localhost:8000/docs`

### 8) Useful Docker Desktop commands
```bash
# See status
docker compose ps

# Stream logs
docker compose logs -f

# Restart service
docker compose restart

# Stop
docker compose down
```

## First-use workflow
1. Put test images/videos under `face_web/media/`.
2. Index one image:
   - `POST /index/image` with `{ "path": "your_file.jpg" }`
3. Create a person:
   - `POST /persons` with `{ "name": "Alice" }`
4. Link face and person:
   - `POST /link` with `{ "face_id": 1, "person_id": 1 }`
5. Search by face:
   - `POST /search/face` (multipart form field: `file`)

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

## Troubleshooting (Docker Desktop)
- **`docker: command not found`**
  - Docker Desktop is not installed/running, or terminal not restarted.
- **Port 8000 already in use**
  - Stop the conflicting process/container, or change port mapping in `docker-compose.yml`.
- **Model error on `/index` or `/search/face`**
  - Confirm `face_web/models/buffalo_l/` exists and contains ONNX model files.
- **No media found**
  - Confirm files are inside `face_web/media/` and API path is relative to `/media` (e.g. `images/a.jpg`).

## Notes
- FAISS index is persisted at `FAISS_INDEX_PATH` and is **not** auto-rebuilt on startup.
- Database schema is initialized on startup only.
- Heavy work runs in background threads.
