# SentinelFace — AI Face Recognition Attendance System

![SentinelFace Banner](docs/banner.png)

An enterprise-oriented, GPU-accelerated Face Recognition Attendance System built with **FastAPI**, **InsightFace (RetinaFace + ArcFace)**, **ONNX Runtime GPU (CUDA 13)**, **PostgreSQL**, and **React + TypeScript + Tailwind CSS**.

---

## Key Capabilities

- **GPU-Verified AI Pipeline**:
  - **RetinaFace (`det_10g.onnx`)** for face detection and 5-point facial landmark localization.
  - **ArcFace (`w600k_r50.onnx`)** for 5-point similarity alignment (`112×112`) and L2-normalized 512-dimensional embeddings.
  - **Cosine Similarity Matching** with explicit separation between detection confidence and recognition similarity, plus an `uncertain` band that never auto-marks attendance.
  - **Verified CUDA Execution**: Runs an actual in-memory ONNX inference check on `CUDAExecutionProvider` at startup (verified on **NVIDIA GeForce RTX 5050 Laptop GPU**) with automatic `CPUExecutionProvider` fallback.
- **Automated Attendance Engine**:
  - Daily check-in (`present` / `late` based on configurable schedule + grace period) and check-out.
  - Cooldown-based duplicate attendance prevention and database-level `(user_id, attendance_date)` uniqueness.
  - Audited manual attendance corrections (`AuditLog` with before/after snapshots).
- **Biometric Quality & Privacy (UU PDP Compliance)**:
  - Multi-sample enrollment with sharpness (Laplacian variance), brightness, face size, and duplicate-identity checks.
  - Explicit biometric consent tracking and one-click biometric template erasure (`DELETE /api/users/{id}/biometric`).
- **Operations Console UI**:
  - **Overview**: Daily attendance ledger, 7-day punctuality trend chart, and latest verified scans.
  - **Live Monitor**: Real-time MJPEG camera feed with FPS, inference latency (`ms`), GPU utilization, and active face similarity readout.
  - **Directory & Enrollment**: User management, guided multi-sample face capture, and UU PDP consent.
  - **Attendance, Reports & Settings**: Filtering, manual corrections, audit logs, CSV export, and runtime threshold/schedule configuration.

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **AI / Computer Vision** | Python 3.12, OpenCV, InsightFace (`buffalo_l`), ONNX Runtime GPU 1.32, CUDA 13 / cuDNN 9, NumPy |
| **Backend** | FastAPI, Uvicorn, SQLAlchemy 2.0, PostgreSQL 16 (`psycopg`), Pydantic v2 |
| **Frontend** | React 19, TypeScript, Vite, Tailwind CSS v4, Recharts, Lucide Icons |

---

## Project Structure

```text
├── backend/
│   ├── app/
│   │   ├── api/                # FastAPI REST & MJPEG streaming routes
│   │   ├── attendance/         # Check-in/out engine & duplicate prevention
│   │   ├── core/               # Settings & verified CUDA GPU checker
│   │   ├── database/           # SQLAlchemy engine & session management
│   │   ├── face_recognition/   # Camera, RetinaFace, ArcFace, quality, matcher
│   │   ├── models/             # User, FaceEmbedding, AttendanceRecord, AuditLog
│   │   ├── schemas/            # Pydantic request/response contracts
│   │   ├── services/           # RuntimeManager & biometric consent service
│   │   └── main.py             # FastAPI application entrypoint
│   ├── .env.example
│   └── requirements.txt
├── frontend/
│   └── src/
│       ├── components/         # Shared UI primitives
│       ├── layouts/            # Top command bar & navigation shell
│       ├── pages/              # Overview, Live Monitor, Directory, Enrollment, etc.
│       ├── services/           # Typed API client
│       ├── styles/             # Tailwind & IBM Plex design tokens
│       └── types/              # TypeScript interfaces
├── models/                     # Local InsightFace ONNX cache (auto-downloaded)
├── tests/                      # Pytest suite (Phase 1–4)
└── docs/                       # Setup notes & project assets
```

---

## Quick Start

### 1. Database (PostgreSQL)
Ensure PostgreSQL is running on `localhost:5432` with database `attendance_db` (or update `DATABASE_URL` in `backend/.env`):

```bash
docker run -d --name attendance-postgres \
  -e POSTGRES_USER=postgres \
  -e POSTGRES_PASSWORD=postgres \
  -e POSTGRES_DB=attendance_db \
  -p 5432:5432 postgres:16-alpine
```

### 2. Backend Setup & Run
```bash
cd backend
cp .env.example .env

uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# Ensure InsightFace's CPU onnxruntime dependency does not shadow onnxruntime-gpu:
uv pip uninstall --python .venv/bin/python onnxruntime
uv pip install --python .venv/bin/python --reinstall --no-deps onnxruntime-gpu

.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### 3. Frontend Setup & Run
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`.

---

## Verification & Tests

Run the automated backend test suite (GPU verification, RetinaFace, ArcFace, PostgreSQL attendance engine, and FastAPI endpoints):

```bash
backend/.venv/bin/python -m pytest tests/ -v
```

Verify the frontend TypeScript types and production bundle:

```bash
cd frontend && npm run build
```
