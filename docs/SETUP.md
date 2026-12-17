# Setup & Architecture Guide

## Directory Structure
- `backend/`: FastAPI application, SQLAlchemy ORM models, RetinaFace + ArcFace GPU pipeline, and attendance engine.
- `frontend/`: React + TypeScript + Vite operations console.
- `models/`: Local cache for InsightFace ONNX models (`buffalo_l`: RetinaFace `det_10g.onnx` & ArcFace `w600k_r50.onnx`). Model weights are downloaded automatically on first run and excluded from Git due to GitHub's 100 MB file size limit.
- `tests/`: Pytest suite covering Phase 1 through Phase 4.

## Running Locally
1. Start PostgreSQL (`attendance_db` on port `5432`).
2. Backend:
   ```bash
   cd backend
   uv venv --python 3.12 .venv
   uv pip install --python .venv/bin/python -r requirements.txt
   uv pip uninstall --python .venv/bin/python onnxruntime
   uv pip install --python .venv/bin/python --reinstall --no-deps onnxruntime-gpu
   .venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```
3. Frontend:
   ```bash
   cd frontend
   npm install
   npm run dev
   ```
4. Tests:
   ```bash
   backend/.venv/bin/python -m pytest tests/ -v
   ```
