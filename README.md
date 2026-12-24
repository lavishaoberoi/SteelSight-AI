# SteelSight-AI — Real-Time Steel Surface Defect Detection

- **Live Frontend (Vercel):** https://steelsight-ai-theta.vercel.app/
- **Live Backend API (Railway):** https://web-production-4ed41ef9.up.railway.app
- **API Health Check:** https://web-production-4ed41ef9.up.railway.app/api/health

---

## Overview & Key Features

- **NEU-DET Defect Detection:** Detects, classifies, and localizes steel surface defects across 6 standard classes: `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, and `scratches`.
- **QA Disposition & Reporting:** Automated `PASS` / `FAIL` / `REVIEW REQUIRED` disposition (with domain-shift, blur, and glare checks), SQLite-backed inspection history & analytics, and downloadable PDF QA reports (`fpdf2`).
- **ONNX Runtime Inference:** Lightweight CPU inference using `backend/models/best.onnx` (`onnxruntime` + OpenCV + NumPy) with an automatic OpenCV Demo Mode fallback if `.onnx` weights are absent.

---

## Production Architecture (Split Deployment)

- **Frontend (Vercel):** Static HTML/CSS/JS served from `frontend/` (`Root Directory: frontend`, with `frontend/vercel.json` rewriting `/static/*`). `frontend/app.js` detects `localhost` / `127.0.0.1` automatically and routes requests to `""` locally or `https://web-production-4ed41ef9.up.railway.app` in production via `API_BASE`.
- **Backend (Railway):** FastAPI + ONNX Runtime launched via `Procfile`:
  ```text
  web: uvicorn backend.main:app --host 0.0.0.0 --port $PORT
  ```
- **Persistent Storage:** Railway volume mounted at `/data` (`DATA_DIR=/data`) persists `steelsight.db`, `uploads/`, `annotated/`, `reports/`, and `feedback/` across redeploys.
- **CORS:** Configured via `ALLOWED_ORIGINS` on Railway alongside local development origins (`127.0.0.1:8000`, `localhost:8000`, `localhost:5500`).

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/health` | Service health (`{"status": "ok"}`) and active ONNX / Demo Mode metadata |
| `GET` | `/api/samples` | Lists built-in NEU-DET steel sample images in `backend/samples/` |
| `POST` | `/api/inspect` | Runs defect detection on an uploaded image (`.jpg`, `.png`, `.bmp`, `.webp`, `.avif`) or sample |
| `GET` | `/api/inspections` | Lists persisted inspections with optional `status`, `defect_class`, and `search` filters |
| `GET` | `/api/inspections/{inspection_id}` | Fetches a single inspection record and its detections |
| `DELETE` | `/api/inspections` | Clears all inspection history records (leaves feedback data untouched) |
| `DELETE` | `/api/inspections/{inspection_id}` | Deletes a single inspection record |
| `POST` | `/api/inspections/{inspection_id}/feedback` | Logs human-in-the-loop misdetection feedback and copies the image to `feedback/` |
| `GET` | `/api/analytics` | Returns aggregate KPIs, pass/fail rates, average latency, and per-class defect counts |
| `GET` | `/api/report/{inspection_id}` | Generates and downloads a formatted PDF QA inspection report |

---

## Environment Variables

| Variable | Default (Unset) | Production (Railway) | Purpose |
|---|---|---|---|
| `DATA_DIR` | `backend/` (`backend/data/`, `uploads/`, `annotated/`, `reports/`) | `/data` | Directory for persistent SQLite DB (`steelsight.db`) and generated artifacts |
| `ALLOWED_ORIGINS` | `["*"]` | `https://steelsight-ai-theta.vercel.app` | Comma-separated list of allowed CORS origins (merged with local dev origins) |

---

## Local Development Setup

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start the FastAPI server from the repository root
uvicorn backend.main:app --reload
```

Open **http://127.0.0.1:8000** in your browser (or **http://127.0.0.1:8000/docs** for Swagger UI). Switching between local development and production requires no manual URL edits.

---

## Repository Structure

```text
SteelSight-AI/
├── backend/
│   ├── main.py               # FastAPI server, CORS, REST endpoints, static serving
│   ├── detector.py           # YOLOv8 ONNX inference, tiling, ROI filter, OpenCV fallback
│   ├── database.py           # SQLite persistence, migrations, and analytics queries
│   ├── report_generator.py   # PDF QA report generator (fpdf2)
│   ├── sample_generator.py   # Sample catalog metadata
│   ├── models/
│   │   ├── best.onnx         # Trained NEU-DET YOLOv8 ONNX weights
│   │   └── README.md
│   └── samples/              # Built-in NEU-DET sample images
├── frontend/
│   ├── index.html            # Single-page industrial dark-mode UI
│   ├── styles.css            # Custom styling, scrollbars, hero layout
│   ├── app.js                # API_BASE routing, hover overlay, history & feedback UI
│   ├── vercel.json           # Vercel static rewrite for /static/*
│   └── assets/
│       └── hero-inspection.png
├── Procfile                  # Railway start command
├── requirements.txt          # Lightweight runtime dependencies (onnxruntime, FastAPI, OpenCV)
└── README.md
```
