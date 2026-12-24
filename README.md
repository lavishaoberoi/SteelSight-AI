<div align="center">

# SteelSight-AI

**Real-Time Steel Surface Defect Detection & Quality Assurance Platform**

Automated defect detection, classification, and localization across 6 NEU-DET industrial classes—backed by lightweight ONNX Runtime inference, automated QA disposition, and downloadable PDF inspection reports.

<br />

[![Live Demo](https://img.shields.io/badge/Live_App-Vercel-0B1F3A?style=for-the-badge&logo=vercel&logoColor=white)](https://steelsight-ai-theta.vercel.app/)
[![Backend API](https://img.shields.io/badge/API-Railway-0B1F3A?style=for-the-badge&logo=railway&logoColor=white)](https://web-production-4ed41ef9.up.railway.app)
[![FastAPI](https://img.shields.io/badge/FastAPI-0B1F3A?style=for-the-badge&logo=fastapi&logoColor=white)](https://web-production-4ed41ef9.up.railway.app/docs)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-CPU-0B1F3A?style=for-the-badge&logo=onnx&logoColor=white)](https://web-production-4ed41ef9.up.railway.app/api/health)

<br />

[Live Frontend](https://steelsight-ai-theta.vercel.app/) · [API Health Check](https://web-production-4ed41ef9.up.railway.app/api/health) · [Swagger Docs](https://web-production-4ed41ef9.up.railway.app/docs)

</div>

---

## Preview

<p align="center">
  <img src="frontend/assets/hero-inspection.png" alt="SteelSight-AI Inspection Workspace" width="100%" />
</p>

---

## Key Capabilities

| Capability | Details |
| :--- | :--- |
| **NEU-DET Defect Detection** | Detects, classifies, and localizes 6 standard surface defects: `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, and `scratches`. |
| **Automated QA Disposition** | Evaluates inspections into `PASS`, `FAIL`, or `REVIEW REQUIRED` with built-in domain-shift, blur, and glare checks. |
| **ONNX Runtime Inference** | Lightweight CPU inference via `backend/models/best.onnx` (`onnxruntime`, OpenCV, NumPy) with an automatic OpenCV Demo Mode fallback if weights are absent. |
| **Audit History & PDF Reports** | Persistent SQLite inspection log with filterable analytics, human-in-the-loop misdetection feedback, and instant PDF QA reports via `fpdf2`. |

---

## Production Architecture

SteelSight-AI runs as a split deployment with automatic environment routing—no manual URL edits required when switching between local development and production.

```mermaid
flowchart LR
    U[Browser / Client] --> V[Vercel Frontend<br/>Static HTML/CSS/JS]
    V -->|API_BASE HTTPS + CORS| R[Railway Backend<br/>FastAPI + Uvicorn]
    R --> O[ONNX Runtime<br/>backend/models/best.onnx]
    R --> D[(Persistent Volume /data<br/>steelsight.db · uploads · annotated<br/>reports · feedback)]
```

* **Frontend (Vercel):** Served from `frontend/` (`Root Directory: frontend`, with `frontend/vercel.json` rewriting `/static/*`). `frontend/app.js` detects `localhost` / `127.0.0.1` automatically, routing API calls to `""` locally and `https://web-production-4ed41ef9.up.railway.app` in production.
* **Backend (Railway):** FastAPI + ONNX Runtime launched via `Procfile`:
  ```text
  web: uvicorn backend.main:app --host 0.0.0.0 --port $PORT
  ```
* **Persistent Storage:** Railway volume mounted at `/data` (`DATA_DIR=/data`) persists `steelsight.db`, `uploads/`, `annotated/`, `reports/`, and `feedback/` across redeploys.
* **CORS:** Configured via `ALLOWED_ORIGINS` on Railway alongside local development origins (`127.0.0.1:8000`, `localhost:8000`, `localhost:5500`).

---

## API Reference

| Method | Endpoint | Description |
| :---: | :--- | :--- |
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
| :--- | :--- | :--- | :--- |
| `DATA_DIR` | `backend/` (`backend/data/`, `uploads/`, `annotated/`, `reports/`) | `/data` | Directory for persistent SQLite DB (`steelsight.db`) and generated artifacts |
| `ALLOWED_ORIGINS` | `["*"]` | `https://steelsight-ai-theta.vercel.app` | Comma-separated list of allowed CORS origins (merged with local dev origins) |

---

## Local Development

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start the FastAPI server from the repository root
uvicorn backend.main:app --reload
```

* **App:** [http://127.0.0.1:8000](http://127.0.0.1:8000)
* **Interactive API Docs:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

<div align="center">

Built by **Lavisha Oberoi** · [LinkedIn](https://www.linkedin.com/in/lavisha-oberoi/) · [oberoilavisha28@gmail.com](mailto:oberoilavisha28@gmail.com)

</div>
