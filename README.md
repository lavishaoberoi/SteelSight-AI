# SteelSight AI — Industrial Surface Defect Inspection Platform

**SteelSight AI** is a full-stack industrial quality inspection web application for detecting, localizing, and documenting surface defects on steel sheets using **FastAPI**, **Ultralytics YOLOv8**, **OpenCV**, **SQLite**, and **fpdf2**.

---

## Project Structure

```text
SteelSight-AI/
├── backend/
│   ├── main.py               # FastAPI server, REST endpoints, static UI serving
│   ├── detector.py           # YOLOv8 inference engine + OpenCV Demo Mode fallback
│   ├── database.py           # SQLite persistence & analytics queries
│   ├── report_generator.py   # Industrial PDF QA report generator (fpdf2)
│   ├── sample_generator.py   # Generates 4 synthetic steel sheet test images
│   └── models/
│       └── README.md         # Place custom NEU-DET weights here as best.pt
├── frontend/
│   ├── index.html            # Industrial dark-mode SPA (Tailwind CSS + Inter/JetBrains Mono)
│   ├── styles.css            # Custom industrial styling & range controls
│   └── app.js                # Inspection workspace, analytics charts, & history UI
├── requirements.txt
└── README.md
```

---

## Quick Start (Windows PowerShell)

### 1. Create and Activate Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

*(On macOS/Linux: `python3 -m venv .venv && source .venv/bin/activate`)*

### 2. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 3. (Optional) Add Custom YOLOv8 Weights
Place your trained NEU-DET weights at:
```text
backend/models/best.pt
```
If `best.pt` is not present, SteelSight AI automatically activates **Demo Mode** (OpenCV surface-anomaly localization + NEU-DET class mapping) so you can run end-to-end inspections immediately.

### 4. Launch the Server
```powershell
cd backend
uvicorn main:app --reload
```

Open your browser to:
- **Web App:** http://127.0.0.1:8000
- **Interactive API Docs (Swagger):** http://127.0.0.1:8000/docs

---

## Target NEU-DET Defect Classes

| Class Name | Description | Typical Severity |
|---|---|---|
| `crazing` | Interconnected micro-crack networks from thermal stress | HIGH / CRITICAL |
| `inclusion` | Embedded non-metallic slag or refractory particles | HIGH / CRITICAL |
| `patches` | Broad surface oxidation or pickling discoloration | MEDIUM |
| `pitted_surface` | Clusters of corrosion craters or pinholes | HIGH |
| `rolled-in_scale` | Mill oxide pressed into strip during hot rolling | MEDIUM / HIGH |
| `scratches` | Linear mechanical abrasion from guide rolls/coilers | LOW / MEDIUM |
