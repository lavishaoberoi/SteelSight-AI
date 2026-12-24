"""FastAPI backend server for SteelSight AI industrial surface defect inspection."""

from __future__ import annotations

import json
import os
import shutil
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

try:
    from .database import (
        clear_all_inspections,
        delete_inspection,
        get_analytics,
        get_inspection_by_id,
        get_inspections,
        init_db,
        save_inspection,
    )
    from .detector import NEU_DEFECT_CLASSES, SteelDefectDetector
    from .report_generator import generate_inspection_pdf
    from .sample_generator import SAMPLE_CATALOG, SAMPLES_DIR, generate_samples
except ImportError:
    from database import (
        clear_all_inspections,
        delete_inspection,
        get_analytics,
        get_inspection_by_id,
        get_inspections,
        init_db,
        save_inspection,
    )
    from detector import NEU_DEFECT_CLASSES, SteelDefectDetector
    from report_generator import generate_inspection_pdf
    from sample_generator import SAMPLE_CATALOG, SAMPLES_DIR, generate_samples

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
_ENV_DATA_DIR = os.getenv("DATA_DIR", "").strip()
if _ENV_DATA_DIR:
    _DATA_ROOT = Path(_ENV_DATA_DIR).resolve()
    UPLOADS_DIR = _DATA_ROOT / "uploads"
    ANNOTATED_DIR = _DATA_ROOT / "annotated"
    REPORTS_DIR = _DATA_ROOT / "reports"
    FEEDBACK_DIR = _DATA_ROOT / "feedback"
else:
    UPLOADS_DIR = BASE_DIR / "uploads"
    ANNOTATED_DIR = BASE_DIR / "annotated"
    REPORTS_DIR = BASE_DIR / "reports"
    FEEDBACK_DIR = BASE_DIR / "data" / "feedback"


class FeedbackPayload(BaseModel):
    issue_type: str
    corrected_class: str | None = None
    note: str | None = None

ALLOWED_EXTENSIONS = {".avif", ".bmp", ".jpeg", ".jpg", ".png", ".webp"}

detector: SteelDefectDetector | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize SQLite schema and YOLOv8 ONNX detector."""
    global detector
    for directory in (UPLOADS_DIR, ANNOTATED_DIR, REPORTS_DIR, SAMPLES_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    init_db()
    detector = SteelDefectDetector()
    yield


app = FastAPI(
    title="SteelSight AI API",
    description="Industrial steel surface defect detection powered by YOLOv8 and FastAPI.",
    version="1.0.0",
    lifespan=lifespan,
)

_LOCAL_ORIGINS = [
    "http://127.0.0.1:8000",
    "http://localhost:8000",
    "http://localhost:5500",
]
_ENV_ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "").strip()
if _ENV_ALLOWED_ORIGINS:
    _CORS_ORIGINS = list(
        dict.fromkeys(
            _LOCAL_ORIGINS
            + [o.strip().rstrip("/") for o in _ENV_ALLOWED_ORIGINS.split(",") if o.strip()]
        )
    )
else:
    _CORS_ORIGINS = ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_CORS_ORIGINS,
    allow_credentials=bool(_ENV_ALLOWED_ORIGINS),
    allow_methods=["*"],
    allow_headers=["*"],
)

# Ensure directories exist before mounting StaticFiles
for _dir in (UPLOADS_DIR, ANNOTATED_DIR, SAMPLES_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

app.mount("/media/uploads", StaticFiles(directory=str(UPLOADS_DIR)), name="uploads")
app.mount("/media/annotated", StaticFiles(directory=str(ANNOTATED_DIR)), name="annotated")
app.mount("/media/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


def _serialize_inspection(record: dict[str, Any]) -> dict[str, Any]:
    """Attach public media URLs to an inspection database record."""
    orig_name = Path(record["original_image_path"]).name
    ann_name = Path(record["annotated_image_path"]).name
    record["original_image_url"] = f"/media/uploads/{orig_name}"
    record["annotated_image_url"] = f"/media/annotated/{ann_name}"
    return record


@app.get("/", include_in_schema=False)
async def serve_frontend() -> FileResponse:
    """Serve the SteelSight AI single-page web application."""
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(str(index_path))


@app.get("/api/health")
async def health_check() -> dict[str, Any]:
    """Return service health and active YOLOv8 / Demo Mode status."""
    assert detector is not None
    return {
        "status": "ok",
        "service": "SteelSight AI",
        **detector.get_status(),
    }


@app.get("/api/samples")
async def list_samples() -> list[dict[str, str]]:
    """Return steel sheet sample images from backend/samples/ for one-click inspection."""
    catalog_by_name = {s["filename"]: s for s in SAMPLE_CATALOG}
    items: list[dict[str, str]] = []
    if not SAMPLES_DIR.exists():
        return items
    for path in sorted(SAMPLES_DIR.iterdir()):
        if not path.is_file() or path.suffix.lower() not in ALLOWED_EXTENSIONS:
            continue
        meta = catalog_by_name.get(path.name)
        if meta:
            title = meta["title"]
            subtitle = meta["subtitle"]
        else:
            stem = path.stem.replace("_", " ").replace("-", " ").title()
            title = stem
            subtitle = "NEU-DET Real Steel Sample"
        items.append(
            {
                "filename": path.name,
                "title": title,
                "subtitle": subtitle,
                "url": f"/media/samples/{path.name}",
            }
        )
    return items


@app.post("/api/inspect")
async def run_inspection(
    file: UploadFile | None = File(default=None),
    sample_name: str | None = Form(default=None),
    confidence: float = Form(default=0.18),
    normalize_grayscale: bool = Form(default=True),
    batch_id: str = Form(default="BATCH-2026-001"),
    coil_number: str = Form(default="COIL-A104"),
    line_id: str = Form(default="LINE-CRM-02"),
    inspector_name: str = Form(default="QA Operator"),
) -> dict[str, Any]:
    """Run YOLOv8 defect detection on an uploaded image or built-in sample."""
    assert detector is not None
    conf_clamped = max(0.05, min(0.95, float(confidence)))
    uid = f"INSP-{uuid.uuid4().hex[:8].upper()}"

    if file is not None and file.filename:
        ext = Path(file.filename).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file format '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
            )
        safe_filename = f"{uid}_{Path(file.filename).name}"
        upload_path = UPLOADS_DIR / safe_filename
        with upload_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        display_filename = file.filename
    elif sample_name:
        sample_path = (SAMPLES_DIR / Path(sample_name).name).resolve()
        if not sample_path.exists() or sample_path.parent != SAMPLES_DIR.resolve():
            raise HTTPException(status_code=404, detail="Requested sample image not found.")
        safe_filename = f"{uid}_{sample_path.name}"
        upload_path = UPLOADS_DIR / safe_filename
        shutil.copyfile(sample_path, upload_path)
        display_filename = sample_path.name
    else:
        raise HTTPException(
            status_code=400,
            detail="Please upload an image file or select a sample steel sheet.",
        )

    annotated_path = ANNOTATED_DIR / f"{uid}_annotated.png"
    try:
        result = detector.inspect(
            image_path=upload_path,
            annotated_output_path=annotated_path,
            conf_threshold=conf_clamped,
            normalize_grayscale=normalize_grayscale,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    saved = save_inspection(
        inspection_uid=uid,
        batch_id=batch_id.strip() or "BATCH-UNSPECIFIED",
        coil_number=coil_number.strip() or "COIL-UNSPECIFIED",
        line_id=line_id.strip() or "LINE-01",
        inspector_name=inspector_name.strip() or "QA Operator",
        filename=display_filename,
        original_image_path=str(upload_path),
        annotated_image_path=str(annotated_path),
        confidence_threshold=conf_clamped,
        inference_time_ms=result["inference_time_ms"],
        model_mode=result["model_mode"],
        status=result["status"],
        review_reason=result["review_reason"],
        quality_metrics=result["quality_metrics"],
        max_severity=result["max_severity"],
        detections=result["detections"],
    )
    payload = _serialize_inspection(saved)
    payload["annotated_image_base64"] = result["annotated_image_base64"]
    return payload


@app.get("/api/inspections")
async def list_inspections(
    status: str | None = Query(default=None),
    defect_class: str | None = Query(default=None),
    search: str | None = Query(default=None),
) -> list[dict[str, Any]]:
    """Fetch persisted inspection history with optional filters."""
    records = get_inspections(
        status_filter=status,
        defect_class=defect_class,
        search_query=search,
    )
    return [_serialize_inspection(r) for r in records]


@app.get("/api/inspections/{inspection_id}")
async def get_single_inspection(inspection_id: int) -> dict[str, Any]:
    """Fetch a single inspection record by ID."""
    record = get_inspection_by_id(inspection_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Inspection record not found.")
    return _serialize_inspection(record)


@app.delete("/api/inspections")
async def clear_history() -> dict[str, Any]:
    """Delete all inspection history records while leaving feedback data untouched."""
    deleted_count = clear_all_inspections()
    return {"status": "cleared", "deleted_count": deleted_count}


@app.delete("/api/inspections/{inspection_id}")
async def remove_inspection(inspection_id: int) -> dict[str, str]:
    """Delete an inspection record by ID."""
    deleted = delete_inspection(inspection_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Inspection record not found.")
    return {"status": "deleted"}


@app.post("/api/inspections/{inspection_id}/feedback")
async def flag_inspection_feedback(
    inspection_id: int, payload: FeedbackPayload
) -> dict[str, Any]:
    """Save human-in-the-loop misdetection feedback and copy image for retraining."""
    record = get_inspection_by_id(inspection_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Inspection record not found.")

    FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
    orig_path = Path(record["original_image_path"])
    saved_image_path: str | None = None
    if orig_path.exists():
        dest_path = FEEDBACK_DIR / f"{inspection_id}_{orig_path.name}"
        shutil.copyfile(orig_path, dest_path)
        saved_image_path = str(dest_path)

    entry = {
        "inspection_id": inspection_id,
        "inspection_uid": record["inspection_uid"],
        "predicted_status": record["status"],
        "predicted_detections": record["detections"],
        "issue_type": payload.issue_type,
        "corrected_class": payload.corrected_class or None,
        "note": payload.note or "",
        "copied_image_path": saved_image_path,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    log_path = FEEDBACK_DIR / "feedback_log.jsonl"
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")

    return {"status": "flagged", "inspection_id": inspection_id}


@app.get("/api/analytics")
async def analytics_summary() -> dict[str, Any]:
    """Return aggregate inspection KPIs and per-class defect counts."""
    return get_analytics(NEU_DEFECT_CLASSES)


@app.get("/api/report/{inspection_id}")
async def download_pdf_report(inspection_id: int) -> FileResponse:
    """Generate and download a formatted PDF QA inspection report."""
    record = get_inspection_by_id(inspection_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Inspection record not found.")

    pdf_path = REPORTS_DIR / f"SteelSight_QA_{record['inspection_uid']}.pdf"
    generate_inspection_pdf(record, pdf_path)
    return FileResponse(
        path=str(pdf_path),
        media_type="application/pdf",
        filename=pdf_path.name,
    )
