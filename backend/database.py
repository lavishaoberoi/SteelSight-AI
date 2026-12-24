"""SQLite persistence layer for SteelSight AI inspection records and detections."""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

BASE_DIR = Path(__file__).resolve().parent
_ENV_DATA_DIR = os.getenv("DATA_DIR", "").strip()
DATA_DIR = Path(_ENV_DATA_DIR).resolve() if _ENV_DATA_DIR else (BASE_DIR / "data")
DB_PATH = DATA_DIR / "steelsight.db"


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with row_factory and foreign keys enabled."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Create database tables if they do not already exist."""
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS inspections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                inspection_uid TEXT UNIQUE NOT NULL,
                batch_id TEXT NOT NULL,
                coil_number TEXT NOT NULL,
                line_id TEXT NOT NULL,
                inspector_name TEXT NOT NULL,
                filename TEXT NOT NULL,
                original_image_path TEXT NOT NULL,
                annotated_image_path TEXT NOT NULL,
                confidence_threshold REAL NOT NULL,
                inference_time_ms REAL NOT NULL,
                model_mode TEXT NOT NULL,
                status TEXT NOT NULL,
                review_reason TEXT,
                mean_saturation REAL DEFAULT 0.0,
                blur_score REAL DEFAULT 0.0,
                preprocessing_mode TEXT DEFAULT 'NEU-DET Grayscale + CLAHE',
                defect_count INTEGER NOT NULL,
                max_severity TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        existing_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(inspections);").fetchall()
        }
        migrations = {
            "review_reason": "ALTER TABLE inspections ADD COLUMN review_reason TEXT;",
            "mean_saturation": "ALTER TABLE inspections ADD COLUMN mean_saturation REAL DEFAULT 0.0;",
            "blur_score": "ALTER TABLE inspections ADD COLUMN blur_score REAL DEFAULT 0.0;",
            "preprocessing_mode": "ALTER TABLE inspections ADD COLUMN preprocessing_mode TEXT DEFAULT 'NEU-DET Grayscale + CLAHE';",
        }
        for col, stmt in migrations.items():
            if col not in existing_cols:
                conn.execute(stmt)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                inspection_id INTEGER NOT NULL,
                class_name TEXT NOT NULL,
                confidence REAL NOT NULL,
                severity TEXT NOT NULL,
                x1 REAL NOT NULL,
                y1 REAL NOT NULL,
                x2 REAL NOT NULL,
                y2 REAL NOT NULL,
                norm_x1 REAL NOT NULL,
                norm_y1 REAL NOT NULL,
                norm_x2 REAL NOT NULL,
                norm_y2 REAL NOT NULL,
                FOREIGN KEY (inspection_id) REFERENCES inspections(id) ON DELETE CASCADE
            );
            """
        )


def _format_inspection_row(
    row: sqlite3.Row, detections: list[dict[str, Any]]
) -> dict[str, Any]:
    """Convert an inspection SQLite row + detections list into a JSON-safe dict."""
    record = dict(row)
    record["detections"] = detections
    record["review_reason"] = record.get("review_reason")
    record["quality_metrics"] = {
        "mean_saturation": round(float(record.get("mean_saturation") or 0.0), 2),
        "blur_score": round(float(record.get("blur_score") or 0.0), 2),
        "preprocessing_mode": record.get("preprocessing_mode") or "NEU-DET Grayscale + CLAHE",
    }
    return record


def _format_detection_row(row: sqlite3.Row) -> dict[str, Any]:
    """Convert a detection SQLite row into the API detection schema."""
    return {
        "id": row["id"],
        "class_name": row["class_name"],
        "confidence": round(float(row["confidence"]), 4),
        "severity": row["severity"],
        "bbox": [
            round(float(row["x1"]), 1),
            round(float(row["y1"]), 1),
            round(float(row["x2"]), 1),
            round(float(row["y2"]), 1),
        ],
        "norm_bbox": [
            round(float(row["norm_x1"]), 4),
            round(float(row["norm_y1"]), 4),
            round(float(row["norm_x2"]), 4),
            round(float(row["norm_y2"]), 4),
        ],
    }


def save_inspection(
    *,
    inspection_uid: str,
    batch_id: str,
    coil_number: str,
    line_id: str,
    inspector_name: str,
    filename: str,
    original_image_path: str,
    annotated_image_path: str,
    confidence_threshold: float,
    inference_time_ms: float,
    model_mode: str,
    status: str,
    review_reason: str | None = None,
    quality_metrics: dict[str, Any] | None = None,
    max_severity: str,
    detections: list[dict[str, Any]],
) -> dict[str, Any]:
    """Persist an inspection and its bounding box detections, returning the full record."""
    created_at = datetime.now(timezone.utc).isoformat()
    qm = quality_metrics or {}
    mean_sat = float(qm.get("mean_saturation", 0.0))
    blur_sc = float(qm.get("blur_score", 0.0))
    prep_mode = str(qm.get("preprocessing_mode", "NEU-DET Grayscale + CLAHE"))
    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO inspections (
                inspection_uid, batch_id, coil_number, line_id, inspector_name,
                filename, original_image_path, annotated_image_path,
                confidence_threshold, inference_time_ms, model_mode,
                status, review_reason, mean_saturation, blur_score, preprocessing_mode,
                defect_count, max_severity, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                inspection_uid,
                batch_id,
                coil_number,
                line_id,
                inspector_name,
                filename,
                original_image_path,
                annotated_image_path,
                confidence_threshold,
                inference_time_ms,
                model_mode,
                status,
                review_reason,
                mean_sat,
                blur_sc,
                prep_mode,
                len(detections),
                max_severity,
                created_at,
            ),
        )
        inspection_id = cursor.lastrowid
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            nx1, ny1, nx2, ny2 = det["norm_bbox"]
            conn.execute(
                """
                INSERT INTO detections (
                    inspection_id, class_name, confidence, severity,
                    x1, y1, x2, y2, norm_x1, norm_y1, norm_x2, norm_y2
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    inspection_id,
                    det["class_name"],
                    det["confidence"],
                    det["severity"],
                    x1,
                    y1,
                    x2,
                    y2,
                    nx1,
                    ny1,
                    nx2,
                    ny2,
                ),
            )
    return get_inspection_by_id(int(inspection_id))  # type: ignore[return-value]


def get_inspection_by_id(inspection_id: int) -> dict[str, Any] | None:
    """Fetch a single inspection and its detections by primary key."""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM inspections WHERE id = ?", (inspection_id,)
        ).fetchone()
        if row is None:
            return None
        det_rows = conn.execute(
            "SELECT * FROM detections WHERE inspection_id = ? ORDER BY confidence DESC",
            (inspection_id,),
        ).fetchall()
        return _format_inspection_row(
            row, [_format_detection_row(d) for d in det_rows]
        )


def get_inspections(
    *,
    status_filter: str | None = None,
    defect_class: str | None = None,
    search_query: str | None = None,
) -> list[dict[str, Any]]:
    """Fetch inspection records with optional status, defect class, and Batch ID filters."""
    query = "SELECT DISTINCT i.* FROM inspections i"
    joins: list[str] = []
    conditions: list[str] = []
    params: list[Any] = []

    if defect_class and defect_class != "ALL":
        joins.append("INNER JOIN detections d ON d.inspection_id = i.id")
        conditions.append("d.class_name = ?")
        params.append(defect_class)

    if status_filter and status_filter != "ALL":
        conditions.append("i.status = ?")
        params.append(status_filter.upper())

    if search_query and search_query.strip():
        like_term = f"%{search_query.strip()}%"
        conditions.append(
            "(i.batch_id LIKE ? OR i.coil_number LIKE ? OR i.inspection_uid LIKE ? OR i.inspector_name LIKE ?)"
        )
        params.extend([like_term, like_term, like_term, like_term])

    if joins:
        query += " " + " ".join(joins)
    if conditions:
        query += " WHERE " + " AND ".join(conditions)
    query += " ORDER BY i.id DESC"

    with get_connection() as conn:
        rows = conn.execute(query, params).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            det_rows = conn.execute(
                "SELECT * FROM detections WHERE inspection_id = ? ORDER BY confidence DESC",
                (row["id"],),
            ).fetchall()
            results.append(
                _format_inspection_row(
                    row, [_format_detection_row(d) for d in det_rows]
                )
            )
        return results


def delete_inspection(inspection_id: int) -> bool:
    """Delete an inspection record by ID. Returns True if a row was deleted."""
    with get_connection() as conn:
        cursor = conn.execute(
            "DELETE FROM inspections WHERE id = ?", (inspection_id,)
        )
        return cursor.rowcount > 0


def clear_all_inspections() -> int:
    """Delete all inspection records and cascaded detections, returning deleted count."""
    with get_connection() as conn:
        cursor = conn.execute("DELETE FROM inspections")
        return int(cursor.rowcount)


def get_analytics(defect_classes: list[str]) -> dict[str, Any]:
    """Compute aggregate KPIs and per-class defect counts from SQLite."""
    with get_connection() as conn:
        summary = conn.execute(
            """
            SELECT
                COUNT(*) AS total_inspections,
                COALESCE(SUM(CASE WHEN status = 'PASS' THEN 1 ELSE 0 END), 0) AS pass_count,
                COALESCE(SUM(CASE WHEN status = 'FAIL' THEN 1 ELSE 0 END), 0) AS fail_count,
                COALESCE(AVG(inference_time_ms), 0.0) AS avg_inference_ms,
                COALESCE(SUM(defect_count), 0) AS total_defects
            FROM inspections
            """
        ).fetchone()

        total = int(summary["total_inspections"])
        pass_count = int(summary["pass_count"])
        fail_count = int(summary["fail_count"])
        pass_rate = round((pass_count / total) * 100, 1) if total > 0 else 0.0
        fail_rate = round((fail_count / total) * 100, 1) if total > 0 else 0.0

        class_counts = {cls: 0 for cls in defect_classes}
        rows = conn.execute(
            "SELECT class_name, COUNT(*) AS cnt FROM detections GROUP BY class_name"
        ).fetchall()
        for row in rows:
            class_counts[row["class_name"]] = int(row["cnt"])

        severity_counts = {"CRITICAL": 0, "HIGH": 0, "MEDIUM": 0, "LOW": 0}
        sev_rows = conn.execute(
            "SELECT severity, COUNT(*) AS cnt FROM detections GROUP BY severity"
        ).fetchall()
        for row in sev_rows:
            if row["severity"] in severity_counts:
                severity_counts[row["severity"]] = int(row["cnt"])

        return {
            "total_inspections": total,
            "pass_count": pass_count,
            "fail_count": fail_count,
            "pass_rate": pass_rate,
            "fail_rate": fail_rate,
            "avg_inference_ms": round(float(summary["avg_inference_ms"]), 2),
            "total_defects": int(summary["total_defects"]),
            "defects_by_class": class_counts,
            "severity_breakdown": severity_counts,
        }
