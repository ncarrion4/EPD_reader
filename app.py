from __future__ import annotations

import hashlib
import os
import re
import shutil
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.middleware.sessions import SessionMiddleware

import EPD_reader as reader

BASE_DIR = Path(__file__).resolve().parent

# On Render, set EPD_STORAGE_DIR=/var/data and attach a Persistent Disk
# mounted at /var/data. Locally, the app continues to use ./storage.
STORAGE_DIR = Path(os.getenv("EPD_STORAGE_DIR", str(BASE_DIR / "storage")))
PDF_DIR = STORAGE_DIR / "pdfs"
DB_FILE = STORAGE_DIR / "inventory.sqlite3"
LEGACY_CSV = STORAGE_DIR / "inventory.csv"
STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"

STORAGE_DIR.mkdir(parents=True, exist_ok=True)
PDF_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)
TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)

PARSER_VERSION = os.getenv("EPD_PARSER_VERSION", "1.1")
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "50"))
UPLOAD_CHUNK_SIZE = 1024 * 1024
APP_PASSWORD = os.getenv("EPD_APP_PASSWORD", "")
SESSION_SECRET = os.getenv("EPD_SESSION_SECRET", "change-this-secret")
MAX_BACKGROUND_JOBS = max(1, int(os.getenv("EPD_MAX_BACKGROUND_JOBS", "2")))

app = FastAPI(title="EPD Inventory")
app.add_middleware(
    SessionMiddleware,
    secret_key=SESSION_SECRET,
    https_only=False,
    same_site="lax",
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
executor = ThreadPoolExecutor(max_workers=MAX_BACKGROUND_JOBS, thread_name_prefix="epd")
PROCESS_LOCKS: dict[str, threading.Lock] = {}
PROCESS_LOCKS_GUARD = threading.Lock()


# -----------------------------------------------------------------------------
# Database
# -----------------------------------------------------------------------------

def db_connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_FILE, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


def init_db() -> None:
    with db_connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                sha256 TEXT NOT NULL UNIQUE,
                filename TEXT NOT NULL,
                product_name TEXT NOT NULL,
                uploaded_at TEXT NOT NULL,
                processed_at TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL,
                parser_version TEXT NOT NULL,
                error TEXT NOT NULL DEFAULT '',
                source_path TEXT NOT NULL
            )
            """
        )
        conn.commit()

    # One-time migration from the old CSV inventory.
    if LEGACY_CSV.exists():
        with db_connect() as conn:
            count = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            if count == 0:
                try:
                    df = pd.read_csv(LEGACY_CSV, dtype=str).fillna("")
                except Exception:
                    df = pd.DataFrame()
                for _, row in df.iterrows():
                    if not row.get("id") or not row.get("sha256"):
                        continue
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO documents
                        (id, sha256, filename, product_name, uploaded_at,
                         processed_at, status, parser_version, error, source_path)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            str(row.get("id", "")),
                            str(row.get("sha256", "")),
                            str(row.get("filename", "")),
                            str(row.get("product_name", "")),
                            str(row.get("uploaded_at", "")),
                            str(row.get("processed_at", "")),
                            str(row.get("status", "queued")),
                            str(row.get("parser_version", PARSER_VERSION)),
                            str(row.get("error", "")),
                            str(row.get("source_path", "")),
                        ),
                    )
                conn.commit()


init_db()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_document(doc_id: str) -> Optional[dict]:
    with db_connect() as conn:
        row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
    return dict(row) if row else None


def get_document_by_hash(file_hash: str) -> Optional[dict]:
    with db_connect() as conn:
        row = conn.execute("SELECT * FROM documents WHERE sha256 = ?", (file_hash,)).fetchone()
    return dict(row) if row else None


def list_documents() -> list[dict]:
    with db_connect() as conn:
        rows = conn.execute(
            "SELECT * FROM documents ORDER BY uploaded_at DESC"
        ).fetchall()
    return [dict(row) for row in rows]


def update_document(doc_id: str, **fields: str) -> None:
    if not fields:
        return
    allowed = {
        "filename", "product_name", "uploaded_at", "processed_at",
        "status", "parser_version", "error", "source_path"
    }
    fields = {k: v for k, v in fields.items() if k in allowed}
    if not fields:
        return
    clause = ", ".join(f"{key} = ?" for key in fields)
    values = list(fields.values()) + [doc_id]
    with db_connect() as conn:
        conn.execute(f"UPDATE documents SET {clause} WHERE id = ?", values)
        conn.commit()


def delete_document(doc_id: str) -> Optional[dict]:
    """Delete the DB record, stored PDF and extracted records for one EPD."""
    doc = get_document(doc_id)
    if not doc:
        return None

    with db_connect() as conn:
        conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        conn.commit()

    pdf_path = Path(doc.get("source_path", ""))
    pdf_path.unlink(missing_ok=True)

    records_path = STORAGE_DIR / f"records_{doc_id}.json"
    records_path.unlink(missing_ok=True)

    return doc


def create_document(data: dict) -> None:
    with db_connect() as conn:
        conn.execute(
            """
            INSERT INTO documents
            (id, sha256, filename, product_name, uploaded_at,
             processed_at, status, parser_version, error, source_path)
            VALUES (:id, :sha256, :filename, :product_name, :uploaded_at,
                    :processed_at, :status, :parser_version, :error, :source_path)
            """,
            data,
        )
        conn.commit()


# -----------------------------------------------------------------------------
# Records / parser integration
# -----------------------------------------------------------------------------

def save_records(document_id: str, records: list[dict]) -> None:
    path = STORAGE_DIR / f"records_{document_id}.json"
    pd.DataFrame(records).to_json(path, orient="records", force_ascii=False, indent=2)


def load_records(document_id: str) -> list[dict]:
    path = STORAGE_DIR / f"records_{document_id}.json"
    if not path.exists():
        return []
    try:
        return pd.read_json(path, orient="records").fillna("").to_dict(orient="records")
    except Exception:
        return []


def is_pdf(filename: str) -> bool:
    return bool(filename) and filename.lower().endswith(".pdf")


def clean_product_name(name: str) -> str:
    return re.sub(r"\s+", " ", name or "").strip()


def extract_product_name(pdf_path: Path) -> str:
    try:
        pages = reader.extract_native_pages(pdf_path)
        text = "\n".join(p.get("text", "") for p in pages[:4])
        match = re.search(r"Product name:\s*(.+)", text, re.IGNORECASE)
        if match:
            return clean_product_name(match.group(1))
    except Exception as exc:
        print(f"[product name warning] {pdf_path.name}: {type(exc).__name__}: {exc}")
    return clean_product_name(pdf_path.stem)


def sha256_stream_and_save(upload: UploadFile, target: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with target.open("wb") as fh:
        while True:
            chunk = upload.file.read(UPLOAD_CHUNK_SIZE)
            if not chunk:
                break
            size += len(chunk)
            if size > MAX_UPLOAD_MB * 1024 * 1024:
                raise ValueError(f"File is larger than {MAX_UPLOAD_MB} MB.")
            digest.update(chunk)
            fh.write(chunk)
    return digest.hexdigest(), size


def document_summary(records: list[dict]) -> dict:
    # Inventory cards/tables show a whole-life total, not just A1-A3.
    totals = lifecycle_totals(records)
    return {
        "GWP_tot": {
            "value": totals.get("GWP_tot"),
            "unit": "kg CO₂e",
            "value_kWh": None,
        } if totals.get("GWP_tot") is not None else None,
        "EPR": {
            "value": totals.get("EPR"),
            "unit": "MJ",
            "value_kWh": (
                totals.get("EPR") / 3.6
                if totals.get("EPR") is not None else None
            ),
        } if totals.get("EPR") is not None else None,
        "EPNR": {
            "value": totals.get("EPNR"),
            "unit": "MJ",
            "value_kWh": (
                totals.get("EPNR") / 3.6
                if totals.get("EPNR") is not None else None
            ),
        } if totals.get("EPNR") is not None else None,
    }


def inventory_rows() -> list[dict]:
    rows = []
    for doc in list_documents():
        rows.append({**doc, **document_summary(load_records(doc["id"]))})
    return rows


def inventory_counts() -> dict:
    docs = list_documents()
    statuses = [d.get("status", "").lower() for d in docs]
    return {
        "total": len(docs),
        "processed": statuses.count("processed"),
        "processing": sum(s in {"queued", "processing"} for s in statuses),
        "errors": statuses.count("error"),
    }


def acquire_process_lock(doc_id: str) -> Optional[threading.Lock]:
    with PROCESS_LOCKS_GUARD:
        lock = PROCESS_LOCKS.setdefault(doc_id, threading.Lock())
    if not lock.acquire(blocking=False):
        return None
    return lock


def process_document(doc_id: str, force: bool = False) -> None:
    lock = acquire_process_lock(doc_id)
    if lock is None:
        return

    try:
        doc = get_document(doc_id)
        if not doc:
            return

        if doc["status"] == "processed" and not force and load_records(doc_id):
            return

        pdf_path = Path(doc["source_path"])
        if not pdf_path.exists():
            update_document(doc_id, status="error", error="Stored PDF is missing.")
            return

        update_document(doc_id, status="processing", error="")
        try:
            records = reader.process_pdf(pdf_path)
            if not records:
                raise RuntimeError("No indicator values extracted.")
            frame = reader.add_converted_energy(pd.DataFrame(records))
            save_records(doc_id, frame.to_dict(orient="records"))
            update_document(
                doc_id,
                status="processed",
                processed_at=utc_now(),
                parser_version=PARSER_VERSION,
                error="",
            )
            print(f"[processed] {doc_id}")
        except Exception as exc:
            update_document(
                doc_id,
                status="error",
                error=f"{type(exc).__name__}: {exc}",
            )
            print(f"[processing error] {doc_id}: {type(exc).__name__}: {exc}")
    finally:
        lock.release()


def background_postprocess(doc_id: str) -> None:
    try:
        doc = get_document(doc_id)
        if not doc:
            return
        pdf_path = Path(doc["source_path"])
        if pdf_path.exists():
            update_document(doc_id, product_name=extract_product_name(pdf_path))
        process_document(doc_id, force=False)
    except Exception as exc:
        print(f"[background error] {doc_id}: {type(exc).__name__}: {exc}")



def _to_float(value):
    try:
        if value in (None, ""):
            return None
        return float(str(value).replace(",", "."))
    except (TypeError, ValueError):
        return None


def save_manual_record(doc_id: str, indicator: str, phase: str, value: float, unit: str) -> dict:
    """Add or replace one manually entered lifecycle record."""
    indicator = indicator.strip()
    phase = phase.strip().upper()
    unit = unit.strip()

    if indicator not in {"GWP_tot", "EPR", "EPNR"}:
        raise ValueError("Unsupported indicator.")
    if not phase:
        raise ValueError("Lifecycle module is required.")

    if indicator == "GWP_tot":
        if unit.lower() not in {"kg co2e", "kg co₂e", "kgco2e"}:
            raise ValueError("GWP-total must use kg CO₂e.")
        stored_value = float(value)
        stored_unit = "kg CO₂e"
        value_kwh = None
    else:
        if unit.lower() not in {"mj", "kwh"}:
            raise ValueError("EPR/EPNR must use MJ or kWh.")
        if unit.lower() == "kwh":
            value_kwh = float(value)
            stored_value = value_kwh * 3.6
        else:
            stored_value = float(value)
            value_kwh = stored_value / 3.6
        stored_unit = "MJ"

    records = load_records(doc_id)
    records = [
        r for r in records
        if not (
            str(r.get("indicator", "")) == indicator
            and str(r.get("phase", "")).strip().upper() == phase
        )
    ]
    record = {
        "indicator": indicator,
        "phase": phase,
        "value": stored_value,
        "unit": stored_unit,
        "value_kWh": value_kwh,
        "method": "manual",
        "confidence": 1.0,
        "source": "manual",
    }
    records.append(record)
    save_records(doc_id, records)
    update_document(doc_id, status="processed", processed_at=utc_now(), error="")
    return record


def lifecycle_totals(records: list[dict]) -> dict:
    """Calculate a whole-life total for GWP, EPR and EPNR.

    Rules:
    - Use the consolidated A1-A3 value when it exists; never add A1/A2/A3
      on top of A1-A3.
    - For every other lifecycle module, group scenario variants such as
      C/L and C/I (or D/L and D/I) under their base module and keep the
      value with the largest absolute magnitude.
    - Ignore explicit TOTAL rows so they cannot be double-counted.
    - Sum the selected module values with their original signs.
    """
    selected_totals = {}

    for indicator in ("GWP_tot", "EPR", "EPNR"):
        candidates = {}

        for r in records:
            if r.get("indicator") != indicator:
                continue

            phase = str(r.get("phase") or "").strip().upper()
            if not phase or phase == "TOTAL":
                continue

            value = _to_float(r.get("value"))
            if value is None:
                continue

            base = phase.split("/", 1)[0]

            # If A1-A3 exists, use it instead of A1, A2 and A3 separately.
            if base in {"A1", "A2", "A3"}:
                continue

            candidates.setdefault(base, []).append(value)

        # Prefer the consolidated A1-A3 value if present.
        a1a3 = [
            _to_float(r.get("value"))
            for r in records
            if r.get("indicator") == indicator
            and str(r.get("phase") or "").strip().upper() == "A1-A3"
            and _to_float(r.get("value")) is not None
        ]

        selected = []
        if a1a3:
            selected.append(a1a3[0])
        else:
            # No consolidated A1-A3: fall back to A1+A2+A3.
            for base in ("A1", "A2", "A3"):
                values = [
                    _to_float(r.get("value"))
                    for r in records
                    if r.get("indicator") == indicator
                    and str(r.get("phase") or "").strip().upper() == base
                    and _to_float(r.get("value")) is not None
                ]
                if values:
                    selected.append(values[0])

        # For every other base module, choose the scenario with the largest
        # absolute value. This handles C/L vs C/I, D/L vs D/I, etc.
        for base in (
            "A4", "A5",
            "B1", "B2", "B3", "B4", "B5", "B6", "B7",
            "C1", "C2", "C3", "C4", "D",
        ):
            values = candidates.get(base, [])
            if values:
                selected.append(max(values, key=lambda x: abs(x)))

        selected_totals[indicator] = sum(selected) if selected else None

    return selected_totals



def portfolio_data() -> list[dict]:
    data = []
    for doc in list_documents():
        records = load_records(doc["id"])
        if not records:
            continue
        modules = {}
        for r in records:
            indicator = r.get("indicator")
            phase = r.get("phase")
            if indicator not in {"GWP_tot", "EPR", "EPNR"} or not phase:
                continue
            v = _to_float(r.get("value"))
            if v is not None:
                modules.setdefault(indicator, {})[phase] = v
        data.append({
            "id": doc["id"],
            "filename": doc["filename"],
            "product_name": doc.get("product_name", ""),
            "status": doc["status"],
            "modules": modules,
        })
    return data


def detail_totals(records: list[dict]) -> dict:
    totals = lifecycle_totals(records)
    return {
        "GWP_tot": totals.get("GWP_tot"),
        "EPR": totals.get("EPR"),
        "EPNR": totals.get("EPNR"),
    }


# -----------------------------------------------------------------------------
# HTTP helpers / routes
# -----------------------------------------------------------------------------

def no_store(response):
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response


def require_auth(request: Request) -> Optional[RedirectResponse]:
    if APP_PASSWORD and not request.session.get("authenticated"):
        return RedirectResponse("/login", status_code=303)
    return None


@app.get("/health")
def health():
    return no_store(JSONResponse({
        "status": "ok",
        "app": "EPD Inventory",
        "parser_version": PARSER_VERSION,
    }))


@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request):
    if not APP_PASSWORD:
        return RedirectResponse("/")
    response = templates.TemplateResponse(
        request=request, name="login.html", context={"request": request}
    )
    return no_store(response)


@app.post("/login")
def login(request: Request, password: str = Form(...)):
    if not APP_PASSWORD:
        return RedirectResponse("/")
    if password != APP_PASSWORD:
        response = templates.TemplateResponse(
            request=request,
            name="login.html",
            context={"request": request, "error": "Incorrect password."},
            status_code=401,
        )
        return no_store(response)
    request.session["authenticated"] = True
    return RedirectResponse("/", status_code=303)


@app.post("/logout")
def logout(request: Request):
    request.session.clear()
    return RedirectResponse("/login", status_code=303)


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    auth = require_auth(request)
    if auth:
        return auth
    response = templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "request": request,
            "rows": inventory_rows(),
            "counts": inventory_counts(),
            "max_upload_mb": MAX_UPLOAD_MB,
            "password_enabled": bool(APP_PASSWORD),
            "parser_version": PARSER_VERSION,
            "portfolio": portfolio_data(),
        },
    )
    return no_store(response)


@app.get("/api/status")
def api_status(request: Request):
    auth = require_auth(request)
    if auth:
        return JSONResponse({"detail": "Authentication required"}, status_code=401)
    return no_store(JSONResponse({"counts": inventory_counts(), "rows": inventory_rows(), "portfolio": portfolio_data()}))


@app.get("/api/document/{doc_id}")
def api_document(request: Request, doc_id: str):
    auth = require_auth(request)
    if auth:
        return JSONResponse({"detail": "Authentication required"}, status_code=401)
    doc = get_document(doc_id)
    if not doc:
        raise HTTPException(404, "Document not found")
    records = load_records(doc_id)
    return no_store(JSONResponse({
        **doc,
        "record_count": len(records),
        "summary": document_summary(records),
    }))


@app.post("/api/document/{doc_id}/manual-record")
async def add_manual_record(request: Request, doc_id: str):
    auth = require_auth(request)
    if auth:
        return JSONResponse({"detail": "Authentication required"}, status_code=401)
    if not get_document(doc_id):
        raise HTTPException(404, "Document not found")

    try:
        payload = await request.json()
        indicator = str(payload.get("indicator", "")).strip()
        phase = str(payload.get("phase", "")).strip()
        unit = str(payload.get("unit", "")).strip()
        value = float(str(payload.get("value", "")).replace(",", "."))
        if not (value == value) or value in (float("inf"), float("-inf")):
            raise ValueError("Value must be finite.")
        record = save_manual_record(doc_id, indicator, phase, value, unit)
        return no_store(JSONResponse({"status":"saved","record":record,"message":"Manual value saved."}))
    except (ValueError, TypeError) as exc:
        return no_store(JSONResponse({"status":"error","message":str(exc)}, status_code=400))


@app.post("/upload")
async def upload(
    request: Request,
    files: list[UploadFile] = File(default=[]),
    file: Optional[UploadFile] = File(default=None),
):
    auth = require_auth(request)
    if auth:
        return JSONResponse({"detail": "Authentication required"}, status_code=401)

    # Support both the new multi-file field and older single-file clients.
    upload_items = list(files or [])
    if file is not None:
        upload_items.append(file)

    # Remove duplicate object references while preserving order.
    unique_items = []
    seen_objects = set()
    for item in upload_items:
        if id(item) not in seen_objects:
            unique_items.append(item)
            seen_objects.add(id(item))

    if not unique_items:
        return no_store(JSONResponse({
            "status": "error",
            "message": "No PDF files were selected.",
        }, status_code=422))

    queued = []
    duplicates = []
    errors = []

    for upload_file in unique_items:
        filename = Path((upload_file.filename or "").strip()).name

        if not is_pdf(filename):
            errors.append({
                "filename": filename or "Unnamed file",
                "message": "Not a PDF file.",
            })
            await upload_file.close()
            continue

        temp = STORAGE_DIR / (
            f"upload_{os.getpid()}_"
            f"{datetime.now().strftime('%Y%m%d%H%M%S%f')}_"
            f"{threading.get_ident()}.pdf"
        )

        try:
            try:
                file_hash, size = sha256_stream_and_save(upload_file, temp)
            except ValueError as exc:
                temp.unlink(missing_ok=True)
                errors.append({"filename": filename, "message": str(exc)})
                continue

            existing = get_document_by_hash(file_hash)
            if existing:
                temp.unlink(missing_ok=True)
                duplicates.append({
                    "filename": filename,
                    "doc_id": existing["id"],
                })
                continue

            doc_id = file_hash[:16]
            stored = PDF_DIR / f"{file_hash}.pdf"

            # Extremely unlikely collision safeguard.
            if stored.exists():
                temp.unlink(missing_ok=True)
                duplicates.append({
                    "filename": filename,
                    "doc_id": doc_id,
                })
                continue

            shutil.move(str(temp), stored)

            create_document({
                "id": doc_id,
                "sha256": file_hash,
                "filename": filename,
                "product_name": Path(filename).stem,
                "uploaded_at": utc_now(),
                "processed_at": "",
                "status": "queued",
                "parser_version": PARSER_VERSION,
                "error": "",
                "source_path": str(stored),
            })

            executor.submit(background_postprocess, doc_id)

            queued.append({
                "filename": filename,
                "doc_id": doc_id,
                "size_bytes": size,
            })

        except Exception as exc:
            temp.unlink(missing_ok=True)
            errors.append({
                "filename": filename,
                "message": f"{type(exc).__name__}: {exc}",
            })
        finally:
            await upload_file.close()

    if queued and not errors:
        status = "queued"
    elif queued:
        status = "partial"
    elif duplicates and not errors:
        status = "already_processed"
    else:
        status = "error"

    return no_store(JSONResponse({
        "status": status,
        "queued": queued,
        "duplicates": duplicates,
        "errors": errors,
        "count": len(queued),
        "message": (
            f"{len(queued)} PDF(s) queued for analysis."
            if queued else
            "No new PDFs were queued."
        ),
    }))


@app.post("/delete/{doc_id}")
def delete_one(request: Request, doc_id: str):
    auth = require_auth(request)
    if auth:
        return JSONResponse({"detail": "Authentication required"}, status_code=401)

    deleted = delete_document(doc_id)
    if not deleted:
        raise HTTPException(404, "Document not found")

    return no_store(JSONResponse({
        "status": "deleted",
        "doc_id": doc_id,
        "filename": deleted.get("filename", ""),
        "message": "EPD removed from the inventory.",
    }))


@app.post("/delete")
async def delete_many(request: Request):
    auth = require_auth(request)
    if auth:
        return JSONResponse({"detail": "Authentication required"}, status_code=401)

    try:
        payload = await request.json()
    except Exception:
        payload = {}

    ids = payload.get("ids", []) if isinstance(payload, dict) else []
    ids = [str(x) for x in ids if str(x).strip()]

    if not ids:
        return no_store(JSONResponse({
            "status": "error",
            "message": "No EPDs were selected.",
        }, status_code=400))

    deleted = []
    missing = []

    for doc_id in dict.fromkeys(ids):
        doc = delete_document(doc_id)
        if doc:
            deleted.append({
                "id": doc_id,
                "filename": doc.get("filename", ""),
            })
        else:
            missing.append(doc_id)

    return no_store(JSONResponse({
        "status": "deleted",
        "deleted": deleted,
        "missing": missing,
        "count": len(deleted),
        "message": f"{len(deleted)} EPD(s) removed.",
    }))


@app.post("/reprocess/{doc_id}")
def reprocess(request: Request, doc_id: str):
    auth = require_auth(request)
    if auth:
        return JSONResponse({"detail": "Authentication required"}, status_code=401)
    if not get_document(doc_id):
        raise HTTPException(404, "Document not found")
    executor.submit(process_document, doc_id, True)
    return no_store(JSONResponse({"status": "queued", "doc_id": doc_id, "message": "Reprocessing started."}))


@app.get("/document/{doc_id}", response_class=HTMLResponse)
def document_detail(request: Request, doc_id: str):
    auth = require_auth(request)
    if auth:
        return auth
    doc = get_document(doc_id)
    if not doc:
        raise HTTPException(404, "Document not found")
    records = load_records(doc_id)
    records = sorted(
        records,
        key=lambda r: (
            r.get("indicator", ""),
            reader.PHASE_ORDER.index(r.get("phase", ""))
            if r.get("phase", "") in reader.PHASE_ORDER else 999,
        ),
    )
    response = templates.TemplateResponse(
        request=request,
        name="detail.html",
        context={
            "request": request,
            "doc": doc,
            "records": records,
            "password_enabled": bool(APP_PASSWORD),
            "totals": detail_totals(records),
        },
    )
    return no_store(response)


@app.get("/download/{doc_id}")
def download(request: Request, doc_id: str):
    auth = require_auth(request)
    if auth:
        return auth
    doc = get_document(doc_id)
    if not doc:
        raise HTTPException(404, "Document not found")
    path = Path(doc["source_path"])
    if not path.exists():
        raise HTTPException(404, "Stored PDF not found")
    return Response(
        path.read_bytes(),
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'inline; filename="{doc["filename"]}"',
            "Cache-Control": "no-store",
        },
    )


@app.get("/export.csv")
def export_csv(request: Request):
    auth = require_auth(request)
    if auth:
        return auth
    rows = []
    for item in inventory_rows():
        rows.append({
            "product_name": item.get("product_name", ""),
            "filename": item.get("filename", ""),
            "status": item.get("status", ""),
            "GWP_total_A-D": (item.get("GWP_tot") or {}).get("value"),
            "EPR_total_A-D_MJ": (item.get("EPR") or {}).get("value"),
            "EPR_total_A-D_kWh": (item.get("EPR") or {}).get("value_kWh"),
            "EPNR_total_A-D_MJ": (item.get("EPNR") or {}).get("value"),
            "EPNR_total_A-D_kWh": (item.get("EPNR") or {}).get("value_kWh"),
        })
    csv = pd.DataFrame(rows).to_csv(index=False, encoding="utf-8-sig")
    return Response(
        csv,
        media_type="text/csv",
        headers={
            "Content-Disposition": 'attachment; filename="EPD_inventory.csv"',
            "Cache-Control": "no-store",
        },
    )
