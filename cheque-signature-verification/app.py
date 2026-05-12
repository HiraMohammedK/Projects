"""
app.py - FastAPI server for Cheque Signature Verification System
"""

import os, uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from inference import verify_cheque, load_siamese, load_yolo

# ─────────────────────────── PATHS ───────────────────────────────────────────
BASE_DIR      = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / "uploads"
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)   # create at import time too

ALLOWED_EXT = {"png", "jpg", "jpeg", "bmp", "tif", "tiff"}
STATIC_DIR  = BASE_DIR / "static"


# ─────────────────────────── LIFESPAN ────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Pre-load models on startup; runs once before any request is served."""
    # Re-create uploads dir in case it was removed between restarts
    UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
    print("⏳  Pre-loading YOLO model...")
    load_yolo()
    print("⏳  Pre-loading Siamese model...")
    load_siamese()
    print("✅  Models ready.")
    yield
    # shutdown: nothing to clean up


# ─────────────────────────── APP SETUP ───────────────────────────────────────
app = FastAPI(
    title="SignVerify — Cheque Signature Verification API",
    description="Detects & verifies signatures on cheques using YOLOv8 + SiameseSignatureNet.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────── HELPERS ─────────────────────────────────────────
def _ext(filename: str) -> str:
    return filename.rsplit(".", 1)[-1].lower() if "." in filename else ""


def _check_ext(filename: str, label: str):
    if _ext(filename) not in ALLOWED_EXT:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported {label} file type: .{_ext(filename)}"
        )


async def _save_upload(file: UploadFile, dest: Path):
    contents = await file.read()
    dest.parent.mkdir(parents=True, exist_ok=True)  # defensive mkdir
    dest.write_bytes(contents)


# ─────────────────────────── ROUTES ──────────────────────────────────────────
@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/health", tags=["System"])
async def health():
    """Quick liveness check."""
    return {"status": "ok"}


@app.post("/verify", tags=["Verification"])
async def verify(
    cheque:    UploadFile = File(..., description="Cheque image containing the signature"),
    reference: UploadFile = File(..., description="Reference (known genuine) signature image"),
):
    """
    Upload a cheque image and a reference signature image.
    Returns YOLO detection result, distance score, similarity score, verdict,
    and base64-encoded intermediate pipeline images.
    """
    _check_ext(cheque.filename,    "cheque")
    _check_ext(reference.filename, "reference")

    uid            = uuid.uuid4().hex
    cheque_path    = UPLOAD_FOLDER / f"{uid}_cheque.{_ext(cheque.filename)}"
    reference_path = UPLOAD_FOLDER / f"{uid}_ref.{_ext(reference.filename)}"

    await _save_upload(cheque,    cheque_path)
    await _save_upload(reference, reference_path)

    try:
        result = verify_cheque(str(cheque_path), str(reference_path))
    finally:
        try: cheque_path.unlink(missing_ok=True)
        except: pass
        try: reference_path.unlink(missing_ok=True)
        except: pass

    return JSONResponse(content=result)


# ─────────────────────────── STATIC FILES ────────────────────────────────────
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ─────────────────────────── ENTRY POINT ─────────────────────────────────────
if __name__ == "__main__":
    print("FastAPI app starting on http://0.0.0.0:5000")
    print(f"  → Swagger UI:  http://localhost:5000/docs")
    print(f"  → ReDoc:       http://localhost:5000/redoc")
    uvicorn.run("app:app", host="0.0.0.0", port=5000, reload=False)
