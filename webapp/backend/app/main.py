"""FastAPI application for VoC-Insight v4.1 Research Demo Web App."""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from starlette.concurrency import run_in_threadpool

from . import engine
from src.labels import ABSA_STATE_VI, ASPECT_GROUPS
from src.text_cleaner import clean_text

ALLOWED_UPLOAD_EXTS = {".xlsx", ".xls", ".csv", ".tsv", ".txt"}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
UPLOAD_CHUNK_BYTES = 1024 * 1024
_FILE_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_FEEDBACK_LOCK = threading.Lock()

CURATED_FIGURES: list[tuple[str, str]] = [
    ("fig_ml_models_comparison.png", "Đấu Loại 5 Họ Mô Hình Máy Học Trên Đặc Trưng Frozen PhoBERT & Hybrid"),
    ("fig_per_aspect_f1_comparison.png", "So Sánh 4-Class Macro-F1 Theo Khía Cạnh (Frozen PhoBERT + ML vs Baseline TF-IDF)"),
    ("fig_absa_v4_confusion.png", "Ma Trận Nhầm Lẫn True ABSA 5×4 (Frozen PhoBERT + ML Ensemble)"),
    ("shap_top_negative_words.png", "Top 15 Từ Khóa Đẩy Mạnh Về Cực Tính Tiêu Cực (Linear SHAP)"),
    ("fig_pipeline_architecture.png", "Kiến Trúc Tổng Thể Hệ Thống VoC-Insight v4.2"),
]


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)
    star_rating: int | None = Field(default=None, ge=1, le=5)
    force_fallback: bool = False
    mode: Literal["fast", "accurate"] = "fast"

    @field_validator("text")
    @classmethod
    def _strip_non_empty(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("Nội dung đánh giá không được để trống.")
        return stripped


class FeedbackRequest(BaseModel):
    text_cleaned: str = Field(..., min_length=1, max_length=5000)
    star_rating: int | None = Field(default=None, ge=1, le=5)
    aspect_code: str
    predicted_label: str
    is_correct: bool

    @field_validator("text_cleaned")
    @classmethod
    def _strip_non_empty(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("Nội dung đánh giá không được để trống.")
        return stripped

    @field_validator("aspect_code")
    @classmethod
    def _validate_aspect_code(cls, v: str) -> str:
        if v not in ASPECT_GROUPS:
            raise ValueError(f"Mã khía cạnh không hợp lệ: {v}")
        return v

    @field_validator("predicted_label")
    @classmethod
    def _validate_predicted_label(cls, v: str) -> str:
        if v not in ABSA_STATE_VI:
            raise ValueError(f"Nhãn dự đoán không hợp lệ: {v}")
        return v


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await run_in_threadpool(engine.get_engine)
    yield


app = FastAPI(
    title="VoC-Insight v4.4 API",
    version="4.4.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/api/health")
def health() -> dict[str, Any]:
    eng = engine.get_engine()
    return {
        "status": "ok",
        "active_model": eng.active_model,
        "phobert_available": eng.phobert_bundle is not None,
        "baseline_family": eng.baseline_family,
        "review_conf_threshold": round(eng.review_conf_threshold, 4),
        "temps": eng.temps,
        "modes": eng.get_modes_status(),
    }


@app.post("/api/predict")
def predict(req: PredictRequest) -> dict[str, Any]:
    eng = engine.get_engine()
    try:
        return eng.predict_one(
            text=req.text,
            star_rating=req.star_rating,
            force_fallback=req.force_fallback,
            mode=req.mode,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/feedback")
def save_feedback(req: FeedbackRequest) -> dict[str, Any]:
    # Re-run PII sanitization at trust boundary even if client claims text is already cleaned.
    sanitized_text = clean_text(req.text_cleaned, lowercase=False)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "text_cleaned": sanitized_text,
        "star_rating": req.star_rating,
        "aspect_code": req.aspect_code,
        "predicted_label": req.predicted_label,
        "is_correct": req.is_correct,
    }
    line = json.dumps(record, ensure_ascii=False) + "\n"
    fb_path = engine.FEEDBACK_FILE
    with _FEEDBACK_LOCK:
        fb_path.parent.mkdir(parents=True, exist_ok=True)
        with open(fb_path, "a", encoding="utf-8") as f:
            f.write(line)
        with open(fb_path, "r", encoding="utf-8") as f:
            total = sum(1 for ln in f if ln.strip())
    return {"status": "saved", "total_feedback": total}


@app.get("/api/excel/samples")
def list_excel_samples() -> dict[str, list[dict[str, Any]]]:
    if not engine.SAMPLES_DIR.is_dir():
        return {"samples": []}
    samples = [
        {"filename": p.name, "size_bytes": p.stat().st_size}
        for p in sorted(engine.SAMPLES_DIR.iterdir(), key=lambda x: x.name)
        if p.is_file()
    ]
    return {"samples": samples}


@app.post("/api/excel/analyze")
async def analyze_excel(
    file: UploadFile | None = File(default=None),
    sample_name: str | None = Form(default=None),
    force_fallback: bool = Form(default=False),
    mode: str = Form(default="fast"),
) -> dict[str, Any]:
    if mode not in engine.VALID_MODES:
        if file is not None:
            await file.close()
        raise HTTPException(
            status_code=400,
            detail=f"Chế độ suy diễn không hợp lệ: '{mode}' (chỉ nhận 'fast' hoặc 'accurate').",
        )
    sample_clean = sample_name.strip() if sample_name else None
    has_file = file is not None and bool(file.filename)

    if has_file == bool(sample_clean):
        if file is not None:
            await file.close()
        raise HTTPException(
            status_code=400,
            detail="Vui lòng chỉ chọn đúng một nguồn dữ liệu: tải file lên hoặc chọn file mẫu.",
        )

    eng = engine.get_engine()

    if sample_clean:
        if (
            "/" in sample_clean
            or "\\" in sample_clean
            or ".." in sample_clean
            or "\x00" in sample_clean
            or Path(sample_clean).name != sample_clean
        ):
            raise HTTPException(status_code=400, detail="Tên file mẫu không hợp lệ.")
        samples_root = engine.SAMPLES_DIR.resolve()
        candidate = (samples_root / sample_clean).resolve()
        if candidate.parent != samples_root:
            raise HTTPException(status_code=400, detail="Đường dẫn file mẫu không hợp lệ.")
        if not candidate.is_file():
            raise HTTPException(status_code=404, detail=f"Không tìm thấy file mẫu: {sample_clean}")
        try:
            return await run_in_threadpool(
                eng.analyze_excel_file, candidate, sample_clean, force_fallback, 60.0, mode
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    assert file is not None
    orig_name = Path(file.filename or "").name
    ext = Path(orig_name).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXTS:
        await file.close()
        raise HTTPException(
            status_code=400,
            detail=f"Định dạng file '{ext}' không được hỗ trợ (chỉ nhận {', '.join(sorted(ALLOWED_UPLOAD_EXTS))}).",
        )

    tmp_path: str | None = None
    try:
        total_bytes = 0
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp_path = tmp.name
            while True:
                chunk = await file.read(UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="Kích thước file vượt quá giới hạn tối đa 20 MB.",
                    )
                tmp.write(chunk)
        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="File tải lên bị rỗng.")
        try:
            return await run_in_threadpool(
                eng.analyze_excel_file, tmp_path, orig_name, force_fallback, 60.0, mode
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        await file.close()
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


@app.get("/api/excel/download/{file_id}")
def download_excel(file_id: str) -> FileResponse:
    if not _FILE_ID_RE.fullmatch(file_id):
        raise HTTPException(status_code=400, detail="Mã định danh file không hợp lệ.")
    exports_root = engine.EXPORTS_DIR.resolve()
    target = (exports_root / f"{file_id}.xlsx").resolve()
    if target.parent != exports_root or not target.is_file():
        raise HTTPException(status_code=404, detail="Không tìm thấy file kết quả hoặc file đã hết hạn.")
    return FileResponse(
        path=str(target),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        filename=f"voc_insight_{file_id[:8]}.xlsx",
    )


@app.get("/api/insights")
def get_insights() -> dict[str, Any]:
    eng = engine.get_engine()
    clusters: list[dict[str, Any]] = []
    if engine.INSIGHTS_CSV.is_file():
        df_ins = pd.read_csv(engine.INSIGHTS_CSV, encoding="utf-8-sig")
        for _, row in df_ins.iterrows():
            clusters.append(
                {
                    "cluster_id": int(row["cluster_id"]),
                    "aspect_id": int(row["aspect_id"]),
                    "aspect_cluster": str(row["aspect_cluster"]),
                    "negative_count": int(row["negative_count"]),
                    "pct_of_test_reviews": round(float(row["pct_of_test_reviews"]), 2),
                    "extracted_keywords": "" if pd.isna(row["extracted_keywords"]) else str(row["extracted_keywords"]),
                    "sample_reviews": "" if pd.isna(row["sample_reviews"]) else str(row["sample_reviews"]),
                    "recommended_action": "" if pd.isna(row["recommended_action"]) else str(row["recommended_action"]),
                }
            )

    figures = [
        {"filename": fname, "title": title, "url": f"/api/figures/{fname}"}
        for fname, title in CURATED_FIGURES
        if (engine.FIGURES_DIR / fname).is_file()
    ]
    return {
        "metadata": eng.metadata,
        "clusters": clusters,
        "figures": figures,
    }


# Mount /api/figures BEFORE / so StaticFiles at root never shadows /api/figures/*.
if engine.FIGURES_DIR.is_dir():
    app.mount("/api/figures", StaticFiles(directory=str(engine.FIGURES_DIR)), name="figures")

FRONTEND_DIST = engine.REPO_ROOT / "webapp" / "frontend" / "dist"
if (FRONTEND_DIST / "index.html").is_file():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
else:

    @app.get("/")
    def root_fallback() -> dict[str, str]:
        return {"message": "Frontend chưa build. Chạy npm run build trong webapp/frontend."}
