"""Inference engine for VoC-Insight v4.4 (True ABSA 5x4, Linear SHAP, Dirty Excel pipeline)."""

from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.excel_ingestion import (  # noqa: E402
    _classify_pii_column,
    build_clean_table,
    detect_header_row,
    detect_star_column,
    detect_text_columns,
    mask_tabular_pii,
    pick_best_sheet,
    read_any_file,
    sanitize_excel_dataframe,
)
from src.labels import (  # noqa: E402
    ABSA_STATE_VI,
    ASPECT_COL_VI,
    ASPECT_GROUPS,
    build_absa_postprocess,
)
from src.modeling import (  # noqa: E402
    MAX_LEN_ABSA,
    load_phobert_ml_bundle,
    predict_phobert_ml_probs,
)
from src.text_cleaner import check_no_content, clean_text, segment_words  # noqa: E402

MODELS_DIR = REPO_ROOT / "models"
DATA_DIR = REPO_ROOT / "data"
SAMPLES_DIR = DATA_DIR / "samples_messy"
INSIGHTS_CSV = DATA_DIR / "processed" / "actionable_insights.csv"
FIGURES_DIR = REPO_ROOT / "reports" / "figures"
WEBAPP_DATA_DIR = REPO_ROOT / "webapp" / "data"
EXPORTS_DIR = WEBAPP_DATA_DIR / "exports"
FEEDBACK_FILE = WEBAPP_DATA_DIR / "feedback_log.jsonl"

ASPECT_NAMES_VI = [
    "Hiệu năng & Cấu hình",
    "Màn hình & Camera",
    "Thời lượng Pin & Sạc",
    "Giá cả & Hậu mãi",
    "Thiết kế & Tổng quan",
]

MAX_EXPORT_FILES = 40
PREVIEW_LIMIT = 200
NEG_IDX_V3 = 0
POS_IDX_V3 = 2
ACCURATE_BUNDLE_PATH = MODELS_DIR / "phobert_ml_absa_v44_accurate.pkl"
ACCURATE_MAX_EXCEL_ROWS = 300
VALID_MODES = frozenset({"fast", "accurate"})

_ENGINE: VoCEngine | None = None
_ENGINE_LOCK = threading.Lock()


def _safe_star_int(val: Any) -> int | None:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    num = pd.to_numeric(val, errors="coerce")
    if pd.isna(num) or not math.isfinite(float(num)):
        return None
    iv = int(round(float(num)))
    return iv if 1 <= iv <= 5 else None


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return None if not math.isfinite(f) else round(f, 4)


def _prune_exports_dir(directory: Path, keep: int = MAX_EXPORT_FILES) -> None:
    files = sorted(
        directory.glob("*.xlsx"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for old in files[keep:]:
        try:
            old.unlink()
        except OSError:
            pass


class VoCEngine:
    """Thread-safe inference engine combining PhoBERT ABSA v4, LinearSVC fallback, and LR SHAP."""

    def __init__(self) -> None:
        self._infer_lock = threading.Lock()
        self._accurate_lock = threading.Lock()
        self._accurate_bundle: dict[str, Any] | None = None
        EXPORTS_DIR.mkdir(parents=True, exist_ok=True)

        self.tfidf = joblib.load(MODELS_DIR / "tfidf_vectorizer.pkl")
        self.base_absa_bundle: dict[str, Any] = joblib.load(MODELS_DIR / "baseline_absa_5x4.pkl")
        self.lr_sentiment = joblib.load(MODELS_DIR / "lr_sentiment.pkl")
        self.feature_names = self.tfidf.get_feature_names_out()

        classes = list(self.lr_sentiment.classes_)
        neg_row = classes.index(NEG_IDX_V3)
        pos_row = classes.index(POS_IDX_V3)
        self.lr_polarity_coef = (
            self.lr_sentiment.coef_[pos_row] - self.lr_sentiment.coef_[neg_row]
        ).astype(np.float64)

        meta_path = MODELS_DIR / "model_metadata.json"
        self.metadata: dict[str, Any] = (
            json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        )

        skip_phobert = os.environ.get("VOC_SKIP_PHOBERT", "0").strip() == "1"
        self.phobert_bundle: dict[str, Any] | None = (
            None
            if skip_phobert
            else load_phobert_ml_bundle(str(MODELS_DIR / "phobert_ml_absa_v4.pkl"), warmup=True)
        )

        if self.phobert_bundle is not None:
            self.review_conf_threshold = float(self.phobert_bundle["review_conf_threshold"])
            self.temps = [round(float(t), 6) for t in self.phobert_bundle["temps"]]
        else:
            fast_calib = self.metadata.get("modes", {}).get("fast", {}).get("calibration")
            calib = fast_calib if isinstance(fast_calib, dict) else self.metadata.get("calibration", {})
            self.review_conf_threshold = float(calib.get("review_conf_threshold", 0.5))
            self.temps = [round(float(t), 6) for t in calib.get("temps", [1.0] * 5)]

    def get_accurate_bundle(self) -> dict[str, Any]:
        """Lazy-load model Chính xác (v4.4 PhoBERT + BGE-M3) đúng 1 lần dưới khóa thread-safe."""
        if self._accurate_bundle is not None:
            return self._accurate_bundle
        with self._accurate_lock:
            if self._accurate_bundle is not None:
                return self._accurate_bundle
            if not ACCURATE_BUNDLE_PATH.is_file():
                raise ValueError("Chưa có model Chính xác (v4.4). Vui lòng dùng chế độ Nhanh.")
            shared_ext = self.phobert_bundle["extractor"] if self.phobert_bundle is not None else None
            loaded = load_phobert_ml_bundle(str(ACCURATE_BUNDLE_PATH), extractor=shared_ext, warmup=False)
            if loaded is None:
                raise ValueError("Chưa có model Chính xác (v4.4). Vui lòng dùng chế độ Nhanh.")
            self._accurate_bundle = loaded
            return self._accurate_bundle

    def get_modes_status(self) -> dict[str, Any]:
        modes_meta = self.metadata.get("modes", {}) if isinstance(self.metadata, dict) else {}
        fast_ms = modes_meta.get("fast", {}).get("ms_per_row")
        acc_ms = modes_meta.get("accurate", {}).get("ms_per_row")
        return {
            "fast": {
                "available": self.phobert_bundle is not None,
                "model": self.active_model,
                "ms_per_row": fast_ms,
            },
            "accurate": {
                "available": ACCURATE_BUNDLE_PATH.is_file(),
                "loaded": self._accurate_bundle is not None,
                "max_excel_rows": ACCURATE_MAX_EXCEL_ROWS,
                "ms_per_row": acc_ms,
            },
        }

    @property
    def baseline_family(self) -> str:
        return str(self.base_absa_bundle.get("family", "LinearSVC"))

    @property
    def active_model(self) -> str:
        if self.phobert_bundle is not None:
            return str(self.phobert_bundle.get("model_name", "FrozenPhoBERT_ML_Ensemble"))
        return f"Baseline_TFIDF_{self.baseline_family}"

    def _compute_shap_tokens(self, X_tf) -> list[dict[str, Any]]:
        items: list[tuple[float, int, float]] = []
        for idx, val in zip(X_tf.indices, X_tf.data):
            w = float(self.lr_polarity_coef[idx] * val)
            items.append((abs(w), int(idx), w))
        items.sort(key=lambda x: x[0], reverse=True)
        return [
            {
                "token": str(self.feature_names[idx]),
                "weight": round(w, 4),
                "direction": "negative" if w < 0 else "positive",
            }
            for _, idx, w in items[:10]
        ]

    def _extract_frozen_emb_batch(self, seg_texts: list[str], batch_size: int = 32) -> np.ndarray:
        assert self.phobert_bundle is not None
        with self._infer_lock:
            return self.phobert_bundle["extractor"].extract(
                seg_texts,
                batch_size=batch_size,
                pooling=self.phobert_bundle["pooling"],
            )

    def _predict_bundle_batch(
        self,
        bundle: dict[str, Any],
        seg_texts: list[str],
        clean_texts: list[str],
        batch_size: int = 32,
    ) -> tuple[np.ndarray, np.ndarray]:
        with self._infer_lock:
            if bundle.get("architecture") == "stacking_v44":
                return predict_phobert_ml_probs(
                    bundle,
                    seg_texts,
                    batch_size=batch_size,
                    clean_texts=clean_texts,
                )
            emb = bundle["extractor"].extract(
                seg_texts,
                batch_size=batch_size,
                pooling=bundle["pooling"],
            )
            return predict_phobert_ml_probs(bundle, seg_texts, precomputed_emb=emb)

    def predict_one(
        self,
        text: str,
        star_rating: int | None = None,
        force_fallback: bool = False,
        mode: str = "fast",
    ) -> dict[str, Any]:
        if mode not in VALID_MODES:
            raise ValueError(f"Chế độ suy diễn không hợp lệ: '{mode}' (chỉ nhận 'fast' hoặc 'accurate').")
        t0 = time.perf_counter()
        cleaned = clean_text(text, lowercase=False)
        seg = segment_words(cleaned)
        is_empty = check_no_content(cleaned)
        X_tf = self.tfidf.transform([seg])

        conf_th = self.review_conf_threshold
        if not force_fallback and mode == "accurate":
            bundle = self.get_accurate_bundle()
            model_used = str(bundle.get("model_name", "FrozenPhoBERT_BGE_M3_ML_v44_Accurate"))
            probs_all, pred_all = self._predict_bundle_batch(bundle, [seg], [cleaned], batch_size=1)
            probs = probs_all[0]
            pred_absa = pred_all[0]
            aspect_conf = probs.max(axis=-1)
            conf_th = float(bundle["review_conf_threshold"])
        elif not force_fallback and self.phobert_bundle is not None:
            model_used = str(self.phobert_bundle.get("model_name", "FrozenPhoBERT_ML_v44_Fast"))
            probs_all, pred_all = self._predict_bundle_batch(self.phobert_bundle, [seg], [cleaned], batch_size=1)
            probs = probs_all[0]
            pred_absa = pred_all[0]
            aspect_conf = probs.max(axis=-1)
            conf_th = float(self.phobert_bundle["review_conf_threshold"])
        else:
            model_used = f"Baseline_TFIDF_{self.baseline_family}"
            pred_absa = np.array(
                [int(m.predict(X_tf)[0]) for m in self.base_absa_bundle["models"]],
                dtype=int,
            )
            aspect_conf = None
            probs = None

        post = build_absa_postprocess(
            pred_absa=pred_absa,
            aspect_conf=aspect_conf,
            stars=[star_rating] if star_rating is not None else None,
            is_no_content=[is_empty],
            conf_th=conf_th,
        )

        aspects: list[dict[str, Any]] = []
        for j in range(5):
            lbl_id = int(pred_absa[j])
            raw_conf = float(aspect_conf[j]) if aspect_conf is not None else None
            aspects.append(
                {
                    "aspect_id": j,
                    "code": ASPECT_GROUPS[j],
                    "col_vi": ASPECT_COL_VI[j],
                    "name_vi": ASPECT_NAMES_VI[j],
                    "label_id": lbl_id,
                    "label_vi": ABSA_STATE_VI[lbl_id],
                    "confidence": round(raw_conf, 4) if raw_conf is not None else None,
                    "low_confidence": bool(raw_conf is not None and raw_conf < conf_th),
                    "probs": [round(float(p), 4) for p in probs[j]] if probs is not None else None,
                }
            )

        atr_raw = post["aspects_to_review"][0]
        return {
            "mode": mode,
            "model_used": model_used,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "star_rating": star_rating,
            "cleaned_text": cleaned,
            "segmented_text": seg,
            "is_no_content": bool(is_empty),
            "overall_sentiment": post["overall_sentiment"][0],
            "neg_count": int(post["neg_count"][0]),
            "silent_complaint_level": post["silent_levels"][0],
            "is_hidden_high": bool(post["is_hidden_high"][0]),
            "needs_review": bool(post["needs_review"][0]),
            "min_aspect_conf": _safe_float(post["min_aspect_conf"][0]),
            "aspects_to_review": atr_raw if atr_raw else None,
            "review_conf_threshold": round(conf_th, 4),
            "aspects": aspects,
            "shap_tokens": self._compute_shap_tokens(X_tf),
        }

    def analyze_excel_file(
        self,
        file_path: str | Path,
        orig_filename: str,
        force_fallback: bool = False,
        max_wait_sec: float = 60.0,
        mode: str = "fast",
    ) -> dict[str, Any]:
        if mode not in VALID_MODES:
            raise ValueError(f"Chế độ suy diễn không hợp lệ: '{mode}' (chỉ nhận 'fast' hoặc 'accurate').")
        t0 = time.perf_counter()
        try:
            sheets, meta = read_any_file(file_path)
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"Không thể đọc file bảng tính '{orig_filename}': {exc}") from exc

        sheet_name, raw_df = pick_best_sheet(sheets)
        header_row = detect_header_row(raw_df)
        df = build_clean_table(raw_df, header_row, meta=meta, sheet_name=sheet_name)

        all_detected_txt = detect_text_columns(df)
        text_columns = [str(c) for c in all_detected_txt if c != "review_text"]
        star_col = detect_star_column(df)

        detected_txt_set = set(all_detected_txt)
        pii_masked_columns = [
            str(col) for col in df.columns if _classify_pii_column(col, detected_txt_set) is not None
        ]

        df = mask_tabular_pii(df, text_clean_fn=lambda s: clean_text(s, lowercase=False))
        df["sentence_clean"] = df["review_text"]
        df["sentence_seg"] = df["sentence_clean"].apply(segment_words)
        df["is_no_content"] = df["sentence_clean"].apply(check_no_content)

        n_rows = len(df)
        if not force_fallback and mode == "accurate" and n_rows > ACCURATE_MAX_EXCEL_ROWS:
            raise ValueError(
                f"Chế độ Chính xác chỉ hỗ trợ tối đa {ACCURATE_MAX_EXCEL_ROWS} dòng "
                f"(file có {n_rows} dòng). Vui lòng dùng chế độ Nhanh hoặc chia nhỏ file."
            )

        if n_rows == 0:
            model_used = (
                self.active_model
                if (self.phobert_bundle is not None and not force_fallback)
                else f"Baseline_TFIDF_{self.baseline_family}"
            )
            for j, col_vi in enumerate(ASPECT_COL_VI):
                df[f"pred_absa_{j}"] = pd.Series(dtype=int)
                df[col_vi] = pd.Series(dtype=object)
            for col in (
                "Du_Doan_Cam_Xuc",
                "Do_Tu_Tin_Thap_Nhat",
                "Khia_Canh_Can_Kiem",
                "So_Khia_Canh_Tieu_Cuc",
                "Muc_Do_Khieu_Nai_Ngam",
                "Khieu_Nai_Ngam_4_5_Sao",
                "Can_Kiem_Duyet",
                "Model_Su_Dung",
            ):
                df[col] = pd.Series(dtype=object)
        else:
            seg_texts = df["sentence_seg"].fillna("").astype(str).tolist()
            clean_texts = df["sentence_clean"].fillna("").astype(str).tolist()
            if not force_fallback and mode == "accurate":
                acc_bundle = self.get_accurate_bundle()
                model_used = str(acc_bundle.get("model_name", "FrozenPhoBERT_BGE_M3_ML_v44_Accurate"))
                probs, pred_absa = self._predict_bundle_batch(acc_bundle, seg_texts, clean_texts, batch_size=32)
                aspect_conf = probs.max(axis=-1)
                asp_th = float(acc_bundle["review_conf_threshold"])
            else:
                use_phobert = False
                probe_n = min(8, n_rows)
                probe_probs: np.ndarray | None = None
                probe_pred: np.ndarray | None = None

                if self.phobert_bundle is not None and not force_fallback:
                    t_probe = time.perf_counter()
                    probe_probs, probe_pred = self._predict_bundle_batch(
                        self.phobert_bundle, seg_texts[:probe_n], clean_texts[:probe_n], batch_size=probe_n
                    )
                    est_total = ((time.perf_counter() - t_probe) / probe_n) * n_rows
                    if est_total <= max_wait_sec:
                        use_phobert = True

                if use_phobert:
                    assert self.phobert_bundle is not None and probe_probs is not None and probe_pred is not None
                    model_used = str(self.phobert_bundle.get("model_name", "FrozenPhoBERT_ML_v44_Fast"))
                    if n_rows > probe_n:
                        rest_probs, rest_pred = self._predict_bundle_batch(
                            self.phobert_bundle, seg_texts[probe_n:], clean_texts[probe_n:], batch_size=32
                        )
                        probs = np.vstack([probe_probs, rest_probs])
                        pred_absa = np.vstack([probe_pred, rest_pred])
                    else:
                        probs, pred_absa = probe_probs, probe_pred
                    aspect_conf = probs.max(axis=-1)
                    asp_th = float(self.phobert_bundle["review_conf_threshold"])
                else:
                    model_used = f"Baseline_TFIDF_{self.baseline_family}"
                    X_tf = self.tfidf.transform(seg_texts)
                    pred_absa = np.column_stack([m.predict(X_tf) for m in self.base_absa_bundle["models"]])
                    if all(hasattr(m, "predict_proba") for m in self.base_absa_bundle["models"]):
                        aspect_conf = np.stack(
                            [m.predict_proba(X_tf).max(axis=-1) for m in self.base_absa_bundle["models"]],
                            axis=-1,
                        )
                        asp_th = 0.55
                    else:
                        aspect_conf, asp_th = None, 0.0

            for j, col_vi in enumerate(ASPECT_COL_VI):
                df[f"pred_absa_{j}"] = pred_absa[:, j]
                df[col_vi] = [ABSA_STATE_VI[int(v)] for v in pred_absa[:, j]]

            stars_arr = df[star_col].values if (star_col is not None and star_col in df.columns) else None
            post = build_absa_postprocess(
                pred_absa=pred_absa,
                aspect_conf=aspect_conf,
                stars=stars_arr,
                is_no_content=df["is_no_content"].astype(bool).values,
                conf_th=asp_th,
            )
            df["Du_Doan_Cam_Xuc"] = post["overall_sentiment"]
            df["Do_Tu_Tin_Thap_Nhat"] = post["min_aspect_conf"]
            df["Khia_Canh_Can_Kiem"] = post["aspects_to_review"]
            df["So_Khia_Canh_Tieu_Cuc"] = post["neg_count"]
            df["Muc_Do_Khieu_Nai_Ngam"] = post["silent_levels"]
            df["Khieu_Nai_Ngam_4_5_Sao"] = post["is_hidden_high"]
            df["Can_Kiem_Duyet"] = post["needs_review"]
            df["Model_Su_Dung"] = model_used

        EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
        file_id = uuid4().hex
        export_path = EXPORTS_DIR / f"{file_id}.xlsx"
        sanitize_excel_dataframe(df).to_excel(export_path, index=False, engine="openpyxl")
        _prune_exports_dir(EXPORTS_DIR, keep=MAX_EXPORT_FILES)

        preview_rows: list[dict[str, Any]] = []
        for i in range(min(n_rows, PREVIEW_LIMIT)):
            raw_review = df["review_text"].iloc[i]
            preview_rows.append(
                {
                    "row_index": i,
                    "review_text": "" if pd.isna(raw_review) else str(raw_review),
                    "star_rating": _safe_star_int(df[star_col].iloc[i]) if star_col is not None else None,
                    "overall_sentiment": str(df["Du_Doan_Cam_Xuc"].iloc[i]),
                    "silent_complaint_level": str(df["Muc_Do_Khieu_Nai_Ngam"].iloc[i]),
                    "needs_review": bool(df["Can_Kiem_Duyet"].iloc[i]),
                    "min_aspect_conf": _safe_float(df["Do_Tu_Tin_Thap_Nhat"].iloc[i]),
                    "aspects": {ASPECT_GROUPS[j]: str(df[ASPECT_COL_VI[j]].iloc[i]) for j in range(5)},
                }
            )

        return {
            "mode": mode,
            "file_id": file_id,
            "filename": orig_filename,
            "download_url": f"/api/excel/download/{file_id}",
            "model_used": model_used,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "diagnostics": {
                "format": str(meta.get("format", "unknown")),
                "sheet_name": str(sheet_name),
                "header_row": int(header_row),
                "text_columns": text_columns,
                "star_column": str(star_col) if star_col is not None else None,
                "pii_masked_columns": pii_masked_columns,
                "total_rows": int(n_rows),
                "silent_high_count": int((df["Muc_Do_Khieu_Nai_Ngam"] == "Cao").sum()) if n_rows else 0,
                "silent_mild_count": int((df["Muc_Do_Khieu_Nai_Ngam"] == "Nhẹ").sum()) if n_rows else 0,
                "needs_review_count": int(df["Can_Kiem_Duyet"].astype(bool).sum()) if n_rows else 0,
            },
            "preview_rows": preview_rows,
        }


def get_engine() -> VoCEngine:
    global _ENGINE
    if _ENGINE is None:
        with _ENGINE_LOCK:
            if _ENGINE is None:
                _ENGINE = VoCEngine()
    return _ENGINE
