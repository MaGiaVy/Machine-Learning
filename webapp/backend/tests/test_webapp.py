"""End-to-end API & security tests for VoC-Insight v4.1 FastAPI backend."""

from __future__ import annotations

import io
import json
import math
from pathlib import Path

import openpyxl
import pytest
from fastapi.testclient import TestClient

from webapp.backend.app import engine, main


@pytest.fixture(scope="module")
def client():
    with TestClient(main.app) as c:
        yield c


def test_health(client: TestClient):
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    meta = json.loads((engine.MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    assert data["status"] == "ok"
    assert data["phobert_available"] is True
    expected_fast_name = meta.get("modes", {}).get("fast", {}).get("model_name", "FrozenPhoBERT_ML_v44_Fast")
    expected_fast_th = meta.get("modes", {}).get("fast", {}).get("calibration", meta["calibration"])["review_conf_threshold"]
    assert data["active_model"] == expected_fast_name
    assert data["baseline_family"] == meta["baseline_absa_v4"]["family"]
    assert math.isclose(data["review_conf_threshold"], expected_fast_th, abs_tol=1e-4)
    assert isinstance(data["temps"], list) and len(data["temps"]) == 5


def test_predict_silent_complaint_pii_and_shap(client: TestClient):
    payload = {
        "text": "Thiết kế máy rất đẹp nhưng pin tụt cực nhanh, sạc nóng rực, liên hệ 0901234567 hỗ trợ gấp",
        "star_rating": 5,
    }
    res = client.post("/api/predict", json=payload)
    assert res.status_code == 200
    data = res.json()

    assert data["model_used"] == "FrozenPhoBERT_ML_v44_Fast"
    assert "0901234567" not in data["cleaned_text"]
    assert "[PHONE]" in data["cleaned_text"]
    assert data["star_rating"] == 5
    assert data["neg_count"] >= 1
    assert data["silent_complaint_level"] in {"Nhẹ", "Cao"}

    assert len(data["aspects"]) == 5
    for asp in data["aspects"]:
        assert asp["probs"] is not None and len(asp["probs"]) == 4
        assert math.isclose(sum(asp["probs"]), 1.0, abs_tol=0.02)
        assert asp["confidence"] is not None and 0.0 <= asp["confidence"] <= 1.0

    assert len(data["shap_tokens"]) > 0
    for tok in data["shap_tokens"]:
        assert tok["direction"] in {"negative", "positive"}
        assert isinstance(tok["weight"], (int, float))


def test_predict_fallback_and_validation(client: TestClient):
    res = client.post(
        "/api/predict",
        json={"text": "Pin yếu, màn hình mờ lắm", "star_rating": 2, "force_fallback": True},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["model_used"].startswith("Baseline_TFIDF_")
    assert data["min_aspect_conf"] is None
    assert data["aspects_to_review"] is None
    assert len(data["aspects"]) == 5
    assert all(a["confidence"] is None and a["probs"] is None and a["low_confidence"] is False for a in data["aspects"])

    assert client.post("/api/predict", json={"text": "   ", "star_rating": 5}).status_code == 422
    assert client.post("/api/predict", json={"text": "Máy tốt", "star_rating": 6}).status_code == 422


def test_feedback_masks_pii_and_writes_jsonl(client: TestClient, monkeypatch, tmp_path: Path):
    fb_file = tmp_path / "feedback_log.jsonl"
    monkeypatch.setattr(engine, "FEEDBACK_FILE", fb_file)

    res = client.post(
        "/api/feedback",
        json={
            "text_cleaned": "Pin hao quá, gọi 0912345678 hoặc mail test.user@example.com nhé",
            "star_rating": 5,
            "aspect_code": "BATTERY",
            "predicted_label": "Tiêu cực",
            "is_correct": True,
        },
    )
    assert res.status_code == 200
    assert res.json() == {"status": "saved", "total_feedback": 1}

    raw = fb_file.read_text(encoding="utf-8")
    assert "0912345678" not in raw
    assert "test.user@example.com" not in raw
    rec = json.loads(raw.strip())
    assert "[PHONE]" in rec["text_cleaned"]
    assert "[EMAIL]" in rec["text_cleaned"]
    assert rec["aspect_code"] == "BATTERY"
    assert "timestamp" in rec

    bad = client.post(
        "/api/feedback",
        json={
            "text_cleaned": "Máy tốt",
            "star_rating": 5,
            "aspect_code": "INVALID_CODE",
            "predicted_label": "Tích cực",
            "is_correct": True,
        },
    )
    assert bad.status_code == 422


def test_excel_samples_list(client: TestClient):
    res = client.get("/api/excel/samples")
    assert res.status_code == 200
    samples = res.json()["samples"]
    assert len(samples) == 10
    names = {s["filename"] for s in samples}
    assert "10_html_table_as_xls.xls" in names
    assert all(s["size_bytes"] > 0 for s in samples)


def test_excel_analyze_sample_download_and_traversal_guard(client: TestClient, monkeypatch, tmp_path: Path):
    exports_dir = tmp_path / "exports"
    monkeypatch.setattr(engine, "EXPORTS_DIR", exports_dir)

    # Path traversal must be rejected with HTTP 400
    bad_sample = client.post(
        "/api/excel/analyze",
        data={"sample_name": "../processed/actionable_insights.csv"},
    )
    assert bad_sample.status_code == 400

    # Missing both file and sample_name -> HTTP 400
    assert client.post("/api/excel/analyze").status_code == 400

    # Invalid file_id format -> HTTP 400
    assert client.get("/api/excel/download/not_a_valid_hex_id").status_code == 400

    # Valid real messy sample (HTML table disguised as .xls)
    res = client.post(
        "/api/excel/analyze",
        data={"sample_name": "10_html_table_as_xls.xls"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["filename"] == "10_html_table_as_xls.xls"
    assert data["diagnostics"]["format"] == "html_xls"
    assert data["diagnostics"]["total_rows"] > 0
    assert len(data["preview_rows"]) > 0
    assert data["preview_rows"][0]["row_index"] == 0
    assert set(data["preview_rows"][0]["aspects"].keys()) == {
        "PERF_FEAT",
        "SCREEN_CAM",
        "BATTERY",
        "PRICE_SER",
        "DESIGN_GEN",
    }

    dl = client.get(data["download_url"])
    assert dl.status_code == 200
    assert dl.content[:4] == b"PK\x03\x04"


def test_excel_upload_formula_sanitization_and_size_limit(client: TestClient, monkeypatch, tmp_path: Path):
    exports_dir = tmp_path / "exports"
    monkeypatch.setattr(engine, "EXPORTS_DIR", exports_dir)

    csv_body = (
        "Khách hàng,Số điện thoại,Nhận xét,Số sao\n"
        "Nguyễn Văn An,0987654321,\"=CMD|' /C calc'!A0 pin tụt nhanh lắm\",5\n"
        "Trần Thị Bình,0909111222,\"Máy chạy rất mượt màn hình đẹp\",5\n"
    ).encode("utf-8")

    res = client.post(
        "/api/excel/analyze",
        files={"file": ("upload_test.csv", csv_body, "text/csv")},
        data={"force_fallback": "true"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["model_used"].startswith("Baseline_TFIDF_")
    assert data["diagnostics"]["total_rows"] == 2
    assert len(data["diagnostics"]["pii_masked_columns"]) >= 2

    dl = client.get(data["download_url"])
    assert dl.status_code == 200
    wb = openpyxl.load_workbook(io.BytesIO(dl.content))
    ws = wb.active
    rows = list(ws.iter_rows(values_only=True))
    flat_text = " ".join(str(v) for r in rows for v in r if v is not None)
    assert "0987654321" not in flat_text
    assert "Nguyễn Văn An" not in flat_text
    headers = list(rows[0])
    rev_idx = headers.index("review_text")
    assert str(rows[1][rev_idx]).startswith("'")

    # Unsupported extension -> HTTP 400
    bad_ext = client.post(
        "/api/excel/analyze",
        files={"file": ("evil.exe", b"MZ...", "application/octet-stream")},
    )
    assert bad_ext.status_code == 400

    # Oversized upload -> HTTP 413
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 100)
    too_big = client.post(
        "/api/excel/analyze",
        files={"file": ("big.csv", b"a" * 250, "text/csv")},
    )
    assert too_big.status_code == 413


def test_insights_and_figures(client: TestClient):
    res = client.get("/api/insights")
    assert res.status_code == 200
    data = res.json()

    assert len(data["clusters"]) == 5
    assert data["metadata"]["phobert_absa_v4"]["mean_4cls_macro_f1"] > 0.70
    assert data["metadata"]["phobert_absa_v4"]["mean_aspect_negative_f1"] > 0.74
    assert "Frozen" in data["metadata"]["phobert_absa_v4"]["backbone"]
    assert len(data["figures"]) == 5
    assert any(f["filename"] == "shap_top_negative_words.png" for f in data["figures"])
    assert any(f["filename"] == "fig_ml_models_comparison.png" for f in data["figures"])

    fig_res = client.get("/api/figures/shap_top_negative_words.png")
    assert fig_res.status_code == 200
    assert fig_res.headers["content-type"].startswith("image/png")


def test_predict_invalid_mode_422(client: TestClient):
    res = client.post("/api/predict", json={"text": "Pin trâu máy mượt", "mode": "turbo"})
    assert res.status_code == 422


def test_predict_accurate_unavailable_400(client: TestClient, monkeypatch, tmp_path: Path):
    eng = engine.get_engine()
    monkeypatch.setattr(engine, "ACCURATE_BUNDLE_PATH", tmp_path / "missing_accurate.pkl")
    monkeypatch.setattr(eng, "_accurate_bundle", None)
    res = client.post("/api/predict", json={"text": "Pin trâu máy mượt", "mode": "accurate"})
    assert res.status_code == 400
    assert "Chính xác" in res.json()["detail"]


def test_excel_accurate_row_cap_400(client: TestClient, monkeypatch, tmp_path: Path):
    eng = engine.get_engine()
    load_calls = {"n": 0}

    def _boom():
        load_calls["n"] += 1
        raise AssertionError("Không được nạp model Chính xác khi vượt 300 dòng")

    monkeypatch.setattr(eng, "get_accurate_bundle", _boom)
    rows = ["Nhận xét,Số sao"] + [f"Pin ổn màn hình đẹp dòng {i},5" for i in range(301)]
    csv_bytes = ("\n".join(rows) + "\n").encode("utf-8")
    res = client.post(
        "/api/excel/analyze",
        files={"file": ("over300.csv", csv_bytes, "text/csv")},
        data={"mode": "accurate"},
    )
    assert res.status_code == 400
    assert "300 dòng" in res.json()["detail"]
    assert load_calls["n"] == 0


def test_excel_invalid_mode_400(client: TestClient):
    res = client.post(
        "/api/excel/analyze",
        data={"sample_name": "01_shopee_clean.xlsx", "mode": "turbo"},
    )
    assert res.status_code == 400


def test_health_has_modes(client: TestClient):
    res = client.get("/api/health")
    assert res.status_code == 200
    modes = res.json()["modes"]
    assert set(modes.keys()) == {"fast", "accurate"}
    assert modes["fast"]["available"] is True
    assert modes["accurate"]["max_excel_rows"] == 300
    assert isinstance(modes["accurate"]["available"], bool)
    assert isinstance(modes["accurate"]["loaded"], bool)


def test_accurate_lazy_load_once(monkeypatch, tmp_path: Path):
    import threading
    import time as _time

    eng = engine.get_engine()
    fake_path = tmp_path / "fake_acc.pkl"
    fake_path.write_bytes(b"ok")
    monkeypatch.setattr(engine, "ACCURATE_BUNDLE_PATH", fake_path)
    monkeypatch.setattr(eng, "_accurate_bundle", None)

    calls = {"n": 0}
    sentinel = {"mode": "accurate", "model_name": "FakeAccurate"}

    def _fake_loader(path, extractor=None, warmup=False):
        calls["n"] += 1
        _time.sleep(0.05)
        return sentinel

    monkeypatch.setattr(engine, "load_phobert_ml_bundle", _fake_loader)
    results = []
    threads = [threading.Thread(target=lambda: results.append(eng.get_accurate_bundle())) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert calls["n"] == 1
    assert len(results) == 8 and all(r is sentinel for r in results)


def test_predict_fast_default_mode(client: TestClient):
    res = client.post("/api/predict", json={"text": "Pin rất trâu, camera đẹp"})
    assert res.status_code == 200
    assert res.json()["mode"] == "fast"

