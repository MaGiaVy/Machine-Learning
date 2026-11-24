# VoC-Insight v4.1 — Research Demo Web App

Ứng dụng demo phân tích đánh giá khách hàng TMĐT tiếng Việt (True ABSA 5×4 với PhoBERT v4.0, Linear SHAP, phát hiện Khiếu nại ngầm 4–5★ và xử lý file Excel/CSV bẩn).

## Khởi chạy nhanh (1 lệnh)

```powershell
.\webapp\run_demo.ps1
```

Mở trình duyệt tại `http://127.0.0.1:8000` (Swagger API docs tại `http://127.0.0.1:8000/docs`).

## Build Frontend (khi cập nhật giao diện)

```powershell
cd webapp\frontend
npm install
npm run build
```

## API chính

- `GET /api/health` — Trạng thái mô hình PhoBERT v4.0, ngưỡng tin cậy (`0.5057`) và nhiệt độ hiệu chỉnh.
- `POST /api/predict` — Dự đoán True ABSA 5×4, ẩn danh PII, phát hiện khiếu nại ngầm và giải thích Linear SHAP.
- `POST /api/feedback` — Ghi nhận phản hồi kiểm duyệt người dùng (tự ẩn danh PII trước khi lưu JSONL).
- `GET /api/excel/samples` — Liệt kê 10 file bảng tính mẫu bẩn trong `data/samples_messy/`.
- `POST /api/excel/analyze` — Phân tích file tải lên (≤ 20 MB) hoặc `sample_name` theo Dynamic CPU Speed Router.
- `GET /api/excel/download/{file_id}` — Tải báo cáo `.xlsx` đã ẩn danh PII và chống Excel Formula Injection.
- `GET /api/insights` & `GET /api/figures/<file>` — Báo cáo 5 cụm khiếu nại, metric Test và biểu đồ nghiên cứu.

## Kiểm thử Backend

```powershell
python -m pytest webapp/backend/tests/test_webapp.py -v
```
