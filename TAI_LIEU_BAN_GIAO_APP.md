# TÀI LIỆU BÀN GIAO XÂY DỰNG ỨNG DỤNG WEB — VoC-INSIGHT (PHIÊN BẢN v4.1 TRUE ABSA 5×4)

**Tên hệ thống:** Hệ thống Phân tích Tiếng nói Khách hàng & Phát hiện Khiếu nại Ngầm TMĐT (**VoC-Insight v4.1**)  
**Bộ dữ liệu chuẩn:** UIT-ViSFD (Vietnamese Smartphone Feedback Dataset — đánh giá điện thoại tiếng Việt; sau dedup sạch: `7,762` Train / `250` Eyeball / `300` Calib / `560` Val / `2,224` Test; fingerprint train `ad1b0833a88851e2`)  
**Kiến trúc ứng dụng mục tiêu:** **FastAPI (Python Backend, tái sử dụng trực tiếp package `src/`)** + **SQLite (`voc_insight.db`)** + **React / Next.js (Frontend)**  

> **Tóm tắt chuẩn v4.1 (True ABSA 5×4 — bắt buộc đọc trước khi code App):**
> - **Không viết lại code lõi:** Toàn bộ hàm tiền xử lý, model, hiệu chuẩn nhiệt độ, phân loại khiếu nại ngầm và đọc Excel bẩn **đã có sẵn trong package `src/`** ([src/text_cleaner.py](src/text_cleaner.py), [src/labels.py](src/labels.py), [src/modeling.py](src/modeling.py), [src/excel_ingestion.py](src/excel_ingestion.py)). Backend FastAPI chỉ cần `from src... import ...`, tuyệt đối không copy-paste lại regex cũ.
> - **Tải Weights PhoBERT (~540 MB):** File `models/phobert_absa_v4/phobert_absa_best.pt` nằm trong `.gitignore`. Khi clone repo về làm App, tải `phobert_absa_outputs_v4.zip` tại **[Google Drive của nhóm](https://drive.google.com/drive/folders/17Fgfqa2IFnCnh2ZJzNE0HpobJKnF7PVs)** và giải nén vào `models/phobert_absa_v4/`.
> - **Checkpoint chính:** `models/phobert_absa_v4/phobert_absa_best.pt` + `calibration.json` (`temps` 5 đầu, `review_budget = 0.15`, `review_conf_threshold = 0.5057`, `MAX_LEN_ABSA = 128`). Trên Windows CPU RAM hẹp, nạp zero-copy bằng `with torch.device('meta'): ...` + `torch.load(..., map_location='cpu', mmap=True, weights_only=True)` + `load_state_dict(..., assign=True)`.
> - **Fallback nhanh:** `models/baseline_absa_5x4.pkl` (`LinearSVC`, `C=0.5`, dùng chung `models/tfidf_vectorizer.pkl`).
> - **Chỉ số Test (`N=2,224`, trích từ [models/model_metadata.json](models/model_metadata.json)):** PhoBERT `absa_macro_f1 = 0.8423` vs Baseline `0.7556` (chênh `+0.0869`, 95% Paired Bootstrap CI `[+0.0773, +0.0975]`); `mean_4cls_macro_f1 = 0.7980` vs `0.6895`; `polarity_given_detected = 0.8367`; `review_exact_match = 0.5553` (`55.53%` câu đúng đồng thời cả 5 khía cạnh).
> - **Cờ kiểm duyệt `needs_review` (ngân sách 15%):** `min_aspect_conf < 0.5057` hoặc `is_no_content` → gắn cờ `15.29%` tập test (`340/2,224` câu), precision bắt lỗi `75.29%`, error recall `25.88%`. *(Không dùng điều kiện mâu thuẫn sao vì 4–5★ có khía cạnh chê chính là khiếu nại ngầm).*
> - **Cột đầu ra Excel v4.1 (`NB06`):** `Hieu_Nang_Cau_Hinh`, `Man_Hinh_Camera`, `Pin_Sac`, `Gia_Ca_Hau_Mai`, `Thiet_Ke_Tong_Quan`, `Du_Doan_Cam_Xuc` (`Tiêu cực` / `Trung lập` / `Tích cực` / `Hỗn hợp`), `Do_Tu_Tin_Thap_Nhat`, `Khia_Canh_Can_Kiem`, `So_Khia_Canh_Tieu_Cuc`, `Muc_Do_Khieu_Nai_Ngam` (`N/A` / `Không` / `Nhẹ` / `Cao`), `Khieu_Nai_Ngam_4_5_Sao`, `Can_Kiem_Duyet`, `Model_Su_Dung`.

---

## 1. TỔNG QUAN KIẾN TRÚC & CHIẾN LƯỢC HYBRID AI TRÊN PRODUCTION

```mermaid
flowchart LR
    FE["Frontend (Next.js / React + Tailwind/Shadcn)"] <-->|REST API JSON| API["Backend (FastAPI + Uvicorn)"]
    API <--> DB[("SQLite: voc_insight.db")]
    API --> PRE["1. src.text_cleaner (clean_text + check_no_content + segment_words)"]
    PRE --> HYB{"2. Dynamic CPU Speed Router"}
    HYB -->|"Đánh giá lẻ OR Ước tính <= 60s"| PHO["PhoBERT ABSA 5x4 (phobert_absa_best.pt + ABSATemperatureScaler)"]
    HYB -->|"File lớn (> 60s) OR Chế độ nhanh"| SVC["Baseline ABSA 5x4 (baseline_absa_5x4.pkl: 5 LinearSVC)"]
    PRE --> SHAP["3. Surrogate SHAP (lr_sentiment.pkl < 20ms)"]
    PHO & SVC --> POST["4. Khiếu nại ngầm (N/A, Không, Nhẹ, Cao) + Cờ needs_review (15%) + 5 Cụm Actionable Insights"]
```

### 1.1. Chiến lược Hybrid AI (Phân vai thông minh)
1. **Phân tích 1 đánh giá tức thì (`POST /api/v1/predict`):**
   - Dùng **PhoBERT ABSA v4 (`PhoBertABSA` 5 đầu × 4 trạng thái)** kết hợp **`ABSATemperatureScaler`** (`calibration.json`) để dự đoán đồng thời 5 khía cạnh và xác suất hiệu chuẩn.
   - Song song dùng **`lr_sentiment.pkl` + `tfidf_vectorizer.pkl` + `shap.LinearExplainer`** (Surrogate model) để trích xuất trọng số từ khóa giải thích thời gian thực (<20ms).
2. **Phân tích hàng loạt File Excel/CSV (`POST /api/v1/upload/analyze`):**
   - Dùng đúng logic **Dynamic CPU Speed Router** trong [notebooks/06_excel_auto_detector.ipynb](notebooks/06_excel_auto_detector.ipynb): chạy thử tối đa 8 dòng đầu để đo tốc độ CPU thực tế (`ms/row` sau warm-up).
   - **Nếu tổng thời gian ước tính $\le 60$ giây** (hoặc `model_mode == "phobert"`): chạy **`PhoBERT_ABSA_v4`** theo batch (`batch_size=32`).
   - **Nếu ước tính $> 60$ giây** (hoặc không có file `.pt`, hoặc `model_mode == "baseline"`): tự động fallback sang **`Baseline_TFIDF_LinearSVC`** (`baseline_absa_5x4.pkl`), xử lý hàng nghìn dòng trong < 1 giây và ghi rõ tên model vào cột `Model_Su_Dung`.

### 1.2. Chỉ số Benchmark Chính thức (Tập Test Độc lập — 2,224 đánh giá)
Trích xuất trực tiếp từ [models/model_metadata.json](models/model_metadata.json):

| Chỉ số (Test `N=2,224`) | Baseline TF-IDF (`LinearSVC`, `C=0.5`) | **PhoBERT ABSA v4.0 (`MAX_LEN=128`)** | Chênh lệch ($\Delta$) |
| :--- | :---: | :---: | :---: |
| **ABSA Macro F1 (end-to-end)** | `0.7556` | **`0.8423`** | **+0.0869** *(CI 95%: `[+0.0773, +0.0975]`)* |
| **ABSA Micro F1** | `0.7576` | **`0.8417`** | **+0.0841** |
| **Mean 4-class Macro F1 (5 khía cạnh)** | `0.6895` | **`0.7980`** | **+0.1085** |
| **Polarity-given-Detected Macro F1** | `0.7854` | **`0.8367`** | **+0.0513** |
| **Tập xung đột (`has_conflict`, `n=286`)** | `0.6530` | **`0.7481`** | **+0.0951** |
| **Tập xung đột có Negative (`n=141`)** | `0.6316` | **`0.7248`** | **+0.0932** |
| **Review Exact-Match (đúng cả 5 khía cạnh)** | — | **`0.5553` (55.53%)** | *(44.47% câu sai $\ge 1$ khía cạnh)* |

**F1 4 lớp theo từng khía cạnh (PhoBERT vs Baseline):**
- `PERF_FEAT (absa_0)`: **`0.7723`** vs `0.6427`
- `SCREEN_CAM (absa_1)`: **`0.8345`** vs `0.7309`
- `BATTERY (absa_2)`: **`0.8180`** vs `0.7251`
- `PRICE_SER (absa_3)`: **`0.8268`** vs `0.7421`
- `DESIGN_GEN (absa_4)`: **`0.7381`** vs `0.6068`

---

## 2. DANH MỤC TÀI NGUYÊN BÀN GIAO & CÀI ĐẶT MÔI TRƯỜNG

### 2.1. Các file cần nạp vào Backend
* **Package `src/` (import trực tiếp, không viết lại):**
  * `src/text_cleaner.py`: `clean_text` (an toàn $O(N)$ chống ReDoS, hỗ trợ `pd.NA`), `check_no_content`, `segment_words` (đã khóa thread-safe bằng `threading.Lock` cho FastAPI).
  * `src/labels.py`: `ABSA_COLS`, `ABSA_STATES`, `ABSA_STATE_VI`, `ASPECT_GROUPS`, `ASPECT_COL_VI`, `SENT_MAP_VI`, `derive_overall_sentiment`, `classify_silent_complaint_levels`, `build_absa_postprocess`, `compute_absa_metrics`, `review_exact_match`.
  * `src/modeling.py`: `PhoBertABSA`, `ABSATemperatureScaler`, `load_phobert_absa_mmap` (nạp zero-copy `strict=True`, kiểm tra 0 meta tensor), `MAX_LEN_ABSA` (`128`).
  * `src/excel_ingestion.py`: `read_any_file` (magic bytes + chặn zip-bomb `.xlsx` + HTML UTF-8 + CSV banner), `pick_best_sheet`, `detect_header_row`, `detect_text_columns`, `detect_star_column`, `build_clean_table`, `mask_tabular_pii`, `sanitize_excel_dataframe` (chống Formula Injection).
* **Thư mục `models/`:**
  * `phobert_absa_v4/phobert_absa_best.pt` (~540 MB — tải từ **[Google Drive](https://drive.google.com/drive/folders/17Fgfqa2IFnCnh2ZJzNE0HpobJKnF7PVs)** và bỏ vào `models/phobert_absa_v4/`).
  * `phobert_absa_v4/config.json`, `vocab.txt`, `bpe.codes`, `tokenizer_config.json`, `added_tokens.json`, `calibration.json`, `training_history.json` (đã có sẵn trong Git, giúp nạp PhoBERT **100% offline**).
  * `tfidf_vectorizer.pkl`, `baseline_absa_5x4.pkl`, `baseline_absa_metrics.json`, `lr_sentiment.pkl` (**lưu ý hợp đồng SHAP:** model v3 3 lớp có `classes_ = [0, 1, 2]` với **`NEG_IDX_V3 = 0`, `POS_IDX_V3 = 2`** — tuyệt đối không dùng `NEG_IDX = 1` của ABSA 4 lớp vì sẽ giải thích nhầm lớp Neutral!), `model_metadata.json`.
* **Thư mục `data/processed/`:**
  * `train_clean.csv` (`7,762` dòng — dùng làm background matrix cho `shap.LinearExplainer`, truyền `max_samples=200` nếu muốn đủ 200 mẫu background).
  * `test_pred_phobert.csv` (`2,224` dòng — dùng để **seed dữ liệu ban đầu** vào SQLite `voc_insight.db`). *(Lưu ý: tuyệt đối không dùng `dev_pred_phobert.csv` để báo cáo chỉ số vì tập dev đã dùng cho early stopping và calibration).*
  * `actionable_insights.csv` (`5` cụm giải pháp tương ứng 5 khía cạnh ABSA, phủ 100% trên `1,237` câu có ít nhất 1 khía cạnh tiêu cực của tập Test, tổng `2,195` lượt chê khía cạnh).
  * `sample_excel_predicted.xlsx` (`25` dòng kết quả mẫu từ NB06).
* **Thư mục `data/samples_messy/`:** 10 file Excel/CSV/HTML mô phỏng (synthetic) định dạng xuất thô từ sàn TMĐT để gắn nút demo nhanh trên UI Tab 2.
* **Thư mục `reports/figures/`:** `fig_absa_5x4_heatmap.png`, `fig_absa_v4_confusion.png`, `shap_top_negative_words.png`, và các biểu đồ EDA để hiển thị ở Tab 4.

### 2.2. Thư viện Python cho Backend
Ngoài [requirements.txt](requirements.txt), cài thêm cho FastAPI:
```bash
pip install fastapi uvicorn python-multipart sqlalchemy pydantic
```

---

## 3. BẢNG QUY ĐỔI NHÃN CHUẨN & CÁCH GỌI MODULE LÕI `src/`

### 3.1. Bảng ánh xạ Nhãn v4.1 (Label Mapping)

**5 Nhóm Khía cạnh (`ASPECT_GROUPS` / cột `absa_0..absa_4`):**
| ID (`j`) | Mã nhóm | Tên cột Excel (`NB06`) | Tiếng Việt hiển thị | Nhóm UIT-ViSFD gốc |
| :---: | :--- | :--- | :--- | :--- |
| `0` | `PERF_FEAT` | `Hieu_Nang_Cau_Hinh` | **Hiệu năng & Cấu hình** | `PERFORMANCE`, `STORAGE`, `FEATURES` |
| `1` | `SCREEN_CAM` | `Man_Hinh_Camera` | **Màn hình & Camera** | `SCREEN`, `CAMERA` |
| `2` | `BATTERY` | `Pin_Sac` | **Thời lượng Pin & Sạc** | `BATTERY` |
| `3` | `PRICE_SER` | `Gia_Ca_Hau_Mai` | **Giá cả & Hậu mãi** | `PRICE`, `SER&ACC` |
| `4` | `DESIGN_GEN` | `Thiet_Ke_Tong_Quan` | **Thiết kế & Tổng quan** | `DESIGN`, `GENERAL`, `OTHERS` |

**4 Trạng thái Cực tính mỗi Khía cạnh (`ABSA_STATES` / `ABSA_STATE_VI`):**
| Giá trị | Mã trạng thái | Tiếng Việt hiển thị | Màu UI (Hex) |
| :---: | :--- | :--- | :---: |
| `0` | `None` | **Không có** | `#9CA3AF` (Xám) |
| `1` | `Negative` | **Tiêu cực** | `#EF4444` (Đỏ) |
| `2` | `Neutral` | **Trung lập** | `#F59E0B` (Vàng cam) |
| `3` | `Positive` | **Tích cực** | `#10B981` (Xanh lá) |

**Cảm xúc tổng hợp (`Du_Doan_Cam_Xuc`) & Mức độ Khiếu nại Ngầm (`Muc_Do_Khieu_Nai_Ngam`):**
- **`Du_Doan_Cam_Xuc`:** tính thống nhất qua `build_absa_postprocess()` trong `src/labels.py` — suy ra từ `derive_overall_sentiment(pred_absa)`, nhưng nếu câu vừa có khía cạnh Tiêu cực (`1`) vừa có khía cạnh Tích cực (`3`) thì gán **`Hỗn hợp`** (tránh gán "Tiêu cực" một chiều cho câu kiểu *"Máy mượt nhưng pin yếu"*).
- **`Muc_Do_Khieu_Nai_Ngam` (tính qua `classify_silent_complaint_levels(stars, pred_absa)`):**
  - `N/A`: đánh giá 1–3★, ngoài dải `[1, 5]`, hoặc không có cột số sao (`827` câu trên Test).
  - `Không`: 4–5★ và không có khía cạnh nào Tiêu cực (`960` câu trên Test).
  - `Nhẹ`: 4–5★ có đúng 1 khía cạnh Tiêu cực nhưng vẫn có ít nhất 1 khía cạnh Tích cực (`231` câu trên Test).
  - `Cao` (`Khieu_Nai_Ngam_4_5_Sao = True`): 4–5★ có $\ge 2$ khía cạnh Tiêu cực, hoặc có 1 khía cạnh Tiêu cực mà không khen khía cạnh nào (`206` câu trên Test, chiếm `14.75%` nhóm 4–5★; đối chiếu ground truth đạt **F1 = `0.7475`** vs Baseline `0.6552`, vượt **`+0.0923`**).

---

### 3.2. Cách nạp PhoBERT ABSA v4 Zero-Copy & Dự đoán trong Backend (`app/core/ai_engine.py`)

Tuyệt đối không viết class model mới; gọi trực tiếp các helper chuẩn từ `src/`:

```python
import joblib, torch
import numpy as np

from src.text_cleaner import clean_text, check_no_content, segment_words
from src.excel_ingestion import mask_tabular_pii, sanitize_excel_dataframe
from src.labels import (
    ABSA_STATE_VI, ASPECT_COL_VI, ASPECT_GROUPS, SENT_MAP_VI,
    build_absa_postprocess, classify_silent_complaint_levels, derive_overall_sentiment,
)
from src.modeling import MAX_LEN_ABSA, load_phobert_absa_mmap

# Nạp PhoBERT offline zero-copy (meta + mmap + strict=True + assert 0 meta tensor + warm-up)
phobert_bundle = load_phobert_absa_mmap('models/phobert_absa_v4', dropout=0.2, warmup=True)
# th = phobert_bundle['review_conf_threshold']  # 0.5057 (ngân sách 15% trên df_calib)

# Hậu xử lý thống nhất cho cả 1 câu (API) lẫn batch (Excel) — trả min_aspect_conf=None khi fallback (JSON-safe)
# post = build_absa_postprocess(pred_absa, aspect_conf, stars, is_no_content, conf_th=th)
# Khia_Canh_Can_Kiem tự động liệt kê mọi khía cạnh có conf < th (gắn '(nghi sót)' nếu pred == 0)
```

> **Lưu ý vận hành FastAPI:**
> - Giới hạn độ dài input `text` ở Pydantic schema (vd. `max_length=5000`) và đặt `torch.set_num_threads(...)` + `asyncio.Semaphore(1)`/`threading.Lock` quanh forward pass PhoBERT trên máy CPU 8GB RAM.
> - Khi gọi `shap.LinearExplainer` với `models/lr_sentiment.pkl` (model v3 3 lớp), lấy **`sv_neg = sv_one[0, :, 0]` (`NEG_IDX_V3 = 0`)** và **`sv_pos = sv_one[0, :, 2]` (`POS_IDX_V3 = 2`)**; không dùng `index 1` (đó là lớp Neutral của v3).

---

### 3.3. Động cơ 5 Cụm Đề Xuất Hành Động (`data/processed/actionable_insights.csv`)

Ở bản v4.1, 5 cụm hành động khớp **1-1 với 5 đầu khía cạnh ABSA** (`pred_absa_j == 1`, tức `NEG_IDX = 1`), không dùng regex `CAM_PATTERN` cũ. Một đánh giá chê nhiều khía cạnh sẽ đóng góp vào tất cả các cụm tương ứng (trên tập Test: `1,237` câu có ít nhất 1 khía cạnh tiêu cực tạo ra `2,195` lượt chê khía cạnh, độ phủ **100%**):

| `cluster_id` | `aspect_id` | Tên cụm (`aspect_cluster`) | Số câu chê (Test) | `%` trên Test | Từ khóa đặc trưng (`bigram 1-2 + doc_freq ≥ 5`, 0 trùng lặp) |
| :---: | :---: | :--- | :---: | :---: | :--- |
| `1` | `0` | **Hiệu năng & Cấu hình** | `793` | `35.66%` | `đơ, tắt nguồn, khởi động, treo, đời, phản hồi` |
| `2` | `4` | **Thiết kế & Tổng quan** | `415` | `18.66%` | `chạy chậm, lồi, nhựa, nhất là, nản, viền` |
| `3` | `2` | **Thời lượng Pin & Sạc** | `393` | `17.67%` | `lỗi sạc, pin hao, sac, tụt, tuột, nhanh hết` |
| `4` | `1` | **Màn hình & Camera** | `303` | `13.62%` | `mờ, xấu, nhạt, lỗi camera, sọc, ám` |
| `5` | `3` | **Giá cả & Hậu mãi** | `291` | `13.08%` | `phí, hệ thống, bắp, bảo hành, sẵn, hộp` |

---

## 4. THIẾT KẾ CƠ SỞ DỮ LIỆU SQLITE (`voc_insight.db`)

Khi Backend FastAPI khởi động lần đầu (`lifespan` event), nếu bảng `reviews` trống thì tự động **seed `2,224` dòng từ `data/processed/test_pred_phobert.csv`**.  
*(Lưu ý quan trọng khi seed: `test_pred_phobert.csv` chưa có sẵn 2 cột chuỗi `overall_sentiment` có `'Hỗn hợp'` và `aspects_to_review` — script seed gọi `build_absa_postprocess()` từ `src/labels.py` trên `pred_absa_0..4` và `absa_conf_0..4` để tính đồng bộ 2 cột này lúc `INSERT`).*

```sql
CREATE TABLE IF NOT EXISTS upload_batches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_name TEXT NOT NULL,
    detected_format TEXT,
    sheet_name TEXT,
    total_rows INTEGER NOT NULL,
    model_used TEXT NOT NULL,           -- 'PhoBERT_ABSA_v4' hoặc 'Baseline_TFIDF_LinearSVC'
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS reviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,               -- 'seed_test' | 'buyer_portal' | 'excel_upload'
    batch_id INTEGER REFERENCES upload_batches(id),
    n_star INTEGER,                     -- 1..5 (hoặc NULL nếu file Excel không có cột sao)
    sentence_clean TEXT NOT NULL,       -- Văn bản đã che PII [PHONE], [ORDER_ID], [EMAIL], [URL]
    sentence_seg TEXT NOT NULL,         -- Văn bản đã tách từ pyvi
    is_no_content BOOLEAN DEFAULT 0,
    pred_absa_0 INTEGER NOT NULL,       -- 0..3 (PERF_FEAT)
    pred_absa_1 INTEGER NOT NULL,       -- 0..3 (SCREEN_CAM)
    pred_absa_2 INTEGER NOT NULL,       -- 0..3 (BATTERY)
    pred_absa_3 INTEGER NOT NULL,       -- 0..3 (PRICE_SER)
    pred_absa_4 INTEGER NOT NULL,       -- 0..3 (DESIGN_GEN)
    absa_conf_0 REAL,
    absa_conf_1 REAL,
    absa_conf_2 REAL,
    absa_conf_3 REAL,
    absa_conf_4 REAL,
    min_aspect_conf REAL,
    overall_sentiment TEXT NOT NULL,    -- 'Tiêu cực' | 'Trung lập' | 'Tích cực' | 'Hỗn hợp'
    neg_aspect_count INTEGER NOT NULL,  -- 0..5 (So_Khia_Canh_Tieu_Cuc)
    silent_complaint_level TEXT NOT NULL, -- 'N/A' | 'Không' | 'Nhẹ' | 'Cao'
    is_silent_complaint_45 BOOLEAN DEFAULT 0, -- Muc_Do == 'Cao'
    aspects_to_review TEXT DEFAULT '',  -- Khia_Canh_Can_Kiem
    needs_review BOOLEAN DEFAULT 0,
    review_status TEXT DEFAULT 'pending', -- 'pending' | 'resolved' | 'ignored'
    model_used TEXT DEFAULT 'PhoBERT_ABSA_v4',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

---

## 5. ĐẶC TẢ REST API CONTRACT (FASTAPI `/api/v1`)

### 5.1. `POST /api/v1/predict` — Phân tích tức thì 1 câu & Lưu đồng bộ sang Dashboard
* **Pipeline xử lý:** `clean_text` $\rightarrow$ `check_no_content` $\rightarrow$ `segment_words` $\rightarrow$ `PhoBertABSA` + `ABSATemperatureScaler` $\rightarrow$ `classify_silent_complaint_levels` $\rightarrow$ `SHAP LinearExplainer` (Surrogate LR) $\rightarrow$ `INSERT` vào SQLite (`source='buyer_portal'`).
* **Response JSON mẫu (`200 OK`):**
  ```json
  {
    "success": true,
    "data": {
      "review_id": 2225,
      "sentence_clean": "đặt đơn [ORDER_ID] máy mượt chụp đẹp nhưng pin tụt quá, gọi [PHONE] không ai nghe",
      "is_no_content": false,
      "model_used": "PhoBERT_ABSA_v4",
      "star_rating": 5,
      "overall_sentiment": "Hỗn hợp",
      "aspects": [
        { "id": 0, "code": "PERF_FEAT", "name": "Hiệu năng & Cấu hình", "state_id": 3, "state": "Tích cực", "confidence": 0.912 },
        { "id": 1, "code": "SCREEN_CAM", "name": "Màn hình & Camera", "state_id": 3, "state": "Tích cực", "confidence": 0.884 },
        { "id": 2, "code": "BATTERY", "name": "Thời lượng Pin & Sạc", "state_id": 1, "state": "Tiêu cực", "confidence": 0.935 },
        { "id": 3, "code": "PRICE_SER", "name": "Giá cả & Hậu mãi", "state_id": 1, "state": "Tiêu cực", "confidence": 0.812 },
        { "id": 4, "code": "DESIGN_GEN", "name": "Thiết kế & Tổng quan", "state_id": 0, "state": "Không có", "confidence": 0.781 }
      ],
      "min_aspect_conf": 0.781,
      "neg_aspect_count": 2,
      "silent_complaint_level": "Cao",
      "is_silent_complaint_45": true,
      "needs_review": false,
      "aspects_to_review": "",
      "shap_surrogate_explanation": {
        "note": "Linear Feature Attribution (TF-IDF + LR song song, dùng NEG_IDX_V3=0 trên lr_sentiment.pkl)",
        "tokens": [
          { "token": "tụt", "shap_value": 0.421, "impact": "negative", "color": "red" },
          { "token": "mượt", "shap_value": -0.245, "impact": "positive", "color": "green" }
        ]
      }
    }
  }
  ```

### 5.2. `POST /api/v1/upload/inspect` & `POST /api/v1/upload/analyze` (Tab 2)
* Gọi trực tiếp `read_any_file`, `pick_best_sheet`, `detect_header_row`, `build_clean_table`, `mask_tabular_pii`, `sanitize_excel_dataframe` từ [src/excel_ingestion.py](src/excel_ingestion.py).
* Khi xuất file Excel tải về, chạy `sanitize_excel_dataframe(df)` chống Formula Injection và giữ đầy đủ bộ cột chuẩn của `NB06` (`Hieu_Nang_Cau_Hinh..Thiet_Ke_Tong_Quan`, `Du_Doan_Cam_Xuc`, `Do_Tu_Tin_Thap_Nhat`, `Khia_Canh_Can_Kiem`, `So_Khia_Canh_Tieu_Cuc`, `Muc_Do_Khieu_Nai_Ngam`, `Khieu_Nai_Ngam_4_5_Sao`, `Can_Kiem_Duyet`, `Model_Su_Dung`).

### 5.3. `GET /api/v1/dashboard/overview` (Tab 1 & Tab 4)
* **Số liệu mặc định ban đầu từ `test_pred_phobert.csv` (`2,224` câu):**
  * `needs_review_count`: **`340`** (`15.29%`, ngân sách 15% với `review_conf_threshold = 0.5057`).
  * `silent_complaint_dist`: `Không: 960`, `Nhẹ: 231`, `Cao: 206` (`14.75%` trong nhóm 4–5★), `N/A: 827`.
  * `actionable_insights`: 5 cụm từ `data/processed/actionable_insights.csv` (hoặc đếm động số câu có `pred_absa_j == 1` trong DB).
  * `model_metadata`: đọc trực tiếp từ `models/model_metadata.json` và `models/phobert_absa_v4/training_history.json`.

---

## 6. CHECKLIST NGHIỆM THU KHI XÂY APP XONG

- [ ] Backend import trực tiếp từ `src/` (`src.text_cleaner`, `src.labels`, `src.modeling`, `src.excel_ingestion`), không viết lại hàm làm sạch hay bộ đọc Excel.
- [ ] Tải `phobert_absa_outputs_v4.zip` từ [Google Drive](https://drive.google.com/drive/folders/17Fgfqa2IFnCnh2ZJzNE0HpobJKnF7PVs), giải nén vào `models/phobert_absa_v4/` và nạp bằng `load_phobert_absa_mmap()` (`strict=True`, 0 meta tensor; hoặc tự động fallback sang `Baseline_TFIDF_LinearSVC` nếu chưa tải file `.pt`, trả `min_aspect_conf=None` an toàn JSON).
- [ ] Gửi đánh giá chứa SĐT `0901234567` và mã đơn `#ĐH889911` qua `POST /api/v1/predict` $\rightarrow$ DB và UI chỉ lưu `[PHONE]` và `[ORDER_ID]`.
- [ ] Câu đánh giá 5★ vừa khen vừa chê (ví dụ *"Máy mượt nhưng pin tụt nhanh"*) hiển thị `Du_Doan_Cam_Xuc = "Hỗn hợp"`, `Muc_Do_Khieu_Nai_Ngam = "Nhẹ"`, và không bị gán nhầm vào `needs_review` nếu độ tự tin các đầu đều $\ge 0.5057$.
- [ ] Upload đủ cả **10/10 file** trong `data/samples_messy/` $\rightarrow$ 100% đọc thành công và xuất file Excel đã chống Formula Injection, đủ cột `Khia_Canh_Can_Kiem`, `Muc_Do_Khieu_Nai_Ngam`, `Model_Su_Dung`.
- [ ] Tab 4 hiển thị đúng bảng đối chiếu v4.1: PhoBERT `absa_macro_f1 = 0.8423` vs Baseline `0.7556` (CI 95% `[+0.0773, +0.0975]`), `mean_4cls_macro_f1 = 0.7980` vs `0.6895`, `review_exact_match = 0.5553`, `ECE = 0.0115–0.0225`, kèm hình `fig_absa_v4_confusion.png` và ghi chú SHAP dùng `NEG_IDX_V3 = 0` trên `lr_sentiment.pkl`.
