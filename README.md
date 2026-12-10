# Phân loại Đánh giá Khách hàng TMĐT Tiếng Việt (UIT-ViSFD) — v4.4 True ABSA (5 × 4, Clause-Aware Frozen PhoBERT + BGE-M3 & Dual-Mode Classical ML Stacking)

Dự án **True Aspect-Based Sentiment Analysis (`5 × 4`)** chuẩn môn **Máy học (Machine Learning)** trên tập dữ liệu **đánh giá điện thoại di động tiếng Việt (UIT-ViSFD)**: đóng băng hoàn toàn các encoder (`vinai/phobert-base-v2` và `BAAI/bge-m3`, `requires_grad = False`, **0 fine-tune, 0 backprop, 0 gọi API ngoài**) chỉ làm **bộ trích xuất đặc trưng theo mệnh đề (Clause-Aware Aspect Pooling)**, kết hợp **Word TF-IDF (20k) + Char-WB TF-IDF (30k) + 30 đặc trưng cấu trúc/chuyển ý/từ điển** và dùng **100% mô hình Máy học cổ điển** (**Cross-Aspect Level-2 OOF Stacking** từ `LogisticRegression`, `LinearSVC`, `2-Stage Hierarchical ML`, `LightGBM`) với 2 chế độ vận hành: **⚡ Nhanh** (7-view chỉ dùng PhoBERT-base, 1 lượt forward) và **🎯 Chính xác** (8-view ghép thêm `bge_aspect`), cùng giải thích **SHAP + Occlusion XAI**, gom cụm **Actionable Insights**, bộ đọc Excel thực chiến và Web App FastAPI + React.

## Kết quả Đối chiếu trên Tập Test (`2,224` review; Train sạch `7,762` dòng)

| Chỉ số (Test `N=2,224`) | TF-IDF Baseline (`LogisticRegression`) | `v4.3` (6-view cũ) | **`v4.4 ⚡ Nhanh`** (7-view PhoBERT) | **`v4.4 🎯 Chính xác`** (8-view PhoBERT + BGE-M3) |
|---|---:|---:|---:|---:|
| **Polarity Micro-F1 trung bình theo khía cạnh** (tên cũ "ABSA Macro F1"; **không phải** macro 15 nhãn) | `0.7461` | `0.7748` | **`0.7914`** *(+0.0166 vs v4.3)* | **`0.7942`** *(+0.0480 vs Baseline; 95% CI `[+0.0387, +0.0571]` · +0.0193 vs v4.3; CI `[+0.0125, +0.0257]`)* |
| **Polarity Micro-F1 gộp 15 nhãn** | `0.7461` | `0.7776` | `0.7924` | **`0.7956`** |
| **Mean 4-class Macro F1 (PRIMARY)** | `0.6947` | `0.7097` | **`0.7286`** | **`0.7316`** *(vượt cả Baseline & v4.3 trên 5/5 khía cạnh)* |
| **Polarity-given-Detected Macro F1** (legacy — thiên lệch, xem bên dưới) | `0.7732` | `0.7752` | **`0.7935`** | **`0.7930`** |
| **Tập xung đột (`has_conflict`, `n=286`)** | `0.6263` | `0.6506` | — | **`0.6733`** *(+0.0470 vs Baseline)* |
| **Tập xung đột có Negative (`n=141`)** | `0.5908` | `0.6259` | — | **`0.6526`** *(+0.0618 vs Baseline)* |
| **Khiếu nại ngầm mức Cao (4–5★)** | `0.6467` | `0.6957` | **`0.7032`** *(Macro `0.7257`)* | **`0.6902`** *(Macro `0.7098`)* |
| **Exact-match cấp review (cả 5/5 đúng)** | — | `0.4348` | **`0.4541`** | **`0.4649`** *(53.51% câu sai ≥1 khía cạnh)* |
| **Tốc độ CPU & RAM (25 dòng mẫu)** | ~3 ms/dòng | `118.2 ms/dòng` | **`180.9 ms/dòng`** (`1,033 MB` RAM) | **`789.5 ms/dòng`** (`1,811 MB` RAM, lazy-load, Excel `≤300` dòng) |

### Cách đọc metric (schema v2)

`0.7942` là **polarity micro-F1 trung bình theo 5 khía cạnh**, không phải macro-F1 trên 15 nhãn. Bảng dưới là các metric canonical của `v4.4 🎯 Chính xác` (test `N=2.224`):

| Metric | Số | Nghĩa |
|---|---:|---|
| **Mean 4-class Macro F1 (PRIMARY)** | **`0.7316`** | Macro đủ 4 lớp `None/Neg/Neu/Pos` từng khía cạnh, rồi trung bình 5 khía cạnh |
| Exact-match cấp review | `0.4649` | Cả 5/5 khía cạnh đúng (53,51% review còn sai ≥1 khía cạnh) |
| Per-cell accuracy | `0.8480` | 84,80% số ô aspect–polarity đúng |
| F1 Negative (trung bình khía cạnh) | `0.7597` | KPI bắt khiếu nại |
| F1 Neutral | `0.4206` | Điểm yếu nhất |
| F1 Positive | `0.8623` | Lớp mạnh nhất |
| Macro F1 trên 15 nhãn aspect–polarity | `0.6809` | Chuẩn ABSA học thuật (mỗi nhãn quyền bằng nhau) |
| Polarity macro, gold-detected (đúng) | `0.7586` | Chỉ chấm ô gold có khía cạnh; dự đoán `None` bị tính là sai |
| Polarity-given-detected (legacy) | `0.7930` | **Không dùng làm KPI**: chỉ chấm trên giao `(yt>0)&(yp>0)`, bỏ qua cả false negative lẫn false positive |

**Tái lập toàn bộ bảng số bằng một lệnh:**

```bash
python scripts/evaluate.py --gold data/processed/test_clean.csv \
  --pred baseline=data/processed/test_pred_baseline.csv \
  --pred v43=data/processed/test_pred_phobert_v43.csv \
  --pred v44=data/processed/test_pred_phobert.csv \
  --out reports/metrics_test_v44.json --per-aspect
```

- **Hệ thống Gate mù trên `df_val` (`n=560`, ngưỡng giữ `Δ ≥ +0.003`):**
  - `G0` (`v4.3 orig` 6-view): `0.7847` (khớp gốc).
  - `G1` (`cleanlab` review 300 dòng, sửa 167 dòng / 213 ô): `0.7807` (`Δ = -0.0040`, **loại** do lệch chuẩn gán nhãn so với `val/test` giữ nhãn gốc UIT-ViSFD; giữ làm đối chứng âm tính).
  - `G2` (`orig + pho_aspect`, 7-view **⚡ Nhanh**): **`0.7921`** (`Δ = +0.0074`, **giữ** — câu đối lập tăng `0.6864 → 0.7023`).
  - `G3a` (`G2 + bge_sem` 1 vector toàn câu): `0.7888` (`Δ = -0.0033`, **loại**).
  - `G3b` (`G2 + bge_aspect`, 8-view **🎯 Chính xác**): **`0.7960`** (`Δ = +0.0039`, **giữ** — câu đối lập tăng lên `0.7135`, Exact-Match `46.25%`).
  - `G4` (Aspect-Prompt Colab): **bỏ qua** theo quy tắc Q8 vì `0.7960 ≥ 0.7947`.
- **Mức độ khiếu nại ngầm trên Test (`🎯 Chính xác`):** `Không: 989`, `Nhẹ: 201`, `Cao: 207` (`14.82%` trong nhóm 4–5★), `N/A: 827` (1–3★).
- **Cờ kiểm duyệt `needs_review` (hiệu chuẩn 1 tầng trên `df_calib`, ngân sách 15%):**
  - **🎯 Chính xác** (`review_conf_threshold = 0.4428`): gắn cờ **`13.1%`** tập test (`291/2,224`), precision bắt lỗi **`79.0%`**, error recall **`19.3%`**; Top-Label `ECE = 0.0080–0.0415`.
  - **⚡ Nhanh** (`review_conf_threshold = 0.4404`): gắn cờ **`14.6%`** tập test, precision bắt lỗi **`81.2%`**, error recall **`21.7%`**; Top-Label `ECE = 0.0127–0.0396`.

## Tải weights

Kiến trúc **Clause-Aware Frozen Encoders + Classical ML Stacking (`v4.4`)** đóng gói 2 file `.pkl` nhẹ chạy trực tiếp trên CPU (không có file `.pt` fine-tune):
- **⚡ Nhanh (mặc định):** `models/phobert_ml_absa_v4.pkl` (~39 MB), dùng duy nhất `vinai/phobert-base-v2` đóng băng (`180.9 ms/dòng`, ~1.0 GB RAM).
- **🎯 Chính xác (lazy-load):** `models/phobert_ml_absa_v44_accurate.pkl` (~41 MB), ghép thêm `BAAI/bge-m3` đóng băng (`789.5 ms/dòng`, `1,811 MB` RAM trên CPU; chỉ nạp vào RAM khi chọn chế độ Chính xác; hỗ trợ biến môi trường `VOC_HF_CACHE` hoặc thư mục `.hf_cache/` trên ổ đĩa còn nhiều dung lượng).
- Các file cache `.npz` (trích trên máy/Colab bằng `notebooks/07_colab_frozen_extract.ipynb`, hướng dẫn tại [HUONG_DAN_COLAB_v44.md](docs/colab/HUONG_DAN_COLAB_v44.md)) và `.pt` cũ đều bị loại khỏi Git theo `.gitignore`. Nếu không có gói ML, NB06 và Web App tự động fallback sang `Baseline_TFIDF_LogisticRegression` và ghi rõ ở cột `Model_Su_Dung`.

---

## Tổng hợp Thực nghiệm Tiền xử lý (Phân công 4 thành viên)

> **Xem báo cáo tổng hợp biểu đồ & số liệu tại 1 file duy nhất:** [experiments/R00_tong_hop_thuc_nghiem.ipynb](experiments/R00_tong_hop_thuc_nghiem.ipynb)  
> **Bảng log toàn bộ 73 lần chạy (`E01–E10`):** [reports/experiments_log.csv](reports/experiments_log.csv)

| Thành viên | Mảng tiền xử lý & bài toán TMĐT | Notebook thực nghiệm | Phát hiện chính & Hướng giải quyết |
|---|---|---|---|
| **Thành viên 1** | Chất lượng dữ liệu, câu gần trùng & **bắt 4–5★ khiếu nại ngầm** | [E06_dedup_near_dup_and_star_conflict.ipynb](experiments/E06_dedup_near_dup_and_star_conflict.ipynb) | Lọc near-dup `cosine >= 0.90` (chặn leakage); dùng text-only + `P(neg) >= 0.50` gắn cờ `SILENT_COMPLAINT` bắt `30/54` (`7.70%`) ca 4–5★ chê ngầm (Precision `71.43%`). |
| **Thành viên 2** | Ablation từng luật chuẩn hoá, phủ định & **vế đối lập sau `nhưng`** | [E03](experiments/E03_cleaning_and_teencode_ablation.ipynb) · [E07](experiments/E07_normalization_negation_and_but_clause.ipynb) | Cả 6 nhóm luật trong `src/text_cleaner.py` đều có đóng góp dương (`multi_teencode` `-0.0103`); v4.4 nâng cấp bằng tách mệnh đề + Clause-Aware Aspect Pooling thay cho gắn thẻ `NOT_`/`BUT_`. |
| **Thành viên 3** | Thiết kế nhãn câu hoà & xử lý mất cân bằng lớp / ngưỡng | [E01](experiments/E01_label_scheme_3vs4_class.ipynb) · [E08](experiments/E08_tie_break_labeling.ipynb) · [E09](experiments/E09_class_imbalance.ipynb) | Câu hoà (`16.2%` train) là nguồn nhiễu chính của lớp Trung lập; tune **5 ngưỡng riêng trên OOF train** nâng Multi-label Aspect F1 từ `0.8911 → 0.9047`; `oversample_neu` đạt `0.7521`. |
| **Thành viên 4** | Tăng cường dữ liệu, bộ tách từ & độ dài câu PhoBERT | [E04](experiments/E04_segmenter_pyvi_vs_rdrseg.ipynb) · [E05](experiments/E05_phobert_maxlen_lr_epochs.ipynb) · [E10](experiments/E10_data_augmentation.ipynb) | Giữ `pyvi` (chênh với `RDRSegmenter` chỉ `0.0011` Mean F1); PhoBERT `MAX_LEN=128 + LR=3e-5` đạt **`0.8597`**; `Random Swap x1.0` đạt `0.7535` (tránh `Reverse Teencode`). |

---

## Cấu trúc thư mục

- **Dữ liệu:** review điện thoại (UIT-ViSFD). 10 file Excel trong `data/samples_messy/` là dữ liệu **mô phỏng (synthetic)** các định dạng xuất thô từ sàn TMĐT, chỉ dùng để thử NB06.
- `notebooks/`: Pipeline chính (`00_load_and_merge_raw.ipynb` → `06_excel_auto_detector.ipynb`) + `07_colab_frozen_extract.ipynb` (trích BGE-M3 đóng băng trên Colab) + `08_v44_error_analysis_cleanlab.ipynb` (phân tích lỗi & xếp hạng nhãn cleanlab).
- `experiments/`: Toàn bộ 10 notebook thực nghiệm (`E01–E10`) và notebook tổng hợp (`R00`).
- `src/`: Mã nguồn dùng chung ([labels.py](src/labels.py), [text_cleaner.py](src/text_cleaner.py), [modeling.py](src/modeling.py), [aspect_features.py](src/aspect_features.py), [error_analysis.py](src/error_analysis.py), [label_review.py](src/label_review.py), [excel_ingestion.py](src/excel_ingestion.py), [exp_log.py](src/exp_log.py)).
- `tests/`: Bộ kiểm thử đơn vị (`python -m pytest webapp/backend/tests/test_webapp.py tests -q`).
- [RULE.md](RULE.md) & [coding_style.md](coding_style.md): Quy chuẩn tương thích 3 môi trường (Local / Google Colab / Kaggle GPU) và quy tắc code của nhóm.

## Hạn chế đã biết

- **Neutral yếu:** F1 Neutral còn thấp theo khía cạnh (test chỉ có 78–147 mẫu Neutral/khía cạnh, trừ PRICE_SER 344), kéo `mean_4cls_macro_f1` xuống `0.7316` (đã tăng `+0.0219` so với v4.3). Với bài toán khiếu nại, KPI nghiệp vụ là F1 Negative (`0.7597`); primary học thuật là Mean 4-class Macro F1 (`0.7316`).
- **100% Encoder đóng băng theo phạm vi môn Máy học:** `vinai/phobert-base-v2` và `BAAI/bge-m3` chỉ trích xuất đặc trưng cố định (`requires_grad=False`) để giữ đúng bản chất phân loại bằng thuật toán Máy học cổ điển; chế độ 🎯 Chính xác cần thêm ~2.3 GB dung lượng cache/RAM cho `BAAI/bge-m3` nên mặc định Web App chạy ⚡ Nhanh (`0.7914`, 180.9 ms/dòng) và lazy-load 🎯 Chính xác khi người dùng chọn.
- **Thí nghiệm âm tính G1 (`cleanlab` review 300 dòng):** sửa 167 dòng / 213 ô nhãn trên train giúp `BATTERY` tăng `+0.0040` nhưng tổng Val ABSA giảm `-0.0040` do lệch chuẩn gán nhãn với tập `val/test` giữ nguyên nhãn gốc UIT-ViSFD; đã loại tự động qua Gate G1.
- **Một seed huấn luyện (42):** Paired Bootstrap CI (`[+0.0387, +0.0571]` vs Baseline; `[+0.0125, +0.0257]` vs v4.3) phản ánh dao động mẫu test, không phản ánh dao động huấn luyện. Cả 2 khoảng tin cậy đều nằm hoàn toàn phía trên `0`.
- **`needs_review`:** ngưỡng theo ngân sách ~15% trên `df_calib` (`0.4428` ở 🎯 Chính xác, `0.4404` ở ⚡ Nhanh); gắn cờ `13.1%` test với precision bắt lỗi `79.0%` (`14.6%` / `81.2%` ở ⚡ Nhanh). Không dùng điều kiện mâu thuẫn sao vì sẽ trùng với khiếu nại ngầm.
- **Minh bạch dữ liệu & kiểm soát Overfitting:** Giữ nguyên kích thước chuẩn `7,762 / 1,110 / 2,224` (trong đó có `6` câu được duyệt tay giữ lại (`NEARDUP_KEEP_IDS`) vì khác chi tiết/nhãn như `tr[6587]` *"ip 7"* vs `te[1544]` *"ip 7 +"*: `5` câu trùng Test (`0.22%` tập Test) và `1` câu trùng Dev; `5` câu trùng thật còn lại trong `11` ứng viên cosine ≥ `0.90` đã bị loại; `1` cặp gần trùng `dev(347)–test(1430)` và `170` dòng chỉ có `{OTHERS}` mang nhãn `all-zero`; `is_no_content = 0` trên UIT-ViSFD, chỉ kích hoạt trên dữ liệu Excel bẩn/thực tế). Ở tầng Level-1, các mô hình tuyến tính trên `51,566` chiều TF-IDF thưa có Train–Val gap `14–16%` (`LinearSVC C=0.2: 0.9433→0.7763`, `LogReg C=1.0: 0.9149→0.7723`), nhưng tầng Level-2 OOF Stacking (`C=0.1`) khống chế chặt tổng quát hóa với **Val→Test gap chỉ `0.0007` (⚡) và `0.0018` (🎯)**.
- **SHAP (NB05)** giải thích mô hình surrogate LR/TF-IDF (Fidelity `86.47%` từng khía cạnh, `50.45%` khớp 5/5 trên dự đoán 🎯 Chính xác), kiểm chứng chéo bằng Occlusion XAI.
- **`dev_pred_phobert.csv`:** chứa các dòng `df_dev` đã dùng cho chọn mô hình (`df_val`) và calibration (`df_calib`), **không dùng để đánh giá**; chỉ báo cáo kết quả trên tập test (`test_pred_phobert.csv`).
- **OOF chưa nested hoàn toàn:** TF-IDF/SVD ở tầng Level-1 được fit trên toàn bộ `train` trước khi chia fold OOF, nên metric OOF (`0.7805 ± 0.0015`) hơi lạc quan; test vẫn sạch vì vectorizer không fit trên test. Nested CV đầy đủ (fit lại vectorizer trong từng fold) là việc của v4.5.
- **Test là soft-selection set, không còn holdout tuyệt đối:** test đã được dùng để so sánh v4.3/v4.4 và các biến thể view, nên không còn "mở đúng 1 lần". Mọi gate tiếp theo dùng `df_val` + nested CV; test chỉ mở một lần cho bản cuối.
