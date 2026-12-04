# Phân loại Đánh giá Khách hàng TMĐT Tiếng Việt (UIT-ViSFD) — v4.3 True ABSA (5 × 4, Frozen PhoBERT + 6-View Classical ML Stacking)

Dự án **True Aspect-Based Sentiment Analysis (`5 × 4`)** chuẩn môn **Máy học (Machine Learning)** trên tập dữ liệu **đánh giá điện thoại di động tiếng Việt (UIT-ViSFD)**: đóng băng hoàn toàn `vinai/phobert-base-v2` (`requires_grad = False`, **0 fine-tune**) chỉ làm **bộ trích xuất đặc trưng ngữ nghĩa 2 góc nhìn (`mean_last1 + max_last1`, 1,536 chiều)**, kết hợp **Word TF-IDF (20k) + Char-WB TF-IDF (30k) + 30 đặc trưng cấu trúc/chuyển ý/từ điển** và dùng **100% mô hình Máy học cổ điển** (**6-View Cross-Aspect Level-2 OOF Stacking** từ `LogisticRegression`, `LinearSVC`, `2-Stage Hierarchical ML`, `LightGBM`, `Pure Semantic`, `Pure Lexical`; đối chứng thêm `SVC RBF`, `XGBoost`) để dự đoán đồng thời 4 trạng thái (`0=Không đề cập, 1=Tiêu cực, 2=Trung lập, 3=Tích cực`) cho 5 nhóm khía cạnh (`PERF_FEAT`, `SCREEN_CAM`, `BATTERY`, `PRICE_SER`, `DESIGN_GEN`), kết hợp giải thích **SHAP + Occlusion XAI**, gom cụm **Actionable Insights**, bộ đọc/dự đoán Excel thực chiến và Web App FastAPI + React.

## Kết quả Đối chiếu trên Tập Test (`2,224` review; Train sạch `7,762` dòng)

| Chỉ số (Test `N=2,224`) | TF-IDF Baseline (`LogisticRegression`, `C=2.0`) | Frozen PhoBERT + 6-View ML Stacking (`v4.3`) | Chênh lệch |
|---|---:|---:|---:|
| **ABSA Macro F1 (Chính)** | `0.7461` | **`0.7748`** | **+0.0287** *(95% Paired Bootstrap CI: `[+0.0201, +0.0368]`)* |
| **ABSA Micro F1** | `0.7461` | **`0.7776`** | **+0.0315** |
| **Mean 4-class Macro F1** | `0.6947` | **`0.7097`** *(vượt cả 5/5 khía cạnh)* | **+0.0150** |
| **Polarity-given-Detected Macro F1** | `0.7732` | **`0.7752`** | **+0.0020** |
| **Tập xung đột (`has_conflict`, `n=286`)** | `0.6263` | **`0.6506`** | **+0.0243** |
| **Tập xung đột có Negative (`n=141`)** | `0.5908` | **`0.6259`** | **+0.0351** |
| **Khiếu nại ngầm mức Cao (4–5★)** | `0.6467` | **`0.6957`** *(Macro 3 mức `0.7110`)* | **+0.0490** |
| **Exact-match cấp review (cả 5 khía cạnh đúng)** | — | **`0.4348`** | *(56.52% câu sai ≥1 khía cạnh)* |

- **Đấu loại 6 họ Máy học cổ điển & Stacking trên `df_val` (`n=560`):** `6-View Cross-Aspect Level-2 Stacking (v4.3)` (**`0.7847`**, `4cls = 0.7239`) > `Hybrid LinearSVC (C=0.2)` (`0.7763`) > `Hybrid LogReg (C=1.0)` (`0.7723`) > `Lexical(Word+Char+Dom) LinearSVC` (`0.7670`) > `Hybrid 2-Stage Hierarchical` (`0.7650`) > `Baseline NB03` (`0.7562`) > `Frozen(mean+max) + SVC RBF` (`0.7516`) > `Frozen LogReg` (`0.7374`) > `Hybrid LightGBM` (`0.7365`) > `Hybrid XGBoost` (`0.7292`).
- **Mức độ khiếu nại ngầm trên Test (`Muc_Do_Khieu_Nai_Ngam`):** `Không: 998`, `Nhẹ: 198`, `Cao: 201` (`14.39%` trong nhóm 4–5★), `N/A: 827` (1–3★).
- **Cờ kiểm duyệt `needs_review` (hiệu chuẩn 1 tầng thuần trên `df_calib`, ngân sách 15%, `review_conf_threshold = 0.4579`):** gắn cờ **`18.4%`** tập test (`409/2,224`), precision bắt lỗi **`82.6%`**, error recall **`26.9%`**; Top-Label `ECE = 0.0106–0.0404`; tốc độ CPU thực tế **`118.2 ms/câu`**.

## Tải weights

Do chuyển sang kiến trúc **Frozen PhoBERT Feature Extractor + 6-View Classical ML Stacking**, gói mô hình phân loại `models/phobert_ml_absa_v4.pkl` (~38 MB, chạy trực tiếp trên CPU ~118 ms/câu, không cần GPU Colab hay file `.pt` 540 MB). Khi chạy lần đầu, `FrozenPhoBertExtractor` tự tải 1 lần trọng số gốc đóng băng `vinai/phobert-base-v2` từ Hugging Face Hub vào cache cục bộ và chạy offline hoàn toàn trên CPU. Các file `.pt` nặng cũ và cache nhúng `.npz` vẫn bị loại khỏi Git theo `.gitignore`. Nếu không có gói ML, NB06 và Web App tự động fallback sang `Baseline_TFIDF_LogisticRegression` và ghi rõ ở cột `Model_Su_Dung`.

---

## Tổng hợp Thực nghiệm Tiền xử lý (Phân công 4 thành viên)

> **Xem báo cáo tổng hợp biểu đồ & số liệu tại 1 file duy nhất:** [experiments/R00_tong_hop_thuc_nghiem.ipynb](experiments/R00_tong_hop_thuc_nghiem.ipynb)  
> **Bảng log toàn bộ 73 lần chạy (`E01–E10`):** [reports/experiments_log.csv](reports/experiments_log.csv)

| Thành viên | Mảng tiền xử lý & bài toán TMĐT | Notebook thực nghiệm | Phát hiện chính & Hướng giải quyết |
|---|---|---|---|
| **Thành viên 1** | Chất lượng dữ liệu, câu gần trùng & **bắt 4–5★ khiếu nại ngầm** | [E06_dedup_near_dup_and_star_conflict.ipynb](experiments/E06_dedup_near_dup_and_star_conflict.ipynb) | Lọc near-dup `cosine >= 0.90` (chặn leakage); dùng text-only + `P(neg) >= 0.50` gắn cờ `SILENT_COMPLAINT` bắt `30/54` (`7.70%`) ca 4–5★ chê ngầm (Precision `71.43%`). |
| **Thành viên 2** | Ablation từng luật chuẩn hoá, phủ định & **vế đối lập sau `nhưng`** | [E03](experiments/E03_cleaning_and_teencode_ablation.ipynb) · [E07](experiments/E07_normalization_negation_and_but_clause.ipynb) | Cả 6 nhóm luật trong `src/text_cleaner.py` đều có đóng góp dương (`multi_teencode` `-0.0103`); gắn thẻ `NOT_`/`BUT_` làm thưa TF-IDF nên giữ văn bản tự nhiên và chuyển câu chuyển ý sang PhoBERT. |
| **Thành viên 3** | Thiết kế nhãn câu hoà & xử lý mất cân bằng lớp / ngưỡng | [E01](experiments/E01_label_scheme_3vs4_class.ipynb) · [E08](experiments/E08_tie_break_labeling.ipynb) · [E09](experiments/E09_class_imbalance.ipynb) | Câu hoà (`16.2%` train) là nguồn nhiễu chính của lớp Trung lập; tune **5 ngưỡng riêng trên OOF train** nâng Multi-label Aspect F1 từ `0.8911 → 0.9047`; `oversample_neu` đạt `0.7521`. |
| **Thành viên 4** | Tăng cường dữ liệu, bộ tách từ & độ dài câu PhoBERT | [E04](experiments/E04_segmenter_pyvi_vs_rdrseg.ipynb) · [E05](experiments/E05_phobert_maxlen_lr_epochs.ipynb) · [E10](experiments/E10_data_augmentation.ipynb) | Giữ `pyvi` (chênh với `RDRSegmenter` chỉ `0.0011` Mean F1); PhoBERT `MAX_LEN=128 + LR=3e-5` đạt **`0.8597`**; `Random Swap x1.0` đạt `0.7535` (tránh `Reverse Teencode`). |

---

## Cấu trúc thư mục

- **Dữ liệu:** review điện thoại (UIT-ViSFD). 10 file Excel trong `data/samples_messy/` là dữ liệu **mô phỏng (synthetic)** các định dạng xuất thô từ sàn TMĐT, chỉ dùng để thử NB06.
- `notebooks/`: Pipeline chính end-to-end (`00_load_and_merge_raw.ipynb` → `06_excel_auto_detector.ipynb`).
- `experiments/`: Toàn bộ 10 notebook thực nghiệm (`E01–E10`) và notebook tổng hợp (`R00`).
- `src/`: Mã nguồn dùng chung ([labels.py](src/labels.py), [text_cleaner.py](src/text_cleaner.py), [modeling.py](src/modeling.py), [excel_ingestion.py](src/excel_ingestion.py), [exp_log.py](src/exp_log.py)).
- `tests/`: Bộ kiểm thử đơn vị (`python -m pytest tests -q`).
- [RULE.md](RULE.md) & [coding_style.md](coding_style.md): Quy chuẩn tương thích 3 môi trường (Local / Google Colab / Kaggle GPU) và quy tắc code của nhóm.


## Hạn chế đã biết

- **Neutral yếu:** F1 Neutral còn thấp theo khía cạnh (test chỉ có 78–147 mẫu Neutral/khía cạnh, trừ PRICE_SER 344), kéo `mean_4cls_macro_f1` xuống `0.7097`. Với bài toán khiếu nại, chỉ số chính là F1 Negative và ABSA Macro F1 (`0.7748`).
- **PhoBERT đóng băng 100% theo phạm vi môn Máy học:** `vinai/phobert-base-v2` chỉ trích xuất đặc trưng ngữ nghĩa cố định (`mean_last1 + max_last1`, `requires_grad=False`) để giữ đúng bản chất phân loại bằng thuật toán Máy học cổ điển; do không cập nhật tầng Self-Attention cho văn phong TMĐT nên chưa xử lý sâu các câu chuyển ý dài phức tạp bằng fine-tune end-to-end.
- **Một seed huấn luyện (42):** Paired Bootstrap CI (`[+0.0201, +0.0368]`) phản ánh dao động mẫu test, không phản ánh dao động huấn luyện. Chênh lệch `+0.0287` nằm hoàn toàn phía trên `0` nên kết luận vượt Baseline có ý nghĩa thống kê rất chắc chắn.
- **`needs_review`:** ngưỡng theo ngân sách ~15% trên `df_calib` (`0.4579`, hiệu chuẩn 1 tầng thuần); gắn cờ `18.4%` test với precision bắt lỗi `82.6%` (xem `model_metadata.json` -> `needs_review_test`). Không dùng điều kiện mâu thuẫn sao vì sẽ trùng với khiếu nại ngầm.
- **Minh bạch dữ liệu:** Giữ nguyên kích thước chuẩn `7,762 / 1,110 / 2,224` (trong đó có `1` cặp gần trùng `dev(347)–test(1430)` và `170` dòng chỉ có `{OTHERS}` mang nhãn `all-zero`; `is_no_content = 0` trên UIT-ViSFD, chỉ kích hoạt trên dữ liệu Excel bẩn/thực tế).
- **SHAP (NB05)** giải thích mô hình surrogate LR/TF-IDF (Fidelity `87.88%` từng khía cạnh, `54.81%` khớp 5/5), kiểm chứng chéo bằng Occlusion XAI trực tiếp trên gói 6-View Stacking ML.
- **`dev_pred_phobert.csv`:** chứa các dòng `df_dev` đã dùng cho chọn mô hình (`df_val`) và calibration (`df_calib`), **không dùng để đánh giá**; chỉ báo cáo kết quả trên tập test (`test_pred_phobert.csv`).
