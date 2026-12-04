# VoC-Insight v4.4 — Aspect-Aware Frozen Features + Cleanlab Label Review Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Nâng Val/Test ABSA Macro F1 vượt v4.3 (Val `0.7847`, Test `0.7748`) bằng (1) phân tích lỗi, (2) sửa nhãn train qua cleanlab + review tay, (3) đặc trưng theo khía cạnh từ encoder frozen (PhoBERT + bge-m3), và đưa ra 2 chế độ app ⚡ Nhanh / 🎯 Chính xác.

**Architecture:** Giữ nguyên khung 6-View OOF Level-2 Stacking của v4.3. Thêm Level-1 view mới theo khía cạnh: **pooling theo mệnh đề** (1 forward pass, mỗi khía cạnh lấy mean token của các mệnh đề chứa từ khóa của nó) cho PhoBERT (⚡ Nhanh) và thêm view bge-m3 (🎯 Chính xác). Mọi encoder **frozen**, mọi bộ dự đoán là **ML cổ điển** (LogisticRegression/LinearSVC/LightGBM). Mỗi bước chỉ được giữ nếu qua **gate trên `df_val`**; test sealed mở **1 lần duy nhất** ở cuối.

**Tech Stack:** Python 3, PyTorch (inference only), transformers, scikit-learn, LightGBM, cleanlab 2.9, openpyxl, FastAPI, React/Vite, Google Colab (T4 GPU) cho trích xuất nặng.

**Spec:** Bảng quyết định Q1–Q13 ở mục *Quyết định đã chốt* bên dưới (chốt qua phiên grill-me ngày 2026-12-04) + audit v4.3 trong `walkthrough.md`.

## Quyết định đã chốt

| # | Quyết định |
|---|---|
| Luật môn | Encoder **frozen** (`requires_grad=False`, 0 fine-tune, 0 backprop) chỉ biến text → vector; dự đoán **chỉ bằng ML cổ điển**; **không gọi API ngoài** (tải weights HF để chạy local/Colab là được) |
| Q1 | Giữ `vinai/phobert-base-v2` + ghép thêm `BAAI/bge-m3` frozen |
| Q2/Q8 | Làm (a) pooling theo mệnh đề trước. Nếu Val 🎯 sau (a) `< 0.7947` (= v4.3 `0.7847` + `0.010`) → chạy (b) aspect-prompt trên Colab cho **cả 2 encoder** |
| Q3/Q9 | cleanlab xếp hạng → **top 300** review xuất Excel → **nhóm sửa tay** (`giu/sua/bo`); chỉ train, dev/test không đụng |
| Q4 | Gate: giữ bước nếu Val ABSA Macro F1 tăng `≥ +0.003`; test mở 1 lần cuối |
| Q5 | v4.4 thắng → đồng bộ toàn bộ (NB04 bundle, NB05/06, R00, web app, tests, báo cáo, kịch bản, cẩm nang). Thua → chỉ giữ notebook thí nghiệm làm phụ lục |
| Q6/Q11 | App 2 chế độ: ⚡ Nhanh (PhoBERT, mặc định, nạp sẵn) / 🎯 Chính xác (PhoBERT + bge-m3, **lazy-load**), toggle ở cả Dự đoán & Excel; Excel 🎯 tối đa **300 dòng** + cảnh báo thời gian |
| Q10 | Trong lúc nhóm review Excel → song song trích đặc trưng mệnh đề & chạy Colab bge-m3 |
| Q12 | Báo cáo: 🎯 là kết quả chính; ⚡ ở bảng trade-off (F1 / ms/dòng / RAM); v4.3 là phiên bản trước |
| Q13 | Notebook `notebooks/07_colab_frozen_extract.ipynb` + hướng dẫn Colab; kiểm hash split `ad1b0833a88851e2` |
| Q7 | Nhánh `feat/v4.4-aspect-aware`; file plan `docs/superpowers/plans/2026-12-04-v44-aspect-aware-cleanlab-fix.md` |

## Global Constraints

- Encoder: mọi tham số `requires_grad=False`, chỉ chạy dưới `torch.inference_mode()`; không có `optimizer`, `loss.backward()`, `nn.Linear` head nào được train.
- Bộ dự đoán: chỉ `LogisticRegression`, `LinearSVC`, `LightGBM` (+ `ABSATemperatureScaler` 1 tham số/khía cạnh cho calibration).
- Split chuẩn giữ nguyên: train `7,762` (fingerprint `ad1b0833a88851e2` trên `train_clean.csv` gốc), dev `1,110` (eyeball/calib/val = `250/300/560`), test `2,224`.
- `dev_clean.csv`, `test_clean.csv`, `train_clean.csv` gốc **không bị ghi đè**. Nhãn đã sửa nằm ở file mới `data/processed/train_clean_reviewed.csv`.
- Fit mọi vectorizer/SVD/scaler chỉ trên train; calibration chỉ trên `df_calib (300)`; chọn model chỉ trên `df_val (560)`; test chỉ ở NB04 §7 sau khi `GATES_FROZEN = True`.
- Gate: `Δ Val ABSA Macro F1 ≥ +0.003`; ngưỡng kích hoạt (b): `best_val_accurate < 0.7947`.
- Excel 🎯: `ACCURATE_MAX_EXCEL_ROWS = 300`. Chế độ hợp lệ: `"fast"`, `"accurate"`. Mặc định `"fast"`.
- File cache mới (gitignored): `data/processed/phobert_aspect_views.npz`, `data/processed/bge_m3_frozen_views.npz`, `data/processed/v44_oof_cache_{orig|reviewed}.npz`, `data/processed/v44_aspect_oof_cache.npz`, `src_and_data_v44.zip`.
- Bundle: ⚡ `models/phobert_ml_absa_v4.pkl` (giữ tên cũ để không vỡ caller), 🎯 `models/phobert_ml_absa_v44_accurate.pkl`.
- Thông điệp UI/lỗi bằng tiếng Việt, giống văn phong hiện có trong `webapp/backend/app/main.py`.

## Review Focus

1. **Review rỗng / chỉ emoji / không có từ khóa khía cạnh nào** → `aspect_mask` toàn `False`, vector khía cạnh = 0, không `NaN`, vẫn ra dự đoán (test ở Task 3 & 4).
2. **Review dài hơn `max_len=128` token** → span mệnh đề bị cắt an toàn, không `IndexError`, mệnh đề bị cắt hết thì mask = `False` (test ở Task 4).
3. **Excel review do người điền**: nhãn gõ tay sai hoa/thường/thừa khoảng trắng (`" tiêu cực "`), ô trống, `index` lạ → chuẩn hóa hoặc báo lỗi rõ dòng Excel nào (test ở Task 2).
4. **Nhiều request 🎯 đồng thời lúc model chưa nạp** → chỉ nạp bge-m3 đúng 1 lần (test ở Task 10).
5. **Token PII `[phone]`, `[url]` và dấu `.` trong `chụp.net`** không bị tách sai khi chia mệnh đề (test ở Task 3).

---

## Sơ đồ luồng

```mermaid
flowchart TD
    T0["Task 0: Nhánh + deps"] --> T1["Task 1: Phân tích lỗi (val + OOF)"]
    T1 --> T2["Task 2: cleanlab → Excel 300 dòng"]
    T2 --> H1{{"⏸ CHECKPOINT NGƯỜI: nhóm review Excel"}}
    T0 --> T3["Task 3: Chia mệnh đề + gán khía cạnh"]
    T3 --> T4["Task 4: Pooling theo mệnh đề (encoder frozen)"]
    T4 --> T5["Task 5: Colab notebook + hướng dẫn + cache PhoBERT"]
    T5 --> H2{{"⏸ CHECKPOINT COLAB: bge_m3_frozen_views.npz"}}
    H1 --> T6["Task 6: Áp nhãn review, gate G0/G1"]
    H2 --> T7["Task 7: View khía cạnh + bundle v44, gate G2/G3"]
    T6 --> T7
    T7 --> D{"Val 🎯 < 0.7947?"}
    D -- có --> T8["Task 8: Aspect-prompt trên Colab, gate G4"]
    D -- không --> T9
    T8 --> T9["Task 9: Test sealed 1 lần + NB05/06/R00"]
    T9 --> T10["Task 10: Backend 2 chế độ"]
    T10 --> T11["Task 11: Frontend toggle + build"]
    T11 --> T12["Task 12: Báo cáo/README + verify + commit"]
```

## File Structure

| File | Trách nhiệm |
|---|---|
| `src/error_analysis.py` [NEW] | Tách lỗi ABSA thành phát hiện (FN/FP) vs cực tính, theo slice câu đối lập |
| `src/label_review.py` [NEW] | cleanlab ranking, xuất Excel review, áp kết quả review |
| `src/aspect_features.py` [NEW] | Chia mệnh đề, gán khía cạnh, pooling theo mệnh đề cho mọi encoder HF frozen, aspect-prompt (Task 8), nạp/căn chỉnh cache `.npz`, dựng ma trận view khía cạnh |
| `src/modeling.py` [MODIFY] | `FrozenPhoBertExtractor.extract_aspect`, `load_phobert_ml_bundle` + `predict_phobert_ml_probs` hỗ trợ `stacking_v44` |
| `notebooks/08_v44_error_analysis_cleanlab.ipynb` [NEW] | Bước 1 + 2 (chạy local) |
| `notebooks/07_colab_frozen_extract.ipynb` [NEW] | Trích bge-m3 (+ prompt view tùy chọn) trên Colab |
| `docs/colab/HUONG_DAN_COLAB_v44.md` [NEW] | Hướng dẫn Colab từng bước |
| `notebooks/04_phobert_multitask.ipynb` [MODIFY] | Gate G0–G4, train 2 bundle, test sealed |
| `notebooks/05_*.ipynb`, `06_*.ipynb`, `experiments/R00_*.ipynb` [RERUN/MODIFY] | Đồng bộ số liệu, đo tốc độ 2 chế độ |
| `webapp/backend/app/engine.py`, `main.py` [MODIFY] | 2 chế độ, lazy-load, giới hạn 300 dòng |
| `webapp/frontend/src/{App,SinglePredictView,ExcelBatchView,types}.tsx/ts` [MODIFY] | Toggle chế độ + cảnh báo |
| `tests/test_v44_*.py`, `webapp/backend/tests/test_webapp.py` [NEW/MODIFY] | Test các task |

---

### Task 0: Nhánh, dependency, gitignore

**Files:**
- Modify: `requirements.txt`, `.gitignore`

- [ ] **Step 1:** `git checkout -b feat/v4.4-aspect-aware` (từ `main@9f9d027`).
- [ ] **Step 2:** Thêm vào `requirements.txt`: `cleanlab>=2.9.0`, `lightgbm>=4.0.0` (đang dùng nhưng chưa khai báo). Chạy `pip install "cleanlab>=2.9.0"`.
- [ ] **Step 3:** Thêm vào `.gitignore` các cache trong *Global Constraints* (`phobert_aspect_views.npz`, `bge_m3_frozen_views.npz`, `v44_oof_cache_*.npz`, `v44_aspect_oof_cache.npz`; `src_and_data*.zip` đã có).
- [ ] **Step 4:** Verify: `python -c "import cleanlab, lightgbm; print(cleanlab.__version__)"` → `2.9.x`; `python -m pytest tests -q` → toàn PASS như trước.
- [ ] **Step 5:** Commit `chore(v4.4): branch deps cleanlab+lightgbm & gitignore caches`.

---

### Task 1: Phân tích lỗi (Bước 1)

**Files:**
- Create: `src/error_analysis.py`, `tests/test_v44_error_analysis.py`, `notebooks/08_v44_error_analysis_cleanlab.ipynb` (Phần A)

**Interfaces:**
- Produces: `decompose_absa_errors(y_true: np.ndarray, y_pred: np.ndarray, slice_mask: np.ndarray | None = None) -> pd.DataFrame` — `y_*` shape `(N, 5)` giá trị `0..3`; trả 1 dòng/khía cạnh (`aspect` = `ASPECT_GROUPS[j]`) với cột `n`, `det_fn` (true>0 & pred==0), `det_fp` (true==0 & pred>0), `pol_err` (true>0 & pred>0 & khác nhau), `correct`, `f1_macro_4c`; nếu có `slice_mask` (bool `(N,)`) thêm cột `f1_macro_4c_slice` và `f1_macro_4c_rest`.

- [ ] **Step 1: Test fail**

```python
def test_decompose_counts():
    y_t = np.array([[0, 1, 3, 2, 0], [2, 0, 3, 0, 1]])
    y_p = np.array([[1, 0, 1, 2, 0], [2, 0, 3, 0, 1]])
    df = decompose_absa_errors(y_t, y_p)
    r = df.set_index('aspect')
    assert r.loc['PERF_FEAT', 'det_fp'] == 1
    assert r.loc['SCREEN_CAM', 'det_fn'] == 1
    assert r.loc['BATTERY', 'pol_err'] == 1
    assert r.loc['PRICE_SER', 'correct'] == 2
    assert int(df[['det_fn', 'det_fp', 'pol_err', 'correct']].sum(axis=1).iloc[0]) == 2

def test_decompose_slice_columns():
    y = np.zeros((4, 5), dtype=int)
    df = decompose_absa_errors(y, y, slice_mask=np.array([True, False, True, False]))
    assert {'f1_macro_4c_slice', 'f1_macro_4c_rest'} <= set(df.columns)
```

- [ ] **Step 2:** `python -m pytest tests/test_v44_error_analysis.py -v` → FAIL (`ModuleNotFoundError`).
- [ ] **Step 3:** Implement trong `src/error_analysis.py` (dùng `f1_score(y_true, y_pred, average='macro', labels=[0,1,2,3], zero_division=0)`; **đúng thứ tự tham số**).
- [ ] **Step 4:** Test → PASS.
- [ ] **Step 5: NB08 Phần A** — nạp v4.3 bundle + cache embeddings, dự đoán **`df_val` (560)** và đọc **train OOF** (`v43_oof_cache.npz`, xác suất trung bình 6 view như Task 2). **Không dùng test.** Xuất:
  - Bảng `decompose_absa_errors` cho val và OOF; slice `slice_mask = extract_domain_features(seg)[:, 5] == 1` (câu có từ đối lập).
  - Ma trận nhầm 4×4 cho `DESIGN_GEN` & `PERF_FEAT`; 20 câu val sai điển hình (có `nhưng`).
  - Lưu `data/processed/v44_error_analysis_val.csv`; markdown kết luận: tỉ trọng lỗi phát hiện vs cực tính, F1 slice đối lập vs phần còn lại (đây là bằng chứng biện minh cho Bước 3 trong báo cáo).
- [ ] **Step 6:** Commit `feat(v4.4): error decomposition module + NB08 part A`.

---

### Task 2: cleanlab → Excel review (Bước 2, phần máy)

**Files:**
- Create: `src/label_review.py`, `tests/test_v44_label_review.py`; NB08 Phần B
- Output: `data/review/cleanlab_label_review.xlsx` (commit vào repo)

**Interfaces:**
- Produces:
  - `average_oof_probs(oof: dict[str, np.ndarray], y: np.ndarray) -> np.ndarray` — nhận 6 mảng `v43_oof_cache.npz`; `oof_svc_log`/`oof_lex_log` được đổi sang xác suất bằng `ABSATemperatureScaler().fit(log, y).predict_probs(log)` (đúng như NB04 cell 12); trả trung bình `(N,5,4)`.
  - `rank_label_issues(y: np.ndarray, pred_probs: np.ndarray) -> pd.DataFrame` — với mỗi khía cạnh `j`: `cleanlab.filter.find_label_issues(labels=y[:, j], pred_probs=pred_probs[:, j, :], filter_by='prune_by_noise_rate')`. Review bị gắn cờ nếu ≥1 khía cạnh bị gắn cờ. Cột: `row` (vị trí trong df_train), `score` = `min_j pred_probs[i, j, y[i, j]]`, `flagged_aspects` (list[int]), `suggested` (list 5 int = `argmax`). Sắp `score` tăng dần.
  - `export_review_xlsx(df_train: pd.DataFrame, ranked: pd.DataFrame, pred_probs: np.ndarray, out_path: str, top_n: int = 300) -> int` — trả số dòng ghi.
  - `apply_label_review(df_train: pd.DataFrame, xlsx_path: str) -> tuple[pd.DataFrame, dict]`.
- Layout Excel (sheet `Review`): `index`, `sentence_clean`, `n_star`, `diem_nghi_ngo`; với mỗi `code` trong `ASPECT_GROUPS`: `nhan_hien_tai_{code}`, `goi_y_{code}`, `tin_cay_{code}` (xác suất gợi ý, 3 chữ số); rồi `quyet_dinh` (dropdown `giu,sua,bo`), `nhan_moi_{code}` ×5 (dropdown `ABSA_STATE_VI` = `Không có, Tiêu cực, Trung lập, Tích cực`), `ghi_chu`. Nhãn hiển thị bằng `ABSA_STATE_VI`. Ô khía cạnh bị gắn cờ tô vàng; freeze dòng tiêu đề. Sheet `HuongDan` chứa hướng dẫn 6 dòng (giữ / sửa → điền nhan_moi khía cạnh cần đổi, khía cạnh để trống = giữ nguyên / bỏ = câu rác hoặc không thể gán nhãn).
- Quy tắc `apply_label_review`: chuẩn hóa `strip().lower()` cho `quyet_dinh` và chấp nhận cả nhãn tiếng Việt (`ABSA_STATE_VI`) lẫn tiếng Anh (`ABSA_STATES`: `none/negative/neutral/positive`) không phân biệt hoa thường; lỗi → `ValueError` liệt kê **số dòng Excel** (dòng tiêu đề = 1). `sua` → ghi `absa_j` mới và cập nhật `asp_j = int(absa_j > 0)`; `bo` → xóa dòng; `giu` → không đổi. `index` phải tồn tại & duy nhất trong `df_train`. Summary keys: `n_reviewed, n_giu, n_sua, n_bo, n_label_changes, changes_per_aspect` (dict code → int).

- [ ] **Step 1: Test fail** (dữ liệu giả 6 dòng)

```python
def test_rank_flags_obvious_noise():
    y = np.zeros((200, 5), dtype=int); y[0, 2] = 3
    p = np.full((200, 5, 4), 0.02); p[..., 0] = 0.94
    r = rank_label_issues(y, p)
    assert r.iloc[0]['row'] == 0 and 2 in r.iloc[0]['flagged_aspects']

def test_export_then_apply_roundtrip(tmp_path, tiny_train):  # fixture 6 dòng có cột index, sentence_clean, n_star, absa_0..4, asp_0..4
    ...export top_n=3, mở bằng openpyxl điền: dòng 2 'giu', dòng 3 'Sua ' + nhan_moi_BATTERY=' tiêu cực ', dòng 4 'bo'
    df2, s = apply_label_review(tiny_train, path)
    assert s == {'n_reviewed': 3, 'n_giu': 1, 'n_sua': 1, 'n_bo': 1, 'n_label_changes': 1,
                 'changes_per_aspect': {'PERF_FEAT': 0, 'SCREEN_CAM': 0, 'BATTERY': 1, 'PRICE_SER': 0, 'DESIGN_GEN': 0}}
    assert len(df2) == len(tiny_train) - 1
    assert df2.loc[df2['index'] == idx_sua, 'absa_2'].item() == 1 and df2.loc[df2['index'] == idx_sua, 'asp_2'].item() == 1

def test_apply_blank_decision_raises(tmp_path, tiny_train):   # quyet_dinh trống → ValueError chứa 'dòng 2'
def test_apply_sua_without_label_raises(tmp_path, tiny_train): # 'sua' nhưng 5 nhan_moi trống → ValueError
def test_apply_unknown_index_raises(tmp_path, tiny_train):     # index không có trong train → ValueError
def test_export_has_dropdowns(tmp_path, tiny_train):           # ws.data_validations.dataValidation có list 'giu,sua,bo'
```

- [ ] **Step 2:** Chạy → FAIL.
- [ ] **Step 3:** Implement `src/label_review.py` (dùng `openpyxl.worksheet.datavalidation.DataValidation`, `PatternFill`).
- [ ] **Step 4:** Test → PASS.
- [ ] **Step 5: NB08 Phần B** — chạy trên train thật: in số review bị gắn cờ theo từng khía cạnh, phân bố `score`, xuất `data/review/cleanlab_label_review.xlsx` (300 dòng; nếu tổng gắn cờ < 300 thì xuất hết và ghi chú).
- [ ] **Step 6:** Commit `feat(v4.4): cleanlab label-issue ranking & Excel review workflow`.

> ⏸ **CHECKPOINT NGƯỜI:** báo user mở `data/review/cleanlab_label_review.xlsx`, nhóm điền `quyet_dinh` cho đủ 300 dòng rồi lưu đè cùng tên. Trong lúc chờ → làm Task 3–5 (Q10).

---

### Task 3: Chia mệnh đề & gán khía cạnh

**Files:**
- Create: `src/aspect_features.py` (phần text), `tests/test_v44_aspect_features.py`

**Interfaces:**
- Produces:
  - `LEXICONS_SEG: tuple[tuple[str, ...], ...]` = `modeling._ASPECT_LEXICONS` (dạng có `_`, cho `sentence_seg`/PhoBERT).
  - `LEXICONS_RAW: tuple[tuple[str, ...], ...]` = `tuple(tuple(labels.ASPECT_KWS[j]) for j in range(5))` (dạng có dấu cách, cho `sentence_clean`/bge-m3).
  - `split_clauses(text: str) -> list[str]`
  - `assign_clause_aspects(clauses: list[str], lexicons) -> np.ndarray` — bool `(len(clauses), 5)`.
  - `aspect_clause_texts(text: str, lexicons) -> list[str]` — đúng 5 chuỗi, `''` nếu khía cạnh không có mệnh đề.
- Quy tắc `split_clauses`: hạ chữ thường; tách tại `[.,;!?\n]` **chỉ khi** sau dấu là khoảng trắng/hết chuỗi (giữ `chụp.net`, `m.n`); tách **trước** các từ nối trong `modeling._CONTRAST_CUES` (từ nối đi theo mệnh đề sau); bỏ mệnh đề rỗng; `''`/`None`/`NaN` → `[]`; không tách bên trong `[...]`.
- Quy tắc `assign_clause_aspects`: entry có dấu cách → khớp chuỗi con có biên từ (`f' {entry} ' in f' {clause} '`), ngược lại → khớp token. Mệnh đề **không khớp khía cạnh nào thừa hưởng** khía cạnh của mệnh đề ngay trước (nếu có).

- [ ] **Step 1: Test fail**

```python
def test_split_basic():
    assert split_clauses('pin trâu , camera hơi mờ nhưng giá rẻ') == ['pin trâu', 'camera hơi mờ', 'nhưng giá rẻ']

def test_split_keeps_domains_and_pii():
    assert split_clauses('vào chụp.net xem [phone] nhé') == ['vào chụp.net xem [phone] nhé']

def test_split_empty():
    assert split_clauses('') == [] and split_clauses(None) == [] and split_clauses(float('nan')) == []

def test_assign_seg_and_inherit():
    m = assign_clause_aspects(['pin trâu', 'dùng cả ngày', 'màn_hình đẹp'], LEXICONS_SEG)
    assert m[0, 2] and m[1, 2] and m[2, 1] and not m[1, 1]

def test_assign_raw_multiword():
    m = assign_clause_aspects(['màn hình hơi tối'], LEXICONS_RAW)
    assert m[0, 1]

def test_aspect_clause_texts_no_kw():
    assert aspect_clause_texts('ừ thì vậy', LEXICONS_SEG) == ['', '', '', '', '']
```

- [ ] **Step 2:** Chạy → FAIL. **Step 3:** Implement. **Step 4:** PASS.
- [ ] **Step 5:** Commit `feat(v4.4): clause splitter & aspect assignment`.

---

### Task 4: Pooling theo mệnh đề cho encoder frozen

**Files:**
- Modify: `src/aspect_features.py`, `src/modeling.py:411-520` (thêm method)
- Test: `tests/test_v44_aspect_features.py`

**Interfaces:**
- Consumes: `split_clauses`, `assign_clause_aspects` (Task 3).
- Produces:
  - `extract_aspect_pooled(tokenizer, encoder, texts: list[str], lexicons, max_len: int = 128, batch_size: int = 32, progress_every: int = 0) -> dict[str, np.ndarray]` — keys: `mean`, `max`, `cls` `(N, d)` L2-norm; `aspect` `(N, 5, d)` L2-norm theo hàng, **0 khi mask False**; `aspect_mask` `(N, 5)` bool.
  - `class FrozenEncoder(model_name: str, max_len: int = 128, lexicons=LEXICONS_RAW)` với `.extract_aspect(texts, batch_size=32, progress_every=0) -> dict` (dùng `AutoModel.from_pretrained(..., add_pooling_layer=False)` nếu hỗ trợ, freeze + `eval()`; `.dim` = `hidden_size`).
  - `FrozenPhoBertExtractor.extract_aspect(texts, batch_size=32, progress_every=0) -> dict` gọi `extract_aspect_pooled(self.tokenizer, self.encoder, texts, LEXICONS_SEG, self.max_len, ...)`.
- Thuật toán (không suy ra được từ chữ ký nên ghi rõ): với mỗi text → `split_clauses` → `ids = [cls_id] + concat(tokenizer(clause, add_special_tokens=False).input_ids) + [sep_id]`, ghi span `[start, end)` của từng mệnh đề; cắt còn `max_len` (giữ `sep` cuối), span bị cắt thì kẹp lại, span rỗng sau khi cắt → bỏ. Pad bằng `pad_token_id`, 1 forward cho cả batch, `mean`/`max` trên token thật (trừ cls/sep), `cls` = vị trí 0, `aspect[j]` = mean `last_hidden_state` trên hợp các span thuộc khía cạnh `j`. Text không có mệnh đề → chỉ `[cls, sep]`.

- [ ] **Step 1: Test fail** (dùng PhoBERT đã cache local; đánh dấu `@pytest.mark.slow` nếu suite có marker, không thì để thường — 3 câu, <30s)

```python
def test_phobert_extract_aspect_shapes_and_frozen(pho):  # fixture module-scope FrozenPhoBertExtractor(warmup=False)
    out = pho.extract_aspect(['pin trâu , màn_hình đẹp', '', 'ừ thì vậy'])
    assert out['aspect'].shape == (3, 5, 768) and out['aspect_mask'].shape == (3, 5)
    assert out['aspect_mask'][0, 2] and out['aspect_mask'][0, 1] and not out['aspect_mask'][1].any()
    assert np.allclose(out['aspect'][1], 0) and np.isfinite(out['aspect']).all()
    assert not any(p.requires_grad for p in pho.encoder.parameters())

def test_phobert_global_mean_matches_v43(pho):  # cùng token hóa → global mean ≈ extract(pooling='mean_last1')
    t = ['máy dùng mượt , pin trâu nhưng camera hơi mờ']
    a = pho.extract_aspect(t)['mean'][0]; b = pho.extract(t, pooling='mean_last1')[0]
    assert float(a @ b) > 0.98

def test_long_text_truncation_safe(pho):
    out = pho.extract_aspect(['pin trâu , ' * 200 + 'màn_hình đẹp'])
    assert out['aspect_mask'][0, 2] and not out['aspect_mask'][0, 1]
```

> Ghi chú cho người thực thi: `test_phobert_global_mean_matches_v43` dùng ngưỡng 0.98 vì `extract` cũ tính mean **có** cls/sep; nếu < 0.98 thì kiểm tra lại token hóa thay vì hạ ngưỡng.

- [ ] **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS + `python -m pytest tests -q` toàn PASS.
- [ ] **Step 5:** Commit `feat(v4.4): frozen clause-aware aspect pooling for any HF encoder`.

---

### Task 5: Notebook Colab + hướng dẫn + cache PhoBERT

**Files:**
- Create: `notebooks/07_colab_frozen_extract.ipynb`, `docs/colab/HUONG_DAN_COLAB_v44.md`
- Modify: `src/aspect_features.py` (loader)

**Interfaces:**
- Produces:
  - `save_views_npz(path: str, views_by_split: dict[str, dict[str, np.ndarray]], index_by_split: dict[str, np.ndarray]) -> None` — key dạng `{split}_{view}` (float16 cho embedding, bool cho mask) + `{split}_index` (cột `index` của CSV).
  - `load_views_npz(path: str, df_by_split: dict[str, pd.DataFrame]) -> dict[str, dict[str, np.ndarray]]` — căn theo cột `index` (để train đã `bo` dòng vẫn khớp); `ValueError` nếu thiếu `index` nào.
  - Cache: `data/processed/phobert_aspect_views.npz` (views `aspect`, `aspect_mask`, `mean`, `max`), `data/processed/bge_m3_frozen_views.npz` (views `cls`, `mean`, `aspect`, `aspect_mask`).
- Notebook Colab (chạy được độc lập, mỗi cell có markdown tiếng Việt):
  1. `RUN_BGE = True`, `RUN_PHOBERT = False`, `RUN_PROMPT_VIEWS = False`, `DRIVE_DIR = '/content/drive/MyDrive/VoC_v44'`.
  2. Mount Drive, unzip `src_and_data_v44.zip` vào `/content/voc`, `sys.path.insert(0, '/content/voc')`.
  3. `pip install -q "transformers>=4.30" "scikit-learn>=1.2"` (Colab có sẵn torch).
  4. Kiểm `sha256(','.join(map(str, sorted(train['index']))))[:16] == 'ad1b0833a88851e2'`, kích thước `7762/1110/2224`, `torch.cuda.is_available()`.
  5. bge-m3: `FrozenEncoder('BAAI/bge-m3', max_len=128, lexicons=LEXICONS_RAW).to('cuda')` trên `sentence_clean.str.lower()`; **lưu từng split ngay khi xong** (chống đứt phiên) rồi gộp `bge_m3_frozen_views.npz` vào `DRIVE_DIR`.
  6. (tùy chọn) PhoBERT aspect trên `sentence_seg`.
  7. (Task 8) prompt views khi `RUN_PROMPT_VIEWS = True`.
  8. In assert shape + thời gian từng phần.
- `FrozenEncoder`/`extract_aspect_pooled` phải chạy được trên CUDA: thêm tham số `device: str = 'cpu'` vào `FrozenEncoder.__init__` và chuyển batch sang `encoder.device`.
- `HUONG_DAN_COLAB_v44.md` (tiếng Việt, từng bước có lệnh copy-paste):
  1. Đóng gói ở máy: `Compress-Archive -Path src, data/processed/train_clean.csv, data/processed/dev_clean.csv, data/processed/test_clean.csv -DestinationPath src_and_data_v44.zip -Force`.
  2. Tạo thư mục Drive `MyDrive/VoC_v44/`, upload zip.
  3. Colab → *File → Upload notebook* → chọn `notebooks/07_colab_frozen_extract.ipynb`.
  4. *Runtime → Change runtime type → T4 GPU*.
  5. Sửa cờ ở cell 1, *Runtime → Run all*, cấp quyền Drive.
  6. Tải `bge_m3_frozen_views.npz` (và `*_prompt_views.npz` nếu có) về `d:\E-commerce\data\processed\`.
  7. Kiểm ở máy: `python -c "from src.aspect_features import load_views_npz; ..."` (lệnh đầy đủ in shape).
  8. Xử lý sự cố: đứt phiên (chạy lại, split đã lưu sẽ được bỏ qua), hết GPU quota (đợi hoặc chạy CPU Colab), lỗi hash (zip nhầm file).
  - Thời gian ước tính T4: bge-m3 ~5–15 phút; prompt views ~30–60 phút.

- [ ] **Step 1: Test fail** — `test_views_npz_roundtrip_aligns_by_index`: lưu 3 split giả, xóa 1 dòng train trong df, `load_views_npz` trả đúng hàng còn lại; thiếu `index` → `ValueError`.
- [ ] **Step 2:** FAIL → **Step 3:** Implement → **Step 4:** PASS.
- [ ] **Step 5:** Tạo notebook + hướng dẫn; chạy thử cell 2–4 local bằng cách đặt `DRIVE_DIR` thành thư mục tạm (bỏ qua mount) để chắc notebook không lỗi cú pháp/đường dẫn.
- [ ] **Step 6:** Trích PhoBERT aspect **local** (CPU, ~12–15 phút, chạy nền) → `phobert_aspect_views.npz`; in tỉ lệ review có `aspect_mask` cho từng khía cạnh so với tỉ lệ nhãn ≠ None (báo user nếu độ phủ một khía cạnh < 60%).
- [ ] **Step 7:** Commit `feat(v4.4): Colab frozen extraction notebook + Vietnamese Colab guide`.

> ⏸ **CHECKPOINT COLAB:** user chạy notebook theo hướng dẫn, đặt `bge_m3_frozen_views.npz` vào `data/processed/`.

---

### Task 6: Áp nhãn review & gate G0/G1

**Files:**
- Modify: `notebooks/04_phobert_multitask.ipynb` (cell 1–3, 12)
- Output: `data/processed/train_clean_reviewed.csv`, `data/review/cleanlab_label_review.xlsx` (bản đã điền)

**Interfaces:**
- Consumes: `apply_label_review` (Task 2).
- Produces (biến notebook dùng ở Task 7): `LABEL_TAG ∈ {'orig','reviewed'}`, `train_keep_mask` (bool theo `train_clean.csv` gốc), `df_gates` (DataFrame `gate, config, val_absa_macro_f1, delta, kept`).

- [ ] **Step 1:** `apply_label_review(train_clean, xlsx)` → in summary, lưu `train_clean_reviewed.csv`; assert `dev/test` không bị đọc/ghi trong bước này.
- [ ] **Step 2:** Refactor cell 12 của NB04: phần huấn luyện 6 view OOF + meta + calib thành hàm notebook `run_stack(label_tag, extra_views: dict) -> dict` (trả `p_val`, `p_cal`, model, temps). Cache OOF `v44_oof_cache_{label_tag}.npz`. Mọi mảng train (cache embeddings v4.3, TF-IDF, domain) lọc bằng `train_keep_mask`.
- [ ] **Step 3: G0** — `run_stack('orig', {})` phải tái lập Val `0.7847 ± 0.001` (sanity; lệch hơn → dừng, báo user).
- [ ] **Step 4: G1** — `run_stack('reviewed', {})`; `kept = delta ≥ 0.003`; nếu không qua → `LABEL_TAG = 'orig'` cho các bước sau và ghi lý do.
- [ ] **Step 5:** Commit `feat(v4.4): apply group label review & gates G0/G1`.

---

### Task 7: View khía cạnh + bundle `stacking_v44` (gate G2/G3)

**Files:**
- Modify: `src/aspect_features.py`, `src/modeling.py:697-834`, `notebooks/04_phobert_multitask.ipynb`
- Test: `tests/test_v44_aspect_features.py`, `tests/test_v44_bundle.py`

**Interfaces:**
- Consumes: Task 4/5 cache, Task 6 `run_stack`.
- Produces:
  - `build_aspect_view(j: int, aspect_emb: np.ndarray, aspect_mask: np.ndarray, X_global: np.ndarray, X_clause_tfidf_j, X_domain: np.ndarray, emb_weight: float = 1.2, domain_weight: float = 0.4) -> scipy.sparse.csr_matrix` — ghép `[aspect_emb[:, j]·w, aspect_mask[:, j:j+1], X_global, X_clause_tfidf_j, X_domain·dw]`.
  - Level-1 view mới (mỗi view = 5 `LogisticRegression(C ∈ {0.5,1.0,2.0} chọn trên df_val, class_weight=make_w(...,0.5), max_iter=1000)`, OOF 5-fold cùng `skf`/`strat_key` với 6 view cũ):
    - `pho_aspect`: `aspect_emb` = PhoBERT aspect, `X_global` = PhoBERT `mean`, `X_clause_tfidf_j` = `word_vec.transform(clause_texts_seg[:, j])`.
    - `bge_sem`: `LogisticRegression` trên `hstack[bge cls, bge mean]`.
    - `bge_aspect`: như `pho_aspect` nhưng dùng bge-m3 aspect/mean; clause TF-IDF giữ nguyên `word_vec` trên `clause_texts_seg`.
  - Bundle `stacking_v44` = mọi key của `stacking_v43` + `mode: 'fast'|'accurate'`, `l1_order: list[str]` (thứ tự block meta, ví dụ `['lr','svc','h2','gbdt','sem','lex','pho_aspect']`), `l1_pho_aspect`, `pho_aspect_cfg: {'emb_weight','domain_weight'}`; 🎯 thêm `bge_model_name='BAAI/bge-m3'`, `bge_max_len=128`, `l1_bge_sem`, `l1_bge_aspect`.
  - `load_phobert_ml_bundle(bundle_path, extractor=None, warmup=True)` — với `stacking_v44` & `mode=='accurate'` thì nạp thêm `out['bge'] = FrozenEncoder(bundle['bge_model_name'], bundle['bge_max_len'], LEXICONS_RAW)`.
  - `predict_phobert_ml_probs(bundle, seg_texts, batch_size=32, precomputed_emb=None, clean_texts: list[str] | None = None)` — nhánh `stacking_v44`: **1 forward PhoBERT** qua `extractor.extract_aspect(seg_texts)` lấy `mean`+`max` (= `mean_max` của v4.3) và `aspect`; 🎯 thêm 1 forward bge-m3 trên `[t.lower() for t in clean_texts]`; `clean_texts is None` khi `mode=='accurate'` → `ValueError`. Nhánh `stacking_v43` & cũ giữ nguyên.

- [ ] **Step 1: Test fail**

```python
def test_build_aspect_view_shape():
    X = build_aspect_view(2, np.ones((4, 5, 8)), np.ones((4, 5), bool), np.ones((4, 8)), csr_matrix(np.ones((4, 3))), np.ones((4, 30)))
    assert X.shape == (4, 8 + 1 + 8 + 3 + 30)

def test_v44_fast_bundle_predicts(tmp_path):     # bundle tí hon fit trên 40 câu giả, joblib.dump → load → predict 2 câu
    probs, pred = predict_phobert_ml_probs(load_phobert_ml_bundle(p, extractor=pho), ['pin trâu', ''])
    assert probs.shape == (2, 5, 4) and np.allclose(probs.sum(-1), 1, atol=1e-6) and pred.shape == (2, 5)

def test_v44_accurate_requires_clean_texts(...):  # mode='accurate' & clean_texts=None → ValueError
def test_v43_bundle_path_unchanged(...):           # bundle 'stacking_v43' tí hon vẫn predict như trước
```

- [ ] **Step 2:** FAIL → **Step 3:** Implement → **Step 4:** PASS.
- [ ] **Step 5: G2 (⚡)** — `run_stack(LABEL_TAG, {'pho_aspect': ...})`; giữ nếu `Δ ≥ 0.003` so với bước đã giữ trước đó. Đây là ứng viên ⚡ Nhanh.
- [ ] **Step 6: G3 (🎯)** — thêm `bge_sem` + `bge_aspect`; giữ từng view theo gate (thêm lần lượt `bge_sem` rồi `bge_aspect`). Đây là ứng viên 🎯.
- [ ] **Step 7:** Calib riêng từng bundle trên `df_calib` (`ABSATemperatureScaler` + `tune_absa_calib_threshold(review_budget=0.15)`), lưu `models/phobert_ml_absa_v4.pkl` (⚡) và `models/phobert_ml_absa_v44_accurate.pkl` (🎯), `models/phobert_absa_v4/calibration.json` (⚡) + `calibration_accurate.json` (🎯). Ghi `df_gates`.
- [ ] **Step 8: Quyết định Q8** — nếu `best_val_accurate < 0.7947` → sang Task 8; ngược lại bỏ Task 8 (đánh `skipped` và ghi lý do vào `df_gates`). **Báo user kết quả G0–G3 ngay lúc này.**
- [ ] **Step 9:** Commit `feat(v4.4): clause-aware PhoBERT/bge-m3 L1 views & stacking_v44 bundles`.

---

### Task 8 (có điều kiện): Aspect-prompt views trên Colab (gate G4)

**Files:**
- Modify: `src/aspect_features.py`, `notebooks/07_colab_frozen_extract.ipynb`, `docs/colab/HUONG_DAN_COLAB_v44.md`, NB04, `src/modeling.py` (predict nhánh prompt)

**Interfaces:**
- Produces:
  - `ASPECT_PROMPTS_RAW = ('hiệu năng và tính năng', 'màn hình và camera', 'pin và sạc', 'giá cả và dịch vụ', 'thiết kế và tổng thể')`; `ASPECT_PROMPTS_SEG` = cùng nội dung dạng có `_` (`hiệu_năng và tính_năng`, ...).
  - `extract_aspect_prompt(tokenizer, encoder, texts, prompts, max_len=160, batch_size=32) -> np.ndarray` `(N, 5, d)` — input là cặp `tokenizer(prompt_j, text, truncation='only_second')`, vector = mean `last_hidden_state` **chỉ trên token của text** (dùng `token_type`/vị trí sep để tách), L2-norm.
  - View `pho_prompt` / `bge_prompt`: per-aspect `LogisticRegression` trên `hstack[prompt_emb[:, j], X_domain·0.4]`; bundle thêm `l1_pho_prompt`, `l1_bge_prompt`, `prompt_max_len`.
- [ ] **Step 1:** Test fail `test_prompt_shapes_and_text_only_pooling` (PhoBERT, 2 câu: shape `(2,5,768)`, hữu hạn, 2 prompt khác nhau → vector khác nhau `cos < 0.9999`). **Step 2–4:** FAIL → implement → PASS.
- [ ] **Step 5:** Cập nhật notebook Colab (`RUN_PROMPT_VIEWS=True` chạy cả PhoBERT & bge-m3, lưu `pho_prompt_views.npz`, `bge_prompt_views.npz`) + mục hướng dẫn. ⏸ user chạy Colab.
- [ ] **Step 6: G4** — thêm `pho_prompt` vào ⚡ (chỉ giữ nếu qua gate **và** ms/dòng ⚡ đo ở NB06 ≤ 400; không thì chỉ thêm vào 🎯), `bge_prompt` vào 🎯. Lưu lại bundle + `df_gates`.
- [ ] **Step 7:** Commit `feat(v4.4): aspect-prompt frozen views (Colab) & gate G4`.

---

### Task 9: Test sealed 1 lần + đồng bộ NB04–06, R00

**Files:**
- Modify: NB04 §7–9, `notebooks/05_shap_and_actionable_insights.ipynb`, `notebooks/06_excel_auto_detector.ipynb`, `experiments/R00_tong_hop_thuc_nghiem.ipynb`, `models/model_metadata.json`

- [ ] **Step 1:** NB04 §7 thêm `assert GATES_FROZEN` (gán `True` cuối Task 7/8) rồi đánh giá **cả ⚡ và 🎯 đúng 1 lần** trên test: ABSA Macro/Micro F1, Mean 4-class, per-aspect, exact-match 5/5, Silent Complaint (3-class + Cao F1), ECE, needs-review precision/flag-rate, paired bootstrap CI vs Baseline và vs v4.3 (đọc `test_pred_phobert.csv` cũ **trước khi** ghi đè → lưu `test_pred_phobert_v43.csv`).
- [ ] **Step 2:** `model_metadata.json`: field top-level = 🎯 (kết quả chính); thêm `modes: {fast: {...}, accurate: {...}}` (metrics, `ms_per_row`, `ram_mb`, `bundle`), `v44_gates` (= `df_gates`), `label_review` (summary Task 6). Ghi bằng `json.dumps(..., allow_nan=False)`.
- [ ] **Step 3:** Rerun NB05 (SHAP surrogate trên dự đoán 🎯), NB06 (10 file Excel bẩn ở ⚡; file ≤300 dòng thêm 🎯; đo `ms_per_row` cả 2 chế độ trên 25 câu → ghi vào metadata), R00.
- [ ] **Step 4:** Verify: `jupyter nbconvert --to notebook --execute --inplace` cho NB04/05/06/R00 exit `0`; `python -c "import json;json.load(open('models/model_metadata.json'))"` OK.
- [ ] **Step 5:** Commit `feat(v4.4): sealed test eval both modes & sync NB05/06/R00`.

> Nếu 🎯 **không** vượt v4.3 trên val ở Task 7/8 (mọi gate fail): dừng Task 9–12, chỉ giữ NB08/NB07 + `df_gates` làm phụ lục "thí nghiệm âm tính", hỏi user trước khi làm tiếp (Q5).

---

### Task 10: Backend 2 chế độ

**Files:**
- Modify: `webapp/backend/app/engine.py`, `webapp/backend/app/main.py`
- Test: `webapp/backend/tests/test_webapp.py`

**Interfaces:**
- Produces:
  - `engine.ACCURATE_BUNDLE_PATH = MODELS_DIR / "phobert_ml_absa_v44_accurate.pkl"`, `engine.ACCURATE_MAX_EXCEL_ROWS = 300`.
  - `VoCEngine.get_accurate_bundle() -> dict` — lazy-load dưới `self._accurate_lock` (double-checked), tái dùng `self.phobert_bundle['extractor']`; file thiếu → `ValueError("Chưa có model Chính xác (v4.4). Vui lòng dùng chế độ Nhanh.")`.
  - `predict_one(text, star_rating=None, force_fallback=False, mode: str = "fast")`; `analyze_excel_file(file_path, orig_filename, force_fallback=False, max_wait_sec=60.0, mode: str = "fast")`. Kết quả thêm `"mode"`.
  - 🎯 Excel: kiểm `n_rows > 300` **trước khi** nạp model → `ValueError("Chế độ Chính xác chỉ hỗ trợ tối đa 300 dòng (file có {n} dòng). Vui lòng dùng chế độ Nhanh hoặc chia nhỏ file.")`; 🎯 bỏ qua cơ chế fallback theo `max_wait_sec`.
  - Với bundle `stacking_v44`, engine gọi `predict_phobert_ml_probs(bundle, seg_texts, clean_texts=cleaned_texts)` dưới `_infer_lock` (không dùng `precomputed_emb`); probe thời gian ⚡ = đo predict 8 dòng đầu.
  - `PredictRequest.mode: Literal["fast", "accurate"] = "fast"`; `/api/predict` bọc `try/except ValueError` → `HTTPException(400, detail=str(exc))`; `/api/excel/analyze` thêm `mode: str = Form(default="fast")`, khác `{"fast","accurate"}` → 400; `ValueError` → 400 như hiện tại.
  - `/api/health` thêm `"modes": {"fast": {"available": bool, "model": str, "ms_per_row": float|None}, "accurate": {"available": bool, "loaded": bool, "max_excel_rows": 300, "ms_per_row": float|None}}` (`ms_per_row` lấy từ `metadata['modes']`).
  - Bỏ fallback hardcode `0.5057` ở `engine.py:143` → đọc từ metadata, mặc định `0.5`.
- [ ] **Step 1: Test fail**

```python
def test_predict_invalid_mode_422(client):   # mode='turbo' → 422
def test_predict_accurate_unavailable_400(client, monkeypatch):  # ACCURATE_BUNDLE_PATH → tmp không tồn tại → 400 chứa 'Chính xác'
def test_excel_accurate_row_cap_400(client, tmp_path):  # file 301 dòng, mode='accurate' → 400 chứa '300 dòng'; model KHÔNG bị nạp
def test_excel_invalid_mode_400(client):
def test_health_has_modes(client):           # 'modes' có 'fast','accurate', max_excel_rows == 300
def test_accurate_lazy_load_once(monkeypatch):  # 8 thread gọi get_accurate_bundle với loader giả đếm → đếm == 1
def test_predict_fast_default_mode(client):  # không gửi mode → resp['mode'] == 'fast'
```

- [ ] **Step 2:** FAIL → **Step 3:** Implement → **Step 4:** `python -m pytest webapp/backend/tests/test_webapp.py -q` PASS.
- [ ] **Step 5:** Commit `feat(webapp): fast/accurate modes with lazy-loaded v4.4 accurate bundle`.

---

### Task 11: Frontend toggle + build

**Files:**
- Modify: `webapp/frontend/src/types.ts`, `App.tsx`, `SinglePredictView.tsx`, `ExcelBatchView.tsx`

**Interfaces:**
- `types.ts`: `export type InferenceMode = 'fast' | 'accurate'`; `HealthResponse.modes` đúng schema Task 10; `PredictResponse.mode`.
- `App.tsx`: state `mode` (mặc định `'fast'`) truyền props `mode`, `onModeChange`, `health` xuống 2 view; toggle 2 nút "⚡ Nhanh" / "🎯 Chính xác" (nút 🎯 `disabled` + tooltip khi `!health.modes.accurate.available`), giữ phong cách Liquid-Glass hiện có, có `aria-pressed`.
- `SinglePredictView`: gửi `mode` trong body; khi 🎯 và `!loaded` hiện "Lần đầu dùng chế độ Chính xác sẽ mất thêm thời gian nạp model…"; hiển thị `mode` + `latency_ms` ở kết quả.
- `ExcelBatchView`: gửi `mode` trong FormData; khi 🎯 hiện cảnh báo "Tối đa 300 dòng · ước tính ≈ {ms_per_row}/dòng"; hiển thị lỗi 400 từ server nguyên văn.
- [ ] **Step 1:** Implement. **Step 2:** `cd webapp/frontend; npm run build` → 0 lỗi TypeScript.
- [ ] **Step 3:** Smoke tay: `uvicorn` `:8000`, đổi chế độ ở cả 2 trang, thử file mẫu >300 dòng ở 🎯 thấy thông báo lỗi (browser subagent, flash).
- [ ] **Step 4:** Commit `feat(frontend): fast/accurate mode toggle & accurate-mode warnings`.

---

### Task 12: Báo cáo, README, kiểm tra cuối, commit

**Files:**
- Modify: `README.md`, `baocao/Bao_Cao_Tuan5_VoC_Insight_v4.{docx,md}`, `baocao/Kich_Ban_Thuyet_Trinh_10_Phut_VoC_Insight_v4.docx`, `baocao/Cam_Nang_Bao_Ve_Va_Demo_5p_VoC_Insight.md`, `tests/test_v4_release_checks.py` (ngưỡng số liệu mới), artifact `walkthrough.md`
- Scratch: `scratch/build_baocao_tuan5.py`, `scratch/build_10min_script.py`

- [ ] **Step 1:** Báo cáo thêm: mục Phân tích lỗi (Task 1), Quy trình sửa nhãn cleanlab + review tay (bảng summary, ví dụ 5 câu sửa), Đặc trưng theo mệnh đề (sơ đồ + ví dụ "pin trâu nhưng camera mờ"), bảng gate G0–G4, bảng trade-off ⚡/🎯 (F1, ms/dòng, RAM), khẳng định luật môn (encoder frozen, dự đoán ML). Mọi số đọc từ `model_metadata.json`, không gõ tay.
- [ ] **Step 2:** Quét số cũ: `Select-String -Path README.md,baocao/*.md -Pattern '0\.7748|0\.7097'` chỉ còn xuất hiện ở ngữ cảnh "v4.3 (phiên bản trước)".
- [ ] **Step 3:** Verify toàn bộ: `python -m pytest webapp/backend/tests/test_webapp.py tests -q` → 0 fail; `npm run build` OK; live `:8000` `/api/health` có `modes`, `/api/predict` cả 2 chế độ 200.
- [ ] **Step 4:** Cập nhật `walkthrough.md`; commit `docs(v4.4): sync report, slides, defense guide & README`; báo user để merge vào `main` & push (push vẫn cần user xử lý TLS như lần trước).

---

## Verification Plan

### Automated Tests
- `python -m pytest tests/test_v44_error_analysis.py tests/test_v44_label_review.py tests/test_v44_aspect_features.py tests/test_v44_bundle.py -v`
- `python -m pytest webapp/backend/tests/test_webapp.py tests -q` (toàn suite, 0 fail)
- `cd webapp/frontend; npm run build`
- `jupyter nbconvert --to notebook --execute --inplace` cho NB04, NB05, NB06, NB08, R00 (exit 0)

### Manual Verification
- Nhóm review đủ 300 dòng Excel (Task 2 checkpoint).
- User chạy Colab theo `docs/colab/HUONG_DAN_COLAB_v44.md` và đặt `.npz` đúng chỗ (Task 5/8 checkpoint).
- Mở web app: đổi ⚡/🎯 ở trang Dự đoán và Excel, kiểm thông báo giới hạn 300 dòng.
