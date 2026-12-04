# Cẩm Nang Hiểu Sâu Nghiên Cứu, Demo 5 Phút & Phản Biện — VoC-Insight v4.3 (Frozen PhoBERT + 6-View Cross-Aspect ML Stacking)

> Tài liệu này được soạn bám sát **100% mã nguồn, chỉ số cell notebook và số liệu thực nghiệm thật** trong dự án `d:\E-commerce` (`models/model_metadata.json`, `src/`, `notebooks/00..06`, `webapp/`). Đọc hết một lượt là bạn nắm trọn toàn bộ nghiên cứu của nhóm theo **đúng chuẩn môn Máy học (0 fine-tune Deep Learning)** và tự tin trả lời mọi câu hỏi xoáy khi bảo vệ.

---

## PHẦN 1. BỨC TRANH LỚN: NHÓM MÌNH THỰC SỰ ĐÃ LÀM ĐƯỢC GÌ?

### 1.1. Bài toán thực tế nhóm giải quyết (3 nỗi đau của TMĐT Việt Nam)
Khi bán điện thoại trên Shopee, Tiki, Lazada, Thế Giới Di Động..., doanh nghiệp nhận hàng nghìn bình luận mỗi ngày nhưng gặp 3 vấn đề lớn:
1. **Một câu bình luận vừa khen vừa chê nhiều bộ phận khác nhau** (ví dụ: *"Giao hàng nhanh 5 sao, màn hình đẹp nhưng pin tụt nhanh và chơi game nóng máy"*). Nếu chỉ phân loại cả câu thành 1 nhãn cảm xúc chung (`Tích cực` hoặc `Tiêu cực`), bộ phận kỹ thuật không biết khách đang chê **Pin**, **Hiệu năng**, hay **Hậu mãi**.
2. **Khiếu nại ngầm (Silent Complaints):** Nhiều khách Việt rất "dễ tính", vẫn bấm **4–5 sao** vì shop giao nhanh hoặc lấy xu, nhưng trong nội dung lại phàn nàn lỗi nghiêm trọng (pin hao, sập nguồn, nóng máy). Nếu doanh nghiệp chỉ lọc đánh giá 1–2 sao để chăm sóc khách hàng sẽ bỏ sót hàng trăm ca lỗi sản phẩm.
3. **Dữ liệu doanh nghiệp ngoài đời rất "bẩn" và chứa thông tin cá nhân (PII):** File xuất từ các sàn/ERP thường sai mã hóa (UTF-16, BOM), bị chèn dòng banner tiêu đề lệch, gộp ô (merged cells), lặp dòng tiêu đề giữa trang, thậm chí là file HTML đổi đuôi thành `.xls`, lại chứa SĐT, mã đơn hàng, tên khách, địa chỉ.

### 1.2. Luồng nghiên cứu & kỹ thuật trọn vẹn từ đầu đến cuối (End-to-End)

```text
UIT-ViSFD gốc (11,122 review điện thoại)
   │
   ▼ [NB00 + src/labels.py]
Quy đổi 11 khía cạnh gốc ──► Ma trận True ABSA 5×4 (5 nhóm khía cạnh × 4 trạng thái: 0=Không có, 1=Tiêu cực, 2=Trung lập, 3=Tích cực)
(TUYỆT ĐỐI KHÔNG đọc cột n_star để gán nhãn!)
   │
   ▼ [NB01 + src/text_cleaner.py]
Làm sạch 7 bước (NFC → Emoji → Ẩn danh PII → Rút gọn kéo dài → Teencode → Khôi phục [PHONE]... → Tách từ pyvi)
+ Chống Data Leakage 3 tầng (Dedup nội bộ + Xóa trùng chéo + Lọc Near-Dup cosine ≥ 0.90 + khóa SHA-256)
   │  Kết quả: Train 7,762 | Dev 1,110 (chia 3 tập: Eyeball 250 / Calib 300 / Val 560) | Test 2,224 (niêm phong)
   │
   ├──► [NB03] Baseline TF-IDF + LogisticRegression(C=2.0) ──► Test ABSA Macro-F1 = 0.7461 (Mean 4-cls = 0.6947)
   │
   ├──► [NB04 + src/modeling.py] Frozen PhoBERT Feature Extractor + 6-View Cross-Aspect ML Stacking (True ABSA 5×4)
   │      • Đóng băng 100% vinai/phobert-base-v2 (requires_grad=False, 0 fine-tune) → trích 1,536d (mean_last1 + max_last1)
   │      • Ghép Word TF-IDF (20k) + Char-WB TF-IDF (30k) + 30 Domain Features → Rich Hybrid 51,566d; đấu loại 6 họ ML trên df_val
   │      • 5-fold OOF Stacking bên trong df_train (6 góc nhìn Level-1 → Level-2 Cross-Aspect Logit Meta C=0.1, power=0.25)
   │      • Hiệu chuẩn 1 tầng thuần trên df_calib (300 câu) ──► Ngưỡng τ_conf = 0.4579 (ECE = 0.0106–0.0404)
   │      • Thắng cuộc: 6-View Cross-Aspect ML Stacking ──► Test ABSA Macro-F1 = 0.7748 (+0.0287 vs Baseline, CI 95% [+0.0201, +0.0368])
   │
   ├──► [NB05] Giải thích XAI (Linear SHAP Fidelity 87.88% + Occlusion [UNK] trên Frozen PhoBERT + ML Stacking)
   │           & Gom 5 cụm Actionable Insights (từ khóa Log-odds + DF≥5) ──► actionable_insights.csv
   │
   ├──► [NB06 + src/excel_ingestion.py] Đọc 10/10 file Excel/CSV bẩn (Magic Bytes, Unmerge, PII, Formula Injection)
   │           + Dynamic CPU Speed Router (≤ 60s chạy FrozenPhoBERT_ML_Stacking ~118.2 ms/câu, vượt ngưỡng fallback Baseline)
   │
   └──► [webapp/] Web Demo nghiên cứu (1 server FastAPI :8000 phục vụ API + bản build tĩnh React/Vite Liquid Glass)
```

### 1.3. Tại sao nhóm tách 4 file lõi trong `src/`? (Điểm cộng lớn về tư duy kỹ sư)
Thay vì copy-paste code xử lý văn bản và hậu xử lý vào từng notebook rồi viết lại một bản khác cho Web App (rất dễ gây lỗi lệch kết quả giữa lúc train và lúc chạy thật — gọi là **Training-Serving Skew**), nhóm gom toàn bộ logic lõi vào 4 module dùng chung trong `src/`:
- `src/text_cleaner.py`: Làm sạch 7 bước, ẩn danh PII, tách từ `pyvi` có `threading.Lock()`, lọc câu rác `check_no_content()`.
- `src/labels.py`: Giải mã nhãn UIT-ViSFD 5×4, tính bộ chỉ số `compute_absa_metrics`, `compute_paired_bootstrap_ci`, lọc trùng gần `dedup_remove_train_neardup`, phân loại Khiếu nại ngầm `classify_silent_complaint_levels`, và hậu xử lý dùng chung `build_absa_postprocess`.
- `src/modeling.py`: Chia Dev 3 phần `split_dev_three_way`, bộ trích xuất đóng băng `FrozenPhoBertExtractor` (`requires_grad=False`, `add_pooling_layer=False`), `build_hybrid_features`, khởi tạo tĩnh embedding ngữ nghĩa cho PII `init_semantic_pii_embeddings`, `ABSATemperatureScaler`, `tune_absa_calib_threshold`, và nạp/suy diễn gói ML `load_phobert_ml_bundle` / `predict_phobert_ml_probs`.
- `src/excel_ingestion.py`: Đọc file bằng Magic Bytes `read_any_file`, chống Zip-Bomb, chọn sheet, dò dòng tiêu đề, unmerge đúng vùng ô gộp, dò cột text/sao, che PII dạng bảng `mask_tabular_pii`, chống Formula Injection `sanitize_excel_dataframe`.

### 1.4. 8 con số vàng cần nhớ nằm lòng (100% từ `models/model_metadata.json` & `NB04`–`NB05`)

| Chỉ số | Giá trị chính xác (`v4.3`) | Ý nghĩa để nói ngắn trước hội đồng |
| :--- | :---: | :--- |
| **Kích thước tập sạch** | `7,762 / 1,110 / 2,224` | Train / Dev (`250 eyeball + 300 calib + 560 val`) / Test (`0` câu trùng chéo; sạch `99.8%` dính dấu câu & `0` chấm lặp) |
| **ABSA Macro-F1 (Test)** | **`0.7748`** vs `0.7461` | 6-View Cross-Aspect ML Stacking vượt Baseline **`+0.0287`** (Bootstrap 95% CI `[+0.0201, +0.0368]`) |
| **Mean 4-Class Macro-F1** | **`0.7097`** vs `0.6947` | Vượt Baseline trên **cả 5/5 nhóm khía cạnh** (`+0.0150`; trên Val nhảy lên `0.7239`) |
| **Review Exact-Match (5/5)** | **`43.48%`** | Tỉ lệ review mà mô hình ML đoán đúng *đồng thời cả 5 khía cạnh* trên tập Test (`+1.62%` vs v4.2) |
| **Calibration (ECE & $\tau$)** | `ECE = 0.0106–0.0404`, `τ = 0.4579` | Hiệu chuẩn 1 tầng thuần trên `df_calib`; cờ 18.39% ca khó bắt trúng lỗi **`82.64%`** (`BATTERY ECE = 0.0106`) |
| **Khiếu nại ngầm 4–5★ (Test)** | Macro F1 `0.7110` · Mức Cao **`0.6957`** | Trên `1,397` câu 4–5★, bắt mức Cao vượt Baseline (`0.6467`) tới **`+4.90%`** (Acc `80.96%`) |
| **SHAP Surrogate Fidelity** | **`87.88%`** per-aspect | Độ đồng thuận giữa 5 đầu Linear SHAP với 6-View Stacking trên toàn bộ 2,224 câu Test (`54.81%` khớp 5/5) |
| **Excel thực chiến & CPU (NB06)** | **`10/10` PASS · `118.2 ms/câu`** | Nhận diện đúng 10 định dạng Excel bẩn và chạy trực tiếp trên CPU laptop 8 GB RAM chỉ `~0.12s/câu` |

---

## PHẦN 2. KỊCH BẢN DEMO 5 PHÚT CHI TIẾT TỪNG NHỊP

### Chuẩn bị trước khi bấm giờ (làm sẵn ngoài giờ)
1. Mở PowerShell tại `d:\E-commerce`, chạy đúng 1 dòng:
   ```powershell
   python -m uvicorn webapp.backend.app.main:app --host 127.0.0.1 --port 8000
   ```
2. Đợi ~10–15 giây cho PhoBERT nạp xong (`Application startup complete`), mở Chrome/Edge vào `http://127.0.0.1:8000`.
3. Kiểm tra chấm xanh **`FrozenPhoBERT_ML_Ensemble ONLINE`** đã sáng trên góc trái. *(Nếu phòng chiếu máy chiếu quá sáng làm khó nhìn nền kính trong, bấm nút **`✦ Kính: Mờ đậm`** ở góc trên để tăng tương phản chữ ngay lập tức.)*

### 4 nhịp thuyết trình (tổng 5 phút)

#### Nhịp 1 (0:00 – 0:45) — Đặt bài toán & Khoe ngay True ABSA 5×4 + Khiếu nại ngầm
- **Thao tác:** Đứng ngay tab `01 // PHÂN TÍCH 1 CÂU` (mặc định đã chạy sẵn **Preset `#A Khiếu nại ngầm 5★`**).
- **Lời thoại gợi ý:**
  > *"Trên sàn TMĐT Việt Nam, bình luận điện thoại rất hay vừa khen vừa chê, và đặc biệt có tình trạng **Khiếu nại ngầm**: khách chấm 4–5 sao vì giao hàng nhanh nhưng trong bài lại chê pin tụt, máy nóng. Tuân thủ đúng môn Máy học, nhóm em đóng băng hoàn toàn `PhoBERT-base-v2` chỉ làm bộ trích xuất đặc trưng đa góc nhìn `mean+max` (1,536 chiều), ghép với Word/Char-WB TF-IDF + 30 đặc trưng miền cấu trúc và dùng **6-View Cross-Aspect Level-2 OOF Stacking** (100% Máy học cổ điển) phân loại bài toán **True ABSA 5×4**.*
  > *Như câu mẫu 5 sao này: máy tách rõ **Giá & Hậu mãi = Tích cực**, nhưng **Hiệu năng & Pin = Tiêu cực** → báo tổng quan **Hỗn hợp**, bật cảnh báo **Khiếu nại ngầm Mức Cao**, đồng thời hiện từ khóa **SHAP** giải thích (`tụt`, `nóng` đỏ; `giao_hàng`, `nhanh` xanh)."*

#### Nhịp 2 (0:45 – 2:15) — Mời Thầy đọc câu test trực tiếp + So sánh Baseline + Kiểm duyệt ca khó
- **Lời thoại mở lời:**
  > *"Em xin mời thầy đọc giúp em một câu đánh giá điện thoại bất kỳ — có thể có teencode, dính dấu câu, viết tắt `bh`, số điện thoại, hoặc khen 5 sao nhưng chê khéo để em chạy trực tiếp trên Frozen PhoBERT + 6-View ML Stacking ạ."*
- **Thao tác:** Xóa ô văn bản → gõ câu của thầy → bấm chọn số sao thầy nói → nhấn **`Ctrl + Enter`** (~0.12 giây trả kết quả).
- **Chỉ nhanh 4 điểm đắt giá dựa trên kết quả vừa ra:**
  1. **Tiền xử lý sạch & ẩn danh PII:** Chỉ khung `TIỀN XỬ LÝ (pyvi + teencode)` — cho thầy thấy từ ghép tiếng Việt được nối gạch dưới (`giao_hàng`, `màn_hình`), dấu câu dính chữ được tách sạch, `bh` phân giải đúng ngữ cảnh (*bây giờ* vs *bảo hành*) và PII tự động chuyển thành `[PHONE]`, `[PERSON]`, `[ORDER_ID]`.
  2. **Ma trận xác suất 5×4 đã hiệu chuẩn 1 tầng thuần:** Chỉ cột xác suất `P0..P3` — giải thích xác suất đã qua **Temperature Scaling 1 tầng thuần** riêng cho từng đầu trên tập `df_calib` để không bị tự tin ảo (`ECE = 0.0106–0.0404`).
  3. **Đối chứng sống với Baseline:** Tích vào ô **`Chạy nhanh Baseline TF-IDF`** ngay trên chính câu thầy vừa đọc → so sánh trực tiếp giữa TF-IDF `LogisticRegression` đơn thuần và Rich Hybrid Frozen PhoBERT + 6-View ML Stacking, sau đó bỏ tích để quay lại mô hình chính.
  4. **Không "đoán bừa" (`NEEDS_REVIEW` + Feedback):** Bấm nhanh **Preset `#B Ca khó`** (~10 giây), chỉ dòng `⚠ nghi sót (<0.4579)` và hai nút **`✓ Đúng / ✕ Sai`** → *"Với 15% ca mô hình ít tự tin nhất (`min_conf < 0.4579`), hệ thống tự gắn cờ `NEEDS_REVIEW` (bắt trúng lỗi **82.64%**) để chuyển người kiểm duyệt; khi bấm Đúng/Sai, backend tự che lại PII rồi lưu log JSONL phục vụ cải tiến vòng sau."*

#### Nhịp 3 (2:15 – 3:30) — Xử lý thực chiến 10 loại file Excel bẩn (Tab `02 // UPLOAD EXCEL`)
- **Thao tác:** Bấm chuyển tab **`02 // UPLOAD EXCEL (NB06)`**, bấm nút file **`10_html_table_as_xls.xls`** (hoặc `09_merged_cells_pagination.xlsx`).
- **Lời thoại gợi ý:**
  > *"Đi thực tế doanh nghiệp không ai xuất file CSV sạch chuẩn như tập học thuật. File xuất từ sàn/ERP hay bị đổi đuôi (bảng HTML đổi đuôi thành `.xls`), dòng tiêu đề bị đẩy lệch bởi banner, gộp ô, hoặc lẫn cột SĐT/địa chỉ khách hàng.*
  > *Ở đây hệ thống tự nhận diện file bằng **Magic Bytes** (`html_xls`), tự dò dòng tiêu đề, tự tìm cột bình luận và cột sao, **tự động che toàn bộ cột PII** trước khi suy diễn. Đặc biệt có **Dynamic CPU Router**: đo tốc độ 8 dòng đầu, nếu ước lượng ≤ 60 giây chạy Frozen PhoBERT + 6-View ML Stacking (chỉ `118.2 ms/câu`), còn file hàng chục nghìn dòng trên máy yếu sẽ tự fallback sang Baseline TF-IDF. Bấm lọc **Khiếu nại ngầm** sẽ ra ngay các ca 4–5★ có lỗi, và bấm tải `.xlsx` sẽ xuất file đã chống lỗ hổng **Excel Formula Injection**."*

#### Nhịp 4 (3:30 – 5:00) — Kết quả thực nghiệm & 5 cụm Actionable Insights (Tab `03 // INSIGHTS & SHAP`)
- **Thao tác:** Chuyển tab **`03 // INSIGHTS & SHAP`**.
- **Lời thoại gợi ý:**
  > *"Trên tập Test niêm phong 2,224 review, sau khi đấu loại 6 họ ML cổ điển trên `df_val`, mô hình thắng cuộc **6-View Cross-Aspect Level-2 OOF Stacking** đạt **ABSA Macro-F1 = 0.7748**, vượt Baseline TF-IDF LogisticRegression (`0.7461`) tới **`+0.0287`** có ý nghĩa thống kê với khoảng tin cậy Paired Bootstrap 95% là **`[+0.0201, +0.0368]`** và thắng trên **cả 5/5 khía cạnh** (`Mean 4-class = 0.7097`); tỉ lệ đúng trọn vẹn cả 5 khía cạnh cùng lúc đạt **43.48%**, và F1 bắt Khiếu nại ngầm mức Cao đạt **0.6957** (vượt Baseline `+4.90%`, Macro F1 `0.7110`)."*
- **Thao tác chốt:**
  - Bấm mở rộng dòng Cụm **`#01 Hiệu năng & Cấu hình (799 ca — 35.93%)`** cho thầy thấy từ khóa bigram, bình luận mẫu thực tế và khuyến nghị kỹ thuật.
  - Bấm phóng to nhanh hình **`fig_ml_models_comparison.png`** (đấu loại 6 họ ML + Stacking) và **`shap_top_negative_words.png`** (nhắc Fidelity đạt `87.88%`).
- **Câu kết (15 giây):**
  > *"Điểm cốt lõi của nhóm là tuân thủ trọn vẹn chuẩn môn Máy học — chỉ dùng PhoBERT đóng băng làm bộ trích xuất đặc trưng đa góc nhìn `mean+max`, thiết kế Rich Hybrid Feature Engineering và 6-View Cross-Aspect OOF Stacking — đồng thời kiểm soát chặt toàn bộ vòng đời: chống data leakage 4 lớp, hiệu chuẩn 1 tầng thuần bắt lỗi `82.64%`, đọc trọn 10/10 file Excel bẩn thực tế và đóng gói chạy hoàn toàn offline trên laptop 8 GB RAM chỉ `118 ms/câu`."*

---

## PHẦN 3. NGÂN HÀNG 27 CÂU HỎI PHẢN BIỆN THỰC CHIẾN CỦA GIẢNG VIÊN

### NHÓM A — TIỀN XỬ LÝ DỮ LIỆU, TEENCODE, PII, `pyvi` & CHỐNG DATA LEAKAGE

#### Câu 1: Vì sao quy trình làm sạch văn bản của nhóm có tới 7 bước theo đúng thứ tự đó? Đảo thứ tự có hỏng không?
- **Ý thầy kiểm tra:** Bạn có thực sự thiết kế pipeline hay chỉ gọi regex bừa bãi.
- **Trả lời ăn điểm:** Có 3 lý do kỹ thuật bắt buộc phải giữ đúng thứ tự trong `src/text_cleaner.py`:
  1. **Unicode NFC + xóa Variation Selector (`\ufe0f`, `\u200d`) phải chạy đầu tiên:** Tiếng Việt hay trộn mã NFD (chữ + dấu tách rời) và emoji có ký tự ẩn; chuẩn hóa trước thì mọi regex phía sau mới khớp chính xác.
  2. **Chuyển Emoji → tiếng Việt (`❤️` → `yêu_thích`, `😡` → `tức_giận`, `🔋` → `pin`) trước khi lọc ký tự lạ:** Nếu xóa ký tự không phải chữ cái trước thì mất sạch tín hiệu cảm xúc từ emoji (vốn rất phổ biến trên sàn TMĐT).
  3. **Ẩn danh PII (URL, Email, Mã đơn, SĐT, Tên người) phải chạy TRƯỚC rút gọn ký tự lặp và TRƯỚC tách từ `pyvi`:** Nếu rút gọn ký tự lặp trước, SĐT `0900001234` hay mã đơn `ORD999888` sẽ bị bóp mất số lặp nên regex PII không nhận ra nữa! Và sau bước này nhóm dùng token tạm `_PHONE_` (khôi phục về `[PHONE]` ở bước 6) để tránh bước tách từ hay teencode phá hỏng dấu ngoặc vuông.
- **Vị trí code:** `src/text_cleaner.py` hàm `clean_text()` (dòng 253–334) và `NB01` Cell `09`–`14`.

#### Câu 2: Tại sao PhoBERT nhóm lại đặt `lowercase=False` (giữ chữ Hoa/Thường), còn TF-IDF lại chuyển về chữ thường?
- **Ý thầy kiểm tra:** Hiểu bản chất mô hình pre-trained đang dùng.
- **Trả lời ăn điểm:** `vinai/phobert-base-v2` là mô hình **cased** (phân biệt chữ hoa/thường lúc pre-train). Chữ viết hoa giữ tín hiệu tên riêng (VD: `Thế Giới Di Động`, `Samsung`, `OK`) và tên người để regex nhận diện `[PERSON]`. Ngược lại, TF-IDF không có ngữ cảnh sâu nên `lowercase=True` giúp gom `"Pin"` và `"pin"` về chung 1 chiều vector để giảm thưa dữ liệu (`15,000` đặc trưng). Riêng khi `lowercase=True` trong `clean_text`, code tách riêng các token `[PHONE]`, `[PERSON]` để giữ nguyên chữ IN HOA cho placeholder PII.
- **Vị trí code:** `src/text_cleaner.py` dòng 330–332 (`_PII_TOKEN_SPLIT_RE`), `NB01` Cell `14`, `NB03` Cell `18`.

#### Câu 3: Khi rút gọn chữ kéo dài (`đẹppp`, `quáaaa`), làm sao nhóm không làm hỏng các từ hợp lệ có 2 chữ giống nhau như `free`, `full`, `app`, `oppo` hay cặp nguyên âm `ưu` (`lưu ý`)?
- **Ý thầy kiểm tra:** Xử lý biên (edge case) của tiếng Việt và từ mượn tiếng Anh trong domain điện thoại.
- **Trả lời ăn điểm:** Nhóm xử lý bằng 2 cơ chế riêng biệt:
  1. **Tách tuyệt đối họ nguyên âm `u` và `ư`** trong `_VOWEL_FAMILY_PATTERNS` (`([ùúủũụ])u+` riêng, `([ưừứửữự])ư+` riêng) — nhờ đó từ `"lưu"` (`ư` + `u`) hay `"ưu điểm"` không bao giờ bị nuốt thành `"lư"`!
  2. **Whitelist 50+ từ tiếng Anh/thương hiệu có 2 chữ cái liền kề** (`_DOUBLE_LETTER_WORDS`: `free`, `full`, `app`, `call`, `oppo`, `shopee`, `tgdd`, `screen`...). Khi gặp chuỗi ≥ 3 ký tự lặp (như `freee`, `full`, `apppp`), hàm `_dedup_word` thử khôi phục về 2 chữ hoặc 1 chữ, nếu khớp whitelist thì giữ 2 chữ (`free`, `app`), còn lại mới rút về 1 chữ (`đẹppp` → `đẹp`). Tiếng cười `kkk`, `hahaha` cũng được chuyển thành `cười` trước khi rút gọn.
- **Vị trí code:** `src/text_cleaner.py` dòng 98–123 và hàm `_dedup_word` dòng 230–250; kiểm định bằng `NB01` Cell `09`–`10` và `26`–`27`.

#### Câu 4: Chuẩn hóa teencode (`k`, `m`, `v`, `kg`, `cam`) rất dễ biến sai nghĩa câu bình thường (như `4 M`, `5 V`, `2 kg`, `màu cam`, `cảm ứng` → `cam ứng`). Nhóm chống lỗi này thế nào? Và có giới hạn nào còn tồn tại không?
- **Ý thầy kiểm tra:** Trung thực khoa học và kiểm soát độ chính xác của từ điển teencode.
- **Trả lời ăn điểm:**
  - Nhóm dùng **regex có ranh giới từ và ngữ cảnh** chứ không dùng `.replace()` thô:
    - `cam` chỉ đổi thành `camera` khi **không đứng sau `màu`** (`(?<!màu\s)`) và **không đứng trước `ứng / kết / đoan / chịu`** (`(?!\s+(?:ứng|kết|đoan|chịu))`).
    - Các ký tự đơn `m`, `v`, `r`, `z` và `kg` có kiểm tra cửa sổ 16 ký tự phía trước (`\d\s+$`): nếu đứng ngay sau chữ số như `5 V`, `2 kg`, `4 m` thì **giữ nguyên đơn vị đo**, không đổi thành `vậy / không / mình`.
    - Khớp chữ hoa/thường qua `_match_case` (`TGDĐ` → `Thế Giới Di Động`, `OKIE` → `OK`).
  - **Khắc phục triệt để lỗi đa nghĩa `bh` ở bản v4.3 (điểm cộng nghiên cứu lặp!):** Chữ viết tắt **`bh`** có 2 nghĩa *"bảo hành"* và *"bây giờ"*. Ở bản cũ map cứng `bh → bảo hành` gây kích hoạt nhầm `PRICE_SER Negative`; sang **v4.3**, `src/text_cleaner.py` đã bổ sung bộ giải nhập nhằng theo ngữ cảnh (nếu đứng cạnh `đến/từ/tới/giờ/vẫn/chưa/mới/còn/dùng/xài/lúc/mua` → `bây giờ`, còn lại mới đổi thành `bảo hành`), đồng thời tách sạch dấu câu dính chữ (`1,351 → 3` ca) và 18 biến thể teencode vùng miền (`sài→xài`, `tuột→tụt`, `lắc→lag`...).
- **Vị trí code:** `src/text_cleaner.py` (`_BH_NOW_CTX`, `_PUNCT_STUCK_RE`, `_TEENCODE_DICT`), kiểm thử ở `tests/test_src_core.py`.

#### Câu 5: Tại sao phải tách từ tiếng Việt bằng `pyvi` trước khi đưa vào PhoBERT? Nếu gặp `[PHONE]` thì `pyvi` có làm hỏng không?
- **Ý thầy kiểm tra:** Kiến thức đặc thù về PhoBERT.
- **Trả lời ăn điểm:** Khác với BERT tiếng Anh hay XLM-R, bộ từ điển BPE của `PhoBERT` được huấn luyện trên văn bản tiếng Việt **đã tách từ cấp độ từ ghép** (nối bằng dấu gạch dưới `_`, ví dụ `"điện thoại"` → `"điện_thoại"`, `"bảo hành"` → `"bảo_hành"`). Nếu không tách từ trước, PhoBERT sẽ tách rời từng âm tiết làm giảm mạnh chất lượng biểu diễn ngữ nghĩa.
  - Khi đưa `[PHONE]` vào `pyvi`, `ViTokenizer` có tật chèn khoảng trắng thành `[ PHONE ]`. Vì vậy ở `segment_words()` nhóm phải chạy thêm regex `_PYVI_BRACKET_FIX_RE` để vá lại thành `[PHONE]` nguyên vẹn, đồng thời bọc `_PYVI_LOCK = threading.Lock()` để đảm bảo **an toàn đa luồng** khi chạy FastAPI Web App.
- **Vị trí code:** `src/text_cleaner.py` dòng 170, 179, 352–364 (`segment_words`), kiểm chứng ở `NB01` Cell `11` & `27`.

#### Câu 6: Nhóm chống Data Leakage (rò rỉ dữ liệu) kỹ đến mức nào? Tại sao trong `NB01` lại có bước lọc `near-duplicate` và kiểm tra mã băm `SHA-256`?
- **Ý thầy kiểm tra:** Độ tin cậy khoa học của điểm F1 `0.7748` (không bị ảo do câu giống hệt nhau nằm ở cả Train và Test).
- **Trả lời ăn điểm:** Nhóm chống leakage theo **4 lớp tường lửa**:
  1. **Lớp 1 — Khử trùng nội bộ Train & Dev (`NB01` Cell `19`–`20`):** Chuẩn hóa khóa `_norm_key` (chữ thường + bỏ dấu câu). Nếu 2 câu trùng nhau mà **mâu thuẫn nhãn** (nhiễu gán nhãn) thì **xóa sạch cả nhóm**, không giữ bừa; nếu cùng nhãn thì giữ 1 bản.
  2. **Lớp 2 — Xóa trùng khớp tuyệt đối giữa Train với Dev/Test (`NB01` Cell `21`–`22`):** Xóa mọi dòng trong Train có `sentence_clean` trùng với Dev hoặc Test, xác minh `train ∩ dev = 0`, `train ∩ test = 0`, `dev ∩ test = 0`.
  3. **Lớp 3 — Lọc gần trùng (Near-Duplicate) dùng cổng 2 bước (`NB01` Cell `23`–`24`):** Tính TF-IDF ký tự `char_wb (3..5)` với câu ≥ 5 từ, tìm mọi câu Train có cosine ≥ `0.90` với Dev/Test. Tìm ra 12 ứng viên → duyệt tay từng cặp: 5 câu thực sự trùng/copy bị loại bỏ, 7 câu chỉ trùng cấu trúc chung khác nghĩa (`NEARDUP_KEEP_IDS`) được giữ lại minh bạch và xuất file audit `train_neardup_dropped.csv`. *(Minh bạch audit: còn duy nhất 1 cặp gần trùng giữa `dev(id=347)` và `test(id=1430)` được giữ nguyên để bảo toàn chuẩn so sánh tập benchmark `1,110 / 2,224`.)*
  4. **Lớp 4 — Khóa toàn vẹn SHA-256 (`NB01` Cell `29`):** Băm danh sách ID tập Train sau lọc phải đúng `n = 7,762` và fingerprint `ad1b0833a88851e2` — nếu dữ liệu nguồn đổi thì code tự dừng để kiểm tra lại. Ngoài ra toàn bộ `TfidfVectorizer`, `5-fold OOF Stacking` và `class_weight` chỉ `fit` duy nhất trên `df_train`.
- **Vị trí code:** `NB01` Cell `19`–`24`, `29`; `src/labels.py` (`dedup_remove_train_neardup`).

#### Câu 7: Tại sao tập Dev (`1,110` mẫu) không dùng chung một cục mà phải tách làm 3 tập `Eyeball (250)`, `Calib (300)`, `Val (560)`?
- **Ý thầy kiểm tra:** Tư duy quy trình thực nghiệm ML chuẩn (phương pháp Andrew Ng).
- **Trả lời ăn điểm:** Nếu vừa nhìn vào Dev để soi lỗi sửa rule, vừa dùng Dev để chọn mô hình/siêu tham số, vừa dùng Dev để học ngưỡng hiệu chuẩn, thì tập Dev sẽ bị **overfit ngầm** (rò rỉ lựa chọn mô hình). Tách thành 3 tập rời nhau hoàn toàn (`split_dev_three_way` phân tầng theo `sentiment + aspect_group`):
  - **`Eyeball (250)`:** Duy nhất tập được mở mắt ra đọc từng câu sai để phân tích lỗi và sửa tiền xử lý.
  - **`Val (560)`:** Tập mù chỉ dùng chấm điểm để chọn mô hình thắng cuộc (Baseline & 6-View Cross-Aspect ML Stacking).
  - **`Calib (300)`:** Tập mù dành riêng cho bước **Temperature Scaling 1 tầng thuần** và tìm ngưỡng ngân sách kiểm duyệt `τ_conf = 0.4579`.
  - **`Test (2,224)`:** Niêm phong hoàn toàn cho tới bước chấm điểm cuối cùng!
- **Vị trí code:** `src/modeling.py` dòng 47–60 (`split_dev_three_way`), `NB03` Cell `08`, `NB04` Cell `05`.

---

### NHÓM B — THIẾT KẾ NHÃN TRUE ABSA 5×4 & ÁP DỤNG MÔ HÌNH (BASELINE VS PHOBERT)

#### Câu 8: Bộ UIT-ViSFD gốc có 11 khía cạnh (`PERFORMANCE`, `CAMERA`, `BATTERY`...), tại sao nhóm gộp về 5 nhóm khía cạnh × 4 trạng thái? Xử lý thế nào nếu cùng 1 nhóm vừa có nhãn khen vừa có nhãn chê?
- **Ý thầy kiểm tra:** Lý do nghiệp vụ + quy tắc gán nhãn rõ ràng khi gom nhóm.
- **Trả lời ăn điểm:**
  - Trong UIT-ViSFD, một số nhãn rất ít mẫu (như `STORAGE`, `OTHERS`) nên gộp thành **5 nhóm khía cạnh thực tiễn** bám sát bộ phận vận hành doanh nghiệp:
    - `0 — PERF_FEAT`: `PERFORMANCE`, `STORAGE`, `FEATURES` (Hiệu năng & Cấu hình)
    - `1 — SCREEN_CAM`: `SCREEN`, `CAMERA` (Màn hình & Camera)
    - `2 — BATTERY`: `BATTERY` (Thời lượng Pin & Sạc)
    - `3 — PRICE_SER`: `PRICE`, `SER&ACC` (Giá cả & Hậu mãi)
    - `4 — DESIGN_GEN`: `DESIGN`, `GENERAL` (Thiết kế & Tổng quan — loại thẻ `{OTHERS}` không rõ cực tính ra khỏi nhãn 5×4).
  - **Quy tắc giải quyết xung đột cùng nhóm (Conflict Resolution):** Ví dụ câu khen `SCREEN#Positive` nhưng chê `CAMERA#Negative` (đều thuộc nhóm 1). Theo ưu tiên quản trị rủi ro VoC (không bỏ sót lỗi sản phẩm), nhóm quy định thứ tự ưu tiên: **`Negative (1) > Neutral (2) > Positive (3) > None (0)`**, đồng thời đánh dấu cờ `has_conflict` để đo riêng hiệu năng mô hình trên lát cắt câu xung đột (`conflict_absa_macro_f1 = 0.7481`).
- **Vị trí code:** `src/labels.py` dòng 9–29, 85–112 (`parse_visfd_labels`), `NB00` Cell `10`–`19`.

#### Câu 9: Cột số sao (`n_star`) có sẵn trong bộ dữ liệu, tại sao nhóm KHÔNG đưa vào làm đầu vào cho mô hình dự đoán cảm xúc?
- **Ý thầy kiểm tra:** Bẫy leakage kinh điển của sinh viên làm bài toán review.
- **Trả lời ăn điểm:** Đưa `n_star` vào làm feature sẽ gây ra **2 lỗi chí mạng**:
  1. Mô hình sẽ học vẹt "5 sao = Tích cực" → **mù hoàn toàn trước Khiếu nại ngầm** (4–5★ nhưng chê pin/nóng máy), làm hỏng đúng mục tiêu cốt lõi của đề tài!
  2. Ngoài thực tế có rất nhiều file khảo sát/bình luận Facebook/CSKH **không có cột số sao** (`star_col = None`).
  Vì vậy mô hình ABSA dự đoán 100% từ nội dung văn bản; `n_star` chỉ được dùng ở bước **hậu xử lý (post-processing)** để đối chiếu chéo với kết quả dự đoán nhằm phát hiện mức độ Khiếu nại ngầm!
- **Vị trí code:** `src/labels.py` dòng 113–124 (chỉ đọc cặp `{ASPECT#Polarity}`) và dòng 338–366 (`classify_silent_complaint_levels`).

#### Câu 10: Nhóm xây dựng Baseline `TF-IDF + ML` thế nào để đảm bảo so sánh công bằng với Frozen PhoBERT + Stacking?
- **Ý thầy kiểm tra:** Baseline có bị "làm yếu cố tình" để nâng bi mô hình chính không.
- **Trả lời ăn điểm:** Nhóm tune Baseline cực kỳ nghiêm túc và cùng 1 thước đo `5×4`:
  - **TF-IDF tối ưu riêng cho tiếng Việt có PII (`NB03` Cell `18`):** `ngram_range=(1, 2)` (bắt cụm 2 từ như `nhanh hết`, `tụt pin`, `không tốt`), `max_features=15000`, `min_df=2`, `max_df=0.95`, `sublinear_tf=True` (dùng $1 + \log(\text{tf})$ giảm ảnh hưởng từ lặp quá nhiều), và tùy chỉnh `token_pattern=r'(?u)\b\w+\b|\[\w+\]'` để **giữ được cả từ 1 ký tự (`1..5`, `ổ`) lẫn thẻ `[PHONE]`, `[ORDER_ID]`** (mặc định của sklearn sẽ vứt bỏ dấu ngoặc vuông và token 1 ký tự!).
  - **Đấu loại công bằng (`NB03` Cell `52`):** Cho `LogisticRegression` và `LinearSVC` (đều dùng `class_weight='balanced'`) tự tune siêu tham số `C ∈ {0.5, 1.0, 2.0}` bằng **5-fold Stratified Cross-Validation** đặt trọn trong `Pipeline` (chống leak IDF giữa các fold), sau đó chọn họ mô hình thắng theo `Val Dev absa_macro_f1`. Trên dữ liệu sạch v4.3, `LogisticRegression(C=2.0)` thắng `LinearSVC` trên `df_val` và đạt Test `absa_macro_f1 = 0.7461`, `Mean 4-class = 0.6947` (tăng từ `0.6895` ở v4.2).
- **Vị trí code:** `NB03` Cell `18` và Cell `52`–`53`.

#### Câu 11: Nhóm dùng PhoBERT như thế nào để đúng yêu cầu môn Máy học (không fine-tune Deep Learning)? Tại sao cần kết hợp Rich Hybrid Features + 6-View Cross-Aspect Stacking?
- **Ý thầy kiểm tra:** Xác nhận 100% không fine-tune Deep Learning và hiểu rõ bản chất trích xuất đặc trưng vs phân loại ML cổ điển.
- **Trả lời ăn điểm:**
  - **100% đóng băng PhoBERT (`FrozenPhoBertExtractor`, `src/modeling.py`):** Nạp `vinai/phobert-base-v2` với `add_pooling_layer=False`, đặt `p.requires_grad = False` cho toàn bộ trọng số (`0` trainable params), chạy suy diễn 1 lần dưới `torch.inference_mode()` để rút ra vector 1,536 chiều **`mean_max` (`mean_last1 + max_last1`)** — qua ablation 5 chiến lược trên `df_val` vượt `mean_last1` (`0.7291`), `mean_last4` (`0.7183`), `cls_last1` (`0.7021`), `max_last1` (`0.6851`) để đạt **`0.7359`**. Hoàn toàn **0 epoch fine-tune, 0 backprop**!
  - **Tại sao ghép Rich Hybrid (`51,566` chiều) + 6-View Cross-Aspect Level-2 OOF Stacking?**
    - Ablation trên `df_val` chứng minh từng khối đặc trưng đều tăng F1 đơn điệu: `Word TF-IDF 20k (0.7720)` → `+Char-WB 30k (0.7723)` → `+30 Domain/Contrast/Negation/Aspect-Lexicon Features (0.7763)`.
    - Khi đưa 6 góc nhìn Level-1 đa dạng (Hybrid LogReg `C=1.0`, Hybrid LinearSVC `C=0.2`, 2-Stage Hierarchical, Hybrid LightGBM, Pure Semantic Frozen LogReg, Pure Lexical LinearSVC) qua **5-fold OOF Stacking bên trong `df_train`**, mỗi đầu Level-2 nhận toàn bộ `120` chiều log-odds của cả 5 khía cạnh để học tương quan liên khía cạnh (Cross-Aspect), giúp **Val nhảy lên `0.7847` (`4cls = 0.7239`)** và **Test đạt `0.7748`** (`+0.0287` vs Baseline, `95% CI [+0.0201, +0.0368]`, thắng **5/5 khía cạnh**)!
- **Vị trí code:** `src/modeling.py` (`FrozenPhoBertExtractor`, `extract_domain_features`, `build_hybrid_features`, `predict_phobert_ml_probs`) và `NB04` Cell `05–18`.

#### Câu 12: Dữ liệu ABSA 5×4 mất cân bằng lớp rất nặng (nhiều câu không nhắc tới khía cạnh → lớp `0=Không có` chiếm đa số, lớp `2=Trung lập` cực ít). Nhóm xử lý mất cân bằng thế nào?
- **Ý thầy kiểm tra:** Tại sao mô hình không đoán toàn bộ là `Không có` để ăn điểm Accuracy ảo.
- **Trả lời ăn điểm:** Nhóm dùng **Trọng số lớp nghịch đảo tần suất làm mịn mũ 0.5 (`power=0.5`) kết hợp `Label Smoothing = 0.03`**:
  - Công thức cho từng đầu $j \in \{0..4\}$ và từng lớp $c \in \{0..3\}$:
    $$w_{j,c} = \left(\frac{N}{4 \cdot \text{count}_{j,c}}\right)^{0.5}$$
    rồi chuẩn hóa về trung bình $= 1$ trên mỗi đầu (`compute_absa_class_weights`).
  - **Tại sao mũ `0.5` (căn bậc hai) mà không phải mũ `1.0` (`balanced` thuần)?** Mũ `1.0` phạt quá gắt lớp hiếm `Trung lập`, khiến mô hình sinh quá nhiều False Positive; căn bậc hai vừa nâng Recall cho lớp thiểu số (`Tiêu cực`, `Trung lập`) vừa giữ Precision ổn định.
  - **Label Smoothing (`0.03`):** Tránh mô hình đẩy logit lên quá lớn (`±∞`), giúp mô hình tổng quát hóa tốt hơn và dễ hiệu chuẩn xác suất (Temperature Scaling) hơn.
  - Tổng loss là trung bình cộng 5 đầu: `loss = sum(loss_fns[j](logits[:, j, :], y_b[:, j]) for j in range(5)) / 5.0`.
- **Vị trí code:** `src/modeling.py` dòng 302–314 (`compute_absa_class_weights`), `NB04` Cell `10` & `12`.

#### Câu 13: Khi thêm 5 token PII mới (`[PHONE]`, `[ORDER_ID]`, `[EMAIL]`, `[URL]`, `[PERSON]`) vào từ điển PhoBERT, nhóm khởi tạo trọng số embedding của chúng như thế nào?
- **Ý thầy kiểm tra:** Một chi tiết kỹ thuật rất tinh tế mà ít nhóm làm được.
- **Trả lời ăn điểm:** Nếu chỉ gọi `resize_token_embeddings()` bình thường, 5 token mới sẽ mang vector **ngẫu nhiên**, mà số lần xuất hiện của `[PHONE]`/`[ORDER_ID]` trong tập train ít nên 6 epoch không đủ học ngữ nghĩa tốt. Nhóm viết hàm `init_semantic_pii_embeddings()` khởi tạo mỗi token mới bằng **trung bình cộng vector embedding của cụm từ tiếng Việt tương ứng có sẵn trong PhoBERT**:
  - `[PHONE]` ← trung bình embedding của `"số điện_thoại"`
  - `[ORDER_ID]` ← `"mã đơn_hàng"`
  - `[EMAIL]` ← `"email"`, `[URL]` ← `"đường_dẫn"`, `[PERSON]` ← `"khách_hàng"`.
  Nhờ đó ngay từ Epoch 0 mô hình đã hiểu ngữ nghĩa các thẻ ẩn danh này!
- **Vị trí code:** `src/modeling.py` dòng 13–20 và 137–161 (`init_semantic_pii_embeddings`), gọi tại `NB04` Cell `07`.

---

### NHÓM C — HUẤN LUYỆN, HIỆU CHUẨN XÁC SUẤT, KHIẾU NẠI NGẦM & PHÂN TÍCH LỖI

#### Câu 14: Quá trình chọn mô hình Máy học cổ điển trên đặc trưng Frozen PhoBERT được thực hiện như thế nào?
- **Trả lời ăn điểm:**
  - **Bước 1 (Ablation 5 chiến lược Pooling trên `df_val`):** So sánh 5 cách gộp token từ encoder đóng băng `vinai/phobert-base-v2` (`add_pooling_layer=False`, `requires_grad=False`): `max_last1 (0.6851)` < `cls_last1 (0.7021)` < `mean_last4 (0.7183)` < `mean_last1 (0.7291)` < **`mean_max (0.7359)`**.
  - **Bước 2 (Feature Ablation & Chống Overfitting trên `df_val`, `n=560`):** Chứng minh tăng tiến `Word20k (0.7720)` → `+Char30k (0.7723)` → `+Domain30 (0.7763)`, đồng thời hạ `C` chống overfit (`LinearSVC C=0.2` cắt Train–Val gap `-5.1%`; `LogReg C=1.0` cắt gap `-7.3%`).
  - **Bước 3 (6-View Cross-Aspect Level-2 OOF Stacking + Calibration 1 tầng thuần):** Tính 5-fold OOF hoàn toàn trong `df_train` cho 6 góc nhìn Level-1 → học Meta `LogisticRegression(C=0.1, power=0.25)` trên 120 chiều log-odds (chọn thẳng trên `df_val`: **`Val ABSA = 0.7847, Val 4cls = 0.7239`**; cổng `df_val` chủ động bác bỏ bước nhân class multiplier thêm vì không cải thiện). Sau đó hiệu chuẩn 1 tầng duy nhất trên `df_calib (300)` và chấm 1 lần duy nhất trên `Test (2,224)` đạt **`0.7748`**. Toàn bộ seed cố định `42`.
- **Vị trí code:** `NB04` Cell `07–18` và `src/modeling.py` (`FrozenPhoBertExtractor`, `extract_domain_features`, `build_hybrid_features`, `predict_phobert_ml_probs`).

#### Câu 15: Tại sao không đo bằng Accuracy mà dùng `ABSA Macro-F1` và làm thêm `Paired Bootstrap CI 95%`?
- **Trả lời ăn điểm:**
  - Nếu đo bằng Accuracy, một mô hình lười đoán toàn bộ `0=Không có` vẫn có thể đạt ~70–80% Accuracy vì phần lớn khía cạnh không được nhắc trong 1 câu ngắn!
  - **`ABSA Macro-F1` (`compute_absa_metrics`):** Chỉ tính `TP` khi mô hình **vừa bắt đúng khía cạnh có xuất hiện (`> 0`) vừa đoán đúng cực tính (`yt == yp`)**; phạt cả `FP` (đoán ra khía cạnh không có hoặc sai cực tính) và `FN` (bỏ sót khía cạnh có thật), rồi lấy trung bình đều 5 khía cạnh.
  - **Paired Bootstrap CI 95% (`1,000` lần lấy mẫu lại có hoàn lại trên cùng bộ chỉ số dòng cho cả 6-View Stacking và Baseline LogisticRegression):** Chứng minh mức tăng **`+0.0287`** (khoảng tin cậy **`[+0.0201, +0.0368]`**, gần gấp đôi biên v4.2 và nằm hoàn toàn lớn hơn 0) là **có ý nghĩa thống kê**, không phải do ăn may chia mẫu Test. *(Lưu ý trung thực ghi trong `metadata`: CI này đo dao động mẫu Test với 1 training seed = 42.)*
- **Vị trí code:** `src/labels.py` (`compute_absa_metrics`, `compute_paired_bootstrap_ci`), `NB04` Cell `21`.

#### Câu 16: Temperature Scaling là gì? Làm sao ra ngưỡng `τ_conf = 0.4579` và chỉ số `ECE = 0.0106–0.0404` nói lên điều gì?
- **Ý thầy kiểm tra:** Đây là một trong những điểm mạnh DS sâu nhất của nhóm — giải thích rành mạch là cực kỳ ghi điểm!
- **Trả lời ăn điểm:**
  - Các mô hình phân loại có trọng số lớp dễ bị lệch thang xác suất; sang bản `v4.3` nhóm loại bỏ bước hiệu chuẩn lồng 2 tầng cũ, chỉ dùng **1 tầng Temperature Scaling thuần túy (`ABSATemperatureScaler`)** ngay trên log-odds đầu ra của Level-2 Meta Stacking.
  - **Temperature Scaling 5 đầu độc lập:** Chia vector log-odds đầu $j$ cho 1 tham số nhiệt độ dương $T_j$ trước khi qua Softmax: $p_j = \text{softmax}(z_j / T_j)$. Bộ nhiệt độ $T_0..T_4$ (`[1.2612, 1.0571, 0.9904, 1.0693, 0.8562]`) được tối ưu bằng `L-BFGS-B` để cực tiểu hóa NLL chỉ trên tập **`df_calib` (300 mẫu)** — giữ nguyên argmax nhưng đưa xác suất về đúng tần suất thực tế!
  - **Kiểm chứng bằng Top-Label ECE (Expected Calibration Error, 10 bins trên Test):** Sai lệch trung bình giữa độ tự tin dự đoán và độ chính xác thực tế chỉ còn **`0.0106 – 0.0404`** trên cả 5 đầu (`BATTERY = 0.0106`, `SCREEN_CAM = 0.0144`).
  - **Ngưỡng ngân sách kiểm duyệt `τ_conf = 0.4579`:** Với mỗi review lấy `min_conf = min_j(max_c P(absa_j == c))`. Theo ngân sách vận hành thực tế doanh nghiệp chỉ đủ người duyệt lại **`15%`** ca khó nhất (`review_budget = 0.15`), nhóm lấy phân vị 15% của `min_conf` trên `df_calib` ra `τ = 0.4579`. Khi áp sang tập Test niêm phong: tỷ lệ gắn cờ là **`18.39%`** (`409/2,224`, trong sai số 2σ hữu hạn của `n=300`), trong đó **`82.64%`** thực sự là ca có lỗi (bắt gọn **`26.89%`** tổng số ca lỗi). Khi đầu nào bị `pred == 0` mà `conf < 0.4579`, hệ thống chú thích **`(nghi sót)`** để nhân viên kiểm lại.
- **Vị trí code:** `src/modeling.py` (`ABSATemperatureScaler`, `tune_absa_calib_threshold`), `NB04` Cell `12`, `18`, `21`.

#### Câu 17: Định nghĩa và công thức phân loại `Khiếu nại ngầm` (`N/A`, `Không`, `Nhẹ`, `Cao`) là gì? Kiểm chứng độ chính xác ra sao?
- **Trả lời ăn điểm:**
  - Chỉ xét trên các đánh giá có số sao **`4★` hoặc `5★`** (`1–3★` hoặc thiếu sao → **`N/A`**). Gọi `nc` là số khía cạnh dự đoán `Tiêu cực`, `pc` là số khía cạnh dự đoán `Tích cực`:
    - `nc == 0` → **`Không`** (4–5★ đồng nhất, không có phàn nàn).
    - `nc == 1` và `pc >= 1` → **`Nhẹ`** (khen rồi góp ý nhẹ 1 khía cạnh phụ).
    - Còn lại (`nc >= 2`, hoặc `nc == 1` mà **không hề khen** `pc == 0`) → **`Cao`** (cờ đỏ cần CSKH xử lý ngay!).
  - **Kiểm chứng định lượng trên 1,397 review 4–5★ của tập Test (đối chiếu nhãn thật UIT-ViSFD):** 3-class Macro F1 đạt **`0.7110`** (Acc `80.96%`, tăng `+2.12%` so với v4.2), riêng F1 bắt **Khiếu nại ngầm mức Cao** đạt **`0.6957`** (vượt Baseline `0.6467` tới **`+4.90%`**).
- **Vị trí code:** `src/labels.py` (`classify_silent_complaint_levels`), `NB04` Cell `18`.

#### Câu 18: Mô hình hiện tại yếu nhất ở đâu? Nhóm đã phân tích lỗi sâu như thế nào?
- **Trả lời ăn điểm:** Nhóm phân tích lỗi trên Ma trận nhầm lẫn 4×4 (`fig_absa_v4_confusion.png`) và chỉ rõ 3 điểm yếu minh bạch:
  1. **Lớp `2 = Trung lập` có F1 thấp nhất:** Do số lượng mẫu huấn luyện ít nhất (78–147 câu Test/khía cạnh trừ `PRICE_SER`) và ranh giới ngữ nghĩa tự nhiên giữa *"tạm ổn"* (`Trung lập`) với *"ổn/tốt"* (`Tích cực`) hay *"hơi kém"* (`Tiêu cực`) rất mong manh.
  2. **Giới hạn của Frozen Feature Extractor (0 fine-tune):** Vì không cập nhật tầng Self-Attention của PhoBERT theo dữ liệu TMĐT, ở các câu xung đột phức tạp (`has_conflict`, F1 = `0.6506`) mô hình ML cổ điển có trần vật lý so với fine-tune end-to-end.
  3. **Nhiễu gán nhãn UIT-ViSFD ở `PRICE_SER` & `DESIGN_GEN`:** Một phần ca FP/FN đến từ ranh giới mờ giữa `Không có` và `Trung lập` trong nhãn gốc; tuy nhiên lỗi từ đa nghĩa `bh` (*"bây giờ"* vs *"bảo hành"*) đã được khắc phục hoàn toàn ở v4.3.
- **Vị trí code:** `NB04` Cell `18–19`.

---

### NHÓM D — GIẢI THÍCH MÔ HÌNH (XAI: SHAP + OCCLUSION) & ACTIONABLE INSIGHTS

#### Câu 19: Vì sao nhóm dùng SHAP trên mô hình tuyến tính (`LinearExplainer`) và kiểm chứng độ trung thành ra sao?
- **Ý thầy kiểm tra:** Hiểu khái niệm **Surrogate Model** và kiểm chứng **Fidelity**.
- **Trả lời ăn điểm:**
  - Dùng **Linear Surrogate (`LogisticRegression` 5 đầu 4 lớp trên TF-IDF + `shap.LinearExplainer`)** tính chính xác SHAP toàn cục trên cả `2,224` câu Test chỉ mất vài giây và hiển thị trực quan từ khóa trên Web App `< 1 ms`.
  - Để chứng minh lời giải thích khớp sát với mô hình chính **Frozen PhoBERT + 6-View ML Stacking**, nhóm làm **2 bước kiểm chứng chéo trong `NB05`**:
    1. **Đo độ trung thành (Fidelity — Cell `04`):** So sánh trực tiếp dự đoán của 5 đầu LR tuyến tính với gói Stacking trên tập Test → độ đồng thuận từng khía cạnh đạt **`87.88%`** (**`54.81%`** khớp tuyệt đối cả 5/5 khía cạnh!).
    2. **Token-level Occlusion XAI trực tiếp trên gói Frozen PhoBERT + ML Stacking (Cell `09`):** Che lần lượt từng từ bằng `[UNK]` ngay trên `predict_phobert_ml_probs` rồi đo độ sụt xác suất $P(\text{absa}_j = \text{Negative})$.
- **Vị trí code:** `NB05` Cell `04`–`09`.

#### Câu 20: Tại sao trong `webapp/backend/app/engine.py` tính trọng số SHAP từng từ lại lấy `lr.coef_[2] - lr.coef_[0]`?
- **Ý thầy kiểm tra:** Cạm bẫy chỉ số lớp (class index) giữa v3 và v4!
- **Trả lời ăn điểm:** File `models/lr_sentiment.pkl` là mô hình LogisticRegression 3 lớp cảm xúc (`classes_ = [0, 1, 2]`, trong đó **`0 = Negative`**, `1 = Neutral`, **`2 = Positive`** — khác với 4 lớp ABSA có `1 = Negative`). Với mô hình tuyến tính $f(x) = w^\top x + b$, đóng góp chính xác của từ $i$ đẩy câu về cực tính Tích cực trừ cực tính Tiêu cực là $(w_{\text{pos}, i} - w_{\text{neg}, i}) \cdot x_{\text{tfidf}, i}$. Nếu ra số **âm** (màu đỏ trên web) nghĩa là từ đó kéo mạnh về **Tiêu cực**; ra số **dương** (màu xanh) là kéo về **Tích cực**, chạy mất **< 1 ms** khi demo web!
- **Vị trí code:** `webapp/backend/app/engine.py` dòng 63–64, 115–120, 150–163 (`_compute_shap_tokens`).

#### Câu 21: 5 cụm Actionable Insights được gom và trích xuất từ khóa bằng thuật toán gì? Sao không dùng K-Means gom cụm văn bản cho nhanh?
- **Trả lời ăn điểm:**
  - **Không dùng K-Means mù** vì K-Means gom theo từ vựng dễ tạo các cụm lẫn lộn khó hành động; trong khi mô hình True ABSA 5×4 đã phân loại chính xác từng câu chê vào đúng 5 nhóm khía cạnh nghiệp vụ (`Hiệu năng: 799`, `Thiết kế/Tổng quan: 394`, `Pin & Sạc: 391`, `Màn hình & Camera: 269`, `Giá & Hậu mãi: 232`), bao phủ **100%** số review tiêu cực trên tập Test (có lệnh `assert` kiểm chứng!).
  - **Trích xuất từ khóa đặc trưng (`NB05` Cell `12`):** Dùng **Log-odds có làm mịn Laplace ($\alpha = 0.5$) nhân trọng số $\log(1 + \text{DF})$** trên `unigram + bigram (1, 2)` với ngưỡng xuất hiện tối thiểu `min_doc_freq = 5` review, lọc bỏ `VN_STOP` (từ chung, tên hãng như `samsung`, `oppo`, từ chửi chung chung như `thất_vọng`, `tệ`), sau đó qua hàm `assign_unique_cluster_keywords` để **mỗi từ chỉ thuộc duy nhất 1 cụm đặc trưng nhất** và loại unigram thừa nếu đã có bigram chứa nó. Nhờ vậy mỗi cụm hiện ra đúng từ khóa bệnh lý (`đơ, tắt nguồn, treo` cho Hiệu năng; `lỗi sạc, pin hao, tụt` cho Pin; `mờ, lỗi camera, sọc, ám` cho Màn hình/Camera).
- **Vị trí code:** `NB05` Cell `11`–`13`.

---

### NHÓM E — EXCEL THỰC CHIẾN, TỐI ƯU CPU 8 GB RAM & BẢO MẬT WEB APP

#### Câu 22: Hệ thống xử lý file Excel bẩn của nhóm thông minh ở chỗ nào so với gọi `pd.read_excel()` bình thường?
- **Trả lời ăn điểm:** Nếu gọi `pd.read_excel()` bình thường trên 10 file mẫu trong `data/samples_messy/`, đa số sẽ lỗi hoặc đọc sai sạch! `src/excel_ingestion.py` giải quyết trọn 6 bài toán thực tế:
  1. **Định tuyến bằng Magic Bytes (`read_any_file`):** Đọc 4 KB đầu file thay vì tin đuôi file: `PK\x03\x04` → `.xlsx` (Zip OOXML), `<html/<table` → bảng HTML đội lốt `.xls` (đọc qua `lxml` + `chardet`), `\xd0\xcf\x11\xe0` → BIFF `.xls` cũ (`xlrd`), còn lại → CSV/TSV tự dò encoding (UTF-8 BOM, UTF-16) và tự dò dấu phân cách (`,`, `;`, `\t`) bằng `csv.reader`.
  2. **Tự chọn Sheet & Dòng tiêu đề (`pick_best_sheet`, `detect_header_row`):** Chọn sheet có nhiều ô chữ dài > 15 ký tự nhất; quét 15 dòng đầu đếm từ khóa header TMĐT để bỏ qua banner quảng cáo phía trên; tự xóa các dòng tiêu đề bị lặp lại ở giữa trang khi in ấn.
  3. **Unmerge có chọn lọc (`build_clean_table`):** Chỉ `ffill` **đúng tọa độ `merged_ranges`** đọc từ `openpyxl`, tuyệt đối không `ffill` bừa toàn cột (tránh tự bịa số điện thoại hoặc số sao cho dòng bị trống!).
  4. **Dò cột văn bản & cột sao an toàn (`detect_text_columns`, `detect_star_column`):** Dùng bộ lọc token loại trừ (`sdt`, `dia chi`, `nguoi nhan`...) và xử lý được cả trường hợp file có **2 cột tên trùng nhau** (`_dedupe_columns`) hay **2 cột nhận xét** (như `Ưu điểm` + `Nhược điểm` → tự gộp thành `review_text`).
  5. **Che PII cấp cột bảng (`mask_tabular_pii`):** Tự phát hiện và thay toàn bộ cột SĐT, Zalo, Mã đơn, Họ tên, Người nhận, Địa chỉ, CCCD, Email thành `[PHONE]`, `[PERSON]`, `[ADDRESS]`... trước khi chạy AI.
  6. **Dynamic CPU Speed Router:** Đo thời gian chạy thử 8 dòng đầu, tự ước lượng nếu toàn file chạy `≤ 60 giây` thì dùng `PhoBERT_ABSA_v4` (tái dùng luôn logit của 8 dòng đo thử, không tính lại!), vượt 60 giây tự động chuyển sang `LinearSVC`.
- **Vị trí code:** `src/excel_ingestion.py` (toàn file 524 dòng), `NB06` Cell `05`–`32`, `webapp/backend/app/engine.py` dòng 253–405.

#### Câu 23: Laptop của sinh viên chỉ có 8 GB RAM và không có GPU rời — làm sao chạy được PhoBERT (~540 MB) + FastAPI + React mượt mà khi demo?
- **Trả lời ăn điểm:** Nhóm áp dụng 3 kỹ thuật tối ưu hệ thống thực thụ:
  1. **Zero-copy `meta` + `mmap` (`load_phobert_absa_mmap`):** Bình thường `torch.load()` + khởi tạo model tốn gấp đôi RAM (~1.1–1.5 GB) nên hay gây lỗi `WinError 1114 / MemoryError` trên Windows 8 GB RAM. Nhóm khởi tạo kiến trúc rỗng trên `torch.device('meta')` (0 byte RAM), sau đó ánh xạ trực tiếp file `.pt` từ ổ cứng qua `mmap=True, weights_only=True` và gán `assign=True, strict=True`, kiểm tra `0` meta tensor còn sót rồi warm-up 1 câu mẫu.
  2. **Kiến trúc 1 Server duy nhất (Zero Node RAM khi demo):** Frontend React + Vite được `npm run build` thành file tĩnh gọn nhẹ trong `webapp/frontend/dist/`, để FastAPI phục vụ trực tiếp ở cổng `:8000` — khi thuyết trình không cần chạy thêm tiến trình Node dev server và không có DB nặng.
  3. **Kiểm soát luồng (Thread-safety):** Bọc `_PYVI_LOCK` cho `pyvi` và `_infer_lock` cho suy diễn PyTorch trong Singleton `VoCEngine`, giúp xử lý nhiều request liên tiếp không bị crash.
- **Vị trí code:** `src/modeling.py` dòng 366–403 (`load_phobert_absa_mmap`), `webapp/backend/app/engine.py` dòng 106–177, `webapp/backend/app/main.py` dòng 304–306.

#### Câu 24: Nhóm có những chốt chặn bảo mật nào khi cho người dùng tải file Excel lên và gửi feedback?
- **Trả lời ăn điểm:** Đủ 5 lớp bảo mật ở ranh giới tin cậy (Trust Boundary):
  1. **Chống Zip-Bomb `.xlsx`:** Kiểm tra tổng dung lượng giải nén trong file zip không vượt quá `100 MB` (`_check_xlsx_zip_safety`) trước khi đưa vào `openpyxl`.
  2. **Giới hạn Upload & dọn rác:** Chỉ nhận đuôi trong whitelist `{.xlsx, .xls, .csv, .tsv, .txt}`, đọc theo từng chunk `1 MB` và cắt ngay HTTP `413` nếu vượt **`20 MB`**, xóa file tạm trong `finally:`.
  3. **Chống Path Traversal:** Khi chọn `sample_name` hoặc tải `download/{file_id}`, chặn tuyệt đối `/`, `\`, `..`, kiểm tra `candidate.parent == root` và ép `file_id` khớp regex 32 ký tự hex `^[0-9a-f]{32}$`.
  4. **Chống Excel Formula Injection (CSV/XLSX Injection):** Mọi ô chuỗi bắt đầu bằng `=`, `+`, `-`, `@`, `\t`, `\r` (ví dụ khách cố tình bình luận `=HYPERLINK(...)` hay `=CMD|...`) được `sanitize_excel_dataframe()` tự chèn tiền tố dấu nháy đơn `'` trước khi xuất `.xlsx`.
  5. **Không bao giờ ghi PII thô xuống ổ đĩa:** Endpoint `/api/feedback` chạy lại `clean_text()` phía server trước khi ghi dòng JSONL (dù phía client có gửi nhầm chuỗi chưa làm sạch).
- **Vị trí code:** `src/excel_ingestion.py` dòng 86–95, 486–494; `webapp/backend/app/main.py` dòng 134–266; kiểm thử tự động trong `webapp/backend/tests/test_webapp.py` (`8/8 PASS`) và `tests/` (`46/46 PASS`).

---

### NHÓM F — CÂU HỎI PHẢN BIỆN VỀ 10 THỰC NGHIỆM (`E01–E10`) & LÝ DO KHÔNG NHỒI VÀO NOTEBOOK CHÍNH

#### Câu 25: Tại sao nhóm tách riêng 10 notebook thực nghiệm (`experiments/E01..E10` + `R00`) mà KHÔNG nhét thẳng vào 7 notebook nghiên cứu chính (`notebooks/00..06`)?
- **Ý thầy kiểm tra:** Tư duy tổ chức dự án khoa học dữ liệu (Experimentation vs. Reproducible Pipeline).
- **Trả lời ăn điểm:** Có **3 lý do bắt buộc** không được nhét `E01–E10` vào `NB00–NB06`:
  1. **Tách bạch "Phòng thí nghiệm thử-sai" với "Dây chuyền tái lập sạch":** 10 thực nghiệm chạy tới **73 lượt (runs)** — trong đó có rất nhiều nhánh *cố tình làm hỏng dữ liệu* để kiểm chứng (tắt từng luật làm sạch, gắn thẻ `NOT_`/`BUT_` làm tụt F1, nhân bản câu tráo từ, cài Java chạy `RDRSegmenter`, thử `LR = 1e-5` làm underfit). Nhồi 73 runs đó vào `NB01–NB06` sẽ khiến pipeline chính dài hàng trăm cell, chạy lại mất hàng tiếng, khó tái lập và rất dễ sót biến toàn cục gây rò rỉ dữ liệu.
  2. **Tiết kiệm chi phí GPU & đúng tiến trình nghiên cứu (v3 → v4.1):** `E01–E10` được chạy tập trung ở giai đoạn **v3** (`7,776` câu train, 3 lớp cảm xúc + đa nhãn khía cạnh) để sàng lọc nhanh giả thuyết. Sau khi có bằng chứng định lượng đầy đủ (lưu ở `reports/experiments_log.csv` và tổng hợp ở `experiments/R00_tong_hop_thuc_nghiem.ipynb`), nhóm **chỉ chắt lọc những phát hiện đã chứng minh thắng và tương thích** để tích hợp vào pipeline chính **v4.1 True ABSA 5×4** (`NB00–NB06`).
  3. **Trung thực khoa học (Negative Results cũng có giá trị):** Việc lưu riêng các thực nghiệm thất bại (`E01`, `E04`, `E07` Phần 2, `E08` drop ties, `E10`) cho thấy nhóm **không chọn cấu hình theo cảm tính**, mà mọi quyết định trong `NB01–NB06` đều có bằng chứng thực nghiệm chứng minh *"tại sao chọn A và tại sao loại B"*.

#### Câu 26: Giữa `Random Swap` (`E10`) tăng nhẹ lên `0.7535` và `RDRSegmenter` (`E04`) tăng nhẹ lên `0.8507`, tại sao nhóm vẫn kiên quyết KHÔNG đưa 2 kỹ thuật này vào `NB01`/`NB04`?
- **Trả lời ăn điểm:**
  - **Không đưa `Random Swap` / `Deletion` / `Reverse Teencode` (`E10`):** Mức tăng `+0.0057` (`0.7478 → 0.7535`) chỉ đo trên TF-IDF túi từ (bag-of-words vốn không quan tâm thứ tự từ) ở 1 seed. Khi chuyển sang **True ABSA 5×4 trên PhoBERT**, tráo từ ngẫu nhiên là **cực kỳ nguy hiểm** vì dễ đảo chủ thể của tính từ (VD: *"Màn hình đẹp, pin yếu"* bị tráo thành *"Màn hình yếu, pin đẹp"* → **đầu độc nhãn 5×4**!), còn xóa từ ngẫu nhiên có thể xóa mất chữ `"không"` làm đảo ngược hoàn toàn cảm xúc! Riêng `Reverse Teencode` thậm chí làm tụt F1 xuống `0.7280–0.7421` vì bơm rác vào train trong khi lúc suy diễn câu đã được làm sạch.
  - **Không đưa `RDRSegmenter` (`E04`):** Trên GPU Colab, `RDRSegmenter` chỉ hơn `pyvi` đúng **`+0.0011`** Mean F1 (`0.8507` vs `0.8496`, thậm chí Sentiment F1 của `RDRSegmenter` còn *thấp hơn* `pyvi`: `0.7956` vs `0.8002`!), nhưng lại bắt buộc cài thêm **Java Runtime (JRE) + file JAR VnCoreNLP** rất nặng RAM cho máy 8 GB và dễ vỡ môi trường khi triển khai Web App FastAPI trên Windows. Chi phí vận hành quá lớn cho lợi ích bằng 0 nên chọn `pyvi` thuần Python là quyết định kỹ thuật tối ưu.

#### Câu 27: Tại sao nhóm thử gắn thẻ phủ định `NOT_` và vế sau `nhưng` `BUT_` (`E07`) để trị 2 nhóm lỗi lớn nhất trên Eyeball, nhưng cuối cùng lại BỎ không dùng?
- **Trả lời ăn điểm:** Khi soi lỗi Baseline trên `df_eyeball` ở `NB03`, nhóm thấy 2 nguyên nhân sai nhiều nhất là câu phủ định (`38.2%`) và câu chuyển ý sau `nhưng/tuy nhiên` (`34.5%`). Tuy nhiên, thực nghiệm `E07` Phần 2 chứng minh rõ: gắn tiền tố `NOT_word` làm tụt Dev F1 (`0.7478 → 0.7422`), gắn `BUT_prefix` làm tụt mạnh xuống **`0.7219`** (`but_slice` sập từ `0.6730 → 0.6106`), lặp 2 lần vế sau `nhưng` cũng tụt còn `0.7435`.
  - **Nguyên nhân sâu xa:** Với TF-IDF, tạo thêm từ nhân tạo `NOT_tốt`, `BUT_pin` làm **nổ chiều không gian từ vựng và làm thưa tần suất n-gram**. Còn với PhoBERT, gắn thẻ nhân tạo sẽ **phá vỡ ngữ pháp tự nhiên** vốn đã được pre-train; cơ chế Self-Attention của PhoBERT tự đọc được quan hệ phủ định và chuyển ý tốt hơn nhiều mà không cần chế thẻ thủ công!

---

## PHẦN 4. TRÌNH BÀY KỸ 10 THỰC NGHIỆM (`E01–E10`, 73 RUNS) & BẢNG QUYẾT ĐỊNH CHỌN / LOẠI

> **Nguồn đối chiếu trực tiếp:** `reports/experiments_log.csv` (`73` dòng log đầy đủ) và `experiments/R00_tong_hop_thuc_nghiem.ipynb` (Cell `00`–`13`, biểu đồ `reports/figures/r00_experiments_summary.png`). Tất cả 10 thực nghiệm được nhóm chia làm **4 mảng nghiên cứu** cho 4 thành viên:

### 4.1. Chi tiết từng thực nghiệm `E01` đến `E10`

| Mã & File | Mục tiêu thử nghiệm | Kết quả định lượng thực tế (từ `experiments_log.csv`) | Quyết định với Pipeline chính v4.1 (`NB00–NB06`) | Lý do TẠI SAO CHỌN hoặc TẠI SAO KHÔNG BỎ VÀO NB CHÍNH |
| :--- | :--- | :--- | :---: | :--- |
| **`E01`**<br>`E01_label_scheme_3vs4_class.ipynb` | Thử tách câu khen-chê lẫn lộn thành lớp thứ 4 (`Mixed`) ở cấp toàn câu (`3class` vs `4class`) | `3class`: **`0.7478`** (`neu_f1 = 0.5466`)<br>`4class`: **`0.6826`** (`-0.0652`, `neu_f1` sập còn `0.3667`) | **LOẠI** *(Không bỏ vào NB chính)* | Xé nhỏ dữ liệu làm lớp Trung lập đổ sập. Sang **v4.1**, ma trận `5×4` giải quyết tận gốc câu hỗn hợp ở cấp từng khía cạnh (và hậu xử lý tự suy ra `'Hỗn hợp'`) nên lớp `Mixed` toàn câu hoàn toàn thừa! |
| **`E02`**<br>`E02_tfidf_ablation_and_learning_curve.ipynb`<br>*(20 runs)* | Ablation tham số TF-IDF (`unigram / bigram / trigram`, `min_df`, `max_features=30k`) + mở rộng lưới `C` (`0.05..10.0`) | • `bigram 15k`: **`0.7478`** tốt hơn `unigram` (`0.7394`), `trigram` (`0.7448`), `30k` (`0.7427`, overfit gap `0.1863`).<br>• Aspect mở `C` lên `5.0–10.0`: Dev tăng **`0.8911 → 0.8992`**. | **CHỌN 1 PHẦN**<br>*(Giữ `bigram 15k` & mở `C` ở `NB03`; loại `trigram/30k`)* | Khẳng định cấu hình TF-IDF `NB03` không bị thiếu đặc trưng; `trigram/30k` không đưa vào NB chính vì chỉ tăng độ thưa và overfit (`train_f1` vọt lên 93–99% mà Dev giảm). |
| **`E03`**<br>`E03_cleaning_and_teencode_ablation.ipynb`<br>*(4 runs)* | Chứng minh tác động kết hợp của Làm sạch văn bản (`clean_text`) và Tách từ (`pyvi`) | `1_raw_only`: `0.7418`<br>`2_clean_no_pyvi`: `0.7368`<br>`3_raw_plus_pyvi`: `0.7395`<br>**`4_clean_and_pyvi`: `0.7478`** (cao nhất!) | **TÍCH HỢP CHÍNH THỨC**<br>*(`NB01`, `src/text_cleaner.py`)* | Chứng minh 2 bước phải đi **cặp đôi cộng hưởng**: thiếu `clean` thì `pyvi` tách sai teencode; thiếu `pyvi` thì từ ghép sau khi chuẩn hóa bị đứt rời làm rớt F1 (`-0.0110`). |
| **`E04`**<br>`E04_segmenter_pyvi_vs_rdrseg.ipynb`<br>*(2 runs GPU)* | So sánh bộ tách từ `pyvi` (thuần Python) vs `RDRSegmenter` (VnCoreNLP / Java) trực tiếp trên PhoBERT | `pyvi`: Mean F1 = **`0.8496`** (`sent=0.8002, asp=0.8991, unk=0.0383%`)<br>`RDRSegmenter`: Mean F1 = **`0.8507`** (`sent=0.7956, asp=0.9058, unk=0.0145%`) | **GIỮ `pyvi` / LOẠI `RDRSegmenter`** | Chênh lệch Mean F1 chỉ `+0.0011` (nhiễu 1 seed, thậm chí `sent_f1` còn giảm `-0.0046`), trong khi `RDRSegmenter` ép cài **Java JRE + JAR** nặng RAM và dễ lỗi khi chạy Web App trên Windows 8 GB RAM → **không bỏ vào NB chính**. |
| **`E05`**<br>`E05_phobert_maxlen_lr_epochs.ipynb`<br>*(4 runs GPU)* | Tìm bộ siêu tham số tối ưu `MAX_LEN` (`128` vs `256`) và `LR` (`1e-5 / 2e-5 / 3e-5`) cho PhoBERT | `128, lr=1e-5`: `0.8068` (underfit)<br>`256, lr=2e-5`: `0.8444` (`680.5s`)<br>`128, lr=2e-5`: `0.8482` (`633.7s`)<br>**`128, lr=3e-5`: `0.8597`** (`sent=0.8102, asp=0.9091`) | **TÍCH HỢP CHÍNH THỨC**<br>*(`NB04` v4.1 dùng `MAX_LEN=128, LR=3e-5`)* | `MAX_LEN=128` vẫn phủ **99.55%** chiều dài câu Dev, tăng tốc gấp rưỡi, ít tốn VRAM/RAM hơn hẳn `256` mà F1 tăng thêm **`+0.0153`**! Cấu hình `256` và `1e-5` bị loại khỏi NB chính. |
| **`E06`**<br>`E06_dedup_near_dup_and_star_conflict.ipynb`<br>*(5 runs)* | Kiểm toán near-duplicate (`cos >= 0.90` trên Dev) & phát hiện **4–5★ Khiếu nại ngầm** | • `dev_neardup_slice (n=5)` bị thuộc lòng `1.0000` trước lọc → rớt về thực chất `0.8222` sau lọc.<br>• Bắt 4–5★ chê (`54/701` câu = `7.70%`): `argmax` Precision `49.18%` → **`P(neg)>=0.5`** nâng lên **`71.43%`** (`P>=0.6` đạt `92.00%`). | **TÍCH HỢP & NÂNG CẤP**<br>*(`NB01` lọc near-dup 2 bước; `NB04/NB06` 3 mức Khiếu nại ngầm)* | Phát hiện thực tế cực giá trị: biến ý tưởng `E06` thành quy trình lọc near-dup có bỏ dấu chấm lặp ở `NB01` và hệ thống phân cấp 3 mức `Không / Nhẹ / Cao` đạt F1 Cao `0.7475` trên Test v4.1. |
| **`E07`**<br>`E07_normalization_negation_and_but_clause.ipynb`<br>*(12 runs)* | • **Phần 1:** Leave-one-rule-out tắt từng nhóm luật trong `text_cleaner.py`<br>• **Phần 2:** Thử thẻ `NOT_word`, `BUT_prefix`, lặp 2× vế sau `nhưng` | • **P1 (`full_clean = 0.7478`):** Tắt `multi_teencode` rớt `-0.0103` (`0.7375`), `elongation` `-0.0034`, `cam` `-0.0030`, `single_teencode` `-0.0021`, `emoji` `-0.0012`; tắt `pii` `0.7485`.<br>• **P2:** `NOT_` tụt `0.7422`; `BUT_prefix` sập **`0.7219`**; `but_double` `0.7435`; gộp cả hai `0.7317`. | **P1: GIỮ NGUYÊN 6 LUẬT**<br>**P2: LOẠI HOÀN TOÀN** | • P1 chứng minh từng luật trong `src/text_cleaner.py` đều có ích (riêng `pii` giữ bắt buộc để bảo mật dữ liệu).<br>• **P2 không bỏ vào NB chính** vì phá vỡ phân bố từ vựng (tạo từ hiếm nhân tạo), làm tụt F1 cả tổng thể lẫn lát cắt câu có `nhưng` (`0.6730 → 0.6106`). |
| **`E08`**<br>`E08_tie_break_labeling.ipynb`<br>*(4 runs)* | Thử 4 luật xử lý **`16.2%` câu hòa khen = chê** trong gán nhãn 3 lớp (`tie_neutral`, `tie_negative`, `tie_specific_aspect`, `drop_ties_train`) | `tie_neutral`: `0.7478` (`fair_non_tie=0.6568`)<br>`tie_negative`: `0.6934` (nhưng `neg_f1` vọt lên **`0.8649`**)<br>`drop_ties_train`: tổng thể sập **`0.6531`** (`neu_f1=0.2643`), dù `fair_non_tie` lên `0.7166`. | **CHUYỂN HÓA THÀNH KIẾN TRÚC 5×4 / LOẠI `drop_ties_train`** | Chính `E08` chứng minh ép câu vừa khen vừa chê về 1 nhãn luôn bị mâu thuẫn → là động lực trực tiếp lên **True ABSA 5×4** (kế thừa ưu tiên `Neg > Neu > Pos` trong cùng nhóm). **Không bỏ `drop_ties_train` vào NB chính** vì vứt mất `16.2%` review thực tế khiến mô hình mù câu hỗn hợp! |
| **`E09`**<br>`E09_class_imbalance.ipynb`<br>*(6 runs)* | So sánh 4 cách trị mất cân bằng (`none`, `balanced`, `smooth`, `oversample_neu`) & tune **5 ngưỡng riêng** Multi-Label | • Sentiment: `none (0.7150)` < `smooth (0.7400)` < `balanced (0.7478)` < `oversample_neu (0.7521)`.<br>• Multi-label Aspect: ngưỡng cố định `0.5` (`0.8911`) → **5 ngưỡng riêng OOF** (`0.40/0.46/0.42/0.46/0.30`) vọt lên **`0.9047` (`+0.0136`)**. | **CHỌN 5 NGƯỠNG OOF & `weight_smooth` / LOẠI `oversample_neu`** | Đưa 5 ngưỡng OOF vào `NB03` và nguyên lý trọng số làm mịn căn bậc hai (`power=0.5`) vào `NB04` v4.1. **Không bỏ `oversample_neu` vào v4.1** vì trong `5×4`, nhân bản 1 câu có `Neutral` ở khía cạnh A sẽ làm méo phân bố 4 khía cạnh còn lại và dễ gây overfit trên PhoBERT. |
| **`E10`**<br>`E10_data_augmentation.ipynb`<br>*(14 runs)* | Thử 3 kỹ thuật tăng cường dữ liệu cho lớp Trung lập (`Random Swap`, `Random Deletion 10%`, `Reverse Teencode`, hệ số `×0.5` & `×1.0`) | `no_aug_balanced`: `0.7478` (`no_aug_none`: `0.7150`)<br>`swap_x1.0_none`: `0.7535` (`+0.0057`)<br>`del10_x1.0_none`: `0.7527`<br>`rev_teen_*`: sập còn **`0.7280 – 0.7421`** | **LOẠI HOÀN TOÀN** *(Không bỏ vào NB chính)* | 1. `Reverse Teencode` gây lệch phân bố làm tụt F1.<br>2. Với **ABSA 5×4 trên PhoBERT**, `Random Swap` cực kỳ rủi ro vì dễ **tráo nhầm tính từ giữa 2 khía cạnh** (*"màn đẹp, pin yếu"* → *"màn yếu, pin đẹp"* = hỏng nhãn thật!), còn `Deletion` dễ xóa mất từ phủ định `"không"` → tuyệt đối không đưa vào NB chính! |

### 4.2. Tóm tắt 1 câu để trả lời gọn khi thầy hỏi *"Nhóm thực nghiệm nhiều thế thì rốt cuộc giữ gì, bỏ gì?"*
> *"Thưa thầy, nhóm chạy tổng cộng **10 thực nghiệm (`73` runs)** lưu minh bạch ở `experiments/R00_tong_hop_thuc_nghiem.ipynb`: giữ lại những thứ thực sự thắng và an toàn cho sản xuất (**6 luật làm sạch + `pyvi` từ `E03/E04/E07`, `MAX_LEN=128 & LR=3e-5` từ `E05`, lọc near-dup & cảnh báo Khiếu nại ngầm từ `E06`, nguyên lý `5×4` & `Neg>Neu>Pos` từ `E08`, trọng số làm mịn `power=0.5` & ngưỡng OOF từ `E02/E09`**); đồng thời kiên quyết **loại khỏi notebook chính** các phương án làm tụt F1, gây nặng môi trường hoặc có nguy cơ làm hỏng nhãn đa khía cạnh (`E01` 4-class Mixed, `E04` RDRSegmenter cần Java, `E07` thẻ `NOT_/BUT_`, `E08` drop ties, `E09` oversample, `E10` Random Swap/Deletion/Reverse Teencode)."*

---

## PHẦN 5. BẢN ĐỒ GIẢI PHẪU CODE: "THẦY HỎI CHỖ NÀO → MỞ ĐÚNG CELL NÀO & ĐỌC TỪNG DÒNG"

Nếu trong lúc hỏi đáp, giảng viên yêu cầu *"Em mở code chỗ X lên giải thích từng dòng cho thầy nghe"*, hãy tra nhanh bảng dưới đây:

### 5.1. Tiền xử lý & Gán nhãn (`NB00`, `NB01`, `src/text_cleaner.py`, `src/labels.py`)

| Thầy hỏi về... | Mở đúng file & vị trí | Từng dòng làm gì (đọc thuộc ý chính) |
| :--- | :--- | :--- |
| **Gán nhãn True ABSA 5×4 & xung đột cùng nhóm** | `NB00` Cell `14` & `src/labels.py` dòng `99–112` | 1. `_PAIR_RE.findall(lbl)` tách tất cả cặp `{ASPECT#Polarity}` từ chuỗi nhãn gốc.<br>2. Khởi tạo `absa = [0, 0, 0, 0, 0]` (mặc định `0=Không có`).<br>3. Bỏ qua `OTHERS`; tra `g = ASPECT_MAP[asp]` (`0..4`) và `s = _ABSA_POL_MAP[pol]` (`1/2/3`).<br>4. So sánh độ ưu tiên `_POL_PRIORITY` (`Neg=3 > Neu=2 > Pos=1 > None=0`): nếu lớn hơn thì ghi đè `absa[g] = s`.<br>5. Đếm nhóm có `len(grp_pols[g]) > 1` để bật cờ `has_conflict`. |
| **7 bước làm sạch + PII + Teencode** | `NB01` Cell `14` & `src/text_cleaner.py` dòng `253–334` | 1. Chặn `None/NaN/pd.NA` → `''`.<br>2. Chuẩn hóa Unicode `NFC`, xóa ký tự ẩn `\ufe0f/\u200d`, sửa `₫` dính chữ thành `đ`, chuẩn hóa dấu ngoặc.<br>3. Map emoji lặp/đơn qua `_EMOJI_MAP`, xóa icon không hỗ trợ tránh `<unk>`.<br>4. Ẩn danh theo thứ tự: URL → Email (chỉ chạy nếu có `'@'` tránh ReDoS) → Bare domain → Mã đơn → SĐT → Tên người (`_mask_person` có kiểm tra ngữ cảnh tránh che nhầm địa chỉ/tên hãng).<br>5. Đổi `kkk/haha` → `cười`, rút gọn nguyên âm tách riêng `u`/`ư`, rút phụ âm giữ whitelist `_DOUBLE_LETTER_WORDS`.<br>6. Chuẩn hóa teencode (`cam`, đơn chữ `k/m/v/r/j/z`, đa chữ `_TEENCODE_DICT`) có kiểm tra số đứng trước (`max(0, start-16)` $O(1)$).<br>7. Đổi `_PHONE_` → `[PHONE]` và xử lý `lowercase` nếu được yêu cầu. |
| **Chống Data Leakage & Near-Dup + SHA-256** | `NB01` Cell `19, 21, 23, 29` | • **Cell 19:** Tạo `_norm_key`, `groupby('_norm_key')[lbl_cols].transform('nunique').max(axis=1)` → giữ dòng có `grp_tr == 1` (loại sạch nhóm mâu thuẫn nhãn), rồi `drop_duplicates(keep='first')`.<br>• **Cell 21:** `df_train = df_train[~df_train['sentence_clean'].isin(s_dev | s_test)]` đảm bảo 0 câu trùng chéo.<br>• **Cell 23:** Gọi `dedup_remove_train_neardup(..., threshold=0.90, min_words=5)` tính cosine trên TF-IDF `char_wb (3..5)`, loại 5 câu trùng thật và giữ 7 câu trong `NEARDUP_KEEP_IDS`.<br>• **Cell 29:** Tính `_fp = hashlib.sha256(...)[:16]` và `assert len(df_train) == 7762 and _fp == 'ad1b0833a88851e2'` trước khi lưu `*_clean.csv`. |

### 5.2. Áp dụng Mô hình Baseline & Frozen PhoBERT + 6-View ML Stacking (`NB03`, `NB04`, `src/modeling.py`)

| Thầy hỏi về... | Mở đúng file & vị trí | Từng dòng làm gì (đọc thuộc ý chính) |
| :--- | :--- | :--- |
| **Chia Dev 3 phần** | `NB03` Cell `08` & `src/modeling.py` | 1. `_build_safe_strata` tạo nhãn ghép `sentiment + '_' + aspect_group` (tự gộp các nhóm hiếm `< min_count` về `sentiment` để `train_test_split` không lỗi).<br>2. Lần 1 cắt 250 mẫu ra `df_eyeball`.<br>3. Lần 2 cắt 300 mẫu từ phần còn lại ra `df_calib`, phần dư (`560`) là `df_val`. |
| **Train Baseline 5×4 (TF-IDF + ML)** | `NB03` Cell `18` & Cell `52` | 1. Cell `18`: Khai báo `tfidf_params` (`ngram_range=(1,2)`, `max_features=15000`, `sublinear_tf=True`, regex giữ `[PHONE]` & 1 ký tự).<br>2. Cell `52`: Lặp qua 2 họ `LogisticRegression` và `LinearSVC`, với mỗi `C ∈ [0.5, 1.0, 2.0]` chạy `cross_val_predict` 5-fold đặt `TfidfVectorizer` bên trong `Pipeline` cho từng đầu `j=0..4`.<br>3. Ghép 5 cột dự đoán `np.column_stack(cv_preds)` chấm `compute_absa_metrics`, chọn `best_c`, fit trên Train, chấm `Val Dev` để chọn họ thắng (`LogisticRegression C=2.0` ở v4.3). |
| **Frozen PhoBERT Extractor & Khởi tạo PII** | `NB04` Cell `06–07` & `src/modeling.py` | 1. `FrozenPhoBertExtractor`: Nạp `vinai/phobert-base-v2` với `add_pooling_layer=False`, khóa cứng `p.requires_grad = False` (`0` trainable params).<br>2. `init_semantic_pii_embeddings()`: Thêm 5 special token PII vào tokenizer → `resize_token_embeddings` → gán vector tĩnh bằng trung bình embedding tiếng Việt tương ứng (`"số điện_thoại"`, `"mã đơn_hàng"`...).<br>3. `extract()`: Chạy 1 pass `torch.inference_mode()` trích 4 góc nhìn (`mean_last1`, `max_last1`, `mean_last4`, `cls_last1`), ghép `mean_max` (1,536d, L2-normalized). |
| **Rich Hybrid Features & 6-View OOF Stacking** | `NB04` Cell `08–15` & `src/modeling.py` | 1. `extract_domain_features` tạo 30 đặc trưng miền (độ dài, phủ định, từ chuyển ý, 5 từ điển khía cạnh & xung đột); `build_hybrid_features` ghép `mean_max` (1,536d × 1.2) + Word TF-IDF 20k + Char-WB 30k (× 0.8) + Domain 30 (× 0.4).<br>2. Tính 5-fold Stratified OOF hoàn toàn trong `df_train` cho 6 góc nhìn Level-1 (Hybrid LogReg `C=1.0`, Hybrid LinearSVC `C=0.2`, 2-Stage Hierarchical, Hybrid LightGBM, Pure Semantic, Pure Lexical).<br>3. Train Level-2 Cross-Aspect Meta `LogisticRegression(C=0.1, power=0.25)` trên 120 chiều log-odds → thắng tuyệt đối trên `df_val` (`0.7847`, `4cls = 0.7239`). |
| **Hiệu chuẩn 1 tầng & Ngưỡng `0.4579`** | `NB04` Cell `16–18` & `src/modeling.py` | 1. Chạy `predict_phobert_ml_probs(..., apply_calibration=False)` lấy log-odds thô trên 300 câu `df_calib`.<br>2. `ABSATemperatureScaler().fit()`: Vòng lặp `j=0..4`, dùng `L-BFGS-B` tìm $T_j$ cực tiểu hóa NLL từng đầu (`T = [1.2612, 1.0571, 0.9904, 1.0693, 0.8562]`).<br>3. `tune_absa_calib_threshold()`: Lấy phân vị 15% của `min_conf` trên `df_calib` → `review_conf_threshold = 0.4579`, lưu vào `calibration.json`. |
| **Hậu kiểm ECE & Khiếu nại ngầm Test** | `NB04` Cell `19–21` | 1. Chia 10 bin đều `[0, 1]` tính Top-Label `ECE = 0.0106–0.0404` (`BATTERY = 0.0106`).<br>2. Chấm `Test ABSA Macro-F1 = 0.7748` (`+0.0287` vs Baseline, 95% CI `[+0.0201, +0.0368]`, thắng 5/5 khía cạnh).<br>3. Gọi `classify_silent_complaint_levels` trên 1,397 câu `n_star >= 4` → Macro F1 `0.7110`, mức Cao F1 `0.6957` (`+4.90%` vs Baseline `0.6467`). |

### 5.3. Giải thích XAI, Excel bẩn, Thực nghiệm & Web App (`NB05`, `NB06`, `R00`, `webapp/`)

| Thầy hỏi về... | Mở đúng file & vị trí | Từng dòng làm gì (đọc thuộc ý chính) |
| :--- | :--- | :--- |
| **SHAP Toàn cục & Fidelity** | `NB05` Cell `04` | 1. Nạp `tfidf_vectorizer.pkl`, biến đổi Train và toàn bộ `2,224` câu Test.<br>2. Lấy mẫu nền `bg_tr = shap.sample(X_tr, 100)`.<br>3. Train 5 đầu `LogisticRegression` 4 lớp, tạo `shap.LinearExplainer`, tính theo batch 256 câu, chỉ cộng giá trị SHAP lớp `NEG_IDX=1` tại các từ thực sự xuất hiện trong câu (`pres_b`).<br>4. Đo Fidelity: `(lr_pred_mat == pho_pred_mat).mean()` → **`87.88%`** (`54.81%` khớp 5/5). |
| **Occlusion XAI trực tiếp trên Frozen PhoBERT + ML** | `NB05` Cell `09` | 1. Tách câu thành từng từ `words = sentence_seg.split()`.<br>2. Tạo bản sao câu gốc + $L$ biến thể lần lượt thay từ thứ $i$ bằng `[UNK]`.<br>3. Chạy 1 batch qua `FrozenPhoBertExtractor` + `predict_phobert_ml_probs`, tính độ sụt `base_p - probs[i+1]`: từ nào che đi làm xác suất `Negative` rớt sâu nhất chính là từ quan trọng nhất. |
| **Trích xuất từ khóa 5 cụm Insights** | `NB05` Cell `12` | 1. `CountVectorizer(ngram_range=(1,2), binary=True)` đếm số review chứa từng từ (Document Frequency) trong cụm `sub_df` và phần còn lại `rest_df`.<br>2. Tính `lo = log(sub_p) - log(rest_p)` và nhân `log1p(sub_df)` để ưu tiên từ vừa đặc trưng vừa xuất hiện nhiều (`>= 5` review).<br>3. Lọc `VN_STOP` và chạy `assign_unique_cluster_keywords` để mỗi từ chỉ thuộc 1 cụm duy nhất; chọn 2 câu ví dụ tự tin cao nhất không trùng nhau giữa các cụm. |
| **Dynamic CPU Router & Xuất Excel an toàn** | `NB06` Cell `28–31` & `webapp/backend/app/engine.py` | 1. `read_any_file` (Magic Bytes) → `pick_best_sheet` → `detect_header_row` → `build_clean_table` (unmerge đúng `merged_ranges`) → `mask_tabular_pii` → `segment_words`.<br>2. Chạy đo thử `probe` 8 dòng đầu qua Frozen PhoBERT + 6-View Stacking (`118.2 ms/câu`), tính `est_total = sec_per_row * n_rows`. Nếu `<= 60s` thì chạy tiếp từ dòng 8 đến hết theo batch 32 (tái dùng kết quả 8 dòng đầu!); nếu `> 60s` fallback Baseline TF-IDF.<br>3. Gọi `build_absa_postprocess` gắn đủ 11 cột dự đoán → qua `sanitize_excel_dataframe` chống Formula Injection → xuất `.xlsx`. |
| **Tổng hợp 10 thực nghiệm `E01–E10` & Đối chiếu v4.3** | `experiments/R00_tong_hop_thuc_nghiem.ipynb` Cell `01, 11, 12, 13` | 1. Cell `01`: Đọc tự động `73` runs từ `reports/experiments_log.csv` và thống kê số run + `best_dev_f1` theo từng nhóm `E01..E10`.<br>2. Cell `03, 05, 07, 09`: Bảng đối chiếu 4 mảng thực nghiệm của 4 thành viên.<br>3. Cell `11`: Vẽ biểu đồ tổng hợp 4 khung `reports/figures/r00_experiments_summary.png`.<br>4. Cell `12–13`: Bảng chốt cấu hình thắng và đối chiếu rõ sang kết quả `v4.3` (`0.7748`). |
| **API dự đoán 1 câu trên Web App** | `webapp/backend/app/engine.py` & `main.py` | 1. `main.py` kiểm tra Pydantic (`text` 1..5000 ký tự, `star_rating` `1..5` hoặc `None`).<br>2. `engine.predict_one()` gọi `clean_text` → `segment_words` → `check_no_content` → suy diễn Frozen PhoBERT + 6-View Stacking (hoặc Baseline nếu bật `force_fallback`) → `build_absa_postprocess` → `_compute_shap_tokens` (`lr.coef_[2] - lr.coef_[0]`).<br>3. Trả JSON chuẩn RFC 8259 (0 `NaN`) ra React hiển thị ma trận 5×4. |

---

## PHẦN 6. CHECKLIST 60 GIÂY TRƯỚC KHI VÀO PHÒNG BẢO VỆ

- [ ] Đã kiểm tra server chạy tốt tại `http://127.0.0.1:8000` và hiện chấm xanh `FrozenPhoBERT_ML_Ensemble ONLINE`.
- [ ] Đã mở sẵn VS Code (hoặc Jupyter) ở thư mục `d:\E-commerce` để nếu thầy hỏi code có thể nhảy ngay tới `src/text_cleaner.py`, `src/modeling.py` (`FrozenPhoBertExtractor` có `requires_grad = False`), `NB01`, `NB04`, `NB05`, `NB06`, và `experiments/R00_tong_hop_thuc_nghiem.ipynb`.
- [ ] Đã thuộc 4 con số đinh `v4.3`: **ABSA Macro-F1 = `0.7748` (`+0.0287` vs Baseline, CI 95% `[+0.0201, +0.0368]`, vượt cả 5/5 khía cạnh)** · **Hiệu chuẩn 1 tầng `τ = 0.4579` (`ECE 0.0106–0.0404`, Precision bắt lỗi `82.64%`)** · **Khiếu nại ngầm Cao F1 = `0.6957` (`+4.90%` vs Baseline, Macro `0.7110`)** · **Excel bẩn `10/10` PASS · CPU `118 ms/câu`** (và **SHAP Fidelity `87.88%`**, **6-View Cross-Aspect Level-2 OOF Stacking**).
- [ ] Tự tin giữ phong thái: không cần nói nhanh quá — demo tới đâu chỉ tay vào đúng con số trên màn hình tới đó!
