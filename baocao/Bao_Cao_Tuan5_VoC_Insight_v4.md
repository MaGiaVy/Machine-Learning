# BÁO CÁO TUẦN 5 & TỔNG KẾT ĐỒ ÁN MÔN HỌC — VoC-INSIGHT v4.4 (CLAUSE-AWARE ASPECT POOLING + 8-VIEW CLASSICAL ML STACKING, TRUE ABSA 5×4)


**Bảng 1: Thông tin nhóm và tài nguyên bàn giao dự án VoC-Insight v4.4**

| Thông tin chung | Chi tiết |
|---|---|
| Môn học / Lớp | [Điền tên môn học Máy học / Mã lớp] |
| Giảng viên hướng dẫn | [Điền họ tên Giảng viên] |
| Giai đoạn báo cáo | Tuần 5 — Hoàn thiện kiến trúc v4.4 (Clause-Aware Aspect Pooling trên Frozen PhoBERT + Frozen BGE-M3, Cleanlab Audit, Dual-Mode Web App) |
| Thành viên 1 | [Họ và tên - MSSV] — Dữ liệu, Anti-Leakage, E06 (Near-dup & Khiếu nại ngầm), Kiểm định nhãn Cleanlab |
| Thành viên 2 | [Họ và tên - MSSV] — Tiền xử lý (tách dính dấu câu, slang, ngữ cảnh bh), E03, E07, NB05 & NB06 |
| Thành viên 3 | [Họ và tên - MSSV] — Nhãn đa khía cạnh 5×4, E01, E08, E09 (Mất cân bằng & ngưỡng), Baseline NB03 |
| Thành viên 4 | [Họ và tên - MSSV] — Clause-Aware Aspect Pooling, Frozen PhoBERT + BGE-M3 Extractor, 8-View OOF Stacking, NB04/07/08 & Web App Dual-Mode |
| Kho mã nguồn (GitHub) | https://github.com/MaGiaVy/Machine-Learning |
| Gói mô hình ML (Offline) | ⚡ Nhanh: models/phobert_ml_absa_v4.pkl (38.99 MB, 180.9 ms/câu, 1033 MB RAM) \| 🎯 Chính xác: models/phobert_ml_absa_v44_accurate.pkl (41.42 MB, 789.5 ms/câu, 1811 MB RAM, lazy-load) |


## 1. Tóm tắt đề tài và mục tiêu tuần 5

Trong thương mại điện tử (TMĐT), đánh giá sao trung bình thường che giấu các lỗi sản phẩm nghiêm trọng: nhiều khách hàng vẫn chấm 4–5 sao nhưng phàn nàn cụ thể về pin tụt nhanh, giật lag hoặc dịch vụ bảo hành ("khiếu nại ngầm"). Trên tập huấn luyện sạch UIT-ViSFD (7,762 đánh giá điện thoại di động tiếng Việt), có tới 20.64% tổng số đánh giá (tương đương 32.56% trong nhóm 4–5 sao) chứa ít nhất một khía cạnh bị chê.

Đề tài VoC-Insight xây dựng pipeline học máy end-to-end từ làm sạch văn bản, che thông tin cá nhân (PII), chống rò rỉ dữ liệu, phân tích lỗi & kiểm định nhãn bằng Cleanlab, đến bài toán True Aspect-Based Sentiment Analysis (ABSA 5×4): dự đoán đồng thời 4 trạng thái (0=Không đề cập, 1=Tiêu cực, 2=Trung lập, 3=Tích cực) cho cả 5 nhóm khía cạnh (Hiệu năng & Cấu hình, Màn hình & Camera, Thời lượng Pin & Sạc, Giá cả & Hậu mãi, Thiết kế & Tổng quan). Ở phiên bản hoàn thiện v4.4, nhóm giải quyết tận gốc giới hạn trộn tín hiệu câu đối lập của vector toàn câu bằng kỹ thuật Clause-Aware Aspect Pooling trên 2 encoder đóng băng 100% (vinai/phobert-base-v2 và BAAI/bge-m3) kết hợp 8-View Cross-Aspect ML Stacking, cùng hệ thống giải thích SHAP + Occlusion, 5 cụm Actionable Insights và Web App 2 chế độ (⚡ Nhanh / 🎯 Chính xác).

**Cam kết tuân thủ chuẩn môn Máy học: **Toàn bộ hệ thống tuân thủ tuyệt đối chuẩn môn học Máy học (Machine Learning): (1) Hai encoder vinai/phobert-base-v2 và BAAI/bge-m3 được đóng băng 100% (requires_grad=False, torch.inference_mode(), 0 bước lan truyền ngược, 0 fine-tune); (2) Toàn bộ lớp phân loại và stacking sử dụng thuần thuật toán Máy học cổ điển (LogisticRegression, LinearSVC, LightGBM, ABSATemperatureScaler); (3) Không sử dụng bất kỳ API trả phí/mô hình LLM bên ngoài nào (0 external API calls).


**Bảng 2: Tổng hợp mức độ hoàn thành mục tiêu Tuần 5 (phiên bản chốt v4.4)**

| Mục tiêu tuần 5 | Kết quả đạt được của nhóm (v4.4 — Clause-Aware Aspect Pooling + 8-View Classical ML Stacking) | Trạng thái |
|---|---|---|
| Khóa dữ liệu sạch & chống leakage | Train 7,762 / Dev 1,110 (250 eyeball, 300 calib, 560 val) / Test 2,224; 0 trùng lặp chéo; khóa SHA-256 ad1b0833a88851e2; sạch 99.8% dính dấu câu, 0 chuỗi chấm lặp và phân giải ngữ cảnh "bh". | Hoàn thành |
| Phân tích lỗi & Kiểm định nhãn Cleanlab | Chẩn đoán 451 lỗi trên df_val (60.1% Detection / 39.9% Polarity; lát cắt đối lập 0.6864 vs 0.7262). Soát tay 300 câu Train nghi nhiễu nhất (133 giữ / 167 sửa / 213 nhãn) và thực hiện thực nghiệm đối chứng Gate G1 (bác bỏ vì lệch chuẩn với dev chưa sửa: -0.0040). | Hoàn thành |
| Đột phá v4.4 bằng Clause-Aware Aspect Pooling (100% Frozen) | Chế độ 🎯 Chính xác (8-View) đạt Test ABSA Macro F1 = 0.7942 (+0.0480 vs Baseline, CI 95% [+0.0387, +0.0571]; +0.0193 vs v4.3, CI [+0.0125, +0.0257]), thắng cả 5/5 khía cạnh với Mean 4-cls = 0.7316 và Val→Test gap chỉ 0.0018. | Hoàn thành |
| Chế độ ⚡ Nhanh tối ưu CPU & Tái lập toàn bộ pipeline | Chế độ ⚡ Nhanh (7-View, chỉ PhoBERT đóng băng) đạt Test ABSA = 0.7914 (+0.0166 vs v4.3), chạy CPU 180.9 ms/câu (RAM 1033 MB). Toàn bộ 20 notebook (NB00–08 + E01–10 + R00) chạy sạch; 90/90 tests PASS. | Hoàn thành |
| Hiệu chuẩn 1 tầng thuần & kiểm duyệt thông minh | Temperature Scaling 1 tầng trên df_calib: 🎯 Chính xác ECE = 0.0080–0.0415, τ=0.4428, gắn cờ 13.08% test (Precision bắt lỗi 79.04%); ⚡ Nhanh τ=0.4404, Precision 81.17%. | Hoàn thành |
| Sản phẩm Web App Dual-Mode & tài liệu bàn giao | NB06 đọc 10/10 file Excel bẩn + Web App 1-server FastAPI/React Liquid-Glass có thanh chuyển ⚡ Nhanh (mặc định) / 🎯 Chính xác (lazy-load, giới hạn Excel ≤ 300 dòng), chạy hoàn toàn offline. | Hoàn thành |


## 2. Lịch sử làm việc trong tuần 5

Toàn bộ tiến độ tuần 5 (từ hoàn thiện v4.3 đến đột phá v4.4) được ghi nhận minh bạch qua lịch sử commit Git:


**Bảng 3: Lịch sử làm việc Tuần 5 (từ v4.0 → v4.3 → v4.4)**

| Giai đoạn | Thành viên thực hiện | Nội dung công việc chính | Sản phẩm / Minh chứng | Trạng thái |
|---|---|---|---|---|
| Ngày 1–2 | Thành viên 1 & 3 | Chuẩn hóa nhãn True ABSA 5×4, khóa dedup 3 tầng & SHA-256 fingerprint; huấn luyện Baseline TF-IDF + LogisticRegression(C=2.0) đồng nhất 5×4. | src/labels.py, NB00–NB03, baseline_absa_5x4.pkl | Hoàn thành |
| Ngày 3–4 | Thành viên 4 | Xây dựng Frozen PhoBERT (mean+max 1,536d) + Rich Hybrid Features + 6-View Cross-Aspect Level-2 OOF Stacking (v4.3 đạt Test 0.7748) & hiệu chuẩn 1 tầng. | src/modeling.py, NB04 (v4.3), R00 | Hoàn thành |
| Ngày 5 | Cả nhóm (4 TV) | Phân tích lỗi có hệ thống (NB08 Part A: 60.1% detection, đối lập 0.6864), chạy Cleanlab soát tay 300 câu Train & kiểm chứng Gate G1 (bác bỏ -0.0040 do lệch chuẩn annotator). | src/error_analysis.py, src/label_review.py, NB08, cleanlab_label_review.xlsx | Hoàn thành |
| Ngày 6 | Thành viên 4 & 2 | Phát triển Clause-Aware Aspect Pooling (src/aspect_features.py) trên Frozen PhoBERT + Frozen BGE-M3 (Colab T4, 2.56 phút), kiểm định Gate G2/G3a/G3b/G4 → v4.4 đạt Test 0.7942. | src/aspect_features.py, NB04, NB05, NB06, NB07, model_metadata.json | Hoàn thành |
| Ngày 7 | Cả nhóm (4 TV) | Nâng cấp Web App 2 chế độ (⚡ Nhanh / 🎯 Chính xác), chạy sạch 90/90 tests (75 core/release + 15 backend API), đồng bộ README, Báo cáo, Slide & Cẩm nang bảo vệ. | webapp/, tests/, README.md, baocao/ | Hoàn thành |


### 2.2. Nhật ký Chỉnh sửa, Khó khăn, Data Leakage & Xử lý Lỗi từ Đầu Dự án

Toàn bộ các lỗi thực tế, rủi ro rò rỉ dữ liệu và quyết định loại bỏ (negative results) trong quá trình nghiên cứu đều được ghi nhận trung thực theo lịch sử Git:


**Bảng 4: Nhật ký thực tế các khó khăn, rủi ro data leakage và xử lý lỗi (v1 → v4.4)**

| Giai đoạn | Vấn đề / Khó khăn thực tế gặp phải | Nguyên nhân gốc rễ | Giải pháp đã áp dụng & Kiểm chứng |
|---|---|---|---|
| v1–v2 (Tuần 1–2) | Lỗi đảo dấu SHAP ở NB05 (từ tích cực hiển thị nhầm sang tiêu cực) và file Excel xuất thô bị vỡ cấu trúc. | Lọc top SHAP bằng trị tuyệt đối thay vì lọc đóng góp dương lớp Negative (sv_neg > 0); thiếu parser cho file HTML đội lốt .xls và merged cells. | Sửa điều kiện sv_neg_one[i] > 0; xây dựng src/excel_ingestion.py xử lý thành công 10/10 file bẩn (test_task6 PASS). |
| v3 (Tuần 3) | Phát hiện rủi ro Data Leakage từ câu trùng & gần trùng giữa Train/Dev/Test; bản lọc near-dup đầu ở E06 xóa oan 32 câu Train. | Tính cosine trên chuỗi còn giữ chuỗi dấu chấm lặp (".......") khiến các câu khác nghĩa bị ghép trùng; tập gốc có cặp trùng văn bản nhưng mâu thuẫn nhãn. | Bỏ dấu câu lặp (_strip_punct_words) + min_words ≥ 5; hoàn thành 10 thực nghiệm E01–E10 (73 runs, 0 chạm Test). |
| v4.0–v4.2 (Tuần 4) | Sự cố Windows 8GB RAM (GridSearchCV BrokenProcessPool, SHAP OOM 255 MiB); cờ needs_review cũ (ngưỡng 0.73) gắn cờ tới ~49% Test. | n_jobs=-1 mở nhiều process vượt RAM; SHAP densify toàn bộ ma trận cùng lúc; ngưỡng cố định quá cao. | Đổi n_jobs=1 + error_score=raise; batch SHAP 256 dòng; định chuẩn needs_review theo ngân sách 15% trên df_calib. |
| v4.3 (Tuần 5) | LinearSVC C=0.5 overfit (gap >21%); 17.4% câu dính dấu câu và chữ viết tắt "bh" đa nghĩa (bảo hành vs bây giờ) gây FP ở PRICE_SER. | Chưa tinh chỉnh C chống overfit; từ điển teencode map cứng "bh → bảo hành". | Hạ LinearSVC C=0.2, LogReg C=1.0; nâng cấp src/text_cleaner.py tách 99.8% dính dấu câu và giải nhập nhằng ngữ cảnh "bh"; xây 6-View Stacking đạt 0.7748. |
| v4.4 (Tuần 5) | Trần hiệu năng v4.3 (0.7748): câu đối lập khen-chê bị trộn vector toàn câu; Gate G1 sửa 213 nhãn Cleanlab làm Val tụt -0.0040; G3a thêm bge_sem toàn câu làm Val tụt -0.0033; ổ C còn ít dung lượng (1.47 GB). | Global pooling nén cả câu vào 1 vector nên khía cạnh A lẫn cảm xúc khía cạnh B; sửa nhãn trên Train tạo lệch quy ước với Dev/Test gốc chưa sửa; cache HF mặc định lưu ổ C. | Gate Val mù tự động bác bỏ G1 & G3a; Clause-Aware Aspect Pooling (G2 +0.0074, G3b +0.0039) phá trần đạt Test 0.7942 (+0.0193 vs v4.3); thêm VOC_HF_CACHE/.hf_cache trên ổ D và chế độ ⚡ Nhanh mặc định. |


## 3. Tóm tắt quá trình phát triển từ tuần 1 đến tuần 5

Dự án phát triển qua 5 bước tiến hóa liên tiếp, trong đó mỗi quyết định đều được kiểm chứng bằng cổng đánh giá mù (blind validation gate) trên df_val trước khi mở tập Test:


**Bảng 5: Tiến trình phát triển hệ thống VoC-Insight từ Tuần 1 đến bản chốt v4.4**

| Giai đoạn | Mục tiêu chính | Vấn đề phát hiện | Giải pháp & Kết quả chuyển giao |
|---|---|---|---|
| Tuần 1–2 (v1 – v2) | Khám phá UIT-ViSFD, xây pipeline làm sạch cơ bản & baseline TF-IDF cảm xúc 3 lớp. | Nhãn suy từ số sao gây leakage; trùng lặp giữa các tập; Excel thực tế bẩn. | Tách nhãn thuần text; xây src/text_cleaner.py (NFC, PII, Teencode, pyvi) và src/excel_ingestion.py (10/10 file). |
| Tuần 3 (v3) | Mở rộng Multi-label 5 nhóm khía cạnh và chạy thực nghiệm đối chứng E01–E10. | Cần chứng minh từng giả thuyết tiền xử lý/nhãn; v3 chưa tách được câu vừa khen vừa chê. | Hoàn thành E01–E10 (73 runs, tổng hợp tại R00); chứng minh cần chuyển sang ABSA 5×4. |
| Tuần 4 (v4.0 – v4.2) | Thiết kế lại thành True ABSA 5×4, tách Dev 3 phần, chuyển sang Frozen PhoBERT + ML cổ điển. | Soft-voting 2 mô hình (v4.2: Test 0.7704) còn bị overfit LinearSVC và chưa học tương quan giữa 5 khía cạnh. | Chuẩn hóa kiến trúc 100% Frozen Encoder + ML cổ điển, calibration 15% budget, NB05–06 & Web App v4. |
| Tuần 5 — P1 (v4.3) | Nâng cấp tiền xử lý (dính dấu câu, "bh") + 6-View Cross-Aspect Level-2 OOF Stacking. | Chạm trần ở Test 0.7748 (Mean 4-cls 0.7097): câu chuyển ý đối lập chỉ đạt 0.6864 do global pooling trộn cảm xúc. | Lưu mốc v4.3 làm phiên bản đối chiếu; chốt cần phân tích lỗi định lượng trước khi nâng cấp. |
| Tuần 5 — P2 (v4.4 Chốt) | Phân tích lỗi (NB08), kiểm định Cleanlab, Clause-Aware Aspect Pooling (PhoBERT + BGE-M3 đóng băng) & Web App 2 chế độ. | Gate G1 (sửa nhãn Train) tụt -0.0040 và G3a (BGE global) tụt -0.0033 → khẳng định cốt lõi là tách vế theo khía cạnh. | v4.4 🎯 Chính xác (8-View) đạt Test 0.7942 (+0.0193 vs v4.3, thắng 5/5 khía cạnh); ⚡ Nhanh đạt 0.7914 (180.9 ms/câu); 90/90 tests PASS. |


## 4. Dữ liệu cuối cùng và pipeline xử lý


### 4.1. Bộ dữ liệu UIT-ViSFD và Quy trình Chống rò rỉ dữ liệu (Anti-Leakage)

Bộ dữ liệu gốc UIT-ViSFD gồm 11,122 đánh giá điện thoại di động tiếng Việt (7,786 Train / 1,112 Dev / 2,224 Test), có 10 nhãn khía cạnh gốc kèm cực tính (#Positive, #Negative, #Neutral). Trong NB00, 10 khía cạnh gốc được ánh xạ về 5 nhóm khía cạnh chiến lược: PERF_FEAT (PERFORMANCE, STORAGE, FEATURES), SCREEN_CAM (SCREEN, CAMERA), BATTERY (BATTERY), PRICE_SER (PRICE, SER&ACC), và DESIGN_GEN (DESIGN, GENERAL; loại thẻ {OTHERS} không cực tính). Khi một nhóm chứa nhiều khía cạnh gốc có cực tính trái ngược (has_conflict, ~13% dữ liệu), hệ thống áp dụng luật ưu tiên cảnh báo Neg > Neu > Pos để không bỏ sót khiếu nại.


**Bảng 6: Thống kê tập dữ liệu cuối cùng và cơ chế chống rò rỉ dữ liệu**

| Tập dữ liệu | Số dòng gốc | Số dòng sạch cuối | Vai trò & Quy tắc chống rò rỉ (Anti-Leakage) |
|---|---|---|---|
| Train (train_clean.csv) | 7,786 | 7,762 | Huấn luyện mô hình. Đã lọc 11 trùng lặp/mâu thuẫn nội bộ (_norm_key), 1 dòng typo duyệt tay (id=5537), 8 trùng chéo dev/test và 5 near-dup cosine ≥ 0.90. Khóa SHA-256: ad1b0833a88851e2. |
| Dev — Eyeball | — | 250 | Dùng riêng để soi lỗi định tính (eyeball error analysis), không dùng để tune siêu tham số. |
| Dev — Calib | 1,112 | 300 | Dùng riêng để fit ABSATemperatureScaler (5 nhiệt độ T_0..T_4) và chọn ngưỡng needs_review theo ngân sách 15%. |
| Dev — Val | — | 560 | Tập cổng đánh giá mù (blind val gate) duy nhất để chọn/loại mọi cải tiến G0–G4 và đấu loại các họ ML. |
| Test (test_clean.csv) | 2,224 | 2,224 | Niêm phong hoàn toàn cho tới sau khi mọi cổng G0–G4 đóng băng; chỉ mở chấm 1 lần duy nhất. Xác minh 0 trùng lặp với Train và Dev. |
| Tổng cộng | 11,122 | 11,096 | Phân chia nhất quán tuyệt đối cho Baseline (NB03), v4.3 và v4.4 (NB04/NB07/NB08). |


### 4.2. Quy trình Tiền xử lý Dữ liệu Chi tiết (src/text_cleaner.py & NB01)

Để loại bỏ hoàn toàn sai lệch giữa lúc huấn luyện và lúc triển khai (Training-Serving Skew), toàn bộ logic tiền xử lý được đóng gói tập trung trong src/text_cleaner.py và tái sử dụng thống nhất ở NB01–NB08 cũng như Backend Web App. Pipeline giữ nguyên chữ hoa/thường mặc định (lowercase=False) để PhoBERT tận dụng tín hiệu thực thể riêng, và ở bản v4.3–v4.4 bổ sung tách dính dấu câu (sạch 99.8%: 1,351→3 ca), rút gọn chuỗi chấm lặp (285→0) và phân giải ngữ cảnh "bh" ("bây giờ" vs "bảo hành"):


**Bảng 7: Chi tiết 7 bước tiền xử lý văn bản trong src/text_cleaner.py**

| Bước | Tên bước xử lý | Cơ chế kỹ thuật chi tiết trong src/text_cleaner.py | Ví dụ minh họa (Trước → Sau) |
|---|---|---|---|
| 1 | Chuẩn hóa Unicode NFC & Tách dính dấu câu | Đưa về chuẩn dựng sẵn NFC; xóa Variation Selector (️, ︎), ZWJ (‍); chuẩn hóa ngoặc cong; tách dấu câu dính chữ (_PUNCT_STUCK_RE) và rút gọn chuỗi chấm lặp ("....." → "..."). Xử lý ký tự ₫ dính chữ (₫ẹp→đẹp). | "Máy ₫ẹp,pin yếu....." → "Máy đẹp, pin yếu..." |
| 2 | Ánh xạ Emoji & Loại ký tự sinh <unk> | Ánh xạ 90+ emoji cảm xúc/sản phẩm (_EMOJI_MAP) sang từ tiếng Việt gạch dưới chuẩn PhoBERT; xóa symbol ngoài dải Latin/Việt tránh sinh <unk>. | "Pin 🔋🐃 quá 👍👍" → "Pin pin trâu quá hài_lòng" |
| 3 | Ẩn danh PII 5 lớp (Chạy trước rút lặp & tách từ) | Che URL/bare domain (_URL_), Email (_EMAIL_), Mã đơn #DH/ORD/SPX hoặc 12–18 số (_ORDER_ID_), SĐT 03/05/07/08/09/+84 (_PHONE_), Tên người (_PERSON_) có kiểm tra ngữ cảnh không che nhầm "Thế Giới Di Động", địa chỉ. | "Anh Nguyễn Văn A sdt 0901234567 đơn #ĐH12345" → "Anh [PERSON] sdt [PHONE] đơn [ORDER_ID]" |
| 4 | Bảo vệ tiếng cười & Rút gọn ký tự kéo dài | Đổi kkk+/haha+ → "cười". Rút gọn nguyên âm theo 7 họ (tách riêng u và ư để bảo vệ "lưu"). Whitelist 45+ từ tiếng Anh có cặp chữ kép (free, full, app, oppo, tgdd...). | "Đẹpppp quáaaaa, freee app kkk" → "Đẹp quá, free app cười" |
| 5 | Chuẩn hóa Teencode & Phân giải ngữ cảnh "bh" | Từ điển teencode đơn (k, m, v, r, j, z) và đa ký tự (+18 biến thể vùng miền: sài→xài, tuột→tụt, lắc→lag). Bảo vệ ngữ cảnh "màu cam", "5 V", "2 kg"; phân giải "bh" cạnh mốc thời gian → "bây giờ", còn lại → "bảo hành". | "Dùng đến bh vẫn mượt, đi bh nhanh" → "Dùng đến bây giờ vẫn mượt, đi bảo hành nhanh" |
| 6 | Tách từ ghép (pyvi) & Bảo vệ ngoặc PII | Chạy ViTokenizer.tokenize (bọc _PYVI_LOCK an toàn đa luồng); ghép cụm "trải_nghiệm"; vá khoảng trắng ngoặc vuông ([ PHONE ] → [PHONE]). | "Đặt hàng ở [PHONE] trải nghiệm tốt" → "Đặt_hàng ở [PHONE] trải_nghiệm tốt" |
| 7 | Phát hiện câu rỗng / Spam săn xu | check_no_content(): sau khi bỏ token PII, nếu câu < 2 từ có nghĩa hoặc ≤ 8 từ chứa cụm săn xu ("nhận xu", "cho 5 sao", "chưa dùng"...) → gắn cờ is_no_content=True. | "Nhận xu [PHONE]" → is_no_content = True |

Sau bước làm sạch văn bản, NB01 thực hiện lọc trùng lặp 3 tầng đảm bảo chống rò rỉ dữ liệu nghiêm ngặt: (1) Dedup nội bộ theo _norm_key (xóa nhóm mâu thuẫn nhãn: 11 dòng Train, 2 dòng Dev + 1 typo id=5537); (2) Xóa trùng khớp tuyệt đối sentence_clean Train∩(Dev∪Test) (8 dòng → 0 trùng khớp); (3) Lọc Near-Duplicate char_wb cosine ≥ 0.90 (duyệt tay 12 ứng viên: loại 5 câu copy thật, giữ 6 câu NEARDUP_KEEP_IDS — 3205, 3357, 3617, 5358, 5876, 6587, chiếm 0.22% tập Test — vì khác phiên bản máy hoặc thêm vế câu làm đổi nhãn thật, ví dụ tr[6587] "dòng ip 7" có nhãn BATTERY=Trung lập khác với te[1544] "dòng ip 7 +" có nhãn BATTERY=Tiêu cực) và khóa SHA-256 fingerprint ad1b0833a88851e2.


### 4.3. Kiến trúc Pipeline End-to-End và Phân tích Khám phá (EDA)


![Hình 1: Sơ đồ kiến trúc Pipeline End-to-End của VoC-Insight (từ NB00 đến NB08 và cụm thực nghiệm E01–E10)](../reports/figures/fig_pipeline_architecture.png)
*Hình 1: Sơ đồ kiến trúc Pipeline End-to-End của VoC-Insight (từ NB00 đến NB08 và cụm thực nghiệm E01–E10)*


![Hình 2: Phân bố nhãn cảm xúc tổng thể trên tập huấn luyện UIT-ViSFD sạch (N=7,762)](../reports/figures/eda_sentiment_dist.png)
*Hình 2: Phân bố nhãn cảm xúc tổng thể trên tập huấn luyện UIT-ViSFD sạch (N=7,762)*


![Hình 3: Tần suất xuất hiện của 5 nhóm khía cạnh trên tập huấn luyện sạch](../reports/figures/eda_aspect_dist.png)
*Hình 3: Tần suất xuất hiện của 5 nhóm khía cạnh trên tập huấn luyện sạch*


![Hình 4: Bản đồ nhiệt tương quan giữa 5 nhóm khía cạnh và cực tính cảm xúc](../reports/figures/eda_aspect_sentiment_heatmap.png)
*Hình 4: Bản đồ nhiệt tương quan giữa 5 nhóm khía cạnh và cực tính cảm xúc*


![Hình 5: Mối quan hệ giữa số sao đánh giá (1–5★) và cực tính nội dung văn bản (phát hiện khiếu nại ngầm)](../reports/figures/eda_star_vs_sentiment.png)
*Hình 5: Mối quan hệ giữa số sao đánh giá (1–5★) và cực tính nội dung văn bản (phát hiện khiếu nại ngầm)*


![Hình 6: Phân bố ma trận nhãn True ABSA 5×4 (None / Negative / Neutral / Positive) trên tập Train](../reports/figures/fig_absa_5x4_heatmap.png)
*Hình 6: Phân bố ma trận nhãn True ABSA 5×4 (None / Negative / Neutral / Positive) trên tập Train*

Phân tích độ dài BPE trên tập Train (NB02) cho thấy trung bình mỗi đánh giá dài 40.87 subwords (p95=86, p99=119, max=200); 99.37% câu có độ dài ≤ 128 tokens và chỉ 0.43% câu có nhãn Negative vượt quá 128 tokens. Kết hợp thực nghiệm E05, nhóm chốt MAX_LEN_ABSA = 128 nhằm tối ưu tốc độ suy luận và bộ nhớ.


## 5. Baseline và kết quả baseline

Để đánh giá công bằng năng lực của mô hình v4.4, nhóm xây dựng 3 mốc đối chứng tăng dần độ khó trong NB03: (1) Majority-class Dummy, (2) All-1 Presence Dummy, và (3) Baseline chính thức TF-IDF + 5 LogisticRegression (max_features=15,000, ngram_range=(1,2), class_weight=balanced, 5-fold CV chọn C=2.0 trên df_val) dự đoán độc lập 4 lớp cho từng nhóm khía cạnh absa_0..absa_4.


**Bảng 8: Kết quả chi tiết của Baseline TF-IDF + LogisticRegression (5×4) trên tập Test**

| Nhóm khía cạnh (Test N=2,224) | Baseline 4-class Macro F1 | Nhận xét đặc trưng của Baseline TF-IDF + LogisticRegression |
|---|---|---|
| PERF_FEAT (absa_0) | 0.6540 | Bắt tốt từ khóa mạnh (lag, đơ, nóng), nhưng yếu ở cấu trúc phủ định/đối lập dài và lớp Neutral. |
| SCREEN_CAM (absa_1) | 0.7260 | Từ vựng đặc thù rõ (camera, chụp, màn hình, ám vàng) nên TF-IDF đạt hiệu năng khá. |
| BATTERY (absa_2) | 0.7262 | Từ khóa pin/sạc tập trung cao, ít nhập nhằng ngữ cảnh. |
| PRICE_SER (absa_3) | 0.7464 | Khía cạnh có nhiều mẫu Neutral nhất (344 câu) giúp 4-class F1 của Baseline cao nhất. |
| DESIGN_GEN (absa_4) | 0.6207 | Thấp nhất vì chứa nhiều câu đánh giá tổng quan ngắn, thiếu từ khóa đặc trưng rõ ràng. |
| Trung bình / Tổng hợp | ABSA Macro F1: 0.7461 Mean 4-cls: 0.6947 | Vượt xa Majority (0.1693) và All-1 (0.6789); dùng làm nhánh Fallback < 3ms/câu. |


![Hình 7: Đường cong học (Learning Curve) của mô hình Baseline TF-IDF trong thực nghiệm E02](../reports/figures/e02_learning_curve.png)
*Hình 7: Đường cong học (Learning Curve) của mô hình Baseline TF-IDF trong thực nghiệm E02*


## 6. Phương pháp chính v4.4: Phân tích lỗi, Cleanlab Audit & Clause-Aware Aspect Pooling (100% Frozen ML)


### 6.1. Chẩn đoán lỗi v4.3 trên df_val (NB08 Phần A) — Vì sao chạm trần ở 0.7748?

Thay vì thử thuật toán cảm tính, nhóm xây dựng module src/error_analysis.py và phân tích toàn bộ 451 lỗi dự đoán của phiên bản trước v4.3 (6-View Stacking, Val 0.7847 / Test 0.7748) trên tập df_val (560 câu × 5 khía cạnh = 2,800 cặp):

- **Phân rã Detection vs Polarity: **60.1% tổng lỗi (271/451) là lỗi phát hiện khía cạnh (Detection: 124 False Negative + 147 False Positive), trong khi 39.9% (180/451) là lỗi phân biệt cực tính (Polarity).
- **Nút thắt câu đối lập (Contrastive Clause Bottleneck): **Trên lát cắt câu có mệnh đề đối lập (chứa "nhưng", "tuy nhiên", "mỗi tội", "có điều"...), Mean 4-class F1 của v4.3 tụt xuống chỉ còn 0.6864 so với 0.7262 ở phần còn lại (-3.98%).
- **Chẩn đoán gốc rễ: **Nguyên nhân vật lý: Khi dùng Global Mean+Max Pooling toàn câu, câu "pin trâu nhưng camera mờ" bị trộn lẫn tín hiệu khen ("trâu") và chê ("mờ") vào cùng một vector 1,536 chiều duy nhất — khiến bộ phân loại ML cổ điển khó biết tính từ nào thuộc về khía cạnh nào.

### 6.2. Kiểm định nhãn nhiễu bằng Cleanlab & Đối chứng Gate G1 (NB08 Phần B)

Từ OOF probabilities của 6-View Stacking trên df_train (7,762 câu), nhóm sử dụng thư viện Cleanlab (self-confidence & label issue ranking) trong src/label_review.py để xếp hạng và xuất Top-300 đánh giá nghi nhiễu nhãn cao nhất ra data/review/cleanlab_label_review.xlsx. Nhóm rà soát thủ công toàn bộ 300 câu (kèm đối chiếu định lượng quy ước gán nhãn gốc UIT-ViSFD trên Train/Dev): kết quả giữ nguyên 133 câu, sửa 167 câu (213 lượt đổi nhãn: BATTERY 65, DESIGN_GEN 45, PERF_FEAT 42, PRICE_SER 40, SCREEN_CAM 21; 0 câu bị xóa).


**Bảng 9: 5 ví dụ tiêu biểu trong 300 câu Train được phát hiện bởi Cleanlab và rà soát thủ công**

| ID | Câu đánh giá gốc (trích từ Train) | Nhãn gốc | Nhãn sau duyệt | Phân tích lỗi nhãn gốc |
|---|---|---|---|---|
| 6093 | Dùng được 2 tháng bắt wifi quá kém. chán. chỉ được mỗi cái cảm biến vân tay là nhạy | PERF_FEAT: Trung lập | PERF_FEAT: Tiêu cực | Chê wifi quá kém, chán — áp ưu tiên Neg > Pos vân tay. |
| 2865 | Máy khá mạnh chụp hình nét sản phẩm bắt mắt, pin ổn ... | PERF_FEAT: Tiêu cực SCREEN_CAM: Không có | PERF_FEAT: Tích cực SCREEN_CAM: Tích cực | Đảo ngược cực tính hiệu năng và sót nhãn "chụp hình nét". |
| 2993 | Máy dùng rất tốt . Chơi game rất mượt ,pin trâu hơn chút nữa thì ngon ,nói chung là ok | PERF_FEAT: Tiêu cực BATTERY: Không có | PERF_FEAT: Tích cực BATTERY: Trung lập | "Chơi game rất mượt" bị gán nhầm Tiêu cực; góp ý nhẹ về pin là Trung lập. |
| 3638 | Máy ổn so với tầm giá. Nói chung tiền nào của ấy. Thích thì mua. | PRICE_SER: Tiêu cực | PRICE_SER: Trung lập | Theo quy ước UIT-ViSFD (81.6% train), "ổn so với tầm giá" là PRICE#Neutral. |
| 5712 | Pin khủng chơi khỏang 2 ngày mới hết pin... Máy chơi game rất mượt chụp hình rất đẹp | BATTERY: Không có | BATTERY: Tích cực | Lỗi hệ thống tập gốc bỏ sót nhãn BATTERY ở các câu khen "pin khủng / pin trâu". |

**Giá trị khoa học của kết quả âm (Negative Ablation G1): **Kết quả thực nghiệm đối chứng Gate G1 (huấn luyện lại 6-View Stacking trên tập Train đã sửa 167 câu và chấm trên df_val nguyên bản): Val ABSA Macro F1 giảm từ 0.7847 xuống 0.7807 (Δ = -0.0040): dù BATTERY tăng +0.0040 (nhờ vá lỗi sót "pin trâu"), nhưng PRICE_SER giảm -0.0172 và SCREEN_CAM giảm -0.0071 do xuất hiện hiện tượng lệch quy ước gán nhãn (annotator-guideline shift) giữa tập Train đã sửa với tập Dev/Test chuẩn UIT-ViSFD chưa sửa. Cổng Val mù tự động BÁC BỎ nhánh G1 (giữ nguyên nhãn chuẩn gốc) — minh chứng rõ kỷ luật khoa học: chỉ giữ thay đổi thực sự cải thiện trên validation mù.


### 6.3. Đột phá kiến trúc v4.4: Clause-Aware Aspect Pooling + 8-View Cross-Aspect ML Stacking

Để phá nút thắt câu đối lập mà vẫn tuân thủ 100% chuẩn môn Máy học (không fine-tune Deep Learning), nhóm đề xuất kiến trúc Clause-Aware Aspect Pooling (src/aspect_features.py, NB07) kết hợp 2 bộ trích xuất đặc trưng đóng băng hoàn toàn:

- **Bước 1 — Tách mệnh đề (split_clauses): **Tách mỗi bình luận thành các mệnh đề nhỏ theo dấu câu (., ;, !, ?, xuống dòng) và liên từ chuyển ý ("nhưng", "tuy nhiên", "mỗi tội", "có điều", "nhưng mà", "tiếc là", "chỉ tiếc", "trừ việc").
- **Bước 2 — Gán mệnh đề theo khía cạnh (assign_clause_aspects): **Gán từng mệnh đề vào 5 nhóm khía cạnh qua từ điển kép (LEXICONS_SEG có gạch dưới cho PhoBERT và LEXICONS_RAW cho BGE-M3). Ví dụ câu "Pin trâu nhưng camera mờ" được tách thành 2 vế riêng biệt: vế "Pin trâu" gắn riêng cho BATTERY (has_hit=1), vế "camera mờ" gắn riêng cho SCREEN_CAM (has_hit=1), 3 khía cạnh còn lại ghi nhận has_hit=0.
- **Bước 3 — Aspect-Specific Token Pooling (100% Frozen): **Chạy đúng 1 lượt suy diễn (single forward pass, requires_grad=False, torch.inference_mode()) trên toàn câu gốc (bảo toàn chữ hoa/dấu câu nên cosine của vector global so với v4.3 > 0.98), sau đó gộp trung bình (masked mean pooling) các token nằm đúng trong khoảng mệnh đề của khía cạnh j. Kết quả mỗi câu tạo ra bộ vector riêng biệt theo khía cạnh: PhoBERT-base-v2 đóng băng (5 × 768d) và BAAI/bge-m3 đóng băng (5 × 1,024d, trích xuất 1 lần trên Colab T4 trong 2.56 phút).
- **Bước 4 — Xây dựng góc nhìn Level-1 theo khía cạnh (build_aspect_view): **Với mỗi khía cạnh j, ghép [emb_aspect_j × w, has_hit_j, X_global, clause_tfidf_j, domain_30 × dw] để huấn luyện bộ phân loại ML tuyến tính (LogisticRegression C=2.0) sinh thêm 2 góc nhìn Level-1 mới: pho_aspect (độc lập đạt Val 0.7788) và bge_aspect (độc lập đạt Val 0.7933!).
- **Bước 5 — Dual-Mode Cross-Aspect Level-2 OOF Stacking: **Đưa toàn bộ góc nhìn qua 5-Fold Stratified OOF hoàn toàn bên trong df_train (0 leakage) vào Meta-Learner Cross-Aspect LogisticRegression(C=0.1, power=0.25) nhận 140 chiều log-odds (⚡ Nhanh — 7-View) hoặc 160 chiều log-odds (🎯 Chính xác — 8-View), sau đó hiệu chuẩn 1 tầng thuần bằng ABSATemperatureScaler trên df_calib.

**Bảng 10: Kết quả kiểm định từng bước theo cổng mù G0–G4 trên df_val (ngưỡng giữ Δ ≥ +0.0030)**

| Cổng (Gate) | Cấu hình thử nghiệm (df_val, n = 560) | Val ABSA F1 | Δ vs mốc trước | Lát cắt đối lập | Quyết định |
|---|---|---|---|---|---|
| G0 (Mốc v4.3) | 6-View Cross-Aspect Stacking (nhãn gốc) | 0.7847 | — | 0.6864 | Mốc đối chiếu |
| G1 (Cleanlab) | 6-View trên Train sửa tay 167 câu (213 nhãn) | 0.7807 | -0.0040 | — | LOẠI (lệch chuẩn dev) |
| G2 (⚡ Nhanh) | G0 + pho_aspect (7-View, 100% Frozen PhoBERT) | 0.7921 | +0.0074 | 0.7025 (+1.61%) | GIỮ (Chế độ Nhanh) |
| G3a (BGE Global) | G2 + bge_sem (vector BGE-M3 toàn câu) | 0.7888 | -0.0033 | 0.6947 | LOẠI (trộn tín hiệu) |
| G3b (🎯 Chính xác) | G2 + bge_aspect (8-View, +Frozen BGE-M3 Clause) | 0.7960 | +0.0039 | 0.7135 (+2.71%) | GIỮ (Bản chính v4.4) |
| G4 (Aspect-Prompt) | BGE-M3 prompt từng khía cạnh (Colab) | Bỏ qua (Q8) | — | — | SKIP (0.7960 ≥ 0.7947) |

**Ý nghĩa nghiên cứu cốt lõi (G3a vs G3b & Kiểm soát Overfitting 2 tầng): **Phát hiện đắt giá nhất của toàn đồ án nằm ở cặp đối chứng G3a vs G3b: cùng là encoder mạnh BAAI/bge-m3 (568M tham số đóng băng), nhưng nếu chỉ lấy vector toàn câu (G3a: bge_sem) thì Val F1 tụt -0.0033 (0.7921 → 0.7888), còn khi áp dụng Clause-Aware Aspect Pooling (G3b: bge_aspect) thì Val F1 nhảy vọt lên 0.7960 (+0.0039) và lát cắt câu đối lập tăng tổng cộng +2.71% (0.6864 → 0.7135)! Đồng thời, kiểm toán overfitting hai tầng cho thấy: dù các mô hình tuyến tính Level-1 trên 51,566 chiều TF-IDF thưa có Train–Val gap 14–16% (LinearSVC C=0.2: 0.9433 → 0.7763; LogReg C=1.0: 0.9149 → 0.7723 — đặc trưng tự nhiên của bài toán NLP cao chiều), tầng Meta-Learner Level-2 học hoàn toàn trên xác suất OOF ngoài mẫu (140–160 chiều) với điều chuẩn mạnh C=0.1 đã khống chế tuyệt vời sự tổng quát hóa, đưa Val→Test gap xuống chỉ còn 0.0007 (⚡ Nhanh) và 0.0018 (🎯 Chính xác).


**Bảng 11: Bảng xếp hạng đấu loại toàn bộ các họ Máy học cổ điển & Stacking v4.4 trên df_val (n = 560)**

| Mô hình Máy học cổ điển | Tập đặc trưng | Họ thuật toán | Val ABSA F1 | Val 4-cls F1 | Val Pol|Det |
|---|---|---|---|---|---|
| v4.4 🎯 Chính xác (8-View +Pho+BgeAspect) | 160 OOF Logit + Dom | StackingL2_v44(Accurate) | 0.7960 | 0.7345 | 0.7997 |
| BGE-M3 Clause-Aspect (C=2.0) | BgeAspect+Mean+ClTF+Dom | LogisticRegression | 0.7933 | 0.7342 | 0.8144 |
| v4.4 ⚡ Nhanh (7-View +PhoAspect) | 140 OOF Logit + Dom | StackingL2_v44(Fast) | 0.7921 | 0.7338 | 0.8071 |
| PhoBERT Clause-Aspect (C=2.0) | PhoAspect+Mean+ClTF+Dom | LogisticRegression | 0.7788 | 0.7097 | 0.7939 |
| Hybrid + LinearSVC (C=0.2 anti-overfit) | Hybrid (Full 51.6k) | LinearSVC | 0.7763 | 0.6840 | 0.7792 |
| Hybrid + LogisticRegression (C=1.0) | Hybrid (Full 51.6k) | LogisticRegression | 0.7723 | 0.7011 | 0.7884 |
| Lexical(Word+Char+Dom) + LinearSVC | Word20k+Char30k+Dom30 | LinearSVC | 0.7670 | 0.6904 | 0.7803 |
| Hybrid 2-Stage Hierarchical ML | Hybrid (Full 51.6k) | TwoStageHierarchical | 0.7650 | 0.6964 | 0.7837 |
| Baseline NB03: TF-IDF + LogisticRegression | TF-IDF (15k) | LogisticRegression | 0.7562 | 0.6988 | 0.7811 |
| Frozen(mean+max) + SVC (RBF Kernel) | Frozen PhoBERT (1536d) | SVC_RBF | 0.7516 | 0.6915 | 0.7835 |
| Frozen(mean+max) + LogisticRegression | Frozen PhoBERT (1536d) | LogisticRegression | 0.7374 | 0.6727 | 0.7760 |
| Hybrid(SVD+Domain) + LightGBM | Hybrid (SVD192+Dom30) | LightGBM | 0.7365 | 0.6530 | 0.7542 |
| Hybrid(SVD+Domain) + XGBoost | Hybrid (SVD192+Dom30) | XGBoost | 0.7292 | 0.6622 | 0.7480 |


![Hình 8: So sánh Val Dev ABSA Macro F1 giữa các họ mô hình Máy học cổ điển và Stacking trên df_val (n=560)](../reports/figures/fig_ml_models_comparison.png)
*Hình 8: So sánh Val Dev ABSA Macro F1 giữa các họ mô hình Máy học cổ điển và Stacking trên df_val (n=560)*


## 7. Kết quả thực nghiệm cuối cùng


### 7.1. Tổng hợp 10 thực nghiệm đối chứng (E01–E10, 73 lần chạy) & Quyết định tích hợp Pipeline

Trước khi phát triển sang True ABSA 5×4, 4 thành viên đã thực hiện 10 notebook thực nghiệm độc lập (E01–E10, tổng 73 lần chạy lưu tự động tại reports/experiments_log.csv và tổng hợp tại experiments/R00_tong_hop_thuc_nghiem.ipynb). Các thực nghiệm nền tảng này chạy trên v3 để sàng lọc nhanh giả thuyết, sau đó chọn lọc những phát hiện thắng cuộc đưa vào pipeline chính v4.4:


**Bảng 12: Tổng hợp 10 thực nghiệm nền tảng E01–E10 (73 runs) và quyết định tích hợp vào v4.4**

| Mã TN | Nội dung thực nghiệm | Kết quả nổi bật (Dev F1) | Quyết định tích hợp Pipeline v4.4 | Giải thích kỹ thuật |
|---|---|---|---|---|
| E01 | So sánh sơ đồ nhãn 3 lớp vs 4 lớp cảm xúc | 3 lớp: 0.7478 vs 4 lớp: 0.6826 (Neu F1 tụt 0.5466→0.3667) | Đã tích hợp (chuyển thành 5×4) | Không chia 4 lớp toàn câu mà dùng 4 trạng thái riêng cho từng khía cạnh. |
| E02 | Ablation siêu tham số TF-IDF & Learning Curve (20 runs) | LR C=0.5..2.0 ổn định (0.7415–0.7506); C≥5 overfit (gap >0.24) | Đã tích hợp (NB03) | Chọn LogisticRegression(C=2.0) cho Baseline 5×4 trên dữ liệu sạch. |
| E03 | Ablation Làm sạch văn bản & Tách từ pyvi (4 runs) | Raw: 0.7418 → Clean + pyvi: 0.7478 (+0.0060) | Đã tích hợp (NB01, src/text_cleaner.py) | Kết hợp chuẩn hóa + pyvi cho hiệu năng cao nhất trên văn bản TMĐT tiếng Việt. |
| E04 | So sánh bộ tách từ pyvi vs RDRSegmenter trên PhoBERT | pyvi: 0.8496 vs RDR: 0.8507 (chênh +0.0011, sent giảm) | Giữ pyvi / Loại RDRSegmenter | pyvi thuần Python, không cần JVM/Java, triển khai mượt Web App Windows 8GB RAM. |
| E05 | Tuning PhoBERT MAX_LEN (128 vs 256) & LR | MAX_LEN=128 phủ 99.55% độ dài câu và tối ưu tốc độ | Đã tích hợp (MAX_LEN=128) | Chốt MAX_LEN_ABSA=128 giảm RAM và tăng tốc trích xuất Frozen Embeddings. |
| E06 | Lọc Near-Duplicate (cosine ≥0.90) & Bắt khiếu nại ngầm | Lọc near-dup giảm ảo hóa slice trùng (1.000→0.822) | Đã tích hợp (NB01, NB04, NB06) | Loại 5 câu near-dup rò rỉ ở NB01; phát triển 4 mức Muc_Do_Khieu_Nai_Ngam. |
| E07 | Ablation 6 luật làm sạch & Gắn thẻ phủ định NOT_/BUT_ | Bỏ multi_teencode tụt -0.0103; thẻ NOT_/BUT_ sập còn 0.7219 | Giữ 6 luật sạch; Loại NOT_/BUT_ | Thay vì chế thẻ thô, v4.4 dùng Clause-Aware Aspect Pooling giữ ngữ pháp tự nhiên. |
| E08 | Chiến lược gán nhãn câu hòa (tie-break) | tie_neutral: 0.7478 vs drop: 0.6531 | Giải quyết triệt để ở ABSA 5×4 | Ma trận 5×4 giữ nguyên cực tính từng khía cạnh và hậu xử lý tự suy ra "Hỗn hợp". |
| E09 | Xử lý mất cân bằng lớp (class weight, oversample, OOF) | Smooth weight ổn định; 5 ngưỡng OOF nâng Aspect +0.0136 | Tích hợp power=0.5 / 0.25; Loại oversample | Trọng số làm mịn cứu lớp Neutral mà không làm méo 4 khía cạnh còn lại. |
| E10 | Tăng cường dữ liệu (Random Swap, Deletion, Reverse Teencode) | Reverse Teencode tụt 0.7280; Swap rủi ro đảo chủ thể | Loại hoàn toàn khỏi pipeline chính | Tráo từ trong ABSA 5×4 dễ làm hỏng nhãn thật giữa các khía cạnh. |


![Hình 9: Biểu đồ tổng hợp kết quả toàn bộ 10 thực nghiệm E01–E10 (từ R00_tong_hop_thuc_nghiem.ipynb)](../reports/figures/r00_experiments_summary.png)
*Hình 9: Biểu đồ tổng hợp kết quả toàn bộ 10 thực nghiệm E01–E10 (từ R00_tong_hop_thuc_nghiem.ipynb)*


### 7.2. Kết quả chốt cuối cùng của v4.4 🎯 Chính xác (8-View Stacking) trên tập Test niêm phong (N = 2,224)

Sau khi đóng băng toàn bộ quyết định tại các cổng G0–G4 trên df_val, tập Test niêm phong (N = 2,224) được mở đúng 1 lần duy nhất. Bảng dưới đây báo cáo đầy đủ Precision, Recall, F1 và Support cho cả 4 trạng thái trên từng nhóm khía cạnh, tính trực tiếp từ file dự đoán chính thức test_pred_phobert.csv (khớp 100% với Confusion Matrix ở Mục 9):


**Bảng 13: Báo cáo phân loại chi tiết 5×4 của v4.4 🎯 Chính xác (8-View Stacking) trên tập Test (N = 2,224)**

| Nhóm khía cạnh | Trạng thái (Class) | Precision | Recall | F1-score | Support |
|---|---|---|---|---|---|
| PERF_FEAT (Hiệu năng & Cấu hình) | None (Không đề cập) | 0.8601 | 0.8676 | 0.8638 | 680 |
|  | Negative (Tiêu cực) | 0.8362 | 0.8780 | 0.8566 | 779 |
|  | Neutral (Trung lập) | 0.3977 | 0.2381 | 0.2979 | 147 |
|  | Positive (Tích cực) | 0.8354 | 0.8544 | 0.8448 | 618 |
| → Tổng PERF_FEAT | Acc: 0.8260 | 0.7324 | 0.7095 | 0.7158 | 2224 |
| SCREEN_CAM (Màn hình & Camera) | None (Không đề cập) | 0.9664 | 0.9552 | 0.9608 | 1474 |
|  | Negative (Tiêu cực) | 0.7617 | 0.7786 | 0.7701 | 271 |
|  | Neutral (Trung lập) | 0.3924 | 0.3974 | 0.3949 | 78 |
|  | Positive (Tích cực) | 0.8662 | 0.8878 | 0.8768 | 401 |
| → Tổng SCREEN_CAM | Acc: 0.9020 | 0.7467 | 0.7548 | 0.7506 | 2224 |
| BATTERY (Thời lượng Pin & Sạc) | None (Không đề cập) | 0.9822 | 0.9562 | 0.9690 | 1210 |
|  | Negative (Tiêu cực) | 0.8265 | 0.8804 | 0.8526 | 368 |
|  | Neutral (Trung lập) | 0.3750 | 0.3913 | 0.3830 | 92 |
|  | Positive (Tích cực) | 0.8799 | 0.8863 | 0.8831 | 554 |
| → Tổng BATTERY | Acc: 0.9029 | 0.7659 | 0.7786 | 0.7719 | 2224 |
| PRICE_SER (Giá cả & Hậu mãi) | None (Không đề cập) | 0.9071 | 0.9086 | 0.9078 | 1225 |
|  | Negative (Tiêu cực) | 0.6441 | 0.6580 | 0.6510 | 231 |
|  | Neutral (Trung lập) | 0.7562 | 0.7122 | 0.7335 | 344 |
|  | Positive (Tích cực) | 0.8215 | 0.8467 | 0.8339 | 424 |
| → Tổng PRICE_SER | Acc: 0.8404 | 0.7822 | 0.7814 | 0.7816 | 2224 |
| DESIGN_GEN (Thiết kế & Tổng quan) | None (Không đề cập) | 0.7369 | 0.7003 | 0.7181 | 664 |
|  | Negative (Tiêu cực) | 0.6397 | 0.6997 | 0.6684 | 373 |
|  | Neutral (Trung lập) | 0.3611 | 0.2476 | 0.2938 | 105 |
|  | Positive (Tích cực) | 0.8607 | 0.8854 | 0.8729 | 1082 |
| → Tổng DESIGN_GEN | Acc: 0.7689 | 0.6496 | 0.6333 | 0.6383 | 2224 |


### 7.3. Kiểm định Định lượng Calibration (ECE) & Hiệu năng Phát hiện Khiếu nại Ngầm (4–5★)

Hiệu chuẩn xác suất 1 tầng thuần bằng ABSATemperatureScaler trên df_calib (300 câu) cho cả 2 chế độ (🎯 Chính xác: τ = 0.4428, flag 13.08%, Precision bắt lỗi 79.04%; ⚡ Nhanh: τ = 0.4404, flag 14.57%, Precision 81.17%):


**Bảng 14: Kết quả kiểm định hiệu chuẩn xác suất (Top-Label ECE, 10 bins) trên tập Test (N = 2,224)**

| Nhóm khía cạnh | Nhiệt độ T_j (🎯) | Test Accuracy | Mean Confidence | Top-Label ECE (🎯) | Top-Label ECE (⚡) |
|---|---|---|---|---|---|
| PERF_FEAT | 1.2520 | 0.8260 | 0.7871 | 0.0415 | 0.0396 |
| SCREEN_CAM | 1.0987 | 0.9020 | 0.9032 | 0.0138 | 0.0132 |
| BATTERY | 1.0282 | 0.9029 | 0.9065 | 0.0080 | 0.0127 |
| PRICE_SER | 1.0657 | 0.8404 | 0.8326 | 0.0137 | 0.0134 |
| DESIGN_GEN | 0.9864 | 0.7689 | 0.7774 | 0.0094 | 0.0171 |


**Bảng 15: Đánh giá định lượng Muc_Do_Khieu_Nai_Ngam đối chiếu Ground Truth trên tập Test (4–5★)**

| Mức độ Khiếu nại ngầm (4–5★, n = 1,397) | Precision | Recall | F1 (v4.4 🎯) | Support | Ghi chú đối chiếu |
|---|---|---|---|---|---|
| Không (0 khía cạnh chê) | 0.8756 | 0.9232 | 0.8988 | 938 | Độ chính xác tổng 3 mức: Acc = 0.8089 |
| Nhẹ (1 chê + ≥1 khen) | 0.6318 | 0.4721 | 0.5404 | 269 | Macro F1 (🎯): 0.7098 \| (⚡ Nhanh: 0.7257) |
| Cao (≥2 chê hoặc 1 chê, 0 khen) | 0.6618 | 0.7211 | 0.6902 | 190 | Vượt Baseline (0.6467) +0.0435; ⚡ Nhanh đạt 0.7032 |


## 8. So sánh Baseline – v4.3 (phiên bản trước) – v4.4 (⚡ Nhanh & 🎯 Chính xác)

Metric chính của bài toán ABSA 5×4 là End-to-End ABSA Macro F1. Bảng dưới đây trình bày kết quả chính v4.4 🎯 Chính xác, so sánh trực tiếp với chế độ v4.4 ⚡ Nhanh (bảng đánh đổi tốc độ/RAM/F1), phiên bản trước v4.3 và Baseline NB03:


**Bảng 16: Bảng đánh đổi Tốc độ / RAM / Độ chính xác giữa Baseline, v4.3 (trước) và v4.4 Dual-Mode trên Test (N = 2,224)**

| Phương pháp / Phiên bản | Test ABSA Macro F1 | Mean 4-cls / Exact-Match | Tốc độ CPU & RAM (25 câu) | Ưu điểm & Đánh đổi |
|---|---|---|---|---|
| Baseline NB03 (TF-IDF + LogReg C=2.0) | 0.7461 | 4-cls: 0.6947 Pol\|Det: 0.7732 | ~3 ms/câu < 150 MB | Cực nhanh, dùng làm nhánh Fallback cho file Excel hàng chục nghìn dòng. |
| v4.3 (Phiên bản trước) 6-View OOF Stacking (Global) | 0.7748 (+0.0287 vs Base) | 4-cls: 0.7097 Exact: 43.48% | 118.2 ms/câu ~900 MB | Mốc tiền nhiệm 100% Frozen PhoBERT; còn nghẽn ở câu chuyển ý đối lập (Val→Test gap 0.0099). |
| v4.4 ⚡ Nhanh (Mặc định Web) 7-View (+PhoBERT Clause-Aspect) | 0.7914 (+0.0166 vs v4.3) | 4-cls: 0.7286 Exact: 45.41% | 180.9 ms/câu 1033 MB | Chỉ cần 1 encoder PhoBERT đóng băng; Val→Test gap chỉ 0.0007; Silent Complaint Cao F1 = 0.7032. |
| v4.4 🎯 Chính xác (Bản chính) 8-View (+Pho & BGE Clause-Aspect) | 0.7942 (+0.0480 vs Base +0.0193 vs v4.3) | 4-cls: 0.7316 Exact: 46.49% | 789.5 ms/câu 1811 MB (Excel ≤ 300) | Độ chính xác cao nhất, thắng v4.3 cả 5/5 khía cạnh, CI vs v4.3 [+0.0125, +0.0257], Val→Test gap 0.0018. |


**Bảng 17: Bảng đối chiếu chi tiết toàn diện trên tập Test niêm phong (trích từ model_metadata.json)**

| Chỉ số đánh giá (Test N = 2,224) | Baseline
(NB03) | v4.3
(Trước) | v4.4 ⚡ Nhanh
(7-View) | v4.4 🎯 Chính xác
(8-View Chính) | Δ (v4.4 🎯 vs v4.3) |
|---|---|---|---|---|---|
| ABSA Macro F1 (Chính) | 0.7461 | 0.7748 | 0.7914 | 0.7942 | +0.0194 (CI [+0.0125, +0.0257]) |
| ABSA Micro F1 | 0.7461 | 0.7776 | 0.7924 | 0.7956 | +0.0180 |
| Mean 4-class Macro F1 | 0.6947 | 0.7097 | 0.7286 | 0.7316 | +0.0219 (thắng 5/5 khía cạnh) |
|   • PERF_FEAT (4-cls) | 0.6540 | 0.6913 | 0.6963 | 0.7158 | +0.0245 |
|   • SCREEN_CAM (4-cls) | 0.7260 | 0.7352 | 0.7455 | 0.7506 | +0.0154 |
|   • BATTERY (4-cls) | 0.7262 | 0.7292 | 0.7800 | 0.7719 | +0.0427 |
|   • PRICE_SER (4-cls) | 0.7464 | 0.7677 | 0.7762 | 0.7816 | +0.0139 |
|   • DESIGN_GEN (4-cls) | 0.6207 | 0.6250 | 0.6448 | 0.6383 | +0.0133 |
| Review Exact-Match (5/5) | — | 43.48% | 45.41% | 46.49% | +3.01% |
| Xung đột / Xung đột+Neg F1 | 0.6263 / 0.5908 | 0.6506 / 0.6259 | — | 0.6733 / 0.6526 | +0.0227 / +0.0267 |
| Khiếu nại ngầm (Macro / Cao) | — / 0.6467 | 0.7110 / 0.6957 | 0.7257 / 0.7032 | 0.7098 / 0.6902 | ⚡ Nhanh cao nhất (0.7257 / 0.7032) |
| Val → Test Gap | — | 0.0099 | 0.0007 | 0.0018 | Tổng quát hóa cực ổn định (<0.2%) |


![Hình 10: So sánh 4-class Macro F1 theo từng nhóm khía cạnh giữa Baseline TF-IDF và v4.4 (Test, N=2,224)](../reports/figures/fig_per_aspect_f1_comparison.png)
*Hình 10: So sánh 4-class Macro F1 theo từng nhóm khía cạnh giữa Baseline TF-IDF và v4.4 (Test, N=2,224)*


## 9. Phân tích lỗi và hạn chế


### 9.1. Confusion Matrix 4×4 trên 5 khía cạnh (v4.4 🎯 Chính xác)


![Hình 11: Confusion Matrix 4×4 của v4.4 🎯 Chính xác (8-View Stacking) trên 5 nhóm khía cạnh (Test, N=2,224)](../reports/figures/fig_absa_v4_confusion.png)
*Hình 11: Confusion Matrix 4×4 của v4.4 🎯 Chính xác (8-View Stacking) trên 5 nhóm khía cạnh (Test, N=2,224)*


**Bảng 18: Bảng số Confusion Matrix 4×4 cho 5 khía cạnh của v4.4 🎯 Chính xác (khớp 100% Mục 7.2)**

| Khía cạnh | Nhãn thật \ Dự đoán | None | Negative | Neutral | Positive | Tổng thật |
|---|---|---|---|---|---|---|
| PERF_FEAT | None | 590 | 53 | 5 | 32 | 680 |
|  | Negative | 42 | 684 | 26 | 27 | 779 |
|  | Neutral | 14 | 53 | 35 | 45 | 147 |
|  | Positive | 40 | 28 | 22 | 528 | 618 |
| SCREEN_CAM | None | 1408 | 37 | 6 | 23 | 1474 |
|  | Negative | 26 | 211 | 23 | 11 | 271 |
|  | Neutral | 3 | 23 | 31 | 21 | 78 |
|  | Positive | 20 | 6 | 19 | 356 | 401 |
| BATTERY | None | 1157 | 24 | 5 | 24 | 1210 |
|  | Negative | 8 | 324 | 24 | 12 | 368 |
|  | Neutral | 3 | 22 | 36 | 31 | 92 |
|  | Positive | 10 | 22 | 31 | 491 | 554 |
| PRICE_SER | None | 1113 | 56 | 26 | 30 | 1225 |
|  | Negative | 51 | 152 | 18 | 10 | 231 |
|  | Neutral | 34 | 27 | 245 | 38 | 344 |
|  | Positive | 29 | 1 | 35 | 359 | 424 |
| DESIGN_GEN | None | 465 | 103 | 6 | 90 | 664 |
|  | Negative | 69 | 261 | 17 | 26 | 373 |
|  | Neutral | 23 | 17 | 26 | 39 | 105 |
|  | Positive | 74 | 27 | 23 | 958 | 1082 |


### 9.2. Phân tích 10 mẫu lỗi cụ thể

Dưới đây là 10 mẫu dự đoán sai điển hình trích trực tiếp từ test_pred_phobert.csv (v4.4 🎯 Chính xác), tập trung vào 3 nguồn lỗi còn tồn tại: (1) bỏ sót khiếu nại PRICE_SER Negative, (2) nhầm lẫn lớp Neutral ít mẫu, và (3) biên mờ của DESIGN_GEN (None ↔ Negative):


**Bảng 19: Phân tích 10 mẫu lỗi điển hình trên tập Test v4.4 (theo chuẩn Rubric)**

| Mẫu đánh giá (đã che PII) | Nhãn thật | Dự đoán | Xác suất | Loại lỗi | Nguyên nhân | Hướng xử lý |
|---|---|---|---|---|---|---|
| Máy chụp hình có vẻ hơi kém hay do máy mình bị lỗi chụp hình, chụp mờ không bằng oppo f3 của mình | PRICE_SER: Tiêu cực | PRICE_SER: Không đề cập | 0.983 | False Negative (PRICE_SER) | Khiếu nại giá/hậu mãi ẩn trong câu dài hoặc pha trộn khen khía cạnh khác | Bổ sung dữ liệu khiếu nại bảo hành/giá & tách nhóm PRICE và SER&ACC |
| Có anh em nào bị như mình không note 10+ ban ngày vân tay rất nhậy ban đêm thì không nhạy chạm 3 lần mới được .chán ss | PRICE_SER: Tiêu cực | PRICE_SER: Không đề cập | 0.978 | False Negative (PRICE_SER) | Khiếu nại giá/hậu mãi ẩn trong câu dài hoặc pha trộn khen khía cạnh khác | Bổ sung dữ liệu khiếu nại bảo hành/giá & tách nhóm PRICE và SER&ACC |
| Máy mua về dùng chưa được 1 tháng đã bị giật, đơ , lag , dù mình đã đóng hết các ứng dụng chạy ngầm, đúng là máy tàu chỉ có vậy th | PRICE_SER: Tiêu cực | PRICE_SER: Không đề cập | 0.977 | False Negative (PRICE_SER) | Khiếu nại giá/hậu mãi ẩn trong câu dài hoặc pha trộn khen khía cạnh khác | Bổ sung dữ liệu khiếu nại bảo hành/giá & tách nhóm PRICE và SER&ACC |
| Xem fim hay youtube rất mờ. Cam48 nhưng chup ảnh rất xấu. Pin 5000 nhưng xài ngang ngửa pin 3000 mua 3năm trước. Tệ hơn máy j7pro  | PRICE_SER: Tiêu cực | PRICE_SER: Không đề cập | 0.854 | False Negative (PRICE_SER) | Khiếu nại giá/hậu mãi ẩn trong câu dài hoặc pha trộn khen khía cạnh khác | Bổ sung dữ liệu khiếu nại bảo hành/giá & tách nhóm PRICE và SER&ACC |
| Máy dùng thì ngon nhưng sạc pin rất tệ. không hiểu do sạc hay máy .sạc phải 4 tiếng mới đầy. mong điện máy xanh tư vấn | PRICE_SER: Tiêu cực | PRICE_SER: Không đề cập | 0.842 | False Negative (PRICE_SER) | Khiếu nại giá/hậu mãi ẩn trong câu dài hoặc pha trộn khen khía cạnh khác | Bổ sung dữ liệu khiếu nại bảo hành/giá & tách nhóm PRICE và SER&ACC |
| Tháng đầu tiên xài thì ngon tháng sau xài nó mát mát làm sao lúc bấm ăn lúc không , rất khó chịu , đôi khi còn đơ nữa , thua hãng  | PERF_FEAT: Trung lập | PERF_FEAT: Tiêu cực | 0.966 | Nhầm lớp Neutral | Lớp Neutral ít mẫu (78–147 câu/khía cạnh) & ranh giới ngôn từ mơ hồ | Thu thập thêm mẫu Neutral hoặc tối ưu ngưỡng lớp Trung lập |
| Chủ yếu mua về để chiến game . dùng được khoảng hơn 2h liên tục . đã test game free fire. Võ lâm Truyền Kỳ mobile máy khá là ok .  | BATTERY: Trung lập | BATTERY: Không đề cập | 0.985 | Nhầm lớp Neutral | Lớp Neutral ít mẫu (78–147 câu/khía cạnh) & ranh giới ngôn từ mơ hồ | Thu thập thêm mẫu Neutral hoặc tối ưu ngưỡng lớp Trung lập |
| Con này dùng tạm ổn, tác vụ thông thường thì không thấy vấn đề. cũng tạm mượt thôi chứ không mượt lắm. màn to mà chỉ HD nên hơi xấ | SCREEN_CAM: Trung lập | SCREEN_CAM: Tiêu cực | 0.993 | Nhầm lớp Neutral | Lớp Neutral ít mẫu (78–147 câu/khía cạnh) & ranh giới ngôn từ mơ hồ | Thu thập thêm mẫu Neutral hoặc tối ưu ngưỡng lớp Trung lập |
| Mới mua được 2 ngày.. màn hình đen xì.. ấn giữ nút nguồn ms lên... màn ám vàng.. xấu... camera còn tệ hơn máy giá rẻ hơn | DESIGN_GEN: Không đề cập | DESIGN_GEN: Tiêu cực | 0.928 | False Positive (DESIGN_GEN) | Nhóm DESIGN_GEN gộp cả GENERAL nên câu chê chung dễ kích hoạt nhầm | Tách riêng DESIGN (ngoại quan) khỏi GENERAL ở phiên bản 10×4 |
| Máy này dùng giật lag lắm, may nong, pin hao camera xấu, không nên mua! Có tiền nên mua iphone dùng tốt hơn | DESIGN_GEN: Không đề cập | DESIGN_GEN: Tiêu cực | 0.928 | False Positive (DESIGN_GEN) | Nhóm DESIGN_GEN gộp cả GENERAL nên câu chê chung dễ kích hoạt nhầm | Tách riêng DESIGN (ngoại quan) khỏi GENERAL ở phiên bản 10×4 |

Phân tích chuyên sâu PRICE_SER Negative (v4.4): Trên tập Test, PRICE_SER Negative ghi nhận 84 ca False Positive (Không có: 56, Trung lập: 27, Tích cực: 1) và 79 ca False Negative — giảm đồng thời cả FP lẫn FN so với v4.3 (86 FP / 85 FN). Hai nguyên nhân còn lại là nhiễu gán nhãn gốc UIT-ViSFD và ranh giới hẹp giữa PRICE với SER&ACC.


### 9.3. Các hạn chế đã biết (trình bày minh bạch)

- **Lớp Neutral yếu do ít mẫu: **F1 lớp Trung lập ở các khía cạnh ít mẫu còn hạn chế (tập Test chỉ có 78–147 mẫu Neutral/khía cạnh, trừ PRICE_SER 344 mẫu). Dù v4.4 đã nâng Mean 4-class F1 lên 0.7316, lớp Neutral vẫn là nút thắt lớn nhất.
- **Giới hạn Frozen Encoder & phụ thuộc từ điển tách vế: **Do tuân thủ tuyệt đối chuẩn môn Máy học (đóng băng 100% PhoBERT và BGE-M3, 0 fine-tune), các tầng Self-Attention giữ nguyên trọng số pre-train tổng quát; nhờ Clause-Aware Aspect Pooling, mô hình đã thu hẹp đáng kể khoảng cách nhưng vẫn có giới hạn ở các câu hàm ý/mỉa mai không chứa từ khóa khía cạnh rõ ràng.
- **Chi phí lưu trữ & đánh đổi tốc độ/RAM cho chế độ 🎯 Chính xác: **Đĩa cục bộ khi triển khai 🎯 Chính xác cần ~2.3 GB trống cho cache BAAI/bge-m3 (khuyến nghị đặt VOC_HF_CACHE hoặc thư mục .hf_cache trên ổ D để tránh đầy ổ C). Đo thực tế trên CPU 25 dòng mẫu: 🎯 Chính xác tốn 789.5 ms/câu và 1811 MB RAM (so với ⚡ Nhanh chỉ 180.9 ms/câu và 1033 MB RAM) — vì vậy Web App chọn ⚡ Nhanh làm mặc định và giới hạn Excel ở chế độ 🎯 Chính xác ≤ 300 dòng (~4 phút tối đa).
- **Minh bạch kiểm toán Near-Duplicate & OOF: **Minh bạch về Near-Duplicate & ranh giới OOF: tập sạch giữ 6 câu NEARDUP_KEEP_IDS (0.22% Test, đã duyệt tay vì khác chi tiết/nhãn như "ip 7" vs "ip 7 +" ở ID 6587/1544) và 1 cặp dev(347)–test(1430) để bảo toàn kích thước chuẩn 1,110/2,224. Trong NB04, TF-IDF/SVD fit 1 lần trên toàn df_train trước khi chia 5-fold OOF (không chạm Val/Test; bằng chứng Val→Test gap chỉ 0.0007–0.0018).
- **Một seed huấn luyện (seed=42): **Paired Bootstrap CI ([+0.0387, +0.0571] vs Baseline; [+0.0125, +0.0257] vs v4.3) phản ánh dao động mẫu Test với 1 seed cố định (42).
- **Cờ needs_review là bộ lọc ưu tiên: **Ở ngân sách 15% trên df_calib (ngưỡng τ = 0.4428), bộ lọc gắn cờ 13.08% Test với Precision bắt lỗi 79.04% và Error Recall 19.33% — là bộ lọc ưu tiên duyệt tay chứ không thay thế hoàn toàn kiểm duyệt viên.
- **Phạm vi dữ liệu & nhiễu nhãn gốc: **UIT-ViSFD thuộc ngành hàng điện thoại di động (2016–2020, random split), có một tỷ lệ nhiễu gán nhãn gốc (đã kiểm chứng thực nghiệm qua 300 câu Cleanlab — Gate G1) và 10 file Excel NB06 là dữ liệu mô phỏng (synthetic).
- **SHAP Surrogate Fidelity: **SHAP trong NB05 là Linear Feature Attribution (TF-IDF + LR song song) có độ trung thành (Fidelity) 86.47% theo từng khía cạnh (50.45% khớp trọn 5/5) với v4.4 8-View Stacking; kiểm chứng chéo bằng Token Occlusion trực tiếp trên gói ML.

## 10. Demo và sản phẩm thử nghiệm


### 10.1. Giải thích mô hình (XAI) & 5 Cụm Đề xuất Hành động (NB05)

Notebook 05 tính Linear Feature Attribution bằng SHAP trên toàn bộ 2,224 mẫu Test (batched 256 mẫu) cho 5 đầu LR/TF-IDF song song, đạt độ trung thành (Fidelity) 86.47% từng khía cạnh (50.45% exact-match 5/5) so với v4.4 🎯 Chính xác (8-View Stacking), kết hợp Token Occlusion XAI trực tiếp trên gói ML. Từ dự đoán v4.4, 5 cụm Actionable Insights bao phủ 100% của 1,198 đánh giá có ít nhất 1 khía cạnh tiêu cực (2,131 lượt đề cập tiêu cực), trích xuất từ khóa bigram log-odds (min_df=5, 0 trùng lặp):


![Hình 12: Top 15 từ khóa đẩy mạnh nhất về cực tính Tiêu cực (SHAP trên Surrogate LR/TF-IDF, N=2,224)](../reports/figures/shap_top_negative_words.png)
*Hình 12: Top 15 từ khóa đẩy mạnh nhất về cực tính Tiêu cực (SHAP trên Surrogate LR/TF-IDF, N=2,224)*


**Bảng 20: Kết quả 5 cụm Actionable Insights từ NB05 v4.4 (phủ 100% của 1,198 review tiêu cực trên Test)**

| Cụm | Nhóm khía cạnh | Số câu chê (% Test) | Từ khóa đặc trưng (0 trùng) | Đề xuất hành động cải thiện |
|---|---|---|---|---|
| 1 | Hiệu năng & Cấu hình | 818 (36.78%) | đơ, khởi động, cuộc gọi, phải khởi động, sóng yếu, loạn cảm ứng | Tối ưu Hiệu năng, Đa nhiệm & Xử lý Giật Lag: Phát hành bản vá tối ưu quản lý RAM/CPU, kiểm soát xung nhịp và rà soá... |
| 2 | Thiết kế & Tổng quan | 408 (18.35%) | thui, không thể chấp nhận, lưng nhựa, chả, muốn đập, đổi trả | Nâng cấp Độ bền Vật liệu Ngoại quan, Phụ kiện & Trải nghiệm Tổng thể: Kiểm tra ngoại quan khung viền/mặt lưng và ph... |
| 3 | Thời lượng Pin & Sạc | 392 (17.63%) | tụt nhanh, pin tụt, nhanh hết, sao sạc, nhanh tụt, pin chỉ | Cải thiện Thời lượng Pin, Kiểm soát Nhiệt độ & Củ sạc: Rà soát mạch quản lý nguồn, kiểm định bộ sạc kèm máy và tối ... |
| 4 | Màn hình & Camera | 277 (12.46%) | mờ, xấu, nhợt nhạt, sọc, ám, bóng | Nâng cấp Thuật toán Xử lý Ảnh & Kiểm soát Chất lượng Tấm nền Hiển thị: Tinh chỉnh lấy nét/chụp thiếu sáng và siết Q... |
| 5 | Giá cả & Hậu mãi | 236 (10.61%) | phí, đắt, bảo hành, khách, sẵn, mang | Chuẩn hóa Quy trình Bảo hành, CSKH & Chính sách Giá/Hậu mãi: Đào tạo lại thái độ phục vụ, rút ngắn thời gian bảo hà... |


### 10.2. Động cơ Đọc File Excel Bẩn (NB06) và Web App Dual-Mode (⚡ Nhanh / 🎯 Chính xác)

Notebook 06 chứng minh khả năng xử lý trọn vẹn 10/10 file Excel/CSV/HTML xuất thô bẩn (lệch dòng tiêu đề, nhiều sheet, gộp 2 cột nhận xét, lặp tiêu đề giữa trang, merged cells, HTML đội lốt .xls, UTF-16 TSV) và xuất file sample_excel_predicted.xlsx chống Formula Injection.

Web App 1-server FastAPI + React/Vite (Liquid Glass UI) ở phiên bản v4.4.0 hỗ trợ trực tiếp 2 chế độ suy diễn ngay trên thanh công cụ: (1) ⚡ Nhanh (mặc định, preload 7-View Frozen PhoBERT ~180.9 ms/câu, 1,033 MB RAM, dùng được cho mọi lô Excel qua Dynamic CPU Router) và (2) 🎯 Chính xác (lazy-load 8-View + Frozen BGE-M3 qua double-checked locking, giới hạn an toàn ≤ 300 dòng cho upload Excel). Toàn bộ 90/90 test tự động (75 core/v4.4/release + 15 FastAPI API) đều PASS 100%.


## 11. Phân công, minh chứng cá nhân và khai báo sử dụng AI


**Bảng 21: Bảng phân công và minh chứng cá nhân của 4 thành viên**

| Thành viên | Công việc đã thực hiện | File / Notebook / Minh chứng | Mức hoàn thành |
|---|---|---|---|
| Thành viên 1 [Họ tên - MSSV] | Kiểm soát chất lượng dữ liệu, dedup 3 tầng, E06 (near-dup & khiếu nại ngầm), NB00–NB01 và phối hợp rà soát 300 mẫu nhãn Cleanlab. | NB00, NB01, E06, train_neardup_dropped.csv, cleanlab_label_review.xlsx, test_task1.py | 100% |
| Thành viên 2 [Họ tên - MSSV] | Xây dựng tiền xử lý & che PII (src/text_cleaner.py: tách dính dấu câu, giải nhập nhằng bh), E03/E07, NB05 (SHAP & Insights) & NB06 (Excel). | src/text_cleaner.py, src/excel_ingestion.py, E03, E07, NB05, NB06, test_task4.py, test_task6_excel_ingestion.py | 100% |
| Thành viên 3 [Họ tên - MSSV] | Thiết kế hệ nhãn True ABSA 5×4 (src/labels.py), E01/E08/E09, Baseline NB03, phân tích lỗi Detection/Polarity (NB08 Part A) & test core. | src/labels.py, src/error_analysis.py, src/label_review.py, E01, E08, E09, NB02, NB03, NB08 | 100% |
| Thành viên 4 [Họ tên - MSSV] | Xây dựng Clause-Aware Aspect Pooling (src/aspect_features.py), Frozen PhoBERT + BGE-M3 Extractor (NB07), 8-View Cross-Aspect OOF Stacking (NB04), R00 & Web App Dual-Mode. | src/aspect_features.py, src/modeling.py, NB04, NB07, R00, model_metadata.json, test_v44_*.py, webapp/ | 100% |


### Khai báo sử dụng AI (AI Usage Disclosure)

- **Phạm vi sử dụng: **Công cụ AI (LLM coding assistant) được sử dụng để hỗ trợ: (1) rà soát lỗi kỹ thuật, thiết kế module src/aspect_features.py, src/error_analysis.py, src/label_review.py và viết bộ 90 tests pytest; (2) tối ưu Web App Dual-Mode (lazy-load, giới hạn Excel, cache ổ D); (3) hỗ trợ tổng hợp bảng biểu và định dạng báo cáo Word.
- **Trách nhiệm & kiểm chứng: **Toàn bộ dữ liệu UIT-ViSFD, việc thiết kế bài toán tuân thủ chuẩn môn Máy học (100% Frozen encoders, 0 fine-tune, 0 API ngoài), duyệt tay 300 mẫu Cleanlab, chạy Colab trích xuất BGE-M3, đối chiếu số liệu từ các notebook và kiểm duyệt 90/90 tests PASS do các thành viên nhóm trực tiếp thực hiện và chịu trách nhiệm.

## 12. Kết luận và hướng phát triển

Đồ án VoC-Insight v4.4 đã hoàn thành trọn vẹn pipeline Máy học cổ điển có khả năng tái lập cao cho bài toán True ABSA 5×4 trên đánh giá TMĐT tiếng Việt (100% đóng băng vinai/phobert-base-v2 và BAAI/bge-m3, 0 fine-tune, 0 external API). Bằng cách phân tích lỗi định lượng và giải quyết tận gốc nút thắt câu đối lập qua Clause-Aware Aspect Pooling, chế độ chính 🎯 Chính xác (8-View Cross-Aspect Stacking) đạt Test ABSA Macro F1 = 0.7942 (+0.0480 vs Baseline, CI 95% [+0.0387, +0.0571]; +0.0193 vs v4.3, CI [+0.0125, +0.0257], thắng v4.3 trên cả 5/5 khía cạnh với Mean 4-class = 0.7316, Exact-Match = 46.49%, Val→Test gap chỉ 0.0018), song song với chế độ ⚡ Nhanh (7-View, Test = 0.7914, CPU 180.9 ms/câu, 1033 MB RAM; 🎯 Chính xác 789.5 ms/câu, 1811 MB RAM), SHAP Fidelity 86.47%, 5 cụm đề xuất hành động, đọc 10/10 file Excel bẩn, Web App Dual-Mode và 90/90 tests tự động PASS.

Hướng phát triển tiếp theo:

- **1. Mở rộng 10×4 ABSA: **Mở rộng từ 5×4 về đủ 10×4 khía cạnh gốc của UIT-ViSFD để loại bỏ hoàn toàn xung đột nội nhóm (ví dụ tách Camera vs Màn hình, Giá vs Bảo hành).
- **2. Tối ưu tốc độ BGE-M3 CPU (ONNX/INT8): **Thử nghiệm lượng tử hóa (INT8/ONNX) cho Frozen BGE-M3 để giảm dung lượng ổ cứng và tăng tốc CPU cho chế độ 🎯 Chính xác.
- **3. Đa seed & mở rộng đa ngành hàng: **Huấn luyện đa seed (3–5 seeds) và thu thập thêm dữ liệu lớp Trung lập đa ngành hàng (laptop, gia dụng, thời trang).
- **4. Vòng lặp Active Learning từ Web App: **Tận dụng log JSONL từ nút Đúng/Sai trên Web App để xây vòng lặp Active Learning bán tự động cập nhật bộ phân loại ML định kỳ.

## 13. Tài liệu tham khảo

[1] L. Phan, T. Nguyen, K. Van Nguyen, and N. L.-T. Nguyen, "UIT-ViSFD: A Vietnamese Smartphone Feedback Dataset for Aspect-Based Sentiment Analysis," in Proc. RIVF, 2021.

[2] D. Q. Nguyen and A. T. Nguyen, "PhoBERT: Pre-trained language models for Vietnamese," in Findings of EMNLP 2020, pp. 1037–1042, 2020.

[3] J. Chen, S. Xiao, P. Zhang, K. Luo, D. Lian, and Z. Liu, "BGE M3-Embedding: Multi-Lingual, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation," arXiv:2402.03216, 2024.

[4] C. G. Northcutt, L. Jiang, and I. L. Chuang, "Confident Learning: Estimating Uncertainty in Dataset Labels (Cleanlab)," Journal of Artificial Intelligence Research (JAIR), vol. 70, pp. 1373–1411, 2021.

[5] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On Calibration of Modern Neural Networks," in Proc. ICML, pp. 1321–1330, 2017.

[6] S. M. Lundberg and S.-I. Lee, "A Unified Approach to Interpreting Model Predictions (SHAP)," in NeurIPS, vol. 30, 2017.

[7] F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," JMLR, vol. 12, pp. 2825–2830, 2011.

[8] T. V. Tran, "PyVi: Python Vietnamese Toolkit," GitHub Repository, https://github.com/trungtv/pyvi.


## Phụ lục: Dàn ý Slide thuyết trình 5–7 phút (8 Slide chuẩn Rubric — bản v4.4)

Dàn ý chuẩn bị thuyết trình theo đúng Rubric (chiếm 5% tổng điểm):


**Bảng 22: Dàn ý 8 Slide thuyết trình cuối kỳ (5–7 phút — phiên bản v4.4)**

| Slide | Tiêu đề | Nội dung chính & Hình minh họa (thời lượng dự kiến) |
|---|---|---|
| Slide 1 | Tên đề tài & Nhóm | VoC-Insight v4.4: True ABSA 5×4 & Phát hiện Khiếu nại Ngầm TMĐT tiếng Việt (Clause-Aware Aspect Pooling + 8-View Classical ML Stacking). Cam kết 100% Frozen encoders, 0 fine-tune, 0 API ngoài (30 giây). |
| Slide 2 | Bài toán & Mục tiêu | Nghịch lý 4–5★ vẫn có khiếu nại ngầm (32.56% nhóm 4–5★ trên Train có ≥1 khía cạnh chê). Chuyển từ cảm xúc chung sang True ABSA 5×4 (45 giây). |
| Slide 3 | Dữ liệu, Chống Leakage & Cleanlab Audit | UIT-ViSFD sạch (7,762 / 1,110 / 2,224), chống leakage 4 lớp (SHA-256), tách dính dấu câu 99.8%, giải nhập nhằng "bh". Soát tay 300 câu Cleanlab (167 sửa / 213 nhãn) & bài học Gate G1 (-0.0040 → bác bỏ vì lệch chuẩn dev) (1 phút). |
| Slide 4 | Đột phá v4.4: Clause-Aware Aspect Pooling | Chẩn đoán lỗi v4.3 (60.1% detection, câu đối lập 0.6864). Ví dụ "pin trâu nhưng camera mờ": tách mệnh đề → pool token riêng từng khía cạnh trên Frozen PhoBERT & Frozen BGE-M3 → 8-View Cross-Aspect Stacking (1 phút). |
| Slide 5 | Cổng G0–G4 & Kết quả Sealed Test | Gate Val: 0.7847 → G2 0.7921 → G3a (BGE global) 0.7888 [LOẠI] → G3b 0.7960 [GIỮ]. Sealed Test: 🎯 Chính xác = 0.7942 (+0.0193 vs v4.3, thắng 5/5 khía cạnh, 789.5 ms/câu, 1811 MB RAM); ⚡ Nhanh = 0.7914 (180.9 ms/câu, 1033 MB RAM) (1 phút). |
| Slide 6 | Phân tích lỗi, Calibration & Hạn chế | Confusion Matrix 5×4, Top-Label ECE 0.0080–0.0415 (τ=0.4428, Precision bắt lỗi 79.04%), minh bạch 3 hạn chế (lớp Neutral ít mẫu, giới hạn frozen/lexicon, RAM/đĩa cho BGE-M3) (45 giây). |
| Slide 7 | Demo Web App Dual-Mode & Excel bẩn | Demo Live Web App (:8000): chuyển ⚡ Nhanh / 🎯 Chính xác, SHAP Fidelity 86.47% + 5 cụm (1,198 review tiêu cực, 0 từ trùng), đọc 10/10 file Excel bẩn (HTML .xls, merged cells, Formula Injection) (1 phút). |
| Slide 8 | Kết luận & Hướng phát triển | Tổng kết 90/90 tests PASS, Val→Test gap chỉ 0.0018, tuân thủ 100% môn Máy học, Web App offline Dual-Mode và 4 hướng mở rộng (10×4 ABSA, ONNX/INT8 BGE-M3, đa seed, Active Learning) (30 giây). |
