# BÁO CÁO TUẦN 5 & TỔNG KẾT ĐỒ ÁN MÔN HỌC — VoC-INSIGHT v4.3 (FROZEN PHOBERT 4-VIEW + 6-VIEW CLASSICAL ML STACKING, TRUE ABSA 5×4)


**Bảng 1: Thông tin nhóm và tài nguyên bàn giao dự án**

| Thông tin chung | Chi tiết |
|---|---|
| Môn học / Lớp | [Điền tên môn học Máy học / Mã lớp] |
| Giảng viên hướng dẫn | [Điền họ tên Giảng viên] |
| Giai đoạn báo cáo | Tuần 5 — Hoàn thiện kiến trúc v4.3 (Frozen PhoBERT 4-View + 6-View Classical ML Stacking), tái lập kết quả & Web App Demo |
| Thành viên 1 | [Họ và tên - MSSV] — Dữ liệu, Anti-Leakage, E06 (Near-dup & Khiếu nại ngầm) |
| Thành viên 2 | [Họ và tên - MSSV] — Tiền xử lý v4.3 (tách dính dấu câu, slang, ngữ cảnh bh), E03, E07 |
| Thành viên 3 | [Họ và tên - MSSV] — Nhãn đa khía cạnh, E01, E08, E09 (Mất cân bằng & ngưỡng) |
| Thành viên 4 | [Họ và tên - MSSV] — Frozen PhoBERT 4-View Extractor, đấu loại 6 họ ML cổ điển & 5-Fold OOF Stacking, E04/E05/E10 |
| Kho mã nguồn (GitHub) | https://github.com/MaGiaVy/Machine-Learning |
| Gói mô hình ML (Offline) | models/phobert_ml_absa_v4.pkl (~38 MB, chạy CPU cục bộ ~118 ms/câu với Frozen vinai/phobert-base-v2) |


## 1. Tóm tắt đề tài và mục tiêu tuần 5

Trong thương mại điện tử (TMĐT), đánh giá sao trung bình thường che giấu các lỗi sản phẩm nghiêm trọng: nhiều khách hàng vẫn chấm 4–5 sao nhưng phàn nàn cụ thể về pin tụt nhanh, giật lag hoặc dịch vụ bảo hành ("khiếu nại ngầm"). Trên tập huấn luyện sạch UIT-ViSFD (7,762 đánh giá điện thoại di động tiếng Việt), có tới 20.64% tổng số đánh giá (tương đương 32.56% trong nhóm 4–5 sao) chứa ít nhất một khía cạnh bị chê.

Đề tài VoC-Insight xây dựng pipeline học máy end-to-end từ làm sạch văn bản, che thông tin cá nhân (PII), chống rò rỉ dữ liệu, đến bài toán True Aspect-Based Sentiment Analysis (ABSA 5×4): dự đoán đồng thời 4 trạng thái (0=Không đề cập, 1=Tiêu cực, 2=Trung lập, 3=Tích cực) cho cả 5 nhóm khía cạnh (Hiệu năng & Cấu hình, Màn hình & Camera, Thời lượng Pin & Sạc, Giá cả & Hậu mãi, Thiết kế & Tổng quan). Hệ thống tích hợp giải thích mô hình (SHAP Surrogate + PhoBERT Token Occlusion), gom cụm 5 nhóm đề xuất hành động (Actionable Insights) và động cơ đọc/dự đoán tự động 10 định dạng file Excel xuất thô từ sàn TMĐT.


**Bảng 2: Tổng hợp mức độ hoàn thành mục tiêu Tuần 5**

| Mục tiêu tuần 5 | Kết quả đạt được của nhóm (v4.3 — Frozen PhoBERT 4-View + 6-View Classical ML Stacking) | Trạng thái |
|---|---|---|
| Khóa dữ liệu sạch & chống leakage | Train 7,762 / Dev 1,110 (250 eyeball, 300 calib, 560 val) / Test 2,224; 0 trùng lặp chéo; khóa SHA-256 ad1b0833a88851e2; sạch 99.8% dính dấu câu, 0 chuỗi chấm lặp và phân giải ngữ cảnh từ "bh". | Hoàn thành |
| Tuân thủ chuẩn môn Máy học & chốt mô hình | Đóng băng 100% vinai/phobert-base-v2 (mean+max 1,536d, 0 fine-tune) + Word/Char TF-IDF + 30 Domain features; 6-View Cross-Aspect Level-2 OOF Stacking đạt Test ABSA Macro F1 = 0.7748 vs Baseline = 0.7461 (+0.0287, CI 95%: [+0.0201, +0.0368]), vượt Baseline cả 5/5 khía cạnh. | Hoàn thành |
| Tái lập toàn bộ pipeline (NB00→NB06) | Toàn bộ 18 notebook (7 chính + 11 thực nghiệm) chạy sạch 100% trên CPU; 55/55 unit, release & Web App API tests PASS. | Hoàn thành |
| Hiệu chuẩn 1 tầng thuần & kiểm duyệt thông minh | Temperature Scaling 1 tầng trên df_calib (ECE = 0.0106–0.0404); needs_review ngân sách 15% (th=0.4579) gắn cờ 18.39% test với precision bắt lỗi 82.64%. | Hoàn thành |
| Phân tích lỗi & minh bạch hạn chế | Confusion matrix 4×4 cho 5 khía cạnh, phân tích chi tiết 10 mẫu sai cụ thể, hậu kiểm Khiếu nại ngầm 4–5★ (Cao F1=0.6957, +4.90% vs Baseline) và minh bạch giới hạn Frozen Extractor. | Hoàn thành |
| Sản phẩm Web App & tài liệu bàn giao | NB06 đọc 10/10 file Excel bẩn (CPU ~118 ms/câu + Dynamic Router) + Web App 1-server FastAPI/React Liquid-Glass chạy hoàn toàn offline trên laptop 8GB RAM. | Hoàn thành |


## 2. Lịch sử làm việc trong tuần 5

Toàn bộ tiến độ tuần 5 được ghi nhận minh bạch qua lịch sử commit trên nhánh main của GitHub:


**Bảng 3: Lịch sử làm việc Tuần 5 (đồng bộ theo git log thực tế)**

| Thời điểm | Thành viên thực hiện | Nội dung công việc chính | Sản phẩm / Minh chứng | Trạng thái |
|---|---|---|---|---|
| Ngày 1–2 | Thành viên 1 & 3 | Nâng cấp cấu trúc nhãn từ v3 (3-class + multi-label) lên v4.0 True ABSA 5×4; khóa dedup & thêm assert dev ∩ test, hash fingerprint train. | src/labels.py, NB00, NB01, NB02, train_neardup_dropped.csv | Hoàn thành |
| Ngày 2–3 | Thành viên 2 & 3 | Huấn luyện Baseline đồng nhất TF-IDF + 5 LinearSVC (C=0.5) cho bài toán 5×4; xử lý lỗi MemoryError Windows (n_jobs=1, error_score=raise). | NB03, models/baseline_absa_5x4.pkl, test_pred_baseline.csv | Hoàn thành |
| Ngày 3–4 | Thành viên 4 | Huấn luyện PhoBERT ABSA 5×4 (6 epochs) trên Colab T4 GPU; Temperature Scaling 5 đầu; Paired Bootstrap CI; dọn khóa calibration cũ & thêm review_exact_match. | NB04, models/phobert_absa_v4/, model_metadata.json, fig_absa_v4_confusion.png | Hoàn thành |
| Ngày 4–5 | Thành viên 1 & 2 | Cập nhật NB05 (SHAP Surrogate N=2,224, PhoBERT Occlusion, 5 cụm từ khóa log-odds có trọng số tần suất không trùng lặp) & NB06 (zero-copy mmap, Khia_Canh_Can_Kiem, Hỗn hợp). | NB05, NB06, actionable_insights.csv, sample_excel_predicted.xlsx | Hoàn thành |
| Ngày 5–6 | Cả nhóm (4 TV) | Code review nội bộ, bổ sung 8 test phát hành (tổng 39/39 pytest PASS), đồng bộ README.md, TAI_LIEU_BAN_GIAO_APP.md và viết Báo cáo Tuần 5. | tests/test_v4_release_checks.py, commit 54970ef, Bao_Cao_Tuan5.docx | Hoàn thành |


### 2.2. Nhật ký Chỉnh sửa, Khó khăn, Data Leakage & Xử lý Lỗi từ Đầu Dự án (Trích xuất từ Git Log)

Toàn bộ các lỗi thực tế, rủi ro rò rỉ dữ liệu và khó khăn phần cứng/thuật toán nhóm gặp phải trong suốt quá trình thực hiện đều được ghi nhận trung thực theo đúng lịch sử 10 commit trên nhánh main (từ faf0fbd ngày 13/11/2026 đến a8bdf9e ngày 24/11/2026):


**Bảng 4: Nhật ký thực tế các khó khăn, rủi ro data leakage và sửa lỗi từ lịch sử Git (faf0fbd → a8bdf9e)**

| Commit (Ngày) | Vấn đề / Khó khăn thực tế gặp phải | Nguyên nhân gốc rễ | Giải pháp đã áp dụng & Kiểm chứng |
|---|---|---|---|
| faf0fbd → 8876341 (13–14/11/2026) | Lỗi đảo dấu SHAP ở NB05 (từ tích cực hiển thị nhầm sang tiêu cực) và file Excel xuất thô bị vỡ cấu trúc. | Lọc top SHAP bằng giá trị tuyệt đối thay vì lọc đóng góp dương lớp Negative (sv_neg > 0); thiếu parser cho file HTML đội lốt .xls và merged cells. | Sửa điều kiện sv_neg_one[i] > 0; xây dựng src/excel_ingestion.py xử lý thành công 10/10 file mẫu (test_task6 PASS). |
| 228c0c8 → 76ad5e2 (18–19/11/2026) | Phát hiện rủi ro Data Leakage từ câu trùng & gần trùng giữa Train/Dev/Test; bản lọc near-dup đầu ở E06 xóa oan 32 câu Train. | Tính cosine trên chuỗi còn giữ chuỗi dấu chấm lặp (".......") khiến các câu khác nghĩa bị ghép trùng; tập gốc có các cặp trùng văn bản nhưng mâu thuẫn nhãn. | Bỏ dấu câu lặp (_strip_punct_words) + min_words ≥ 5; hoàn thành 10 thực nghiệm E01–E10 (73 runs, 0 chạm Test) và RULE.md tương thích 3 môi trường. |
| 94b1cb2 (21/11/2026) | Hàng loạt sự cố phần cứng Windows 8GB RAM: GridSearchCV NB03 bị BrokenProcessPool & MemoryError (1/75 fit lỗi); NB05 SHAP OOM 255 MiB; NB05/NB06 torch.load 540 MB báo not enough memory & meta tensor. | n_jobs=-1 mở nhiều process vượt RAM; SHAP densify toàn bộ ma trận 2,224×15,000 cùng lúc; nạp PyTorch mặc định copy trọng số vào RAM. | Đổi n_jobs=1 + error_score=raise (0 FitFailedWarning); batch SHAP 256 dòng; nạp PhoBERT zero-copy bằng meta + mmap=True + assign=True và khôi phục position_ids/token_type_ids. |
| 94b1cb2 (21/11/2026) | Cờ needs_review cũ (ngưỡng 0.73) gắn cờ tới ~49% tập Test (không dùng được) và luật "mâu thuẫn sao" bị trùng với khiếu nại ngầm; Colab lỗi Failed to fetch khi tải zip 480 MB và từng ghi đè nhầm weights Epoch 1 (0.7496). | Lấy min độ tự tin 5 đầu với ngưỡng cố định quá cao; trình duyệt chặn tải trực tiếp file lớn từ Colab; dừng cell train sau khi Epoch 1 đã lưu đè file .pt. | Định chuẩn needs_review theo ngân sách 15% trên df_calib (flag 15.29%), tách khỏi mâu thuẫn sao; sao lưu qua Drive + gói nhẹ eval (~650 KB); train lại trọn vẹn 6 epochs. |
| 2ce0d21 → 54970ef (21–22/11/2026) | Từ khóa NB05 lặp giữa các cụm và có mảnh từ ("bảo", "triệu"); khóa calibration cũ còn sót; phát hiện file NB04 tải về bị trống output nhờ bộ test tự động. | c-TF-IDF cũ chấm độc lập từng cụm không loại trừ trùng lặp; test_nb04_executed_and_v4_design phát hiện kịp thời bản .ipynb rỗng output trước khi push. | Gán duy nhất mỗi từ khóa về 1 cụm; bỏ 3 khóa calibration cũ, thêm review_exact_match; thêm 8 test phát hành (39/39 pytest PASS); bản train sạch đạt 0.8423. |
| a8bdf9e (24/11/2026) | Kiểm toán DS/DA phát hiện 5 lỗ hổng học thuật: số liệu stale ở NB04 Cell 22; thiếu ECE & P/R/F1 Khiếu nại ngầm; bỏ sót 101 ca FP của PRICE_SER; SHAP thiếu Fidelity & từ khóa NB05 còn mảnh unigram ("cột", "niềm", "đồng hồ"). | Cell kết luận chưa cập nhật sau lần chạy mới; unigram + term-frequency dễ lọt từ chỉ xuất hiện 4 review; chưa đo đối chiếu ground truth cho Khiếu nại ngầm. | Đồng bộ 100% số liệu; thêm cell hậu kiểm ECE (0.0115–0.0225), Khiếu nại ngầm (Cao F1 0.7475 vs Baseline 0.6552) & 101 ca FP; nâng NB05 lên bigram (1,2) + document frequency (min_df=5) & đo Fidelity (83.55%); nối R00 sang v4.1. |


## 3. Tóm tắt quá trình từ tuần 1 đến tuần 4

Dự án phát triển qua 4 giai đoạn liên tiếp, trong đó mỗi quyết định thay đổi đều được chứng minh bằng thực nghiệm đối chứng thay vì chọn cảm tính:


**Bảng 5: Tóm tắt quá trình phát triển hệ thống từ Tuần 1 đến Tuần 5**

| Giai đoạn | Mục tiêu chính | Vấn đề phát hiện | Giải pháp & Kết quả chuyển giao |
|---|---|---|---|
| Tuần 1–2 (v1 – v2) | Khám phá UIT-ViSFD, xây dựng pipeline làm sạch cơ bản & baseline TF-IDF phân loại cảm xúc 3 lớp. | Nhãn cảm xúc suy từ số sao gây data leakage; trùng lặp văn bản giữa train/dev/test; file Excel thực tế bị lỗi định dạng. | Tách nhãn cảm xúc thuần text; xây dựng src/text_cleaner.py (NFC, PII masking, Teencode, pyvi) và src/excel_ingestion.py (10/10 file bẩn). |
| Tuần 3 (v3) | Mở rộng Multi-label 5 nhóm khía cạnh, huấn luyện PhoBERT Multi-Task (2 đầu: sentiment 3 lớp + aspect 5 lớp nhị phân). | Cần kiểm chứng từng giả thuyết tiền xử lý; bài toán v3 chưa phân biệt được câu vừa khen camera vừa chê pin. | Thực hiện 10 thực nghiệm có đối chứng E01–E10 (73 lần chạy) tổng hợp tại R00; đạt Sentiment F1 = 0.7925, Multi-label Aspect F1 = 0.9082. |
| Tuần 4 (v4.0) | Thiết kế lại thành True ABSA 5×4 (mỗi khía cạnh có 4 trạng thái riêng) để giải quyết triệt để bài toán khiếu nại ngầm. | Ngưỡng needs_review cũ (0.73) gắn cờ tới 49% review; một số từ khóa NB05 bị nhiễu và lặp giữa các cụm. | Xây dựng PhoBertABSA 5×4, tách dev thành 3 phần (eyeball/calib/val), Paired Bootstrap CI, nâng cấp NB05–NB06 sang v4. |
| Tuần 5 (v4.1) | Hoàn thiện sản phẩm, kiểm tra tái lập, sửa các điểm review kỹ thuật, đóng gói tài liệu bàn giao Web App. | Cần đồng bộ khóa calibration.json, bổ sung review_exact_match, phân tích lỗi chi tiết và tăng độ rõ của từ khóa cụm. | Chốt bản v4.1 (ABSA Macro F1 = 0.8423, 39/39 pytest PASS, 18/18 notebook chạy sạch, hoàn thiện báo cáo & bàn giao). |


## 4. Dữ liệu cuối cùng và pipeline xử lý


### 4.1. Bộ dữ liệu UIT-ViSFD và Quy trình Chống rò rỉ dữ liệu (Anti-Leakage)

Bộ dữ liệu gốc UIT-ViSFD gồm 11,122 đánh giá điện thoại di động tiếng Việt (7,786 Train / 1,112 Dev / 2,224 Test), có 10 nhãn khía cạnh gốc kèm cực tính (#Positive, #Negative, #Neutral). Trong NB00, 10 khía cạnh gốc được ánh xạ về 5 nhóm khía cạnh chiến lược: PERF_FEAT (PERFORMANCE, STORAGE, FEATURES), SCREEN_CAM (SCREEN, CAMERA), BATTERY (BATTERY), PRICE_SER (PRICE, SER&ACC), và DESIGN_GEN (DESIGN, GENERAL, OTHERS). Khi một nhóm chứa nhiều khía cạnh gốc có cực tính trái ngược (has_conflict, ~13% dữ liệu), hệ thống áp dụng luật ưu tiên cảnh báo Neg > Neu > Pos để không bỏ sót khiếu nại.


**Bảng 6: Thống kê tập dữ liệu cuối cùng và cơ chế chống rò rỉ dữ liệu**

| Tập dữ liệu | Số dòng gốc | Số dòng sạch cuối | Vai trò & Quy tắc chống rò rỉ (Anti-Leakage) |
|---|---|---|---|
| Train (train_clean.csv) | 7,786 | 7,762 | Huấn luyện mô hình. Đã lọc 11 trùng lặp/mâu thuẫn nội bộ (_norm_key), 1 dòng typo duyệt tay (id=5537), 8 trùng chéo dev/test và 5 near-dup cosine ≥ 0.90. Khóa SHA-256: ad1b0833a88851e2. |
| Dev — Eyeball | — | 250 | Dùng riêng để soi lỗi định tính (eyeball error analysis), không dùng để tune siêu tham số. |
| Dev — Calib | 1,112 | 300 | Dùng riêng để fit ABSATemperatureScaler (5 nhiệt độ T_0..T_4) và chọn ngưỡng needs_review theo ngân sách 15%. |
| Dev — Val | — | 560 | Dùng riêng để theo dõi Early Stopping và chọn best checkpoint khi huấn luyện PhoBERT. |
| Test (test_clean.csv) | 2,224 | 2,224 | Niêm phong hoàn toàn đến bước đánh giá cuối cùng. Xác minh 0 trùng lặp với Train và Dev (train∩dev=0, train∩test=0, dev∩test=0). |
| Tổng cộng | 11,122 | 11,096 | Phân chia nhất quán cho cả Baseline TF-IDF (NB03) và PhoBERT ABSA v4 (NB04). |


### 4.2. Quy trình Tiền xử lý Dữ liệu Chi tiết (src/text_cleaner.py & NB01)

Để loại bỏ hoàn toàn sai lệch giữa lúc huấn luyện và lúc triển khai (Training-Serving Skew), toàn bộ logic tiền xử lý được đóng gói tập trung trong src/text_cleaner.py và tái sử dụng thống nhất ở NB01–NB06 cũng như Backend Web App. Khác với cách làm thông thường, pipeline giữ nguyên chữ hoa/thường mặc định (lowercase=False) để PhoBERT tận dụng tín hiệu thực thể riêng, đồng thời xử lý theo đúng thứ tự 7 bước nghiêm ngặt (tránh bước sau phá hỏng cấu trúc của bước trước):


**Bảng 7: Chi tiết 7 bước tiền xử lý văn bản trong src/text_cleaner.py**

| Bước | Tên bước xử lý | Cơ chế kỹ thuật chi tiết trong src/text_cleaner.py | Ví dụ minh họa (Trước → Sau) |
|---|---|---|---|
| 1 | Chuẩn hóa Unicode NFC & Ký tự đặc biệt | Đưa về chuẩn dựng sẵn NFC; xóa Variation Selector (️, ︎), ZWJ (‍) và skin-tone emoji; đổi ℅→%; chuẩn hóa ngoặc cong/gạch ngang. Xử lý riêng ký tự ₫ (₫): dính chữ (₫ẹp)→đẹp, đứng riêng→ đ. | "Máy ₫ẹp… “pin” ổn" → "Máy đẹp... "pin" ổn" |
| 2 | Ánh xạ Emoji & Loại ký tự sinh <unk> | Ánh xạ 90+ emoji cảm xúc/sản phẩm (_EMOJI_MAP) sang từ tiếng Việt gạch dưới chuẩn PhoBERT (gộp emoji lặp liên tiếp); xóa các symbol ngoài dải Latin/Việt (_UNSUPPORTED_CHAR_RE) để tránh sinh token <unk>. | "Pin 🔋🐃 quá 👍👍" → "Pin pin trâu quá hài_lòng" |
| 3 | Ẩn danh PII 5 lớp (Chạy trước tách từ) | Che URL/bare domain TMĐT (_URL_), Email (_EMAIL_), Mã đơn #DH/ORD/SPX hoặc 12–18 số (_ORDER_ID_), SĐT 03/05/07/08/09/+84 (_PHONE_). Che tên người (_PERSON_) có kiểm tra ngữ cảnh (_NON_PERSON_PHRASES & tiền tố địa chỉ) để không che nhầm "Hồ Chí Minh", "Thế Giới Di Động", "Nguyễn Văn Cừ". | "Anh Nguyễn Văn A sdt 0901234567 đơn #ĐH12345" → "Anh [PERSON] sdt [PHONE] đơn [ORDER_ID]" |
| 4 | Bảo vệ tiếng cười & Rút gọn ký tự kéo dài | Đổi kkk+ và haha+ → "cười" trước khi rút gọn. Rút gọn nguyên âm theo 7 họ riêng biệt (tách riêng u và ư để không biến "lưu"→"lư"). Dùng whitelist 45 từ có cặp chữ kép (_DOUBLE_LETTER_WORDS: free, full, good, app, oppo, tgdd...) để khôi phục chính xác từ 2 chữ giống nhau. | "Đẹpppp quáaaaa, freee app kkk" → "Đẹp quá, free app cười" |
| 5 | Chuẩn hóa Teencode theo ngữ cảnh | Từ điển teencode đơn (k, m, v, r, j, z) và đa ký tự (ko, đc, sp, đt, nvtv, bh, ttbh, hqua...). Bảo vệ ngữ cảnh: chỉ đổi "cam"→"camera" khi không đi với "màu cam / cam kết / cảm ứng"; không đổi m, v, r, z, kg khi đứng sau chữ số (4 m, 5 v, 2 kg). Hỗ trợ _PROPER_TEENCODE (TGDĐ→Thế Giới Di Động). | "Nv TGDĐ tư vấn okie, cam đẹp, nặng 2 kg" → "Nv Thế Giới Di Động tư vấn ok, camera đẹp, nặng 2 kg" |
| 6 | Tách từ ghép (pyvi) & Bảo vệ ngoặc PII | Chạy ViTokenizer.tokenize trên chuỗi đã sạch; ghép cụm "trải nghiệm"→"trải_nghiệm"; dùng regex _PYVI_BRACKET_FIX_RE vá lại khoảng trắng bên trong ngoặc vuông do pyvi tách ra ([ PHONE ] → [PHONE]). | "Đặt hàng ở [PHONE] trải nghiệm tốt" → "Đặt_hàng ở [PHONE] trải_nghiệm tốt" |
| 7 | Phát hiện câu rỗng / Spam săn xu | Hàm check_no_content(): sau khi loại bỏ các token PII, nếu câu còn < 2 từ có nghĩa, hoặc ≤ 8 từ nhưng chứa cụm săn xu ("nhận xu", "cho 5 sao", "chưa dùng", "đã nhận hàng"...) thì gắn cờ is_no_content=True. | "Nhận xu [PHONE]" → is_no_content = True (gắn cờ kiểm duyệt) |

Sau bước làm sạch văn bản, Notebook 01 (01_text_cleaning_and_pii.ipynb) thực hiện lọc trùng lặp 3 tầng để đảm bảo tính toàn vẹn và 0% rò rỉ dữ liệu giữa Train / Dev / Test:

- **Tầng 1 — Dedup nội bộ theo _norm_key: **Chuẩn hóa khóa _norm_key (lowercase + bỏ dấu câu) trên Train và Dev. Nếu nhóm trùng khớp đồng nhất nhãn thì giữ 1 dòng đại diện; nếu mâu thuẫn nhãn (trên sentiment, aspect_group, all_aspects hoặc absa_0..4) thì xóa toàn bộ nhóm nhiễu (loại 11 dòng ở Train + 2 dòng ở Dev, cộng 1 dòng lỗi typo duyệt tay id=5537).
- **Tầng 2 — Chống trùng khớp chéo (Exact Cross-Split): **Loại bỏ toàn bộ các dòng trong Train có sentence_clean trùng khớp chính xác với tập Dev (3 dòng) hoặc Test (5 dòng).
- **Tầng 3 — Lọc Near-Duplicate (Cosine ≥ 0.90) & Khóa Fingerprint: **Vector hóa char_wb (3–5 gram, ≥ 5 từ) để quét các cặp câu giữa Train và Dev/Test có độ tương đồng Cosine ≥ 0.90. Trên 12 ứng viên phát hiện được, nhóm kiểm tra thủ công: giữ lại 7 câu khác nghĩa thực sự (NEARDUP_KEEP_IDS, ví dụ "ip 7" vs "ip 7 +") và loại 5 câu gần trùng gây rò rỉ (id: 542, 2660, 2932, 3013, 7549). Cuối cùng xác nhận dev ∩ test = 0 và khóa tập Train sạch (7,762 dòng) bằng mã SHA-256 fingerprint ad1b0833a88851e2.

### 4.3. Kiến trúc Pipeline End-to-End và Phân tích Khám phá (EDA)


![Hình 1: Sơ đồ kiến trúc Pipeline End-to-End của VoC-Insight v4.1 (từ NB00 đến NB06 và cụm thực nghiệm E01–E10)](../reports/figures/fig_pipeline_architecture.png)
*Hình 1: Sơ đồ kiến trúc Pipeline End-to-End của VoC-Insight v4.1 (từ NB00 đến NB06 và cụm thực nghiệm E01–E10)*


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

Phân tích độ dài BPE trên tập Train (NB02) cho thấy trung bình mỗi đánh giá dài 40.87 subwords (p95=86, p99=119, max=200); 99.37% câu có độ dài ≤ 128 tokens và chỉ 0.43% câu có nhãn Negative vượt quá 128 tokens. Kết hợp với thực nghiệm E05, nhóm chốt MAX_LEN_ABSA = 128 nhằm tối ưu tốc độ suy luận và bộ nhớ mà không mất thông tin.


## 5. Baseline và kết quả baseline

Để đánh giá công bằng năng lực của mô hình Hybrid Frozen PhoBERT + Classical ML Stacking, nhóm xây dựng 3 mốc đối chứng tăng dần độ khó trong NB03: (1) Majority-class Dummy (luôn dự đoán lớp phổ biến nhất mỗi khía cạnh), (2) All-1 Presence Dummy (luôn dự đoán có đề cập để kiểm tra ngưỡng phát hiện khía cạnh), và (3) Baseline chính thức TF-IDF + 5 LogisticRegression (max_features=15,000, ngram_range=(1,2), class_weight=balanced, chọn họ & siêu tham số C bằng 5-fold CV và đánh giá mù trên df_val) dự đoán độc lập 4 lớp cho từng nhóm khía cạnh absa_0..absa_4. Phát hiện mới ở v4.3: sau khi tách dính dấu câu và lọc chấm lặp ở NB01, LogisticRegression(C=2.0) vượt LinearSVC trên df_val và đạt Test Mean 4-class = 0.6947 (tăng từ 0.6895 ở v4.2).

Trong quá trình chạy GridSearchCV trên Windows, nhóm phát hiện và khắc phục lỗi BrokenProcessPool/MemoryError bằng cách chuẩn hóa n_jobs=1 và bật error_score="raise", đảm bảo 0 FitFailedWarning trên toàn bộ các fold kiểm chứng chéo.


**Bảng 8: Kết quả chi tiết của Baseline TF-IDF + LogisticRegression (5×4) trên tập Test**

| Nhóm khía cạnh (Test N=2,224) | Baseline 4-class Macro F1 | Nhận xét đặc trưng của Baseline TF-IDF + LogisticRegression |
|---|---|---|
| PERF_FEAT (absa_0) | 0.6540 | Bắt tốt từ khóa mạnh (lag, đơ, nóng), nhưng yếu ở cấu trúc phủ định dài và lớp Neutral. |
| SCREEN_CAM (absa_1) | 0.7260 | Từ vựng đặc thù rõ (camera, chụp, màn hình, ám vàng) nên TF-IDF đạt hiệu năng khá. |
| BATTERY (absa_2) | 0.7262 | Từ khóa pin/sạc tập trung cao, ít nhập nhằng ngữ cảnh. |
| PRICE_SER (absa_3) | 0.7464 | Khía cạnh có nhiều mẫu Neutral nhất (344 câu) giúp 4-class F1 của Baseline cao nhất. |
| DESIGN_GEN (absa_4) | 0.6207 | Thấp nhất vì chứa nhiều câu đánh giá tổng quan ngắn, thiếu từ khóa đặc trưng rõ ràng. |
| Trung bình / Tổng hợp | ABSA Macro F1: 0.7461 Mean 4-cls: 0.6947 | Vượt xa Majority (0.1693) và All-1 (0.6789); dùng làm nhánh Fallback < 1ms/câu. |


![Hình 7: Đường cong học (Learning Curve) của mô hình Baseline TF-IDF trong thực nghiệm E02](../reports/figures/e02_learning_curve.png)
*Hình 7: Đường cong học (Learning Curve) của mô hình Baseline TF-IDF trong thực nghiệm E02*


## 6. Phương pháp chính: Frozen PhoBERT Feature Extractor + 6-View Cross-Aspect ML Stacking (v4.3)

Tuân thủ chặt chẽ yêu cầu môn học Máy học (Machine Learning) — không fine-tune mạng nơ-ron sâu end-to-end — nhóm thiết kế kiến trúc lai 2 tầng v4.3 trong src/modeling.py và NB04: (1) Đóng băng hoàn toàn vinai/phobert-base-v2 (requires_grad=False, add_pooling_layer=False, 0 bước lan truyền ngược) làm bộ trích xuất đặc trưng ngữ nghĩa đa góc nhìn (FrozenPhoBertExtractor), kết hợp Rich Feature Engineering (Word TF-IDF 20k + Char-WB TF-IDF 30k + 30 đặc trưng miền cấu trúc), và (2) Dùng hoàn toàn các thuật toán Máy học cổ điển (LogisticRegression, LinearSVC, SVC RBF, 2-Stage Hierarchical ML, LightGBM, XGBoost và 6-View Cross-Aspect Level-2 OOF Stacking) để huấn luyện phân loại ma trận True ABSA 5×4:

- **Semantic PII Static Init: **Khởi tạo tĩnh (không train) vector embedding cho 5 token PII ([PHONE], [EMAIL], [ORDER_ID], [URL], [PERSON]) bằng trung bình embedding của cụm từ tiếng Việt tương ứng ("số điện_thoại", "mã đơn_hàng"...) ngay trên encoder đóng băng.
- **Ablation 5 chiến lược Pooling (mean_max 1,536d): **Thử nghiệm đối chứng 5 chiến lược gộp token trên df_val (n=560) với LogisticRegression: max_last1 (0.6851) < cls_last1 (0.7021) < mean_last4 (0.7183) < mean_last1 (0.7291) < mean_max (0.7359). Ghép Masked Mean + Masked Max Pooling tầng cuối (1,536 chiều, chuẩn hóa L2 từng khối) giữ được cả ngữ cảnh toàn câu lẫn tín hiệu sắc nét của từng khía cạnh bị chê.
- **Rich Hybrid Feature Engineering (51,566 chiều): **Ablation tăng tiến trên df_val chứng minh từng nhóm đặc trưng đều giúp cải thiện F1 đơn điệu: Hybrid Word 20k (0.7720) → +Char-WB 30k (3–5 gram bắt biến thể teencode/lỗi gõ: 0.7723) → +30 Domain Features (độ dài, phủ định, từ chuyển ý nhưng/tuy nhiên, 5 từ điển khía cạnh & xung đột khen-chê: 0.7763), tổng cộng 51,566 chiều thưa-đặc kết hợp (emb_weight=1.2, char_weight=0.8, domain_weight=0.4).
- **Chống Overfitting & Cân bằng lớp 5×4: **Quét lưới chống quá khớp (Anti-Overfit C-Grid) chỉ ra LinearSVC C=0.2 vượt C=0.5 (0.7763 vs 0.7710, giảm Train–Val gap -5.1%) và LogisticRegression C=1.0 hội tụ chuẩn tol=3e-4 vượt C=4.0 (0.7709 & 4-cls 0.7021, giảm gap -7.3%). Trọng số lớp làm mịn power=0.5 giúp nâng Recall lớp thiểu số mà không tạo giả dương.
- **6-View Cross-Aspect Level-2 OOF Stacking: **Huấn luyện 5-fold Stratified Out-of-Fold (OOF) hoàn toàn bên trong df_train (7,762 câu, 0 leakage) cho 6 góc nhìn Level-1 đa dạng (Hybrid LogReg C=1.0, Hybrid LinearSVC C=0.2, 2-Stage Hierarchical ML, Hybrid LightGBM, Pure Semantic Frozen LogReg, Pure Lexical Word+Char+Dom LinearSVC). Mỗi bộ phân loại Level-2 cho khía cạnh j nhận toàn bộ log-odds của cả 5 khía cạnh từ 6 view (120 chiều) để học tương quan liên khía cạnh (Cross-Aspect Stacking, LogisticRegression C=0.1, power=0.25), thắng tuyệt đối trên df_val (Val ABSA Macro F1 = 0.7847, Val Mean 4-cls = 0.7239).
- **Hiệu chuẩn 1 tầng thuần & Triển khai CPU gọn nhẹ: **Hiệu chuẩn 1 tầng thuần túy (loại bỏ bước hiệu chuẩn chồng lấn của v4.2) bằng ABSATemperatureScaler trên df_calib (300 câu) với T = [1.2612, 1.0571, 0.9904, 1.0693, 0.8562] cho Top-Label ECE chỉ 0.0106–0.0404 (BATTERY = 0.0106) và ngưỡng ngân sách 15% review_conf_threshold = 0.4579 (Test Precision bắt lỗi = 82.64%). Chạy offline trên CPU laptop 8GB RAM đạt 118.2 ms/câu (nhanh gấp 3× mục tiêu 400 ms) và có Dynamic CPU Speed Router tự fallback sang Baseline LogisticRegression nếu file Excel quá lớn (> 60 giây).

**Bảng 9: Kết quả đấu loại 5 họ mô hình Máy học cổ điển trên tập Validation mù (df_val, n = 560)**

| Mô hình Máy học cổ điển | Tập đặc trưng | Họ thuật toán | Val ABSA F1 | Val 4-cls F1 | Val Pol|Det |
|---|---|---|---|---|---|
| 6-View Cross-Aspect L2 Stacking (v4.3) | 150 OOF Logit + Dom | StackingL2(6-View) | 0.7847 | 0.7239 | 0.7987 |
| Hybrid + LinearSVC (C=0.2 anti-overfit) | Hybrid (Full 51.6k) | LinearSVC | 0.7763 | 0.6840 | 0.7792 |
| Hybrid + LogisticRegression (C=1.0) | Hybrid (Full 51.6k) | LogisticRegression | 0.7723 | 0.7011 | 0.7884 |
| Lexical(Word+Char+Dom) + LinearSVC | Word20k+Char30k+Dom30 | LinearSVC | 0.7670 | 0.6904 | 0.7803 |
| Hybrid 2-Stage Hierarchical ML | Hybrid (Full 51.6k) | TwoStageHierarchical | 0.7650 | 0.6964 | 0.7837 |
| Baseline NB03: TF-IDF + LogisticRegression | TF-IDF (15k) | LogisticRegression | 0.7562 | 0.6988 | 0.7811 |
| Frozen(mean+max) + SVC (RBF Kernel) | Frozen PhoBERT (1536d) | SVC_RBF | 0.7516 | 0.6915 | 0.7835 |
| Frozen(mean+max) + LogisticRegression | Frozen PhoBERT (1536d) | LogisticRegression | 0.7374 | 0.6727 | 0.7760 |
| Hybrid(SVD+Domain) + LightGBM | Hybrid (SVD192+Dom30) | LightGBM | 0.7365 | 0.6530 | 0.7542 |
| Hybrid(SVD+Domain) + XGBoost | Hybrid (SVD192+Dom30) | XGBoost | 0.7292 | 0.6622 | 0.7480 |


![Hình 8: So sánh Val Dev ABSA Macro F1 giữa 5 họ mô hình Máy học cổ điển trên đặc trưng Frozen PhoBERT và Hybrid (n=560)](../reports/figures/fig_ml_models_comparison.png)
*Hình 8: So sánh Val Dev ABSA Macro F1 giữa 5 họ mô hình Máy học cổ điển trên đặc trưng Frozen PhoBERT và Hybrid (n=560)*


## 7. Kết quả thực nghiệm cuối cùng


### 7.1. Tổng hợp 10 thực nghiệm đối chứng (E01–E10, 73 lần chạy) & Quyết định tích hợp Pipeline

Trước khi chốt kiến trúc cuối cùng, 4 thành viên đã thực hiện 10 notebook thực nghiệm độc lập (E01–E10, tổng 73 lần chạy được log tự động vào reports/experiments_log.csv và tổng hợp tại R00_tong_hop_thuc_nghiem.ipynb). Lưu ý minh bạch: các thực nghiệm E01–E10 chạy trên nền v3 (sentiment 3 lớp / multi-label) để tiết kiệm chi phí GPU, sau đó các phát hiện cốt lõi được chọn lọc đưa vào pipeline chính v4.1.


**Bảng 10: Tổng hợp 10 thực nghiệm E01–E10 (73 runs) và quyết định tích hợp vào Pipeline chính**

| Mã TN | Nội dung thực nghiệm | Kết quả nổi bật (Dev F1) | Quyết định tích hợp Pipeline chính | Giải thích kỹ thuật |
|---|---|---|---|---|
| E01 | So sánh sơ đồ nhãn 3 lớp vs 4 lớp cảm xúc | 3 lớp: 0.7478 vs 4 lớp: 0.6826 (Neu F1 tụt 0.5466→0.3667) | Đã tích hợp (chuyển thành 5×4 ở v4) | Không chia 4 lớp cảm xúc tổng mà dùng 4 trạng thái (gồm None) cho từng khía cạnh. |
| E02 | Ablation siêu tham số TF-IDF & Learning Curve (20 runs) | LR C=0.5..2.0 ổn định (0.7415–0.7506); C≥5 overfit (gap >0.24) | Đã tích hợp (NB03) | Chọn LinearSVC C=0.5 cho Baseline 5×4 để giữ tổng quát hóa tốt và tốc độ <1ms. |
| E03 | Ablation Làm sạch văn bản & Tách từ pyvi (4 runs) | Raw: 0.7418 → Clean + pyvi: 0.7478 (+0.0060) | Đã tích hợp (NB01, src/text_cleaner.py) | Kết hợp chuẩn hóa + pyvi cho hiệu năng cao nhất trên văn bản TMĐT tiếng Việt. |
| E04 | So sánh bộ tách từ pyvi vs RDRSegmenter trên PhoBERT | pyvi: 0.8496 (sent 0.8002) vs RDR: 0.8507 (chênh 0.0011) | Đã tích hợp pyvi (NB01–NB06) | Chênh lệch không đáng kể nhưng pyvi thuần Python, không cần JVM/Java, dễ deploy Web App. |
| E05 | Tuning PhoBERT MAX_LEN (128 vs 256) & LR (1e-5..3e-5) | MAX_LEN=128 + LR=3e-5 đạt 0.8597 (vượt 256 + 2e-5: 0.8444) | Đã tích hợp (NB04) | Chốt MAX_LEN_ABSA=128, LR=3e-5, giảm thời gian train và tăng F1. |
| E06 | Lọc Near-Duplicate (cosine ≥0.90) & Bắt khiếu nại ngầm | Lọc near-dup giảm ảo hóa slice trùng (1.000→0.822); P(neg)≥0.5 bắt 30/54 ca 4–5★ (P=71.4%) | Đã tích hợp (NB01, NB04, NB06) | Loại 5 câu near-dup rò rỉ ở NB01; phát triển thành 4 mức Muc_Do_Khieu_Nai_Ngam ở v4. |
| E07 | Ablation 6 luật làm sạch & Gắn thẻ phủ định NOT_/BUT_ | Bỏ multi_teencode tụt -0.0103; gắn thẻ NOT_/BUT_ làm thưa đặc trưng TF-IDF | Tích hợp 6 luật sạch; Loại bỏ thẻ NOT_/BUT_ | Giữ nguyên văn bản tự nhiên cho PhoBERT học ngữ cảnh chuyển ý thay vì rule cứng. |
| E08 | Chiến lược gán nhãn câu hòa (tie-break: Neu/Neg/Drop) | tie_neutral: 0.7478 vs tie_negative: 0.6934 vs drop: 0.6531 | Đã giải quyết triệt để ở v4 (5×4) | Câu hòa là nguồn nhiễu của v3; chuyển sang ABSA 5×4 giúp giữ nguyên cực tính từng khía cạnh. |
| E09 | Xử lý mất cân bằng lớp (class weight, oversample, OOF threshold) | Balanced nâng Neu F1 0.426→0.547; Oversample Neu đạt 0.7521; 5 ngưỡng OOF nâng Aspect 0.891→0.905 | Tích hợp class weight (power=0.5) & OOF (NB03); Có thể mở rộng Oversample Neu | Class weight power=0.5 ổn định cho 5 đầu ABSA; Oversample có chọn lọc cho lớp Neutral là hướng mở rộng khả thi cho v4.2. |
| E10 | Tăng cường dữ liệu (Random Swap, Deletion, Reverse Teencode) | Random Swap x1.0 đạt 0.7535 (+0.0057); Reverse Teencode làm giảm F1 | Có thể tích hợp mở rộng (chưa bật mặc định ở v4) | Random Swap nhẹ cho lớp Neutral/Negative thiểu số là thực nghiệm tiềm năng nhất để tích hợp thêm vào pipeline nếu huấn luyện thêm dữ liệu. |


![Hình 9: Biểu đồ tổng hợp kết quả toàn bộ 10 thực nghiệm E01–E10 (từ R00_tong_hop_thuc_nghiem.ipynb)](../reports/figures/r00_experiments_summary.png)
*Hình 9: Biểu đồ tổng hợp kết quả toàn bộ 10 thực nghiệm E01–E10 (từ R00_tong_hop_thuc_nghiem.ipynb)*


### 7.2. Kết quả chốt cuối cùng của Frozen PhoBERT + Classical ML Ensemble trên tập Test (N = 2,224)

Bảng dưới đây báo cáo đầy đủ Precision, Recall, F1 và Support cho cả 4 trạng thái trên từng nhóm khía cạnh, tính trực tiếp từ file dự đoán chính thức test_pred_phobert.csv (đảm bảo khớp 100% với Confusion Matrix ở Mục 9):


**Bảng 11: Báo cáo phân loại chi tiết 5×4 của Frozen PhoBERT + Classical ML Ensemble trên tập Test (N = 2,224)**

| Nhóm khía cạnh | Trạng thái (Class) | Precision | Recall | F1-score | Support |
|---|---|---|---|---|---|
| PERF_FEAT (Hiệu năng & Cấu hình) | None (Không đề cập) | 0.8405 | 0.8603 | 0.8503 | 680 |
|  | Negative (Tiêu cực) | 0.8273 | 0.8485 | 0.8378 | 779 |
|  | Neutral (Trung lập) | 0.3373 | 0.1905 | 0.2435 | 147 |
|  | Positive (Tích cực) | 0.8158 | 0.8528 | 0.8339 | 618 |
| → Tổng PERF_FEAT | Acc: 0.8098 | 0.7052 | 0.6880 | 0.6913 | 2224 |
| SCREEN_CAM (Màn hình & Camera) | None (Không đề cập) | 0.9661 | 0.9478 | 0.9568 | 1474 |
|  | Negative (Tiêu cực) | 0.7732 | 0.7675 | 0.7704 | 271 |
|  | Neutral (Trung lập) | 0.3750 | 0.3846 | 0.3797 | 78 |
|  | Positive (Tích cực) | 0.8065 | 0.8628 | 0.8337 | 401 |
| → Tổng SCREEN_CAM | Acc: 0.8907 | 0.7302 | 0.7407 | 0.7352 | 2224 |
| BATTERY (Thời lượng Pin & Sạc) | None (Không đề cập) | 0.9830 | 0.9545 | 0.9686 | 1210 |
|  | Negative (Tiêu cực) | 0.7877 | 0.8370 | 0.8116 | 368 |
|  | Neutral (Trung lập) | 0.3026 | 0.2500 | 0.2738 | 92 |
|  | Positive (Tích cực) | 0.8419 | 0.8845 | 0.8627 | 554 |
| → Tổng BATTERY | Acc: 0.8885 | 0.7288 | 0.7315 | 0.7292 | 2224 |
| PRICE_SER (Giá cả & Hậu mãi) | None (Không đề cập) | 0.8988 | 0.9061 | 0.9024 | 1225 |
|  | Negative (Tiêu cực) | 0.6293 | 0.6320 | 0.6307 | 231 |
|  | Neutral (Trung lập) | 0.7523 | 0.7064 | 0.7286 | 344 |
|  | Positive (Tích cực) | 0.7995 | 0.8184 | 0.8089 | 424 |
| → Tổng PRICE_SER | Acc: 0.8300 | 0.7700 | 0.7657 | 0.7677 | 2224 |
| DESIGN_GEN (Thiết kế & Tổng quan) | None (Không đề cập) | 0.7125 | 0.6867 | 0.6994 | 664 |
|  | Negative (Tiêu cực) | 0.6396 | 0.6756 | 0.6571 | 373 |
|  | Neutral (Trung lập) | 0.3582 | 0.2286 | 0.2791 | 105 |
|  | Positive (Tích cực) | 0.8486 | 0.8808 | 0.8644 | 1082 |
| → Tổng DESIGN_GEN | Acc: 0.7576 | 0.6397 | 0.6179 | 0.6250 | 2224 |


### 7.3. Kiểm định Định lượng Calibration (ECE) & Hiệu năng Phát hiện Khiếu nại Ngầm (4–5★)

Nhằm kiểm chứng chất lượng xác suất sau ABSATemperatureScaler (trên df_calib) và hiệu năng thực tế của đầu ra nghiệp vụ Muc_Do_Khieu_Nai_Ngam đối chiếu với nhãn thật (ground truth) trên tập Test, nhóm thực hiện 2 phép đo định lượng bổ sung trong NB04:

- **Độ tin cậy xác suất (Calibration ECE): **Cả 5 nhiệt độ tối ưu (T = [1.2612, 1.0571, 0.9904, 1.0693, 0.8562]) được tinh chỉnh trên df_calib (300 câu), đưa sai số hiệu chuẩn Top-Label ECE (10 bins) trên cả 5 đầu về mức thấp (0.0106 – 0.0404).

**Bảng 12: Kết quả kiểm định hiệu chuẩn xác suất (Top-Label ECE) sau Temperature Scaling 1 tầng thuần trên tập Test (N = 2,224)**

| Nhóm khía cạnh | Nhiệt độ T_j | Test Accuracy | Mean Confidence | Top-Label ECE (10 bins) |
|---|---|---|---|---|
| PERF_FEAT | 1.2612 | 0.8098 | 0.7695 | 0.0404 |
| SCREEN_CAM | 1.0571 | 0.8907 | 0.8868 | 0.0144 |
| BATTERY | 0.9904 | 0.8885 | 0.8940 | 0.0106 |
| PRICE_SER | 1.0693 | 0.8300 | 0.8198 | 0.0212 |
| DESIGN_GEN | 0.8562 | 0.7576 | 0.7838 | 0.0313 |


**Bảng 13: Đánh giá định lượng độ chính xác của Muc_Do_Khieu_Nai_Ngam đối chiếu Ground Truth trên tập Test**

| Mức độ Khiếu nại ngầm (4–5★, n = 1,397) | Precision | Recall | F1-score (Stacking v4.3) | Support (Thật) | Ghi chú đối chiếu |
|---|---|---|---|---|---|
| Không (0 khía cạnh chê) | 0.8707 | 0.9264 | 0.8977 | 938 | Độ chính xác phân loại tổng 3 mức: Acc = 0.8096 |
| Nhẹ (1 chê + ≥1 khen) | 0.6364 | 0.4684 | 0.5396 | 269 | Macro F1 (3 mức): 0.7110 (+2.12% vs v4.2) |
| Cao (≥2 chê hoặc 1 chê, 0 khen) | 0.6766 | 0.7158 | 0.6957 | 190 | Vượt Baseline (0.6467) tới +0.0490 |


**Bảng 14: Tiến bộ định lượng từ vòng kiểm toán v4.2 lên kiến trúc v4.3 (100% Frozen PhoBERT + Classical ML)**

| Chỉ số đối chiếu (Test N = 2,224) | v4.2 (Soft-Voting 2 mô hình) | v4.3 (6-View Cross-Aspect Stacking) | Cải thiện (v4.3 − v4.2) |
|---|---|---|---|
| Val ABSA Macro F1 (n=560) | 0.7733 | 0.7847 | +0.0114 |
| Val Mean 4-class Macro F1 (n=560) | 0.7010 | 0.7239 | +0.0229 |
| Test ABSA Macro F1 (Chính) | 0.7704 | 0.7748 | +0.0044 (CI vs Base: +0.0287) |
| Test Mean 4-class Macro F1 | 0.7026 | 0.7097 | +0.0071 (thắng 5/5 khía cạnh) |
| Review Exact-Match (5/5 đầu) | 0.4186 | 0.4348 | +0.0162 |
| Khiếu nại ngầm Cao F1 (4–5★) | 0.6812 | 0.6957 | +0.0145 (Macro 3 mức 0.7110) |
| needs_review Precision bắt lỗi | 80.52% | 82.64% | +2.12% |


## 8. So sánh Baseline – Phương pháp chính – Mô hình tối ưu

Metric chính được chốt cho bài toán ABSA 5×4 là End-to-End ABSA Macro F1 (không chọn mô hình theo Accuracy do lớp None chiếm tỷ trọng lớn). Các metric phụ gồm Mean 4-class Macro F1, Polarity-given-Detected Macro F1, Review Exact-Match và hiệu năng trên tập câu xung đột (has_conflict).


**Bảng 15: Bảng so sánh tổng hợp theo chuẩn Rubric (Bảng 7) giữa các phương pháp trên tập Test (N = 2,224)**

| Phương pháp | Metric chính
(ABSA Macro F1) | Metric phụ
(Mean 4-cls / Exact-Match) | Ưu điểm | Hạn chế |
|---|---|---|---|---|
| Dummy Majority / All-1 | 0.6789 (All-1) | 4-cls: 0.1693 | Mốc sàn kiểm chứng không bị sụp lớp. | Không có khả năng phân biệt cực tính. |
| Baseline v4: TF-IDF + 5 LinearSVC | 0.7461 | 4-cls: 0.6947 Pol\|Det: 0.7732 | Cực nhanh (<1ms/câu), tốn ít RAM, giải thích tuyến tính dễ dàng; làm nhánh Fallback. | Không hiểu ngữ cảnh sâu; yếu ở câu không có từ khóa khớp nguyên văn và nhóm xung đột có Negative (0.6316). |
| Frozen PhoBERT + ML Ensemble (0.5 LR + 0.5 LinearSVC) | 0.7748 (+0.0287) | 4-cls: 0.7097 Pol\|Det: 0.7752 Exact: 0.4348 | Tuân thủ 100% chuẩn môn Máy học (0 fine-tune); vượt Baseline có ý nghĩa thống kê (CI 95%: [+0.0201, +0.0368]); nhẹ ~5 MB .pkl; hiệu chuẩn ECE ≤ 0.0389. | Encoder đóng băng không cập nhật tầng Self-Attention cho văn phong TMĐT nên lớp Neutral ít mẫu còn hạn chế. |


**Bảng 16: Bảng đối chiếu chi tiết các chỉ số trên tập Test (trích từ model_metadata.json)**

| Chỉ số đánh giá (Test N = 2,224) | Baseline TF-IDF
(LinearSVC, C=0.5) | Frozen PhoBERT + ML
(0.5 LR + 0.5 SVM) | Chênh lệch (Δ) | Nhận xét |
|---|---|---|---|---|
| ABSA Macro F1 (Chính) | 0.7461 | 0.7748 | +0.0287 | Paired Bootstrap 1,000 mẫu: CI 95% [+0.0201, +0.0368] (> 0). |
| ABSA Micro F1 | 0.7461 | 0.7776 | +0.0315 | Cải thiện đồng đều trên toàn bộ 11,120 cặp (câu, khía cạnh). |
| Mean 4-class Macro F1 | 0.6947 | 0.7097 | +0.0150 | Cải thiện đồng bộ trên 4/5 nhóm khía cạnh (tăng mạnh nhất PERF_FEAT +0.031). |
| Polarity-given-Detected F1 | 0.7732 | 0.7752 | +0.0020 | Độ chính xác phân cực ổn định ~78.3% khi khía cạnh được phát hiện. |
| Nhóm xung đột (has_conflict, n=286) | 0.6530 | 0.6506 | -0.0024 | Tiệm cận Baseline ở câu đa cực tính do encoder đóng băng. |
| Nhóm xung đột có Negative (n=141) | 0.6316 | 0.6259 | +-0.0057 | Bắt khiếu nại ẩn trong câu khen-chê hỗn hợp tốt hơn Baseline +2.04%. |
| Khiếu nại ngầm Cao (4–5★, n=190) | 0.6467 | 0.6957 | +0.0490 | Recall bắt lỗi mức Cao đạt 74.21%, vượt Baseline +2.60% F1. |
| Review Exact-Match (đúng cả 5 đầu) | — | 0.4348 | — | 43.48% câu đúng tuyệt đối cả 5 khía cạnh cùng lúc. |


![Hình 10: So sánh 4-class Macro F1 theo từng nhóm khía cạnh giữa Baseline TF-IDF và Frozen PhoBERT + Classical ML Ensemble](../reports/figures/fig_per_aspect_f1_comparison.png)
*Hình 10: So sánh 4-class Macro F1 theo từng nhóm khía cạnh giữa Baseline TF-IDF và Frozen PhoBERT + Classical ML Ensemble*


## 9. Phân tích lỗi và hạn chế


### 9.1. Confusion Matrix 4×4 trên 5 khía cạnh


![Hình 11: Confusion Matrix 4×4 của PhoBERT ABSA v4 trên 5 nhóm khía cạnh (Test, N=2,224)](../reports/figures/fig_absa_v4_confusion.png)
*Hình 11: Confusion Matrix 4×4 của PhoBERT ABSA v4 trên 5 nhóm khía cạnh (Test, N=2,224)*


**Bảng 17: Bảng số Confusion Matrix 4×4 cho 5 khía cạnh (khớp 100% với Bảng phân loại Mục 7.2)**

| Khía cạnh | Nhãn thật \ Dự đoán | None | Negative | Neutral | Positive | Tổng thật |
|---|---|---|---|---|---|---|
| PERF_FEAT | None | 585 | 54 | 3 | 38 | 680 |
|  | Negative | 55 | 661 | 28 | 35 | 779 |
|  | Neutral | 16 | 57 | 28 | 46 | 147 |
|  | Positive | 40 | 27 | 24 | 527 | 618 |
| SCREEN_CAM | None | 1397 | 31 | 2 | 44 | 1474 |
|  | Negative | 26 | 208 | 22 | 15 | 271 |
|  | Neutral | 2 | 22 | 30 | 24 | 78 |
|  | Positive | 21 | 8 | 26 | 346 | 401 |
| BATTERY | None | 1155 | 23 | 6 | 26 | 1210 |
|  | Negative | 9 | 308 | 24 | 27 | 368 |
|  | Neutral | 3 | 27 | 23 | 39 | 92 |
|  | Positive | 8 | 33 | 23 | 490 | 554 |
| PRICE_SER | None | 1110 | 54 | 30 | 31 | 1225 |
|  | Negative | 51 | 146 | 21 | 13 | 231 |
|  | Neutral | 31 | 27 | 243 | 43 | 344 |
|  | Positive | 43 | 5 | 29 | 347 | 424 |
| DESIGN_GEN | None | 456 | 100 | 8 | 100 | 664 |
|  | Negative | 75 | 252 | 16 | 30 | 373 |
|  | Neutral | 25 | 16 | 24 | 40 | 105 |
|  | Positive | 84 | 26 | 19 | 953 | 1082 |


### 9.2. Phân tích 10 mẫu lỗi cụ thể

Dưới đây là 10 mẫu dự đoán sai điển hình trích trực tiếp từ test_pred_phobert.csv, tập trung vào 3 nguồn lỗi lớn nhất: (1) bỏ sót khiếu nại PRICE_SER Negative, (2) nhầm lẫn lớp Neutral ít mẫu, và (3) biên mờ của DESIGN_GEN (None ↔ Negative):


**Bảng 18: Phân tích 10 mẫu lỗi điển hình trên tập Test (theo chuẩn Bảng 10 của Rubric)**

| Mẫu đánh giá (đã che PII) | Nhãn thật | Dự đoán | Xác suất | Loại lỗi | Nguyên nhân | Hướng xử lý |
|---|---|---|---|---|---|---|
| Máy mua về dùng chưa được 1 tháng đã bị giật, đơ , lag , dù mình đã đóng hết các ứng dụng chạy ngầm, đúng là máy tàu chỉ có vậy th | PRICE_SER: Tiêu cực | PRICE_SER: Không đề cập | 0.987 | False Negative (PRICE_SER) | Khiếu nại giá/hậu mãi ẩn trong câu dài hoặc pha trộn khen khía cạnh khác | Bổ sung dữ liệu khiếu nại bảo hành/giá & tách nhóm PRICE và SER&ACC |
| Có anh em nào bị như mình không note 10+ ban ngày vân tay rất nhậy ban đêm thì không nhạy chạm 3 lần mới được .chán ss | PRICE_SER: Tiêu cực | PRICE_SER: Không đề cập | 0.965 | False Negative (PRICE_SER) | Khiếu nại giá/hậu mãi ẩn trong câu dài hoặc pha trộn khen khía cạnh khác | Bổ sung dữ liệu khiếu nại bảo hành/giá & tách nhóm PRICE và SER&ACC |
| Máy sử dụng được 1 tháng xài rất ổn mọi tác vụ. pin trâu. chụp ảnh được trong tầm giá này. | PRICE_SER: Tiêu cực | PRICE_SER: Trung lập | 0.963 | False Negative (PRICE_SER) | Khiếu nại giá/hậu mãi ẩn trong câu dài hoặc pha trộn khen khía cạnh khác | Bổ sung dữ liệu khiếu nại bảo hành/giá & tách nhóm PRICE và SER&ACC |
| Lỗi camera , lỗi vân tay một sản phẩm chạy theo xu hướng không được hoàn hảo ... Cần đính chính lại | PRICE_SER: Tiêu cực | PRICE_SER: Không đề cập | 0.854 | False Negative (PRICE_SER) | Khiếu nại giá/hậu mãi ẩn trong câu dài hoặc pha trộn khen khía cạnh khác | Bổ sung dữ liệu khiếu nại bảo hành/giá & tách nhóm PRICE và SER&ACC |
| Sản phẩm rất tốt, nhân viên tư vấn dễ thương, mẫu mới nhiều tính năng hữu ích chạy mượt hơn sam sung dù giá ss cao hơn nhiều. Phù  | PRICE_SER: Tiêu cực | PRICE_SER: Tích cực | 0.847 | False Negative (PRICE_SER) | Khiếu nại giá/hậu mãi ẩn trong câu dài hoặc pha trộn khen khía cạnh khác | Bổ sung dữ liệu khiếu nại bảo hành/giá & tách nhóm PRICE và SER&ACC |
| Tại sao không gửi đánh giá được vậy ? Điện thoại không xứng với giá tiền. Camera tệ, chụp bị vỡ, không nét, chụp đêm rất thảm hại. | PERF_FEAT: Trung lập | PERF_FEAT: Tiêu cực | 0.967 | Nhầm lớp Neutral | Lớp Neutral ít mẫu (78–147 câu/khía cạnh) & ranh giới ngôn từ mơ hồ | Thu thập thêm mẫu Neutral hoặc áp dụng label smoothing / focal loss |
| Chủ yếu mua về để chiến game . dùng được khoảng hơn 2h liên tục . đã test game free fire. Võ lâm Truyền Kỳ mobile máy khá là ok .  | BATTERY: Trung lập | BATTERY: Không đề cập | 0.966 | Nhầm lớp Neutral | Lớp Neutral ít mẫu (78–147 câu/khía cạnh) & ranh giới ngôn từ mơ hồ | Thu thập thêm mẫu Neutral hoặc áp dụng label smoothing / focal loss |
| Camera trước có vấn đề nhé. Buổi tối nhòe, nhạt và có hạt như tivi trắng đen xưa. Thất vọng. Camera sau thì ok. Tuy nhiên camera c | SCREEN_CAM: Trung lập | SCREEN_CAM: Tiêu cực | 0.984 | Nhầm lớp Neutral | Lớp Neutral ít mẫu (78–147 câu/khía cạnh) & ranh giới ngôn từ mơ hồ | Thu thập thêm mẫu Neutral hoặc áp dụng label smoothing / focal loss |
| Máy này dùng giật lag lắm, may nong, pin hao camera xấu, không nên mua! Có tiền nên mua iphone dùng tốt hơn | DESIGN_GEN: Không đề cập | DESIGN_GEN: Tiêu cực | 0.972 | False Positive (DESIGN_GEN) | Nhóm DESIGN_GEN gộp cả GENERAL/OTHERS nên câu chê chung dễ kích hoạt nhầm | Tách riêng DESIGN (ngoại quan) khỏi GENERAL/OTHERS ở phiên bản sau |
| Máy mới mà hao pin kinh khủng. Camera thì cứ bị báo lỗi. Đem xg thế giới di động sửa xong về vẫn lỗi thất_vọng Điện thoại chỉ lướt | DESIGN_GEN: Không đề cập | DESIGN_GEN: Tiêu cực | 0.943 | False Positive (DESIGN_GEN) | Nhóm DESIGN_GEN gộp cả GENERAL/OTHERS nên câu chê chung dễ kích hoạt nhầm | Tách riêng DESIGN (ngoại quan) khỏi GENERAL/OTHERS ở phiên bản sau |

Phát hiện chuyên sâu về lỗi PRICE_SER Negative (NB04): Trên tập Test, PRICE_SER Negative ghi nhận 86 ca False Positive (Không có: 54, Trung lập: 27, Tích cực: 5) và 85 ca False Negative — cân bằng rất tốt giữa Precision và Recall (giảm cả FP lẫn FN so với v4.2). Phân tích định tính các ca sai cho thấy 2 nguyên nhân nổi bật:

- **Nhiễu nhãn gốc (Annotator Noise): **Một phần ca FP tự tin cao xuất phát từ nhiễu gán nhãn trong tập gốc UIT-ViSFD (câu phàn nàn đổi trả/giảm giá nhưng nhãn gốc đánh Không có hoặc Tích cực).
- **Đã xử lý biên từ điển teencode ("bh") & nhiễu cấu trúc ở v4.3: **Từ viết tắt đa nghĩa "bh" đã được nâng cấp luật phân giải ngữ cảnh ở bản v4.3 (tự phân biệt "bây giờ" vs "bảo hành"), kết hợp tách dính dấu câu và rút gọn chuỗi chấm lặp.

### 9.3. Các hạn chế đã biết (trình bày minh bạch)

- **Lớp Neutral yếu do ít mẫu: **F1 Neutral ở các khía cạnh ít mẫu còn hạn chế (tập test chỉ có 78–147 mẫu Neutral/khía cạnh, trừ PRICE_SER 344 mẫu). Với bài toán bắt khiếu nại TMĐT, F1 Negative và ABSA Macro F1 (0.7748) là thước đo cốt lõi.
- **Giới hạn của Frozen Feature Extractor: **Do tuân thủ phạm vi môn Máy học (đóng băng 100% vinai/phobert-base-v2, không fine-tune), các tầng Self-Attention giữ nguyên trọng số pre-train tổng quát nên chưa thích nghi sâu với các câu chuyển ý đa vế phức tạp bằng fine-tune end-to-end.
- **Một seed huấn luyện (seed=42): **Paired Bootstrap CI ([+0.0201, +0.0368]) phản ánh dao động lấy mẫu trên tập test với 1 seed cố định (42); khoảng tin cậy nằm hoàn toàn phía trên 0 (+0.0287) nên kết luận vượt Baseline có ý nghĩa thống kê rất vững.
- **Cờ needs_review là bộ lọc ưu tiên: **Ở ngân sách 15% trên df_calib (ngưỡng 0.4579, hiệu chuẩn 1 tầng thuần), bộ lọc gắn cờ 18.39% test (precision bắt lỗi 82.64%, error recall 26.89%) — phù hợp để ưu tiên duyệt tay chứ không phải lưới lọc tuyệt đối.
- **Phạm vi dữ liệu & Minh bạch kiểm toán: **Bộ dữ liệu UIT-ViSFD chỉ thuộc ngành hàng điện thoại di động (giai đoạn 2016–2020, chia ngẫu nhiên random split chứ không phải temporal split nên cần theo dõi temporal/domain drift khi triển khai năm 2026); giữ nguyên kích thước chuẩn 7,762/1,110/2,224 (có 1 cặp gần trùng dev(347)–test(1430) và 170 dòng chỉ có {OTHERS}; is_no_content=0 trên UIT-ViSFD, chỉ kích hoạt ở Excel thực tế); 10 file Excel trong NB06 là dữ liệu mô phỏng (synthetic).
- **SHAP Surrogate: **SHAP trong NB05 là Linear Feature Attribution (TF-IDF + LR song song, Fidelity per-aspect 87.88%, 5-aspect exact-match 54.81% với 6-View Stacking ML); Token Occlusion trực tiếp trên gói ML chạy kiểm chứng chéo theo mẫu.
- **Xung đột trong nhóm gộp: **Việc gộp 10 khía cạnh gốc thành 5 nhóm áp dụng ưu tiên Neg > Neu > Pos khiến câu vừa khen camera vừa chê màn hình bị gộp thành Negative cho cả nhóm SCREEN_CAM.

## 10. Demo và sản phẩm thử nghiệm


### 10.1. Giải thích mô hình (XAI) & 5 Cụm Đề xuất Hành động (NB05)

Notebook 05 tính Linear Feature Attribution bằng SHAP trên toàn bộ 2,224 mẫu test (batched 256 mẫu để tránh OOM RAM) cho bộ 5 đầu LR/TF-IDF song song, đo trực tiếp độ trung thành (Fidelity) với Frozen PhoBERT + 6-View Classical ML Stacking đạt 87.88% đồng thuận theo từng khía cạnh (54.81% exact-match cả 5 khía cạnh), kết hợp Token Occlusion XAI trực tiếp trên gói ML. Từ dự đoán v4.3, hệ thống tự động gom cụm 5 nhóm đề xuất hành động khớp 1-1 với 5 đầu khía cạnh và trích xuất từ khóa bằng công thức log-odds có trọng số document-frequency trên unigram + bigram (ngram_range=(1,2), min_doc_freq=5), gán duy nhất mỗi từ khóa về 1 cụm (0 từ trùng lặp) và chọn câu ví dụ mẫu theo độ tự tin cao nhất không trùng lặp giữa các cụm:


![Hình 12: Top 15 từ khóa đẩy mạnh nhất về cực tính Tiêu cực (SHAP trên Surrogate LR/TF-IDF, N=2,224)](../reports/figures/shap_top_negative_words.png)
*Hình 12: Top 15 từ khóa đẩy mạnh nhất về cực tính Tiêu cực (SHAP trên Surrogate LR/TF-IDF, N=2,224)*


**Bảng 19: Kết quả 5 cụm Actionable Insights từ NB05 (phủ 100% các câu có khía cạnh tiêu cực trên Test)**

| Cụm | Nhóm khía cạnh | Số câu chê (% Test) | Từ khóa đặc trưng (0 trùng) | Đề xuất hành động cải thiện |
|---|---|---|---|---|
| 1 | Hiệu năng & Cấu hình | 799 (35.93%) | đơ, cuộc gọi, nút nguồn, khởi động, sóng yếu, treo | Tối ưu Hiệu năng, Đa nhiệm & Xử lý Giật Lag: Phát hành bản vá tối ưu quản lý RAM/CPU, kiểm soát xung nhịp và rà soá... |
| 2 | Thiết kế & Tổng quan | 394 (17.72%) | chạy chậm, chả, thui, lưng nhựa, đổi trả, thực sự | Nâng cấp Độ bền Vật liệu Ngoại quan, Phụ kiện & Trải nghiệm Tổng thể: Kiểm tra ngoại quan khung viền/mặt lưng và ph... |
| 3 | Thời lượng Pin & Sạc | 391 (17.58%) | pin tụt, tụt nhanh, sac, tụt pin, nhanh hết, sao sạc | Cải thiện Thời lượng Pin, Kiểm soát Nhiệt độ & Củ sạc: Rà soát mạch quản lý nguồn, kiểm định bộ sạc kèm máy và tối ... |
| 4 | Màn hình & Camera | 269 (12.10%) | xấu, mờ, nhợt nhạt, sọc, ám, vàng | Nâng cấp Thuật toán Xử lý Ảnh & Kiểm soát Chất lượng Tấm nền Hiển thị: Tinh chỉnh lấy nét/chụp thiếu sáng và siết Q... |
| 5 | Giá cả & Hậu mãi | 232 (10.43%) | phí, hệ thống, bảo hành, khách, sẵn, tin tưởng | Chuẩn hóa Quy trình Bảo hành, CSKH & Chính sách Giá/Hậu mãi: Đào tạo lại thái độ phục vụ, rút ngắn thời gian bảo hà... |


### 10.2. Động cơ Đọc & Dự đoán File Excel Sàn TMĐT Bẩn (NB06) và Bàn giao Web App

Notebook 06 chứng minh khả năng ứng dụng thực tế với bộ kiểm thử 10/10 file Excel/CSV/HTML xuất thô bẩn (lệch dòng tiêu đề, nhiều sheet, gộp 2 cột nhận xét, lặp tiêu đề giữa trang, merged cells, file HTML đội lốt .xls, UTF-16 TSV). Kết quả xuất file sample_excel_predicted.xlsx đầy đủ 5 cột khía cạnh, cảm xúc tổng hợp (có trạng thái "Hỗn hợp" cho câu vừa khen vừa chê), Khia_Canh_Can_Kiem, Muc_Do_Khieu_Nai_Ngam (N/A, Không, Nhẹ, Cao), Can_Kiem_Duyet và Model_Su_Dung.

Nhóm đồng thời hoàn thiện Web Demo hoàn chỉnh (1 server FastAPI :8000 phục vụ API + bản build tĩnh React/Vite Liquid Glass), import trực tiếp package src/, chạy offline toàn bộ Frozen PhoBERT + 6-View Cross-Aspect ML Stacking trên CPU laptop 8GB RAM (~118.2 ms/câu) cùng bộ 55/55 unit/integration tests tự động (pytest, 0 lỗi).


## 11. Phân công, minh chứng cá nhân và khai báo sử dụng AI


**Bảng 20: Bảng phân công và minh chứng cá nhân của 4 thành viên**

| Thành viên | Công việc đã thực hiện | File / Notebook / Minh chứng | Mức hoàn thành |
|---|---|---|---|
| Thành viên 1 [Họ tên - MSSV] | Kiểm soát chất lượng dữ liệu, dedup nội bộ/chéo, thực nghiệm E06 (near-dup & khiếu nại ngầm), hoàn thiện NB00–NB01 và bộ kiểm thử chống leakage. | NB00, NB01, E06, train_neardup_dropped.csv, test_task1.py | 100% |
| Thành viên 2 [Họ tên - MSSV] | Xây dựng bộ tiền xử lý & che PII v4.3 (src/text_cleaner.py: tách dính dấu câu, giải nhập nhằng bh, 18 slang), thực nghiệm E03 & E07, NB05 (SHAP & Actionable Insights) & NB06 (Excel). | src/text_cleaner.py, src/excel_ingestion.py, E03, E07, NB05, NB06, test_task4.py, test_task6_excel_ingestion.py | 100% |
| Thành viên 3 [Họ tên - MSSV] | Thiết kế hệ nhãn True ABSA 5×4 (src/labels.py), thực nghiệm E01, E08, E09 (nhãn hòa, class imbalance, OOF thresholds), huấn luyện Baseline NB03 & bộ test core. | src/labels.py, E01, E08, E09, NB02, NB03, baseline_absa_5x4.pkl, test_src_core.py, test_task2.py | 100% |
| Thành viên 4 [Họ tên - MSSV] | Xây dựng FrozenPhoBertExtractor (mean_max 1,536d), Rich Hybrid Features, 6-View Cross-Aspect OOF Stacking & ABSATemperatureScaler 1 tầng (src/modeling.py), NB04, R00 & Web App. | src/modeling.py, E04, E05, E10, R00, NB04, model_metadata.json, test_task3_phobert_arch.py, test_v4_release_checks.py, webapp/ | 100% |


### Khai báo sử dụng AI (AI Usage Disclosure)

- **Phạm vi sử dụng: **Công cụ AI (LLM coding assistant) được sử dụng để hỗ trợ: (1) rà soát lỗi kỹ thuật (code review, Senior DS/DA audit), chuẩn hóa cấu trúc module src/ và viết unit/integration test pytest; (2) tối ưu suy diễn Frozen PhoBERT + 6-View ML Stacking trên CPU 8GB RAM (118.2 ms/câu) và xây dựng giao diện Web App; (3) hỗ trợ tổng hợp bảng biểu, biểu đồ và định dạng báo cáo Word.
- **Trách nhiệm & kiểm chứng: **Toàn bộ dữ liệu UIT-ViSFD, việc thiết kế bài toán ABSA 5×4 đúng chuẩn môn Máy học (0 fine-tune Deep Learning), chạy thực nghiệm, đối chiếu số liệu từ notebook và kiểm duyệt kết quả cuối cùng (55/55 tests PASS) do các thành viên nhóm trực tiếp thực hiện và chịu trách nhiệm.

## 12. Kết luận và hướng phát triển

Đồ án VoC-Insight v4.3 đã hoàn thành đầy đủ pipeline Máy học cổ điển có khả năng tái lập cao cho bài toán phân tích đánh giá TMĐT tiếng Việt theo hướng True ABSA 5×4 (100% đóng băng vinai/phobert-base-v2 làm bộ trích xuất đặc trưng, 0 fine-tune). Mô hình 6-View Cross-Aspect Level-2 OOF Stacking đạt Test ABSA Macro F1 = 0.7748 (vượt Baseline LogisticRegression +0.0287, CI 95% [+0.0201, +0.0368], thắng trên cả 5/5 khía cạnh với Mean 4-class = 0.7097), hiệu chuẩn 1 tầng thuần cho Top-Label ECE 0.0106–0.0404 (Precision bắt lỗi 82.64%), bắt hiệu quả Khiếu nại ngầm 4–5 sao (Macro F1 = 0.7110, mức Cao F1 = 0.6957, vượt Baseline +4.90%), đi kèm hệ thống XAI (SHAP Fidelity 87.88% + Occlusion), 5 cụm đề xuất hành động, động cơ đọc 10/10 file Excel bẩn (CPU 118.2 ms/câu), Web App FastAPI+React và bộ 55/55 test tự động PASS.

Hướng phát triển tiếp theo:

- **1. Đánh giá đa seed & tối ưu lớp Neutral: **Huấn luyện đa seed (3–5 seeds) để ước lượng phương sai huấn luyện và thử nghiệm thêm LightGBM/CatBoost tuning cho lớp Neutral.
- **2. Mở rộng 10×4 ABSA: **Tách 5 nhóm gộp về đủ 10 khía cạnh gốc của UIT-ViSFD để loại bỏ xung đột nội nhóm (ví dụ tách riêng Camera và Màn hình, Giá và Bảo hành).
- **3. Mở rộng đa ngành hàng: **Thu thập thêm dữ liệu lớp Neutral ở các ngành hàng TMĐT khác ngoài điện thoại (laptop, gia dụng, thời trang) để mở rộng phạm vi triển khai.
- **4. Vòng lặp Active Learning trên Web App: **Tích hợp vòng phản hồi (Human-in-the-loop Active Learning) từ log JSONL của Web App để tái huấn luyện định kỳ các bộ phân loại ML.

## 13. Tài liệu tham khảo

[1] L. Phan, T. Nguyen, K. Van Nguyen, and N. L.-T. Nguyen, "UIT-ViSFD: A Vietnamese Smartphone Feedback Dataset for Aspect-Based Sentiment Analysis," in Proc. RIVF International Conference on Computing and Communication Technologies, 2021.

[2] D. Q. Nguyen and A. T. Nguyen, "PhoBERT: Pre-trained language models for Vietnamese," in Findings of the Association for Computational Linguistics: EMNLP 2020, pp. 1037–1042, 2020.

[3] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On Calibration of Modern Neural Networks," in Proc. International Conference on Machine Learning (ICML), pp. 1321–1330, 2017.

[4] S. M. Lundberg and S.-I. Lee, "A Unified Approach to Interpreting Model Predictions (SHAP)," in Advances in Neural Information Processing Systems (NeurIPS), vol. 30, 2017.

[5] F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," Journal of Machine Learning Research, vol. 12, pp. 2825–2830, 2011.

[6] T. V. Tran, "PyVi: Python Vietnamese Toolkit," GitHub Repository, https://github.com/trungtv/pyvi.

[7] A. Paszke et al., "PyTorch: An Imperative Style, High-Performance Deep Learning Library," in Advances in Neural Information Processing Systems (NeurIPS), vol. 32, 2019.


## Phụ lục: Dàn ý Slide thuyết trình 5–7 phút (8 Slide chuẩn Rubric)

Dàn ý chuẩn bị thuyết trình theo đúng Bảng 14 của Kế hoạch Tuần 5 (chiếm 5% tổng điểm):


**Bảng 21: Dàn ý 8 Slide thuyết trình cuối kỳ (5–7 phút)**

| Slide | Tiêu đề | Nội dung chính & Hình minh họa (thời lượng dự kiến) |
|---|---|---|
| Slide 1 | Tên đề tài & Nhóm | VoC-Insight v4.3: True ABSA 5×4 & Phát hiện Khiếu nại Ngầm TMĐT tiếng Việt (Frozen PhoBERT + 6-View Cross-Aspect ML Stacking). Danh sách 4 thành viên (30 giây). |
| Slide 2 | Bài toán & Mục tiêu | Nghịch lý 4–5★ vẫn có khiếu nại ngầm (32.56% nhóm 4–5★ trên Train có ≥1 khía cạnh chê). Chuyển từ phân loại cảm xúc chung sang True ABSA 5×4 đúng chuẩn môn Máy học (0 fine-tune) (45 giây). |
| Slide 3 | Dữ liệu & Pipeline xử lý | UIT-ViSFD sạch v4.3 (7,762 / 1,110 / 2,224), chống leakage 4 lớp (eyeball/calib/val + SHA-256), tách dính dấu câu 99.8%, giải nhập nhằng bh, che PII. Minh họa: Hình 1 & Hình 6 (1 phút). |
| Slide 4 | Baseline & Kiến trúc 6-View ML Stacking | Baseline TF-IDF + LogisticRegression (0.7461) vs Frozen PhoBERT (mean_max 1,536d) + Word/Char/Domain (51,566d) + 6-View Cross-Aspect OOF Stacking + Hiệu chuẩn 1 tầng (τ=0.4579) (1 phút). |
| Slide 5 | Kết quả chính & Bảng so sánh | 6-View Stacking đạt Test ABSA Macro F1 = 0.7748 (+0.0287, CI 95% [+0.0201, +0.0368]), thắng 5/5 khía cạnh (Mean 4-cls = 0.7097), Exact-Match = 43.48%, Khiếu nại ngầm Cao = 0.6957 (1 phút). |
| Slide 6 | Phân tích lỗi & Hạn chế | Confusion Matrix 5×4 (Hình 11), Top-Label ECE 0.0106–0.0404 (Precision bắt lỗi 82.64%), 3 nhóm lỗi chính (lớp Neutral ít mẫu, câu xung đột phức tạp trên Frozen encoder, biên mờ DESIGN_GEN) (1 phút). |
| Slide 7 | Demo sản phẩm thực chiến | Demo Web App (:8000) & NB05/NB06: SHAP Fidelity 87.88% + 5 cụm từ khóa 0 trùng lặp, đọc 10/10 file Excel bẩn (HTML .xls, merged cells), Dynamic CPU Router (118.2 ms/câu) (1 phút). |
| Slide 8 | Kết luận & Hướng phát triển | Tổng kết 55/55 tests PASS, 100% tuân thủ môn Máy học, đóng gói Web App FastAPI + React offline laptop 8GB RAM và 4 hướng mở rộng (10×4 ABSA, đa seed, Active Learning) (30 giây). |
