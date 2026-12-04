# Giải Thích Chi Tiết Tiền Xử Lý Dữ Liệu (Cho Người Mới Học ML) — VoC-Insight v4.1

---

## 1. Tiền xử lý dữ liệu nằm ở những file nào?
Toàn bộ phần tiền xử lý văn bản cho AI học nằm gọn ở **2 file chính** (cộng 2 file phụ trợ):

1. **`notebooks/01_text_cleaning_and_pii.ipynb`** *(File chạy chính — 31 cells)*: Giống như **"dây chuyền rửa rau"**, mở dữ liệu thô, chạy thử, rửa sạch cả 3 tập, lọc câu trùng/rò rỉ đề thi, kiểm tra lại rồi xuất file sạch cho bước huấn luyện AI.
2. **`src/text_cleaner.py`** *(Hộp đồ nghề — 364 dòng)*: Chứa sẵn 3 cái máy chính (`clean_text`, `segment_words`, `check_no_content`). `NB01` chỉ việc gọi ra xài. **Tại sao tách riêng ra `src/`?** Để lúc **dạy AI (train)** và lúc **chạy Web App thật** dùng chung đúng 1 bộ luật — không bị cảnh lúc học một kiểu, lúc đi thi một kiểu!
3. *(File phụ trước đó)* **`notebooks/00_load_and_merge_raw.ipynb`**: Chỉ đổi nhãn gốc thành bảng `5×4` rồi xuất ra `train_raw.csv`, `dev_raw.csv`, `test_raw.csv` làm đầu vào cho `NB01`.
4. *(File phụ hỗ trợ)* **`src/labels.py`** (dòng 261–325): Chứa hàm `dedup_remove_train_neardup` giúp `NB01` tìm các câu "gần giống nhau". *(Còn xử lý file Excel bẩn ngoài đời nằm riêng ở `src/excel_ingestion.py` và `notebooks/06_excel_auto_detector.ipynb`).*

> **Tại sao học Machine Learning phải tiền xử lý?**
> Máy tính không hiểu tiếng Việt như con người, nó chỉ nhìn các ký tự. Nếu khách gõ `"TGDĐ đt đẹppp quáaaa ❤️"`, máy chưa xử lý sẽ tưởng `"đẹppp"` và `"đẹp"` là **2 từ khác nhau hoàn toàn**, không hiểu `"TGDĐ"`, và nếu để nguyên SĐT `0901234567` thì sẽ làm **lộ thông tin cá nhân khách hàng (PII)**. Ngoài ra nếu một câu vừa nằm trong **Tập ôn bài (`Train`)** vừa nằm trong **Đề thi (`Test`)**, AI chỉ học vẹt đáp án chứ không thông minh thật — dân ML gọi lỗi đó là **Data Leakage (lộ đề)**.

---

## 2. Giải thích chi tiết TỪNG CELL của `notebooks/01_text_cleaning_and_pii.ipynb`

*(Ghi rõ cả **Cell 0..30** theo chỉ số JSON và **#1..#31** theo thứ tự ô hiển thị trên màn hình Jupyter để mở lên đối chiếu không bị lệch!)*

### Chặng 1 — Nạp dữ liệu thô (`Cell 0–6` / Jupyter `#1–#7`)
- **Cell 1–2 (`#2–#3`):** Nhập thư viện (`pandas` để đọc bảng, `numpy` để tính toán) và thêm thư mục gốc `d:\E-commerce` vào `sys.path` để Python tìm được thư mục `src/`.
- **Cell 3–6 (`#4–#7`):** Đọc 3 bảng thô từ `NB00`:
  - `df_train`: **7,786 dòng** (tập để AI học/ôn bài).
  - `df_dev`: **1,112 dòng** (tập thi thử để chỉnh mô hình).
  - `df_test`: **2,224 dòng** (đề thi thật — niêm phong để cuối cùng mới chấm).
  - `df_train.info()` & `df_train.head()` chỉ để ngó xem bảng có bị lỗi cột hay thiếu dữ liệu không.

### Chặng 2 — Nhập đồ nghề & Test thử trên 1 câu "ác mộng" (`Cell 7–12` / Jupyter `#8–#13`)
- **Cell 8 (`#9`):** Lôi 3 hàm từ `src/text_cleaner.py` (`clean_text`, `check_no_content`, `segment_words`) và hàm lọc câu gần trùng từ `src/labels.py`.
- **Cell 9 (`#10`):** Tự bịa ra **1 câu thử nghiệm gom đủ mọi loại bẫy** mà khách TMĐT hay gõ:
  `'TGDĐ đt đẹppp quáaaa, lưu ý freee full app call kkk màu cam affordable ORD-2024-001 sđt 090.123.4567 tại thegioididong.com ❤️'`
- **Cell 10 (`#11`):** Chạy `clean_text(tempt, lowercase=False)` → kết quả sạch bong:
  `'Thế Giới Di Động điện thoại đẹp quá, lưu ý free full app call cười màu cam affordable [ORDER_ID] sđt [PHONE] tại [URL] yêu_thích'`
  *Xem nó làm giỏi cỡ nào:* `TGDĐ`→`Thế Giới Di Động`, `đẹppp`→`đẹp`, nhưng **`lưu ý`** không bị mất chữ `u`, **`freee/full/app/call`** giữ đúng 2 chữ cái, **`màu cam`** không bị đổi nhầm thành `màu camera`, **`affordable`** không bị bắt nhầm cụm `ord` thành `[ORDER_ID]`, còn SĐT/mã đơn/web bị ẩn thành `[PHONE]`, `[ORDER_ID]`, `[URL]`, và `❤️` biến thành chữ `yêu_thích`!
- **Cell 11 (`#12`):** Chạy `segment_words(tempt_clean)` → dùng `pyvi` nối các **từ ghép tiếng Việt** bằng dấu gạch dưới:
  `'Thế_Giới_Di_Động điện_thoại đẹp quá , lưu_ý ... [ORDER_ID] sđt [PHONE] tại [URL] yêu_thích'`
  *(Tại sao phải nối gạch dưới? Xem giải thích ở Mục 3 bên dưới!)*
- **Cell 12 (`#13`):** Chạy thử `check_no_content()` → câu `'cho 5 sao nhận xu'` trả `True` (câu rác săn xu, không có thông tin đánh giá), câu `'Máy dùng tốt'` trả `False` (câu có nội dung thật).

### Chặng 3 — Áp dụng hàng loạt cho toàn bộ 11,122 câu (`Cell 13–17` / Jupyter `#14–#18`)
- **Cell 14 (`#15`) — CELL CỐT LÕI NHẤT:**
  ```python
  for df in [df_train, df_dev, df_test]:
      df['sentence_clean'] = df['sentence'].apply(lambda x: clean_text(x, lowercase=False))
      df['is_no_content']  = df['sentence_clean'].apply(check_no_content)
      df['sentence_seg']   = df['sentence_clean'].apply(segment_words)
  ```
  - **Dòng 1:** Lặp qua cả 3 bảng `Train`, `Dev`, `Test` để áp đúng 1 bộ luật y hệt nhau.
  - **Dòng 2:** Tạo cột `sentence_clean` (văn bản đã làm sạch, vẫn giữ chữ Hoa/Thường vì PhoBERT là mô hình phân biệt hoa/thường).
  - **Dòng 3:** Tạo cột `is_no_content` (gắn cờ `True/False` nếu gặp câu rỗng hoặc săn xu).
  - **Dòng 4:** Tạo cột `sentence_seg` (tách từ tiếng Việt nối `_` chuẩn đầu vào cho cả PhoBERT và TF-IDF).
- **Cell 15–17 (`#16–#18`):** In thống kê kiểm tra (trên tập UIT-ViSFD sạch sẵn có `0` câu rỗng) và xem trước 5 dòng đầu so sánh trước/sau.

### Chặng 4 — Chống trùng lặp & Chống lộ đề thi Data Leakage (`Cell 18–24` / Jupyter `#19–#25`)
Đây là phần ăn điểm cực lớn trước giảng viên — đọc kỹ 4 cell này:

- **Cell 19 (`#20`) — Dọn câu trùng & câu "tự mâu thuẫn" bên trong `Train`:**
  ```python
  df_train['_norm_key'] = df_train['sentence_clean'].apply(lambda s: ' '.join(_strip_punct_words(s)))
  grp_tr = df_train.groupby('_norm_key')[lbl_cols].transform('nunique').max(axis=1)
  df_train = df_train[grp_tr == 1].drop_duplicates(subset=['_norm_key'], keep='first').drop(columns=['_norm_key'])
  df_train = df_train[~df_train['index'].isin({5537})].reset_index(drop=True)
  ```
  - **Dòng 1:** Tạo chìa khóa so sánh `_norm_key` bằng cách đưa về chữ thường và vứt sạch dấu câu (`"Pin tốt."` và `"pin tốt!!!"` sẽ ra cùng 1 khóa `"pin tốt"`).
  - **Dòng 2:** Gom các dòng có cùng `_norm_key` lại, đếm xem trong nhóm đó có bao nhiêu kiểu nhãn khác nhau (`nunique`).
    - Nếu `grp_tr == 1`: cả nhóm cùng 1 nhãn → câu bị lặp bình thường → giữ 1 bản (`drop_duplicates(..., keep='first')`).
    - Nếu `grp_tr > 1`: **cùng 1 câu nhưng người gán nhãn lúc ghi Tích cực, lúc ghi Tiêu cực!** → giữ dòng nào cũng dạy sai AI → **xóa sạch cả nhóm (`df_train[grp_tr == 1]`)**!
  - **Dòng 4:** Xóa thêm 1 dòng typo trùng đã soi bằng tay (`index == 5537`). Tổng cộng bước này lọc **`11` dòng** (`7,786 → 7,775`).

- **Cell 20 (`#21`):** Làm y hệt Cell 19 cho `df_dev` → lọc **`2` dòng** (`1,112 → 1,110`). *(Tuyệt đối không đụng vào `df_test` để giữ nguyên đề thi chuẩn `2,224` câu!)*

- **Cell 21–22 (`#22–#23`) — Chặn lộ đề tuyệt đối (`Train` vs `Dev`/`Test`):**
  ```python
  s_dev = set(df_dev['sentence_clean'].fillna(''))
  s_test = set(df_test['sentence_clean'].fillna(''))
  df_train = df_train[~df_train['sentence_clean'].isin(s_dev | s_test)].reset_index(drop=True)
  ```
  - Quét xem có câu nào trong `Train` trùng y hệt `Dev` (`3` câu) hoặc `Test` (`5` câu) không → **xóa hết khỏi `Train`** (`7,775 → 7,767`).
  - Cell 22 kiểm tra lại: `train & dev = 0`, `train & test = 0`, `dev & test = 0`! Không một câu nào bị lộ đề.

- **Cell 23–24 (`#24–#25`) — Bắt câu "na ná nhau" (Near-Duplicate):**
  - *Vấn đề:* Lỡ trong Train là `"Máy dùng rất mượt pin trâu."` còn trong Test là `"Máy dùng rất mượt pin trâu luôn"` — so sánh bằng nhau tuyệt đối sẽ lọt!
  - *Cách làm (`dedup_remove_train_neardup`):* Băm các câu ≥ 5 từ thành các mẩu 3–5 chữ cái (`char_wb` TF-IDF), tính độ giống **Cosine**. Bất kỳ câu Train nào giống ≥ **90% (`0.90`)** với Dev/Test đều bị lôi ra danh sách kiểm duyệt (`train_neardup_dropped.csv`).
  - Tìm thấy `11` ứng viên → nhóm mở mắt đọc từng cặp: giữ lại các câu trong `NEARDUP_KEEP_IDS` vì thực chất nói 2 dòng máy khác nhau (VD `ip 7` vs `ip 7 +`), xóa thẳng **`5` câu** copy thật → `Train` còn chuẩn **`7,762` dòng**!

### Chặng 5 — Kiểm định lại xem hàm rửa có làm hỏng chữ không (`Cell 25–27` / Jupyter `#26–#28`)
- Đây giống bước **QC kiểm tra chất lượng sau khi rửa**: đếm trên toàn bộ `11,096` câu xem có chữ `"lưu ý"` nào bị gãy thành `"lư ý"` không (`0`), có `kkk` nào sót không (`0`), có chữ `"affordable"` nào bị nhận nhầm thành `[ORDER_ID]` không (`0`), có ngoặc `[ PHONE ]` nào bị `pyvi` tách bung khoảng trắng không (`0`)!

### Chặng 6 — Khóa toàn vẹn SHA-256 & Xuất file (`Cell 28–30` / Jupyter `#29–#31`)
- **Cell 29 (`#30`):** Tính mã băm `SHA-256` của toàn bộ danh sách `index` tập Train, bắt buộc phải đúng **`len == 7762`** và mã **`ad1b0833a88851e2`** (nếu sau này ai đổi dữ liệu gốc, `assert` sẽ báo động dừng ngay chứ không âm thầm chạy sai), rồi lưu 3 file sạch `train_clean.csv`, `dev_clean.csv`, `test_clean.csv` ra `data/processed/`.

---

## 3. Mở "hộp đồ nghề" `src/text_cleaner.py` — Bên trong 3 hàm làm gì từng bước?

### Hàm 1: `clean_text()` (dòng 253–334) — 7 bước rửa theo thứ tự KHÔNG ĐƯỢC ĐẢO!

| Thứ tự | Dòng code | Nó làm gì? | Ví dụ (Trước → Sau) | Tại sao phải làm bước này & đứng đúng chỗ này? |
| :---: | :---: | :--- | :--- | :--- |
| **Bước 1** | `259–265` | Chuẩn hóa Unicode `NFC`, xóa ký tự ẩn, sửa `₫`, đổi ngoặc cong | `"điện thoaị"` (lỗi gõ NFD) → `"điện thoại"` | Tiếng Việt có 2 kiểu gõ dấu (dựng sẵn NFC và tách rời NFD). Phải gom về 1 kiểu trước thì các regex sau mới nhận ra chữ. |
| **Bước 2** | `268–271` | Đổi **Emoji** thành từ tiếng Việt + xóa ký tự rác lạ | `"❤️❤️❤️ 😡 🔋"` → `"yêu_thích tức_giận pin"` | Emoji trên Shopee/Tiki mang cảm xúc rất rõ! Phải đổi sang chữ *trước* khi xóa ký tự lạ (`_UNSUPPORTED_CHAR_RE`), không thì mất sạch cảm xúc hoặc PhoBERT biến thành `<unk>` (từ không hiểu). |
| **Bước 3** | `274–282` | **Ẩn danh PII** (URL → Email → Domain → Mã đơn → SĐT → Tên người) | `"0901234567"`, `"Nguyễn Văn An"` → `_PHONE_`, `_PERSON_` | **Phải chạy TRƯỚC Bước 4!** Nếu rút gọn ký tự lặp trước, SĐT `0900001234` sẽ bị bóp mất số `0` nên regex SĐT bị trượt! Dùng tạm `_PHONE_` (không ngoặc vuông) để bước sau khỏi làm gãy dấu `[ ]`. Ngoài ra `_mask_person` có kiểm tra ngữ cảnh để không che nhầm tên đường/cửa hàng (`chi nhánh Nguyễn Trãi`, `Thế Giới Di Động`). |
| **Bước 4** | `285–290` | Bảo vệ tiếng cười & **Rút gọn chữ kéo dài** | `"kkk đẹppp quáaaa freee lưu"` → `"cười đẹp quá free lưu"` | Khách hay gõ kéo dài cho nhấn mạnh. Tách riêng regex chữ **`u`** và **`ư`** để `"lưu"` không thành `"lư"`; giữ danh sách 50+ từ 2 chữ giống nhau (`free, full, app, oppo, shopee`) để không làm hỏng từ tiếng Anh. |
| **Bước 5** | `294–323` | **Chuẩn hóa Teencode** theo ngữ cảnh (`cam`, `k/m/v/r/j/z`, `ko/đc/đt/tgdd...`) | `"ko đc, đt cam nét, 5 V, màu cam"` → `"không được, điện thoại camera nét, 5 V, màu cam"` | Đưa ngôn ngữ teen về tiếng Việt chuẩn để AI hiểu. Có **bẫy ngữ cảnh**: `màu cam` hay `cam kết` giữ nguyên; chữ `m/v/kg` đứng sau con số (`5 V`, `2 kg`) giữ nguyên đơn vị đo! |
| **Bước 6** | `326–328` | Đổi token tạm về thẻ PII chuẩn & gộp khoảng trắng thừa | `"_PHONE_"` → `"[PHONE]"` | Hoàn trả đúng định dạng 5 thẻ đặc biệt mà PhoBERT sẽ được dạy riêng ở `NB04`. |
| **Bước 7** | `330–333` | (Tùy chọn) Chuyển chữ thường nếu `lowercase=True` | `PhoBERT` giữ `False`, `TF-IDF` chuyển `True` | PhoBERT gốc phân biệt Hoa/Thường (`cased`) nên giữ nguyên; nếu bật lowercase thì tách riêng `[PHONE]` ra để giữ in hoa. |

### Hàm 2: `segment_words()` (dòng 352–364) — Tách từ tiếng Việt bằng `pyvi`
- **Làm gì:** Gọi `ViTokenizer.tokenize()` nối các từ ghép tiếng Việt lại: `"màn hình cảm ứng"` → `"màn_hình cảm_ứng"`.
- **Tại sao bắt buộc phải làm?** Tiếng Anh mỗi từ cách nhau bởi dấu cách (`smartphone`), còn tiếng Việt 1 từ có thể gồm 2–3 tiếng (`điện thoại`, `bảo hành`). **PhoBERT được tác giả VinAI huấn luyện trên chữ có dấu gạch dưới `_`**, nên nếu bạn không nối `_`, PhoBERT đọc `"bảo"` và `"hành"` rời nhau sẽ hiểu sai nghĩa!
- **2 mẹo kỹ thuật nhỏ bên trong:**
  1. `pyvi` có tật hay làm bung dấu ngoặc `[PHONE]` thành `[ PHONE ]` → dòng 363 (`_PYVI_BRACKET_FIX_RE`) vá dính lại thành `[PHONE]`.
  2. Bọc trong `with _PYVI_LOCK:` để khi Web App có nhiều người bấm phân tích cùng lúc, `pyvi` không bị đụng luồng gây sập server.

### Hàm 3: `check_no_content()` (dòng 337–349) — Lọc câu rác / câu săn xu
- **Làm gì:** Xóa tạm các thẻ `[PHONE]`... ra rồi đếm số từ có nghĩa. Nếu câu rỗng, hoặc **dưới 2 từ** (VD: `"ok"`, `"..."`), hoặc câu ngắn ≤ 8 từ mà dính cụm săn xu (`"cho 5 sao"`, `"nhận xu"`, `"đã nhận hàng"`, `"chưa dùng"`) → trả về `True`.
- **Tại sao cần?** Ngoài sàn TMĐT thật (lúc up Excel hoặc demo Web), khách copy câu *"giao hàng nhanh cho 5 sao nhận xu"* rất nhiều — gắn cờ `is_no_content = True` để báo hệ thống biết câu này vô nghĩa (`needs_review = True`) chứ không tin mù vào dự đoán AI.

---

## 4. Tóm gọn 1 câu để nhớ mãi suốt đời
> **Tiền xử lý của nhóm = Rửa chữ bẩn về tiếng Việt chuẩn + Che thông tin cá nhân (`clean_text`) → Nối từ ghép cho PhoBERT hiểu (`segment_words`) → Bắt câu rác (`check_no_content`) → Quét sạch câu mâu thuẫn & câu lộ đề thi (`Cell 19–23`) rồi đóng dấu `SHA-256` (`Cell 29`).**

*(Lưu ý khi phản biện: nếu thầy hỏi 1 điểm yếu còn sót của tiền xử lý thì nhớ nhắc thẳng từ điển teencode đang đổi `bh → bảo hành` có thể đổi nhầm một vài câu khách viết `bh` nghĩa là "bây giờ" — nhóm đã chủ động phát hiện ở `NB04` Cell 22.)*
