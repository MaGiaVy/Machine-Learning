# Hướng dẫn chạy Google Colab trích xuất đặc trưng đóng băng (`VoC-Insight v4.4`)

Tài liệu này hướng dẫn từng bước chạy notebook [`notebooks/07_colab_frozen_extract.ipynb`](../../notebooks/07_colab_frozen_extract.ipynb) trên **Google Colab T4 GPU** để trích xuất vector đóng băng (`requires_grad=False`, **0 fine-tuning**) từ `BAAI/bge-m3` (và tuỳ chọn aspect-prompt nếu Gate Q8 kích hoạt).

> **Lưu ý tuân thủ quy định học phần:** Notebook chỉ dùng `BAAI/bge-m3` / `vinai/phobert-base-v2` làm bộ trích xuất đặc trưng đóng băng (`torch.inference_mode()`), không huấn luyện mạng neural và không gọi API ngoài.

---

## Thời gian ước tính (Colab T4 GPU miễn phí)

| Hạng mục | Cờ trong Cell 1 | File kết quả tải về | Thời gian T4 |
|---|---|---|---:|
| **`BAAI/bge-m3` (cả câu + pooling theo mệnh đề)** | `RUN_BGE = True` | `bge_m3_frozen_views.npz` | **~5–15 phút** |
| PhoBERT aspect (tuỳ chọn — đã trích sẵn ở máy) | `RUN_PHOBERT = False` | `phobert_aspect_views.npz` | ~2–3 phút |
| Aspect-Prompt views (chỉ chạy nếu Gate Q8 kích hoạt) | `RUN_PROMPT_VIEWS = True` | `pho_prompt_views.npz`, `bge_prompt_views.npz` | ~30–60 phút |

---

## Các bước thực hiện

### Bước 1 — Đóng gói mã nguồn và 3 file CSV sạch trên máy Windows
*(Nếu mình đã đóng gói sẵn file `d:\E-commerce\src_and_data_v44.zip` cho bạn thì bỏ qua lệnh này và đi thẳng tới Bước 2.)*

Mở PowerShell tại `d:\E-commerce` và chạy:

```powershell
Compress-Archive -Path src, data/processed/train_clean.csv, data/processed/dev_clean.csv, data/processed/test_clean.csv -DestinationPath src_and_data_v44.zip -Force
```

> File `src_and_data_v44.zip` đã nằm trong `.gitignore`, sẽ không bị đẩy lên GitHub.

### Bước 2 — Tải gói zip lên Google Drive
1. Mở [Google Drive](https://drive.google.com).
2. Tạo thư mục mới ngay ngoài `My Drive` đặt tên chính xác là **`VoC_v44`** (đường dẫn trên Colab sẽ là `/content/drive/MyDrive/VoC_v44`).
3. Upload file **`src_and_data_v44.zip`** vào bên trong thư mục `VoC_v44/`.

### Bước 3 — Mở notebook trên Google Colab
1. Truy cập [Google Colab](https://colab.research.google.com).
2. Chọn **File → Upload notebook** → chọn file `d:\E-commerce\notebooks\07_colab_frozen_extract.ipynb`.

### Bước 4 — Bật GPU T4
1. Trên thanh menu Colab, chọn **Runtime → Change runtime type** (*Thời gian chạy → Thay đổi loại thời gian chạy*).
2. Chọn **T4 GPU** → bấm **Save**.

### Bước 5 — Kiểm tra cờ chạy & Run all
1. Ở **Cell 1**, kiểm tra cờ mặc định cho lượt chạy đầu tiên:
   ```python
   RUN_BGE = True
   RUN_PHOBERT = False
   RUN_PROMPT_VIEWS = False
   DRIVE_DIR = '/content/drive/MyDrive/VoC_v44'
   ```
2. Chọn **Runtime → Run all** (*Chạy tất cả*).
3. Khi cửa sổ xin quyền kết nối Google Drive hiện lên, bấm **Connect to Google Drive** và chấp nhận.
4. Theo dõi tiến độ từng split (`train`, `dev`, `test`). Notebook **lưu ngay từng split** lên Drive (`bge_m3_part_train.npz`, `bge_m3_part_dev.npz`, `bge_m3_part_test.npz`) rồi mới gộp thành **`bge_m3_frozen_views.npz`**.

### Bước 6 — Tải file `.npz` về máy cục bộ
1. Khi Cell cuối in `HOÀN TẤT TRÍCH XUẤT`, vào Google Drive → `My Drive/VoC_v44/`.
2. Tải file **`bge_m3_frozen_views.npz`** về máy và đặt đúng vào:
   ```text
   d:\E-commerce\data\processed\bge_m3_frozen_views.npz
   ```
   *(Các file tạm `bge_m3_part_*.npz` trên Drive không cần tải về.)*

### Bước 7 — Kiểm tra toàn vẹn trên máy Windows
Mở PowerShell tại `d:\E-commerce` và chạy lệnh dưới đây để xác nhận file căn khớp 100% với 3 tập chuẩn:

```powershell
python -c "import pandas as pd; from src.aspect_features import load_views_npz; dfs={s: pd.read_csv(f'data/processed/{s}_clean.csv', keep_default_na=False) for s in ('train','dev','test')}; d=load_views_npz('data/processed/bge_m3_frozen_views.npz', dfs); [print(s, {k: v.shape for k,v in d[s].items()}) for s in d]"
```

Kết quả mong đợi:
```text
train {'aspect': (7762, 5, 1024), 'aspect_mask': (7762, 5), 'cls': (7762, 1024), 'mean': (7762, 1024)}
dev {'aspect': (1110, 5, 1024), 'aspect_mask': (1110, 5), 'cls': (1110, 1024), 'mean': (1110, 1024)}
test {'aspect': (2224, 5, 1024), 'aspect_mask': (2224, 5), 'cls': (2224, 1024), 'mean': (2224, 1024)}
```

---

## Xử lý sự cố thường gặp

- **Colab bị đứt phiên giữa chừng:** Chỉ cần bấm **Runtime → Run all** lại. Split nào đã lưu xong `bge_m3_part_<split>.npz` trên Drive sẽ được tự động bỏ qua và chạy tiếp split còn lại.
- **Hết hạn mức GPU T4 miễn phí:** Đợi vài giờ hoặc đổi sang tài khoản Google khác / bật CPU Colab (chậm hơn, khoảng 40–60 phút cho `bge-m3`).
- **Báo lỗi `AssertionError: Sai SHA-256 split`:** File `src_and_data_v44.zip` bị đóng gói nhầm bản CSV cũ. Chạy lại lệnh Bước 1 trên nhánh `feat/v4.4-aspect-aware` và upload đè lên Drive.
- **Thiếu RAM hoặc OOM trên GPU:** Giảm `BATCH_SIZE = 32` xuống `16` ở Cell 1 rồi chạy lại.
