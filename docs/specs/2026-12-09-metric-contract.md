# Hợp đồng Metric ABSA — schema v2

Ngày: 2026-12-09 · Áp dụng cho: `src/labels.py`, `models/model_metadata.json`, README, Web App.

## 1. Vì sao có tài liệu này

Bản v4.4 công bố `0.7942` dưới tên **"ABSA Macro F1"**. Con số này tính đúng, nhưng tên sai bản chất:

- Nó là **micro-F1 trên 3 nhãn polarity** (`None` làm nền), tính riêng từng khía cạnh rồi **lấy trung bình 5 khía cạnh**.
- "Macro" ở đây là macro **theo khía cạnh**, không phải macro **theo lớp**. Macro-F1 chuẩn trên 15 nhãn aspect–polarity là `0.6809`.
- Metric `polarity_given_detected_macro_f1` còn bị **lạm phát thật sự**: mask `(yt>0)&(yp>0)` loại bỏ cả false negative lẫn false positive khỏi mẫu số.

Schema v2 sửa cách gọi tên, giữ alias để tương thích, và thêm metric product-aligned.

## 2. Năm tầng metric

| Tầng | Câu hỏi | Metric canonical |
|---|---|---|
| Ô (cell) | 1 trong 20 ô aspect–polarity đúng chưa? | `per_cell_accuracy` |
| Nhãn (label) | nhãn `BATTERY-Negative` bắt tốt không? | `aspect_polarity_macro_f1` (15 nhãn) |
| Khía cạnh (aspect) | cả 4 trạng thái của một khía cạnh cân bằng không? | `mean_4cls_macro_f1` (**primary**) |
| Review | cả 5 khía cạnh đúng chưa? | `review_exact_match` |
| Sản phẩm | có bắt được khiếu nại không? | `mean_aspect_negative_f1` |

## 3. Định nghĩa

Với `yt`, `yp` là ma trận `(N, 5)` nhận giá trị `0=None, 1=Negative, 2=Neutral, 3=Positive`:

- `mean_4cls_macro_f1` (**primary**): `mean_j macro_f1(yt[:,j], yp[:,j], labels=[0,1,2,3])`.
  Mỗi khía cạnh có quyền bằng nhau; trong mỗi khía cạnh, 4 lớp có quyền bằng nhau.
- `aspect_polarity_macro_f1`: `mean_j macro_f1(yt[:,j], yp[:,j], labels=[1,2,3])` — tương đương macro trên 15 nhãn, `None` làm nền.
- `aspect_polarity_micro_f1`: gộp 15 nhãn rồi tính micro-F1.
- `mean_aspect_polarity_micro_f1`: `mean_j` của micro-F1 polarity từng khía cạnh. **Đây là con số `0.7942`** (alias cũ `absa_macro_f1`).
- `mean_aspect_negative_f1` / `_neutral_` / `_positive_`: `mean_j f1(yt[:,j], yp[:,j], labels=[c])`.
- `review_exact_match`: tỉ lệ review có cả 5 khía cạnh đúng.
- `per_cell_accuracy`: tỉ lệ ô đúng trên toàn bộ `N × 5`.
- `polarity_gold_detected_macro_f1`: `macro_f1` trên 3 polarity, chỉ trên các ô `yt > 0`; dự đoán `None` bị tính là sai.
- `polarity_gold_detected_mean_aspect_f1`: như trên nhưng tính từng khía cạnh rồi lấy trung bình.
- `polarity_pred_detected_macro_f1`: chỉ trên các ô `yp > 0`; dùng để chẩn đoán over-prediction.
- `detection_coverage`: tỉ lệ ô `yp > 0`.

### Metric deprecated (giữ alias, không dùng làm KPI/gate)

| Key | Lý do |
|---|---|
| `absa_macro_f1` | Tên sai: là `mean_aspect_polarity_micro_f1` |
| `absa_micro_f1` | Alias của `aspect_polarity_micro_f1` |
| `polarity_given_detected_macro_f1` | Mask giao hai tập → lạm phát; thay bằng `polarity_gold_detected_macro_f1` |

## 4. Số hiện tại (test `N=2.224`)

| Metric | v4.4 🎯 | Baseline TF-IDF |
|---|---:|---:|
| `mean_4cls_macro_f1` (**primary**) | **0.7316** | 0.6947 |
| `review_exact_match` | 0.4649 | 0.3701 |
| `per_cell_accuracy` | 0.8480 | 0.8068 |
| `mean_aspect_negative_f1` | 0.7597 | 0.7122 |
| `mean_aspect_neutral_f1` | 0.4206 | 0.4095 |
| `mean_aspect_positive_f1` | 0.8623 | 0.8129 |
| `aspect_polarity_macro_f1` | 0.6809 | 0.6449 |
| `aspect_polarity_micro_f1` | 0.7956 | 0.7461 |
| `mean_aspect_polarity_micro_f1` (alias `absa_macro_f1`) | 0.7942 | 0.7461 |
| `polarity_gold_detected_macro_f1` | 0.7586 | 0.7212 |
| `polarity_given_detected_macro_f1` (legacy) | 0.7930 | 0.7732 |
| `detection_coverage` | 0.5343 | — |

Paired bootstrap 95% CI cho chênh lệch so với baseline (1.000 lần resample test, seed 42, khớp `reports/metrics_test_v44.json`):

| Metric | Diff | 95% CI |
|---|---:|---|
| `mean_4cls_macro_f1` | +0.0369 | `[+0.0256, +0.0484]` |
| `aspect_polarity_macro_f1` | +0.0361 | `[+0.0216, +0.0501]` |
| `mean_aspect_negative_f1` | +0.0475 | `[+0.0327, +0.0628]` |
| `review_exact_match` | +0.0949 | `[+0.0760, +0.1138]` |

## 5. Gate cho v4.5 (chạy trên `df_val`, không mở test)

Một thay đổi chỉ được giữ nếu **không giảm** bất kỳ metric nào dưới đây và tăng ít nhất một metric ≥ `+0.003`:

| Gate | Ngưỡng |
|---|---|
| `mean_4cls_macro_f1` | ≥ `0.7316` |
| `review_exact_match` | ≥ `0.4649` |
| `mean_aspect_negative_f1` | ≥ `0.7597` |
| `mean_aspect_neutral_f1` | ≥ `0.4206` |
| `polarity_gold_detected_macro_f1` | ≥ `0.7586` |

## 6. Quy tắc báo cáo

1. Không trình bày con số nào mà không ghi tên metric và tầng của nó.
2. Khi so sánh với baseline, luôn dùng cùng định nghĩa metric.
3. Không dùng `polarity_given_detected_macro_f1` làm KPI; nếu trích dẫn lịch sử, ghi rõ "legacy, bị lạm phát".
4. Bootstrap CI chỉ phản ánh dao động mẫu test, không phản ánh dao động huấn luyện.
5. Test chỉ được mở một lần cho mỗi phiên bản; mọi quyết định trước đó dùng `df_val` + nested CV.
