# Screen Neutral trên `df_val` — kết quả âm tính (2026-12-10)

> Chỉ dùng `df_val`/`df_calib`. Không chạm test. Không thay đổi model production.

## 1. Baseline

Baseline tái tạo từ bundle `phobert_ml_absa_v44_accurate.pkl` + cache hiện tại:

| Metric | Val |
|---|---:|
| `mean_4cls_macro_f1` | 0,7322 |
| `review_exact_match` | 0,4589 |
| `mean_aspect_negative_f1` | 0,7391 |
| `mean_aspect_neutral_f1` | 0,4595 |
| `mean_aspect_positive_f1` | 0,8510 |

Lưu ý: baseline này **thấp hơn 0,7345** đã lưu trong `dev_pred_phobert.csv`. Nguyên nhân: cache
`phobert_aspect_views.npz` / `bge_m3_frozen_views.npz` được tạo lại lúc **20:55**, sau bundle
(**10:37**) và sau `dev_pred` (**10:46**). Vì vậy đây là baseline tái tạo, không phải baseline
headline; muốn v4.5 sạch phải recompute OOF aspect views trước.

## 2. Các biến thể đã thử

| Biến thể | Primary | Exact | Negative F1 | Neutral F1 | Kết luận |
|---|---:|---:|---:|---:|---|
| Baseline | 0,7322 | 0,4589 | 0,7391 | 0,4595 | — |
| Post-hoc Neutral ×1,7 (α chọn trên calib) | 0,7374 (+0,0052) | 0,4411 (−0,0179) | 0,7276 (−0,0115) | 0,4946 (+0,0351) | Fail exact + Negative |
| Meta Neutral weight ×1,5 | 0,7339 (+0,0017) | 0,4429 (−0,0160) | 0,7304 (−0,0087) | 0,4782 (+0,0187) | Fail exact + Negative + Δ < 0,003 |
| Meta Neutral weight ×2,0 | **0,7404 (+0,0082)** | 0,4464 (−0,0125) | 0,7306 (−0,0084) | **0,5022 (+0,0427)** | Fail exact + Negative |
| Meta Neutral weight ×3,0 | 0,7240 (−0,0082) | 0,4125 (−0,0464) | 0,7093 (−0,0298) | 0,4732 (+0,0137) | Fail toàn bộ |
| Meta power 0,5 | 0,7321 (−0,0001) | 0,4393 (−0,0196) | 0,7360 (−0,0031) | 0,4703 (+0,0108) | Fail exact |
| Meta balanced | 0,7230 (−0,0092) | 0,3929 (−0,0660) | 0,7151 (−0,0240) | 0,4784 (+0,0189) | Fail toàn bộ |

## 3. Gate v4.5

Theo `docs/specs/2026-12-09-metric-contract.md`:

> Một thay đổi chỉ được giữ nếu **không giảm** bất kỳ metric nào dưới đây và tăng ít nhất một metric ≥ `+0.003`.

Không biến thể nào qua gate:

- Tăng primary tốt nhất (`×2,0`) làm **exact match giảm 0,0125** và **Negative F1 giảm 0,0084**.
- Post-hoc `×1,7` còn giảm Negative mạnh hơn (`−0,0115`).
- Các biến thể giữ exact tốt hơn (`×1,5`, power 0,5) chỉ tăng primary `+0,0017` / `−0,0001`, dưới ngưỡng `+0,003`.

## 4. Kết luận

1. **Không đưa class-weight / multiplier Neutral vào production.** Nó đổi Neutral lấy Negative và exact match — đúng thứ KPI nghiệp vụ không cho phép.
2. **Không chạy v4.5 retrain** dựa trên tín hiệu này. Retrain chỉ đáng làm khi có thay đổi cấu trúc (ordinal head / two-stage Neutral-vs-rest) hoặc khi cần sửa reproducibility OOF.
3. **Bài học quy trình:** Neutral là lỗi cấu trúc (Neutral bị hút sang Positive/Negative), không phải lỗi cân bằng lớp. Tăng weight chỉ dịch ranh giới, không tạo thêm tín hiệu.

## 5. Việc cần làm nếu muốn thử tiếp

- Recompute OOF aspect views với cache hiện tại (để baseline sạch, không lệch 53 ô).
- Thử **ordinal head** `Neg < Neu < Pos` hoặc **two-stage Neutral-vs-rest** trên cùng fold.
- Chỉ mở test sau khi một biến thể qua đủ gate trên val.
