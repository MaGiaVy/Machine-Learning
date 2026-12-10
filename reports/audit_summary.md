# Audit bất đồng nhãn — `df_val`

> **AI đề xuất, tác giả duyệt 62/62 ô (không sửa verdict).**
> Dùng để ước lượng trần lỗi do nhãn thiếu; không phải metric chính thức, không áp dụng cho test.

## 1. Kết quả audit

| Ca | Ô | Model đúng | Model sai | Không rõ | % model đúng |
|---|---:|---:|---:|---:|---:|
| DESIGN_GEN: gold=None, pred có polarity | 49 | 29 | 20 | 0 | 59.2% |
| PRICE_SER: gold=Negative, pred=None | 13 | 9 | 4 | 0 | 69.2% |

Đã sửa 38 ô theo hướng "model đúng" để tính what-if.

## 2. What-if trên val (upper bound)

| Metric | Val hiện tại | Val sau khi sửa | Δ |
|---|---:|---:|---:|
| Mean 4-class Macro F1 (primary) | 0.7345 | 0.7491 | +0.0146 |
| Macro F1 15 nhãn | 0.6846 | 0.6986 | +0.0140 |
| F1 Negative | 0.7451 | 0.7824 | +0.0373 |
| F1 Neutral | 0.4549 | 0.4549 | +0.0000 |
| Exact-match | 0.4625 | 0.5054 | +0.0429 |
| Per-cell accuracy | 0.8507 | 0.8643 | +0.0136 |

## 3. Cách dùng

- 29/49 ô DESIGN_GEN và 9/13 ô PRICE_SER cho thấy gold nhiều khả năng thiếu/sai nhãn.
- Con số "sau khi sửa" là **trần**, vì chỉ audit ô model sai; không được trích như metric chính thức.
- 62/62 ô đã được tác giả duyệt; có thể trích: "tác giả rà soát toàn bộ ô bất đồng, AI hỗ trợ đề xuất".