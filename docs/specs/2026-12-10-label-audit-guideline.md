# Guideline audit bất đồng nhãn — `df_val` (schema v1)

Mục tiêu: với mỗi ô mà model và gold bất đồng, quyết định **prediction có bảo vệ được không**,
từ đó ước lượng phần lỗi do **nhãn thiếu** thay vì do model.

Phạm vi: chỉ `df_val` (560 review). **Không audit test.** Không sửa `test_clean.csv`.

## 1. Hai ca audit

| Ca | Aspect | Điều kiện | Câu hỏi |
|---|---|---|---|
| `design_none` | `DESIGN_GEN` | `gold = None`, `pred ≠ None` | Câu có nhận xét thiết kế/ngoại hình/tổng thể không? |
| `price_neg_miss` | `PRICE_SER` | `gold = Negative`, `pred = None` | Câu có phàn nàn giá/dịch vụ/bảo hành/giao hàng không? |

## 2. Verdict

- `model_dung` — prediction bảo vệ được; nhiều khả năng gold thiếu nhãn.
- `model_sai` — prediction sai; gold đúng.
- `khong_ro` — câu mơ hồ, không đủ căn cứ.

## 3. Reason code

### `design_none`

| Code | Nghĩa | Verdict |
|---|---|---|
| `design_explicit` | Nhắc thiết kế/ngoại hình/màu/vỏ/kiểu dáng/kích thước/trọng lượng/cầm nắm | `model_dung` |
| `general_eval` | Nhận xét tổng quát về máy/sản phẩm, khen hoặc chê ("máy ok", "hài lòng", "thất vọng", "đáng tiền"). Theo `ASPECT_MAP`, `GENERAL → DESIGN_GEN` | `model_dung` |
| `other_aspect_only` | Cảm xúc chỉ gắn với pin/camera/hiệu năng/giá | `model_sai` |
| `no_sentiment` | Câu mô tả/thông báo, không có cảm xúc | `model_sai` |
| `unclear` | Không kết luận | `khong_ro` |

### `price_neg_miss`

| Code | Nghĩa | Verdict |
|---|---|---|
| `price_complaint` | Đắt, không đáng tiền, bị chặt chém | `model_sai` |
| `service_complaint` | Nhân viên, tư vấn, thái độ | `model_sai` |
| `warranty_complaint` | Bảo hành, đổi trả | `model_sai` |
| `shipping_complaint` | Giao hàng, ship | `model_sai` |
| `promo_complaint` | Khuyến mãi, quà, phụ kiện | `model_sai` |
| `no_complaint` | Không có phàn nàn thuộc nhóm | `model_dung` |
| `unclear` | Không kết luận | `khong_ro` |

Phàn nàn gián tiếp vẫn tính: "mua 5 củ mà...", "giá này mà...", "đặt online thì...".

## 4. Quy tắc chống thiên lệch

1. **Chỉ đọc câu**, không dùng `pred` để quyết định. `pred` chỉ dùng để chọn ô.
2. Không suy diễn khía cạnh không được nhắc.
3. Một câu có thể vừa general vừa aspect cụ thể — ưu tiên aspect cụ thể.
4. Nếu câu có cả khen và chê, chỉ tính phần liên quan tới câu hỏi của ca.

## 5. Cách dùng kết quả (được và không được)

**Được:**
- Ước lượng `defensible_rate` của các ô bất đồng.
- Ước lượng **trần** phần lỗi do nhãn thiếu (upper bound, vì chỉ audit ô model sai).
- Tính "val adjusted estimate" như một con số giả định, ghi rõ là giả định.

**Không được:**
- Trình bày nhãn AI là nhãn người.
- Dùng kết quả này để sửa test hoặc để công bố metric mới như số chính thức.
- Kết luận "model đúng" cho toàn bộ dataset từ một mẫu chỉ gồm ô bất đồng.
