# Phân tích lỗi ABSA — `val` (N=560, 2800 ô)

- Số ô sai: **418** / 2800 (**14.93%**)
- Số review có ít nhất 1 ô sai: **301** / 560

## 1. Nhóm lỗi

| Nhóm | Số ô | % lỗi |
|---|---:|---:|
| Neutral bị đoán sai | 79 | 18.9% |
| Bỏ sót khía cạnh (gold có, pred None) | 103 | 24.6% |
| Bịa khía cạnh (gold None, pred có) | 137 | 32.8% |
| Lật cực Neg↔Pos | 44 | 10.5% |
| Lệch mức độ (Neg↔Neu, Pos↔Neu) | 55 | 13.2% |

## 2. Loại lỗi chi tiết

| Loại | Số ô | % lỗi |
|---|---:|---:|
| `NONE_TO_POS` | 63 | 15.1% |
| `NONE_TO_NEG` | 63 | 15.1% |
| `NEU_TO_POS` | 51 | 12.2% |
| `NEG_TO_NONE` | 47 | 11.2% |
| `POS_TO_NONE` | 46 | 11.0% |
| `POS_TO_NEU` | 29 | 6.9% |
| `NEU_TO_NEG` | 28 | 6.7% |
| `NEG_TO_POS` | 26 | 6.2% |
| `NEG_TO_NEU` | 26 | 6.2% |
| `POS_TO_NEG` | 18 | 4.3% |
| `NONE_TO_NEU` | 11 | 2.6% |
| `NEU_TO_NONE` | 10 | 2.4% |

## 3. Ước lượng nhãn thiếu (nhóm "bịa khía cạnh")

UIT-ViSFD không gán nhãn mọi khía cạnh được nhắc trong câu. Nếu câu có từ khóa của khía cạnh mà gold là `None`, nhiều khả năng đó là **nhãn thiếu**, không phải model bịa.

- Tổng ô "bịa": **137**
- Có từ khóa aspect trong câu (nghi nhãn thiếu): **82** (59.9%)
- Không có từ khóa (model bịa thật): **55**

| Aspect | Ô "bịa" | Có từ khóa | % nghi nhãn thiếu |
|---|---:|---:|---:|
| PERF_FEAT | 29 | 21 | 72.4% |
| SCREEN_CAM | 24 | 22 | 91.7% |
| BATTERY | 12 | 12 | 100.0% |
| PRICE_SER | 23 | 14 | 60.9% |
| DESIGN_GEN | 49 | 13 | 26.5% |

## 4. Lỗi theo khía cạnh

| Aspect | Số ô sai | Tỉ lệ sai | Nhóm lỗi chính |
|---|---:|---:|---|
| PERF_FEAT | 105 | 18.75% | Bịa khía cạnh (gold None, pred có) (29) |
| SCREEN_CAM | 65 | 11.61% | Bịa khía cạnh (gold None, pred có) (24) |
| BATTERY | 47 | 8.39% | Neutral bị đoán sai (16) |
| PRICE_SER | 83 | 14.82% | Bỏ sót khía cạnh (gold có, pred None) (24) |
| DESIGN_GEN | 118 | 21.07% | Bịa khía cạnh (gold None, pred có) (49) |

## 5. Lỗi theo lát cắt

| Lát cắt | Review | Ô | Ô sai | Tỉ lệ sai |
|---|---:|---:|---:|---:|
| Có dấu hiệu đối lập (nhưng/tuy nhiên/mặc dù) | 102 | 510 | 99 | 19.41% |
| Không có dấu hiệu đối lập | 458 | 2290 | 319 | 13.93% |
| Câu ngắn (≤29 token, median) | 289 | 1445 | 168 | 11.63% |
| Câu dài (>29 token) | 271 | 1355 | 250 | 18.45% |
| has_conflict=True | 69 | 345 | 78 | 22.61% |
| has_conflict=False | 491 | 2455 | 340 | 13.85% |

## 6. Ví dụ

### `NONE_TO_POS` (63 ô)

- **PERF_FEAT** · gold `None` → pred `Positive` · conf `0.612` · `#598`
  > Mọi chức năng theo cảm nhận ok hết. Camera đẹp, pin đủ dùng trong 1 ngày. Cảm úng muọt wifi bắt sóng mạnh. Điểm trừ là khi mua hàng nhân viên không tư vấn đặt qua app sẽ được gi...
- **PERF_FEAT** · gold `None` → pred `Positive` · conf `0.6119` · `#290`
  > tầm giá này thì xài quá tuyệt rồi . còn muốn game gủng mượn thì phang con s hay note nhé. máy có hơn 5 củ mà các thánh đòi ngon máy 20 củ
- **PERF_FEAT** · gold `None` → pred `Positive` · conf `0.7031` · `#28`
  > Đã mua xài được tháng nói chung là hài lòng vì không chơi game mua vì độ lạ độc sang ..pin lâu, màn ság đẹp, chụp ảnh ok

### `NONE_TO_NEG` (63 ô)

- **PERF_FEAT** · gold `None` → pred `Negative` · conf `0.6646` · `#929`
  > Dùng được một ngày thấy được phết , nhưng mà điện thoại này bị mát ra vỏ. hôm qua tắm xong chân ướt có người gọi cầm lên nghe chạm tai vào cái camera thò thụt nó giật cho phát t...
- **PERF_FEAT** · gold `None` → pred `Negative` · conf `0.8477` · `#661`
  > Máy mình mới máy gần , xài kỹ mà bị chấm 1 miếng trên mạng hình , gần cây sóng,,,, pin thì mau tụt
- **PERF_FEAT** · gold `None` → pred `Negative` · conf `0.4941` · `#803`
  > Máy xài ổn, nhưng sao Sạc Pin máy nóng quá hog biết là sạc nhanh nên nóng, hay do lỗi phần cứng máy nữa.

### `NEU_TO_POS` (51 ô)

- **PERF_FEAT** · gold `Neutral` → pred `Positive` · conf `0.427` · `#202`
  > Sản phẩm hơi to! Cấu hình khủng, pin trâu, game liên quân mượt! Sạc nhanh đầy! Thỉnh thoảng hay văng game không rõ vì sao!
- **PERF_FEAT** · gold `Neutral` → pred `Positive` · conf `0.5304` · `#358`
  > Mình mua con Xiaomi redmi note 8 pro 6/128gb này từ lúc 10/12/2019 cho tới giờ xài trên 6 tháng rồi vẫn xài ngon hơi nóng máy chút mọi thứ đều ổn chiến game tốt
- **PERF_FEAT** · gold `Neutral` → pred `Positive` · conf `0.7128` · `#306`
  > Máy ngon ,game mượt, pin trâu ,camera tuyệt ms lúc đầu khó sử dụng ,chưa nhạy màn hình nhưg khi cập nhật rồi thì máy mượt hơn ,độ chưa nhạy đã fix 1 chút rồi .Quá ngon trog tầm ...

### `NEG_TO_NONE` (47 ô)

- **PERF_FEAT** · gold `Negative` → pred `None` · conf `0.7257` · `#911`
  > Đừng ai cập nhật phiên bản mới nha... cập nhật xong là nuốt pin 1 ngày 30% luôn đấy
- **PERF_FEAT** · gold `Negative` → pred `None` · conf `0.4754` · `#933`
  > có ai thấy máy dễ bị nóng không? lúc để xạc máy vẫn nóng. mình không biết máy khác có bị vật không. còn lại mọi thứ so với tầm giá là quá ok rồi.
- **PERF_FEAT** · gold `Negative` → pred `None` · conf `0.5066` · `#461`
  > Đôi lúc chiếc A51 của em nó tự khởi động lại máy, đó có phải lỗi không ạ, nhiều lần rồi ạ

### `POS_TO_NONE` (46 ô)

- **PERF_FEAT** · gold `Positive` → pred `None` · conf `0.7751` · `#360`
  > Đã mua máy được 2 tuần.. cảm nhận mấy khá tốt. mạnh đẹp pin ổn. so với giá thì khá hài lòng... nhân viên rất nhiệt tình...
- **PERF_FEAT** · gold `Positive` → pred `None` · conf `0.6931` · `#1080`
  > Đã qua 4 tháng sử dụng không vẫn đe chơi liên quan với qua tuyệt, nhận viên theo phúc vụ rớt, nhất định ủng hộ theo.
- **PERF_FEAT** · gold `Positive` → pred `None` · conf `0.4483` · `#684`
  > Nói chung là OK trong tầm giá... Có nhiều tính năng hay... Cứ mua vễ xài đi rồi sẽ cảm nhận đồng tiền bỏ ra cũng xứng đáng mà...

### `POS_TO_NEU` (29 ô)

- **PERF_FEAT** · gold `Positive` → pred `Neutral` · conf `0.7052` · `#959`
  > Mua được 4 ngày. cảm thấy ok. vừa túi tiền. cảm ứng vân tay cũng được nếu tay không bị bẩn sẽ mở nhạy đấy. mở khóa khuôn mặt thì tốt. chơi liên quân msx cấu hình ok nha. nghe gọ...
- **PERF_FEAT** · gold `Positive` → pred `Neutral` · conf `0.5068` · `#512`
  > Điện thoại này so với giá khá ổn, cảm biến vân tay và nhận diện khuôn mặt rất nhạy, bắt wifi trâu nhưng khi xem Youtube thì hình ảnh không được rõ nét mặc dù mạng wifi rất mạnh ...
- **PERF_FEAT** · gold `Positive` → pred `Neutral` · conf `0.2972` · `#327`
  > Mới xài được tuần .. cấu hình âm thanh camera .. ok thất vọng về pin quá phò tụt quá nhanh. Đáng nhé cho 3* nhưng được cái nhân viên tggd nhiệt tình chu đáo

### `NEU_TO_NEG` (28 ô)

- **PERF_FEAT** · gold `Neutral` → pred `Negative` · conf `0.417` · `#887`
  > Mới mua hơn 1 tuần, sạc nhanh thì có nhanh thật, camera thì tạm ổn, chơi game khá mướt, mỗi tội lâu lâu nổi chứng đứng máy, rồi màn hình giật, pin thì mau tụt :<< Phải xuống đi ...
- **PERF_FEAT** · gold `Neutral` → pred `Negative` · conf `0.7319` · `#778`
  > Máy sau 5 ngày sử dụng chạy mượt. Bàn phím thỉnh thoảng dính chữ. Camera chụp thiếu sức sống, màu sắc, hơi đơn điệu. Bắt wifi tốt.
- **PERF_FEAT** · gold `Neutral` → pred `Negative` · conf `0.5761` · `#665`
  > Với pin 5000 mình có thể dùng cả ngày, không mất tg vừa dùng vừa xạc. Cảm biến vân tay trong màn hình thì phải mất 1s chạm vô mới mở ra được chứ n không có phím như nút home ip ...

### `NEG_TO_POS` (26 ô)

- **PERF_FEAT** · gold `Negative` → pred `Positive` · conf `0.5282` · `#805`
  > Mình mới mua máy được 3 hôm và cho các bạn lời khuyên chân thành. Xiaomi làm máy ngày càng không bằng các máy trước. Mình trước dùng 1 em redmi note4 giờ chuyển qua dùng note7 n...
- **PERF_FEAT** · gold `Negative` → pred `Positive` · conf `0.4186` · `#877`
  > đúng như bạn Mùa tru nói khi xem phim hay đọc báo vuốt màn hình nó cứ giật giật nhức cả mắt biết vậy mua vivo Y91c có 2,390k mà nhiều người dùng nói mượt mà lắm
- **PERF_FEAT** · gold `Negative` → pred `Positive` · conf `0.4902` · `#541`
  > Sản phẩm rất đẹp và tốt mọi người nên mua nhân viên từ vẫn nhiệt tình. Pin khựng máy chụp ảnh đẹp tiếc là không có mặt khẩu vân tay

### `NEG_TO_NEU` (26 ô)

- **PERF_FEAT** · gold `Negative` → pred `Neutral` · conf `0.5903` · `#64`
  > Máy khá là ok. Mua về được vài ngày pin khá khỏe, sạc nhanh, chơi game rất mượt. Nhưng mà nhận diện khuôn mặt không được nhạy lắm với lại lúc mở âm lượng hơi to tí thì lưng máy ...
- **PERF_FEAT** · gold `Negative` → pred `Neutral` · conf `0.4175` · `#958`
  > Sản phẩm rất tốt, em rất vui. Có điều khi nghe nhạc từ zing mp3 và khi thoát khỏi ứng dụng nhạc bị tắt ngừng phát, không phát nhạc khi thoát ứng dụng zing mp3 ra màn hình chính ...
- **PERF_FEAT** · gold `Negative` → pred `Neutral` · conf `0.3832` · `#1051`
  > ngon lành lắm nha mọi người, vân tay thì chắc do mọi người dùng không quen nên cảm thấy nó không nhậy, màn hình cực kỳ đẹp nha

### `POS_TO_NEG` (18 ô)

- **PERF_FEAT** · gold `Positive` → pred `Negative` · conf `0.4174` · `#960`
  > Đã mua và sử dụng. Ngon tuyệt vời!! 5 sao cho A70. Máy không hề bị loạn cảm ứng như những người khác nói. Camera thì đẹp tuyệt. Pin trâu nữa. Chỉ có mỗi vân tay không được nhạy ...
- **PERF_FEAT** · gold `Positive` → pred `Negative` · conf `0.6828` · `#396`
  > Pin hao nhanh , sạc khá lâu , không như trong quảng cáo, cấu hình bình thường hình ảnh tạm ổn, pin 5000 mà xuống nhanh quá, cả ngày để 4g tụt 35&, mặc dù chỉ để trong túi ít khi...
- **PERF_FEAT** · gold `Positive` → pred `Negative` · conf `0.427` · `#876`
  > Dùng tạm ổn trong tầm giá mua lúc hơn 6tr. Dạng máy quốc dân kiểu như j7 prime hồi trước. Ưu: 1. 128gb bộ nhớ 2. Usb type c 3. Loa thoại rõ ràng 4. Pin ok 5. Sạc tầm 1h30 Nhược:...

### `NONE_TO_NEU` (11 ô)

- **PERF_FEAT** · gold `None` → pred `Neutral` · conf `0.4859` · `#638`
  > mua được 5 ngày Nói chung giá máy này Xài được tất cả ổn pin trâu nhung có gam 4G chơi game chạy hơi yếu cho 5* lùn cô bé tư vấn [PERSON] Mỹ Long rất dễ thương nhiệt tình
- **SCREEN_CAM** · gold `None` → pred `Neutral` · conf `0.765` · `#984`
  > Sản phẩm tốt , chơi game mượt , camera cũng tạm chưa hẳn đẹp , nói chung ok hài lòng về nhân viên phục vụ
- **SCREEN_CAM** · gold `None` → pred `Neutral` · conf `0.4792` · `#162`
  > Mình mới mua 2 ngày chưa tải game nặng, cảm thấy mượt , loa to, camera ổn, mình chạy shipper luôn bật màn hình độ sáng tầm 20% thì 8-9-10 phút hết 1%. Nhân viên thegioididong nh...

### `NEU_TO_NONE` (10 ô)

- **PERF_FEAT** · gold `Neutral` → pred `None` · conf `0.9809` · `#101`
  > Tốt , vừa mới mua , ch biết chất lượng như thế nào 128gb hết màu trắng đành Ph mua màu xanh :((
- **PERF_FEAT** · gold `Neutral` → pred `None` · conf `0.3425` · `#1024`
  > Test được 1 tuần xong đi du lịch . Máy pin cực trâu đối với người làm việc với điện thoại nhiều như mình . Màng hình cài chế độ đêm rất đẹp camara thì bít chách chụp mới ra nhu8...
- **PERF_FEAT** · gold `Neutral` → pred `None` · conf `0.8526` · `#736`
  > Hai nút hai bên jack tai nge chức năng là gì vậy mọi người? Sử dụng mà không bít chức năng luôn!
