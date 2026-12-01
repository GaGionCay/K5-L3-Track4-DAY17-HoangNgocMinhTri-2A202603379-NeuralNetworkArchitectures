# Báo cáo Day 17 · MLP, CNN và cải tiến chống dịch ảnh

**Model và config chọn: `cnn`, `w8-flatten-aug2`** (`python train.py --model cnn --augment 2 --seed {0,1,2}`).

Mọi số lấy từ `results.csv` / `summary.py`. Tất cả lượt chạy dùng `n_train = 55000`, 2 epoch, CPU. Accuracy ghi bằng %, dạng trung bình ± độ lệch chuẩn qua seed 0, 1, 2 khi có đủ ba seed.

## 1. MLP thô và CNN: số tham số, `val_acc`, weight sharing

| Model | Config | params | val_acc (3 seed) | test_acc (3 seed) |
|---|---|---|---|---|
| `raw_mlp` | default | 50,890 | 95.23 ± 0.41 | 95.83 ± 0.34 |
| `cnn` | w8-flatten | 9,098 | **98.09 ± 0.12** | 98.47 ± 0.11 |

CNN dùng ít tham số hơn khoảng **5.6 lần** nhưng `val_acc` cao hơn **2.86 điểm %**, và dao động giữa các seed nhỏ hơn (0.12 so với 0.41).

Lý do là **weight sharing**. MLP có một trọng số riêng cho mỗi cặp (pixel, nơ-ron ẩn): riêng `W1` đã có 784 × 64 = 50,176 số, và nét "cạnh dọc" ở góc trái phải học lại từ đầu ở góc phải. Conv 3×3 dùng **cùng một kernel** cho mọi ô 3×3 của ảnh (trong `conv2d` là `w.reshape(C_out, -1) @ cols`, một ma trận nhân với mọi cột của `unfold`). Lớp conv đầu chỉ có 8 × 9 + 8 = 80 tham số. Mỗi kernel được học từ mọi vị trí của mọi ảnh, nên dữ liệu được dùng hiệu quả hơn. Ngoài ra kiến trúc tự mang giả định "đặc trưng cục bộ, giống nhau ở mọi nơi", đúng với ảnh chữ số, nên tổng quát tốt hơn với ít tham số hơn.

## 2. Shuffle test (`--permute`, seed 0)

| Model | val_acc ảnh gốc | val_acc pixel xáo | Chênh | test gốc → xáo |
|---|---|---|---|---|
| `raw_mlp` default | 94.82 | 95.28 | **+0.46** | 95.52 → 95.86 |
| `cnn` w8-flatten | 98.18 | 94.56 | **−3.62** | 98.48 → 94.92 |

Xáo pixel bằng một hoán vị cố định gần như **không ảnh hưởng MLP** (chênh +0.46 điểm, cùng cỡ độ lệch chuẩn 0.41 giữa các seed). Lớp đầu của MLP nối đầy đủ mọi pixel với mọi nơ-ron, nên hoán vị cột đầu vào chỉ tương đương hoán vị hàng của `W1`. Hai bài toán là một, và MLP vốn không dùng thông tin "pixel nào nằm cạnh pixel nào".

CNN **mất 3.62 điểm** và xuống dưới cả MLP. Conv 3×3 và max-pool giả định các pixel kề nhau có liên quan. Sau khi xáo, mỗi ô 3×3 chứa 9 pixel ngẫu nhiên từ khắp ảnh, nên các nét, cạnh và góc không còn tồn tại cục bộ. Pooling gộp những giá trị không liên quan. CNN còn học được 94.56% chủ yếu nhờ lớp `flatten → Linear` cuối, vốn vẫn là một bộ phân loại nối đầy đủ. Vậy lợi thế của CNN đến từ **vị trí tương đối giữa các pixel**, không phải từ tập giá trị pixel.

## 3. Bước 3: các thay đổi riêng lẻ ở seed 0

Ngưỡng theo rubric: `val_acc ≥ 98.18 − 0.50 = 97.68` (CNN gốc seed 0). Trong các cấu hình đạt ngưỡng, chọn `val_shift4` cao nhất. Không dùng `test_acc` để chọn.

| Model | Config | Thay đổi | params | val_acc | val_shift4 | p95_ms | train_s | Đạt ngưỡng |
|---|---|---|---|---|---|---|---|---|
| `cnn` | w8-flatten | baseline | 9,098 | 98.18 | 61.40 | 0.256 | 13.0 | – |
| `cnn` | **w8-flatten-aug2** | `--augment 2` | 9,098 | 98.02 | **90.94** | 0.430 | 21.0 | ✅ |
| `cnn` | w8-flatten-bn | `--bn` | 9,146 | 98.16 | 64.16 | 0.654 | 22.6 | ✅ |
| `cnn` | w8-gap | `--head gap` | 1,418 | 66.14 | 64.86 | 0.538 | 20.0 | ❌ |
| `lstm` | default | kiến trúc khác (đọc 28 hàng) | 24,714 | 96.98 | 49.82 | 0.481 | 11.0 | ❌ |

- **Augmentation** (`--augment 2`): cho model thấy chữ số lệch ±2 pixel lúc train. `val_shift4` tăng từ 61.40 lên 90.94 (+29.5 điểm), chỉ đổi lại −0.16 điểm `val_acc`, không thêm tham số. Chi phí là thời gian train tăng khoảng 60% (21.0 so với 13.0 s) vì phải dịch ảnh mỗi batch. Độ trễ dự đoán không đổi về bản chất: model giống hệt, chênh p95 chủ yếu do nhiễu đo trên CPU.
- **BatchNorm** giữ `val_acc` (98.16) nhưng gần như không giúp chống dịch (64.16). Nó làm train nhanh và ổn định hơn chứ không đổi cái model thấy.
- **GAP head** giảm tham số 6.4 lần nhưng `val_acc` sập còn 66.14. Mạng chỉ có 2 tầng conv, nên sau khi lấy trung bình 7×7, 16 kênh không đủ phân biệt 10 chữ số. `val_shift4 ≈ val_acc` cho thấy nó bất biến với dịch chuyển nhưng là bất biến của một model yếu.
- **LSTM** (kiến trúc khác CNN): 24,714 tham số (gấp 2.7 lần CNN), `val_acc` 96.98, dưới ngưỡng 0.70 điểm, và `val_shift4` chỉ 49.82. LSTM đọc từng hàng và học trọng số riêng cho từng cột pixel trong hàng, nên dịch ngang 4 pixel làm sai mọi bước đầu vào. Nó không có weight sharing theo chiều ngang như conv. Ưu điểm duy nhất ở đây là train nhanh nhất (11.0 s).

Chỉ `aug2` và `bn` đạt ngưỡng. `aug2` có `val_shift4` cao hơn hẳn (90.94 so với 64.16), nên **chọn `cnn w8-flatten-aug2`**.

## 4. Cấu hình chọn qua ba seed, so với CNN gốc

| Chỉ số (%) | `cnn w8-flatten` (gốc) | `cnn w8-flatten-aug2` (chọn) | Chênh |
|---|---|---|---|
| val_acc | 98.09 ± 0.12 | 97.91 ± 0.10 | −0.18 |
| val_shift4 | 60.33 ± 1.40 | 90.11 ± 0.74 | **+29.78** |
| test_acc | 98.47 ± 0.11 | 98.50 ± 0.08 | +0.03 |
| shift2_acc (test) | 95.29 ± 0.66 | 97.73 ± 0.09 | +2.44 |
| shift4_acc (test) | 62.82 ± 1.45 | 91.05 ± 0.60 | **+28.23** |
| params | 9,098 | 9,098 | 0 |
| train_s | 15.4 ± 2.7 | 19.7 ± 1.2 | +4.2 s |

Kết quả seed 0 được giữ ở seed 1 và 2. Trên test, ảnh lệch 4 pixel tăng từ 62.82% lên 91.05%, còn ảnh gốc giữ nguyên (98.47 so với 98.50, chênh nhỏ hơn độ lệch chuẩn). Độ lệch chuẩn của shift4 cũng giảm (1.45 xuống 0.60), nên model ổn định hơn với chữ số lệch tâm. Ở seed 1 và 2, `val_acc` của `aug2` vẫn chỉ thấp hơn baseline cùng seed 0.06 và 0.32 điểm, đều trong ngưỡng 0.5.

**Rủi ro còn lại:** augmentation chỉ dạy dịch ±2 pixel theo hai trục, nhưng ảnh thật (chụp phiếu, form viết tay) còn bị **xoay, đổi tỉ lệ, nét dày/mỏng và nền không đều**. Kể cả với dịch đơn thuần, lệch 4 pixel vẫn mất khoảng 7.5 điểm so với ảnh gốc (91.05 so với 98.50), và lệch xa hơn chưa được đo. **Giảm thiểu:** trước khi triển khai, cắt và căn giữa chữ số theo khối tâm như cách MNIST được tạo. Thêm vào tập đánh giá các kiểu biến dạng đó (xoay ±15°, scale 0.8–1.2) cùng một mẫu dữ liệu thật có nhãn. Nếu accuracy giảm, mở rộng augmentation (affine ngẫu nhiên) và theo dõi tỉ lệ dự đoán có độ tự tin thấp khi chạy thật để phát hiện lệch phân phối.

## Phụ lục · Bước 4 diffusion (bonus)

TinyUNet 349,633 tham số (U-Net 28→14→7 với self-attention ở 7×7, TODO-A), train theo DDPM với T = 200 (TODO-D1 `q_sample`, TODO-D2 `diffusion_loss`): `python diffuse.py --epochs 3`, 55,000 ảnh, CPU, 535.6 s. Loss giảm qua 3 epoch: 0.1323 → 0.0422 → 0.0364. Sinh 64 ảnh bằng DDIM (η = 1) với cùng seed:

| Lần gọi mạng | Giây cho 64 ảnh | ms / lần gọi | Ảnh |
|---|---|---|---|
| 200 | 12.15 | 60.7 | `samples_200.png` |
| 20 | 1.33 | 66.3 | `samples_20.png` |
| 5 | 0.34 | 68.0 | `samples_5.png` |

Thời gian sinh ảnh tỉ lệ gần tuyến tính với số lần gọi mạng (ms/lần gọi gần như cố định ở 61–68 ms), nên 20 bước nhanh hơn 200 bước khoảng 9 lần. Về chất lượng, ở 200 và 20 bước phần lớn ảnh là nét mảnh, liền mạch, nhiều chữ số đọc được (1, 3, 7, 9, 0), dù vẫn có ảnh méo do model nhỏ và chỉ train 3 epoch. Ở 5 bước nét bị nhoè, lấm tấm nhiễu, ít chữ số nhận ra được: mỗi bước DDIM phải nhảy 40 bước của lịch nhiễu nên dự đoán x0 thô hơn. Với model này, 20 bước là điểm cân bằng tốt giữa chất lượng và độ trễ.
