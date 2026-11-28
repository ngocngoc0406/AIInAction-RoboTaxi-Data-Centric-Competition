# Quy trình thực hiện: từ chọn dữ liệu đến huấn luyện (đội 48)

Cuộc thi AIInAction RoboTaxi, hướng dữ liệu (data-centric). Mô hình cố định là `yolo26n-seg`, imgsz 640, 11 lớp.
Điểm chấm bằng 100 × mask mAP@[.5:.95].

| Mục | Giá trị |
|---|---|
| Máy | RTX 3050 Laptop 4 GB, RAM 16 GB, Windows 11 |
| Thư viện | ultralytics 8.4.214, torch 2.7.1+cu118, onnx 1.23.2, onnxslim 0.1.99, onnxruntime 1.32.0 |
| Tái lập | seed 0, `deterministic=True` |
| Bài nộp chính | `submission_best_main.zip` (bản **final**), điểm public **58,66** |

---

## 1. Chọn nguồn dữ liệu

Hai nguồn công khai bổ sung cho nhau:

| Nguồn | Vì sao chọn | Hạn chế |
|---|---|---|
| **Mapillary Vistas v2.0**: 20.000 ảnh đường phố toàn cầu (18.000 train + 2.000 val) | Có mask instance do người gán, đủ cả 11 lớp, rất nhiều mẫu | Ít xe máy, không có bối cảnh giao thông Việt Nam |
| **Traffic-sign-detection-VietNam** (Hugging Face `star092304/...`): 3.387 ảnh | Ảnh đường phố Việt Nam: nhiều xe máy, áo mưa, biển báo VN | Chỉ có hộp bao biển báo, không có mask và không có xe/người. Phải tự tạo nhãn |

Giấy phép: cả hai chỉ dùng cho nghiên cứu, phi thương mại. Chi tiết ở [DATASETS.md](DATASETS.md).

## 2. Chuyển Mapillary về 11 lớp (`tools/convert_mapillary.py`)

1. **Ánh xạ lớp:** car→Car, bus→Bus, truck→Truck. Other vehicle gộp từ other-vehicle, trailer, caravan và on-rails. Sign chỉ lấy biển giao thông (front/back/direction/parking/temporary). Traffic light lấy cả 6 loại.
   Không dùng: biển quảng cáo (`object--sign--*`), xe lăn/xe đẩy, thuyền, biển mơ hồ, động vật.
2. **Ghép người lái với xe** (theo `labeling_guideline.md`):
   - Nới rộng mask người lái thêm khoảng 0,6% cạnh dài ảnh.
   - Gán người lái vào xe 2 bánh tiếp xúc nhiều pixel nhất (ít nhất 10 px).
   - Người và xe gộp thành **một** mask Motorcyclist/Cyclist. Xe 2 bánh không có người lái giữ lớp Motorcycle/Bicycle.
3. **Lọc vật nhỏ:** bỏ đối tượng có cạnh ngắn của hộp bao < 1,25% cạnh dài ảnh.
4. **Mask bị che thành nhiều mảnh:** nối thành một polygon để vẫn là 1 instance.
5. **Vùng đám đông** (vehicle-group, person-group, biển mơ hồ): tô xám (114) để mô hình không học chúng là nền.
6. Ảnh thu về cạnh dài 1280 px, JPEG chất lượng 92.

Chạy xong 20.000/20.000 ảnh, không lỗi (`dataset_convert.log`):

| Car | Bus | Truck | Other | Moto | Motorcyclist | Bicycle | Cyclist | Pedestrian | Sign | Light |
|---|---|---|---|---|---|---|---|---|---|---|
| 100.319 | 3.958 | 5.993 | 1.916 | 2.302 | 2.183 | 2.821 | 2.410 | 25.835 | 56.255 | 26.524 |

## 3. Tạo nhãn nháp cho ảnh Việt Nam (`tools/pseudo_label_vn.py`)

| Bước | Cách làm |
|---|---|
| Phát hiện xe/người/đèn | YOLO11x-seg (COCO) chạy ở imgsz 960. Ngưỡng conf theo lớp: 0,30 cho xe 2 bánh; 0,35 cho Car, Pedestrian, Light; 0,40 cho Bus, Truck; 0,50 cho Other |
| Biển báo | Dùng hộp bao gốc do người gán trong dataset |
| Mask | SAM 2.1-B, prompt bằng hộp bao, 24 hộp mỗi lượt |
| Gộp người lái | Người chồng ngang ≥ 50% với xe, chân nằm trong vùng xe, tâm cao hơn tâm xe → Motorcyclist/Cyclist. Người dáng rộng (w/h ≥ 0,55) ở nửa dưới ảnh → Motorcyclist (xe bị áo mưa che) |
| Chồng lấn | Pixel trùng thuộc về đối tượng gần camera hơn (đáy hộp thấp hơn) |
| Lọc trùng | dhash, khoảng cách Hamming ≤ 12; lấy 1/3 số khung hình liên tiếp |
| Duyệt | Kiểm tra mẫu bằng mắt. Phát hiện người mặc áo mưa bị gán nhầm Pedestrian nên đã sửa luật gộp |

Kết quả: giữ 2.479/2.709 ảnh train, 339/339 ảnh val, 338/339 ảnh test. Phần test được gộp vào train, thành **2.817 train + 339 val**.

| Car | Bus | Truck | Other | Moto | Motorcyclist | Bicycle | Cyclist | Pedestrian | Sign | Light |
|---|---|---|---|---|---|---|---|---|---|---|
| 3.617 | 318 | 1.045 | 4 | 1.933 | **7.348** | 70 | 259 | 1.647 | 5.752 | 390 |

Motorcyclist chiếm nhiều nhất, đúng đặc trưng giao thông Việt Nam. YOLO11x và SAM2 chỉ dùng để tạo nhãn, không có trong bài nộp.

## 4. Cắt gọn tập huấn luyện (`tools/build_fast.py` → `dataset_fast`)

Vòng 0 dùng toàn bộ dữ liệu, ảnh 1280 px, khoảng 31.000 ảnh mỗi epoch sau khi lặp. Mỗi epoch mất khoảng 25 phút, worker hết RAM (MemoryError), nên không kịp hạn. Nhóm chuyển sang cắt gọn dữ liệu và thu ảnh về **640 px**:

| Phần | Số ảnh | Ghi chú |
|---|---|---|
| Mapillary có lớp hiếm/khó (Bus, Truck, Other, xe 2 bánh, người) | 11.107 | Giữ toàn bộ |
| Mapillary không có đối tượng (ảnh nền) | 434 | Giúp giảm báo nhầm |
| Mapillary chỉ có Car/Sign/Light | 1.500 | Lấy ngẫu nhiên, seed 0 |
| Mapillary chỉ có Car/Sign/Light, **bị bỏ** | 4.959 | Car vẫn còn khoảng 100.000 mask |
| VN train | 2.165 | Bỏ 652 ảnh chỉ có biển báo cận cảnh |
| **Tổng train** | **15.206** | Ảnh VN được lặp ×3 khi train (`--vn-repeat 3`) |
| Val | 839 | 339 ảnh VN + 500 ảnh Mapillary |

Nhờ cắt gọn, mỗi epoch còn khoảng 15 phút, và 9,5 giờ chạy được 40 epoch thay vì khoảng 20.

## 5. Huấn luyện

### Tham số chung (`tools/train.py`)

`imgsz 640`, `optimizer auto`, `lr0 0.01`, `lrf 0.01`, `warmup 3`, `nbs 64`, `mosaic 1.0`, `close_mosaic 5`, `scale 0.5`,
`translate 0.1`, `fliplr 0.5`, `hsv 0.015/0.7/0.4`, `amp`, seed 0, deterministic.

### Các vòng

| Vòng | Thời gian | Khởi tạo | Thiết lập | Kết quả |
|---|---|---|---|---|
| 0 `combined` | 27/11 tối | `yolo26n-seg.pt` | Toàn bộ dữ liệu 1280 px; batch 16 hết VRAM, tự giảm về 4 | Dừng ở epoch 1 (hết RAM, quá chậm) |
| **1 `fast`** | 27/11 ~21:40 → 28/11 07:10 | `yolo26n-seg.pt` | `dataset_fast`, batch 8 (tự giảm về 4, tích lũy đến nbs 64), `time=9.5`h, không val mỗi epoch, `save_period=1` | **40 epoch → `final.pt`** |
| 2 `ft` | 28/11 08:50 → 09:27 | `final.pt` | SGD, lr0 0,002, tắt mosaic, lớp hiếm ×3, VN ×2, 0,9 giờ | 2 epoch, không hơn `final` |
| 3 `soup` | 28/11 09:36 | Nhiều checkpoint của cùng lượt train | Lấy trung bình trọng số (`tools/soup.py`), không train thêm. Hai bản `soup2` và `soup6` | Ngang `final` |
| 4 `ft2` | 28/11 10:00 → 10:04 | `ft.pt` | SGD, lr0 0,001, batch 4, 0,2 giờ | Không kịp chấm |
| (cloud) | 28/11 sáng | `yolo26n-seg.pt` | Lượt train trên Modal `train_12223af9`. Tệp `best.pt` tải về lúc 10:42 chỉ là **checkpoint epoch 0** | 13,60, loại |

### Loss vòng 1

| Epoch | 1 | 10 | 20 | 30 | 35 | 36* | 40 |
|---|---|---|---|---|---|---|---|
| box | 1,780 | 1,770 | 1,696 | 1,613 | 1,595 | 1,502 | 1,470 |
| seg | 2,499 | 2,319 | 2,198 | 2,095 | 2,062 | 1,975 | 1,935 |
| cls | 1,895 | 1,477 | 1,365 | 1,273 | 1,237 | 1,154 | 1,117 |

\* Từ epoch 36 tắt mosaic, nên loss giảm rõ ở 5 epoch cuối.

## 6. Xuất và kiểm tra bài nộp

- Xuất ONNX bằng chính mã của notebook chính thức (`tools/export_submission.py`): `format=onnx, imgsz=640, opset=17, simplify=True, dynamic=False, batch=1`. Không bật `nms`, không bật `half`.
- Bộ tự kiểm tra xác nhận kiến trúc yolo26n-seg, nc=11, input `[1,3,640,640]`, output0 `[1,47,8400]`, output1 `[1,32,160,160]`, fp32.
- Mỗi zip chứa đúng 1 tệp `model.onnx` (khoảng 9,2 MiB, giới hạn 42 MiB). Mỗi bài có `run_report_*.json` đi kèm, ghi sha256, tham số xuất, phiên bản thư viện và điểm.

## 7. Kết quả tự chấm (bộ chấm nhúng trong notebook, mask mAP@[.5:.95] × 100)

| Bài | VN val (339) | Mapillary val (300) | Ghi chú |
|---|---|---|---|
| epoch 6 | 36,22 | – | |
| epoch 17 | 42,51 | – | |
| **final (epoch 40)** | 47,46 | **26,30** | **Đã nộp: public 58,66** |
| ft_e1 | 46,67 | 24,48 | |
| ft | 46,78 | 25,25 | |
| soup2 | 47,48 | 25,60 | |
| soup6 | **47,49** | 25,57 | |
| ft2 | – | – | Chưa chấm |
| best.pt (cloud, epoch 0) | 14,44 | 13,33 (500 ảnh) | Loại |

Điểm từng lớp của `final` trên VN val:

| Car | Bus | Truck | Other | Moto | Motorcyclist | Bicycle | Cyclist | Pedestrian | Sign | Light |
|---|---|---|---|---|---|---|---|---|---|---|
| 63,5 | 69,0 | 69,3 | 0,0* | 30,6 | 62,6 | 34,0 | 35,7 | 34,5 | 71,2 | 51,5 |

\* VN val chỉ có 1 nhãn Other vehicle. Trên Mapillary val, lớp này đạt 8,9.

Điểm public dùng công thức 100 × √mask mAP@50. Bản final đạt **58,66**, thấp hơn √mAP50 tự chấm (82,7 trên VN val, 68,9 trên Mapillary val).

## 8. Bài học

1. **Dữ liệu đúng bối cảnh quan trọng hơn số lượng.** Bỏ khoảng 5.000 ảnh chỉ có Car/Sign không làm giảm điểm, mà còn giúp train được gấp đôi số epoch.
2. **Nhãn nháp tự động (YOLO11x + SAM2) đủ dùng** để thêm giao thông Việt Nam, nhưng có lỗi hệ thống (áo mưa, xe đỗ). Cần duyệt bằng mắt, và đã chuẩn bị gói CVAT (`tools/make_cvat_package.py`) để sửa.
3. **Val tự làm chỉ dùng để so sánh tương đối.** Điểm test thật thấp hơn cả Mapillary val, vì nhãn nháp và ảnh val khác phân phối với bộ test.
4. **Fine-tune ngắn và model soup không vượt được bản train đủ 40 epoch** trong thời gian còn lại.
5. **Luôn chấm trước khi nộp.** Tệp `best.pt` tải từ cloud lúc 10:42 là checkpoint epoch 0 (13,60 điểm). Nhờ chấm thử nên đã không nộp nhầm.

## 9. Tái lập

```bash
python tools/convert_mapillary.py          # → dataset_yolo
python tools/pseudo_label_vn.py            # → dataset_vn
python tools/build_fast.py                 # → dataset_fast
python tools/train.py --out dataset_fast --skip-build --vn-repeat 3 --rare-repeat 1 --hours 9.5 --batch 8 --workers 4 --name fast --no-val
python tools/export_submission.py runs/fast/weights/last.pt   # → submission.zip + run_report.json
python tools/rescore.py <các zip>          # chấm lại bằng bộ chấm của notebook
```
