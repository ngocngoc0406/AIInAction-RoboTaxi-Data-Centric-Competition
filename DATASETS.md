# Bộ dữ liệu công khai đã dùng

## Mapillary Vistas Dataset v2.0 (Research edition)

| Mục | Giá trị |
|---|---|
| Tên | Mapillary Vistas Dataset v2.0 |
| Nguồn | https://www.mapillary.com/dataset/vistas |
| Giấy phép | Mapillary Vistas Research Use License (chỉ dùng cho nghiên cứu, phi thương mại) |
| Số ảnh đã dùng | 18.000 (train) + 2.000 (val) = 20.000 |
| Nhãn gốc dùng | `v2.0/instances` (PNG 16-bit, giá trị = lớp×256 + instance, chỉ phủ phần nhìn thấy, không chồng nhau) |
| Script chuyển đổi | `tools/convert_mapillary.py` |

## Ánh xạ về 11 lớp

| Lớp cuộc thi | Lớp Mapillary v2.0 |
|---|---|
| 0 Car | `object--vehicle--car` |
| 1 Bus | `object--vehicle--bus` |
| 2 Truck | `object--vehicle--truck` |
| 3 Other vehicle | `object--vehicle--other-vehicle`, `--trailer`, `--caravan`, `--on-rails` (+ người lái gộp vào nếu có) |
| 4 Motorcycle | `object--vehicle--motorcycle` không có người lái chạm vào |
| 5 Motorcyclist | `object--vehicle--motorcycle` + mọi `human--rider--*` chạm vào xe, gộp thành một mask; `human--rider--motorcyclist` không tìm thấy xe thì giữ riêng |
| 6 Bicycle | `object--vehicle--bicycle` không có người lái |
| 7 Cyclist | `object--vehicle--bicycle` + người lái gộp; `human--rider--bicyclist` không tìm thấy xe thì giữ riêng |
| 8 Pedestrian | `human--person--individual` |
| 9 Sign | `object--traffic-sign--{front, back, direction-front, direction-back, information-parking, temporary-front, temporary-back}` |
| 10 Traffic light | `object--traffic-light--*` (6 loại) |

Không dùng: `object--sign--*` (biển quảng cáo, biển cửa hàng), `object--vehicle--wheeled-slow` (xe đẩy, xe lăn), `object--vehicle--boat`, `object--traffic-sign--ambiguous`, động vật.

## Quy tắc xử lý (theo hướng dẫn gán nhãn)

- Ghép người lái với xe: nới rộng mask người lái khoảng 0,6% cạnh dài ảnh, gán người lái vào xe 2 bánh hoặc xe khác có nhiều pixel tiếp xúc nhất (ít nhất 10 px).
- Bỏ đối tượng có cạnh ngắn của hộp bao nhìn thấy < 1,25% cạnh dài ảnh.
- Mask nhiều mảnh (bị che bởi cột, người phía trước) được nối thành một polygon bằng cầu nối rộng 0 px, nên vẫn là một instance.
- Vùng `vehicle-group`, `person-group`, `traffic-sign--ambiguous` (đám đông không tách được) được tô xám (114) để mô hình không học chúng thành nền.
- Ảnh thu nhỏ về cạnh dài 1280 px, JPEG chất lượng 92.

## Thống kê sau chuyển đổi (train + val)

| Lớp | Số mask |
|---|---|
| Car | 100.319 |
| Bus | 3.958 |
| Truck | 5.993 |
| Other vehicle | 1.916 |
| Motorcycle | 2.302 |
| Motorcyclist | 2.183 |
| Bicycle | 2.821 |
| Cyclist | 2.410 |
| Pedestrian | 25.835 |
| Sign | 56.255 |
| Traffic light | 26.524 |

## Traffic-sign-detection-VietNam (ảnh đường phố Việt Nam)

| Mục | Giá trị |
|---|---|
| Tên | Traffic-sign-detection-VietNam |
| Nguồn | Hugging Face: `star092304/Traffic-sign-detection-VietNam` |
| Giấy phép | Trang dataset ghi CC-BY-4.0; README có huy hiệu CC BY-NC. Nhóm dùng theo điều kiện chặt hơn (phi thương mại, ghi nguồn) |
| Nhãn gốc | Chỉ có hộp bao biển báo (YOLO detect), không có mask, không có xe/người |
| Số ảnh gốc | 2.709 train + 339 val + 339 test |
| Số ảnh giữ lại sau lọc trùng | 2.479 train + 339 val + 338 test; test gộp vào train, tổng 2.817 train + 339 val |
| Script | `tools/pseudo_label_vn.py` (log: `pseudo_label_vn.log`) |

### Cách tạo nhãn 11 lớp (nhãn nháp tự động)

1. **Phát hiện đối tượng:** YOLO11x-seg (COCO) chạy ở imgsz 960. Ánh xạ: car→Car, bus→Bus, truck→Truck, train→Other vehicle, motorcycle→Motorcycle, bicycle→Bicycle, person→Pedestrian, traffic light→Traffic light. Ngưỡng conf: 0,30 cho xe 2 bánh; 0,35 cho Car/Pedestrian/Traffic light; 0,40 cho Bus/Truck; 0,50 cho Other vehicle.
2. **Biển báo:** lấy từ hộp bao gốc của dataset (nhãn người làm).
3. **Mask:** SAM2.1-B nhận hộp bao làm prompt, xử lý 24 hộp mỗi lượt.
4. **Gộp người lái:** người có hộp chồng ngang ≥ 50% với xe 2 bánh, chân nằm trong vùng xe và tâm cao hơn tâm xe thì gộp với xe thành Motorcyclist/Cyclist (một mask). Xe 2 bánh conf thấp (dưới ngưỡng) vẫn được dùng để ghép. Người không ghép được xe nhưng dáng rộng (w/h ≥ 0,55) ở nửa dưới ảnh được coi là Motorcyclist (trường hợp áo mưa che xe).
5. **Không chồng nhau:** pixel trùng thuộc về đối tượng gần camera hơn (đáy hộp thấp hơn), đúng quy tắc chỉ gán phần nhìn thấy.
6. **Lọc:** bỏ đối tượng có cạnh ngắn < 1,25% cạnh dài ảnh; bỏ ảnh gần trùng (dhash, khoảng cách Hamming ≤ 12) và lấy 1/3 khung hình liên tiếp.
7. **Duyệt nhãn:** kiểm tra mẫu bằng mắt, sửa luật gộp người lái sau khi thấy lỗi người mặc áo mưa bị gán Pedestrian.

Thống kê mask sau khi gán (cả train + val):

| Lớp | Số mask |
|---|---|
| Car | 3.617 |
| Bus | 318 |
| Truck | 1.045 |
| Other vehicle | 4 |
| Motorcycle | 1.933 |
| Motorcyclist | 7.348 |
| Bicycle | 70 |
| Cyclist | 259 |
| Pedestrian | 1.647 |
| Sign | 5.752 |
| Traffic light | 390 |

Mô hình dùng để gán nhãn nháp: YOLO11x-seg (Ultralytics, AGPL-3.0) và SAM 2.1 (Meta, Apache-2.0). Chúng chỉ dùng để tạo nhãn, không nằm trong bài nộp.

## Tập huấn luyện cuối cùng (`dataset_fast`, ảnh cạnh dài 640 px)

Script: `tools/build_fast.py` (seed 0), `tools/train.py`.

| Phần | Số ảnh |
|---|---|
| Mapillary train có lớp hiếm/khó (Bus, Truck, Other, xe 2 bánh, người) | 11.107 |
| Mapillary train không có đối tượng (ảnh nền) | 434 |
| Mapillary train chỉ có Car/Sign/Light (lấy ngẫu nhiên) | 1.500 |
| Mapillary train chỉ có Car/Sign/Light bị bỏ | 4.959 |
| VN train (bỏ 652 ảnh chỉ có biển báo cận cảnh) | 2.165 |
| **Tổng train** | **15.206** |
| Val: toàn bộ VN val + 500 ảnh Mapillary val | 839 |

Khi huấn luyện, ảnh VN được lặp 3 lần trong danh sách train (`--vn-repeat 3`) để mô hình thích nghi với giao thông Việt Nam (nhiều xe máy, áo mưa, biển báo VN).
