# Báo cáo huấn luyện (đội 48)

Mô hình cố định: `yolo26n-seg.pt`, imgsz 640. Máy: RTX 3050 Laptop 4 GB, RAM 16 GB, Windows.
Ultralytics 8.4.214, torch 2.7.1+cu118. Seed 0, `deterministic=True`.

## Các vòng huấn luyện

| Vòng | Dữ liệu | Thiết lập | Kết quả |
|---|---|---|---|
| 0 | `dataset_combined`: toàn bộ Mapillary (ảnh 1280 px) + VN, khoảng 31.000 ảnh mỗi epoch sau khi lặp | batch 16, sau đó 8: hết VRAM, Ultralytics tự giảm về 4; workers 10 | Dừng ở epoch 1. Mỗi epoch khoảng 25 phút; worker hết RAM (MemoryError). Không kịp hạn |
| 1 | `dataset_fast`: 15.206 ảnh 640 px (cắt bớt ảnh chỉ có Car/Sign, ảnh VN chỉ có biển báo cận cảnh), VN lặp ×3 | batch 4 (tích lũy gradient đến nbs 64), workers 4, tắt val mỗi epoch, `time=9.5` giờ, `close_mosaic=5`, `save_period=1` | Khoảng 13-15 phút mỗi epoch, 40 epoch (số epoch do `time=9.5` tự tính). Xem bảng dưới |
| 2 | `dataset_fast`, lớp hiếm lặp ×3, VN lặp ×2 | Fine-tune từ `final.pt`: SGD, lr0 0,002, tắt mosaic, 0,9 giờ (batch 8 hết VRAM, tự giảm về 4), 2 epoch | Không hơn `final` trên val (xem bảng dưới) |

## Loss huấn luyện vòng 1 (results.csv)

| Epoch | box | seg | cls |
|---|---|---|---|
| 1 | 1.780 | 2.499 | 1.895 |
| 5 | 1.855 | 2.446 | 1.600 |
| 10 | 1.770 | 2.319 | 1.477 |
| 15 | 1.730 | 2.250 | 1.413 |
| 20 | 1.696 | 2.198 | 1.365 |
| 25 | 1.652 | 2.138 | 1.316 |
| 30 | 1.613 | 2.095 | 1.273 |
| 35 | 1.595 | 2.062 | 1.237 |
| 36 | 1.502 | 1.975 | 1.154 |
| 37 | 1.498 | 1.966 | 1.145 |
| 38 | 1.486 | 1.953 | 1.132 |
| 39 | 1.478 | 1.951 | 1.125 |
| 40 | 1.470 | 1.935 | 1.117 |

Epoch 36-40 tắt mosaic (`close_mosaic=5`), nên loss giảm rõ ở đoạn cuối.

## Điểm tự chấm (bộ chấm nhúng trong notebook, mask mAP@[.5:.95] × 100)

Chấm trên VN val gồm 339 ảnh nhãn nháp. Bài cuối chấm thêm 300 ảnh Mapillary val.
Điểm chỉ dùng để so sánh tương đối giữa các bài; điểm trên web dùng nhãn chuẩn của ban tổ chức.

| Bài | Điểm (VN val) | AP50 | Car | Bus | Truck | Other | Moto | Motorcyclist | Bicycle | Cyclist | Pedestrian | Sign | Light |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| epoch 6 | 36,22 | 56,7 | 56,2 | 55,1 | 54,2 | 0,0 | 18,8 | 55,8 | 17,0 | 27,4 | 17,7 | 64,5 | 31,7 |
| epoch 17 | 42,51 | 63,4 | 61,5 | 58,5 | 65,7 | 0,0 | 25,1 | 60,7 | 23,9 | 27,9 | 29,5 | 68,8 | 46,0 |
| **cuối (epoch 40)** | **47,46** | 68,4 | 63,5 | 69,0 | 69,3 | 0,0 | 30,6 | 62,6 | 34,0 | 35,7 | 34,5 | 71,2 | 51,5 |
| fine-tune epoch 1 (`ft_e1`) | 46,67 | 66,9 | | | | | | | | | | | |
| fine-tune epoch 2 (`ft`) | 46,78 | 67,9 | | | | | | | | | | | |

Bài cuối chấm trên 300 ảnh Mapillary val: **26,30** (AP50 47,4). Ảnh Mapillary có nhiều đối tượng nhỏ ở xa nên khó hơn.

Other vehicle bằng 0 trên VN val vì tập này chỉ có 1 nhãn lớp đó; trên Mapillary val lớp này đạt 8,9.

File bài: `submissions/submission_epoch6.zip`, `submission_epoch17.zip`, `submission_final.zip`. Mỗi file có `run_report_*.json` đi kèm (sha256, tham số xuất, phiên bản thư viện, điểm).

## Vì sao cắt bớt dữ liệu

- Mỗi epoch rút từ khoảng 25 phút xuống khoảng 15 phút. Trong 9,5 giờ chạy được 40 epoch thay vì khoảng 20.
- Phần bị bỏ chủ yếu là ảnh Mapillary chỉ có Car/Sign/Traffic light. Hai lớp này vẫn còn rất nhiều mẫu (Car khoảng 100.000 mask).
- Ảnh có lớp hiếm (Bus, Truck, Other vehicle, xe 2 bánh, người lái, người đi bộ) được giữ toàn bộ.

## Tái lập

1. `python tools/convert_mapillary.py` tạo `dataset_yolo`.
2. `python tools/pseudo_label_vn.py` tạo `dataset_vn`.
3. `python tools/build_fast.py` tạo `dataset_fast`.
4. `python tools/train.py --out dataset_fast --skip-build --vn-repeat 3 --rare-repeat 1 --hours 9.5 --batch 8 --workers 4 --name fast --no-val`
5. `python tools/export_submission.py runs/fast/weights/last.pt` tạo `submission.zip` và `run_report.json`. Bước này dùng nguyên mã xuất, tự kiểm tra và đóng gói của `train_and_export.ipynb`.


## Điểm public trên website (100 × √mask mAP@50, bộ test public)

| Bài | Điểm public | √mAP50 tự chấm, VN val | √mAP50 tự chấm, Mapillary val (500 ảnh) |
|---|---|---|---|
| final | **58,66** | 82,7 | 68,9 |
| ft (fine-tune epoch 2) | chưa nộp | 82,4 | 68,7 |
| ft_e1 | chưa nộp | 81,8 | 67,4 |
| epoch 17 | chưa nộp | 79,7 | 64,7 |

Bài học: điểm test thật thấp hơn cả Mapillary val. Nhãn nháp VN và Mapillary khác ảnh và cách gán nhãn của bộ test, nên val tự làm chỉ dùng để so sánh tương đối giữa các bài.