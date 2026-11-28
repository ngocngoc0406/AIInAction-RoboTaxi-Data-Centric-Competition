# AIInAction RoboTaxi Data-Centric Competition – Đội 48

Phân đoạn instance 11 lớp giao thông (Car, Bus, Truck, Other vehicle, Motorcycle, Motorcyclist, Bicycle, Cyclist,
Pedestrian, Sign, Traffic light) với mô hình cố định **YOLO26n-seg, imgsz 640**. Đội tập trung cải thiện dữ liệu.

## Quy trình
1. **Thu thập**: Mapillary Vistas v2.0 (20.000 ảnh) + Traffic-sign-detection-VietNam (Hugging Face, ~3.100 ảnh VN).
2. **Gán nhãn**: chuyển nhãn Mapillary về 11 lớp (`tools/convert_mapillary.py`); ảnh VN gán nhãn nháp bằng
   YOLO11x-seg + SAM2, gộp người lái với xe (`tools/pseudo_label_vn.py`).
3. **Chọn lọc**: bỏ ảnh ít giá trị, còn 15.206 ảnh train, ảnh VN lặp x3 (`tools/build_fast.py`).
4. **Huấn luyện**: `tools/train.py` (40 epoch, seed 0), fine-tune / soup: `tools/finetune.py`, `tools/soup.py`.
5. **Xuất bài**: `tools/export_submission.py` dùng chính mã của `train_and_export.ipynb` (export ONNX, self-check, đóng gói, chấm).

Chi tiết dữ liệu, giấy phép, ánh xạ lớp: [DATASETS.md](DATASETS.md). Quy trình: [QUY_TRINH.md](QUY_TRINH.md).
Kết quả huấn luyện: [TRAINING_REPORT.md](TRAINING_REPORT.md), `runs/*/results.csv`, `submissions/run_report_*.json`.

## Kết quả tự chấm (mask mAP@[.5:.95] x 100, VN val nhãn nháp)
| Bài | Điểm |
|---|---|
| epoch 6 | 36,2 |
| epoch 17 | 42,5 |
| final (epoch 40) | 47,5 |

## Không có trong repo
Dữ liệu ảnh/nhãn (Mapillary Vistas: CC BY-NC-SA, không phân phối lại; tải từ nguồn gốc rồi chạy lại các script),
weights teacher (`yolo11x-seg.pt`, `sam2.1_b.pt`, tự tải qua Ultralytics), checkpoint từng epoch.
