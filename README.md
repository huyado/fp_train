# Train

Thư mục này dùng để huấn luyện, đánh giá và mô phỏng mô hình nhận dạng hành động người từ dữ liệu keypoint đã trích xuất bằng MediaPipe Pose.

Mô hình chính sử dụng chuỗi frame keypoint làm đầu vào, tạo đặc trưng theo cửa sổ thời gian, sau đó huấn luyện mạng BiLSTM để phân loại 7 hành động.

## Cấu trúc thư mục

```text
train/
├── configs/
│   ├── base_config.py
│   ├── final_config.py
│   ├── isoluted.py
│   ├── continuous.py
│   ├── mo_phong.py
│   ├── overlap.py
│   └── exp_*.py
├── data/
│   ├── csv_dataset/
│   └── domain_split/
├── scripts/
│   ├── train_wconfig.py
│   ├── test_isoluted_wconfig.py
│   ├── test_continuous_wconfig.py
│   └── mo_phong_wconfig.py
├── tools/
│   ├── overlap_score_wconfig.py
│   └── canh_bao_te_nga.wav
├── models/
├── experiments/
└── results/
```

## Nhãn hành động

| Label | Class |
|---:|---|
| 0 | walking |
| 1 | standing |
| 2 | standing up |
| 3 | sitting |
| 4 | sitting down |
| 5 | lying |
| 6 | falling / fall |

## Yêu cầu thư viện

Cài các thư viện Python cần thiết:

```bash
pip install numpy pandas matplotlib scikit-learn tensorflow opencv-python mediapipe
```

Nếu chạy mô phỏng realtime có âm thanh cảnh báo trên Windows, có thể cần thêm thư viện âm thanh tùy theo môi trường chạy.

## Dữ liệu đầu vào

Các file CSV đầu vào là dữ liệu keypoint đã được trích xuất từ video. Mỗi dòng tương ứng với một frame.

Định dạng CSV cần có các cột:

```text
x0, y0, z0, ..., x32, y32, z32, label, video, class, frame
```

Trong đó:

- `x0, y0, z0, ..., x32, y32, z32`: tọa độ 33 landmark cơ thể.
- `label`: nhãn số của hành động.
- `video`: tên video nguồn.
- `class`: tên lớp hành động.
- `frame`: chỉ số frame trong video.

Các file dữ liệu đang được đặt trong:

```text
data/csv_dataset/
data/domain_split/
```

## Cấu hình

Các script chính đều nhận tham số `--config`. Config là đường dẫn module Python, ví dụ:

```bash
--config configs.final_config
```

File `configs/base_config.py` chứa cấu hình nền, gồm đường dẫn dữ liệu, số lớp, kích thước cửa sổ, kiểu đặc trưng, tham số mô hình và tham số huấn luyện.

File `configs/final_config.py` là cấu hình chính cho mô hình cuối cùng.

Một số config quan trọng:

- `configs.final_config`: huấn luyện mô hình chính.
- `configs.isoluted`: đánh giá trên dữ liệu isolated.
- `configs.continuous`: đánh giá trên dữ liệu continuous.
- `configs.mo_phong`: chạy mô phỏng realtime bằng camera.
- `configs.overlap`: tính overlap score giữa segment dự đoán và ground truth.

Trước khi chạy, cần kiểm tra lại các đường dẫn trong config như `train_csv`, `test_csv`, `csv_path`, `model_path`, `output_dir`, `base_output_dir`.

## Kiểu đặc trưng

Mỗi frame ban đầu có 99 giá trị từ 33 landmark, mỗi landmark gồm `x`, `y`, `z`.

Các kiểu đặc trưng được hỗ trợ:

| feature_type | input_dim | Ý nghĩa |
|---|---:|---|
| `pose_only` | 99 | Chỉ dùng tọa độ pose |
| `pose_velocity` | 198 | Pose + vận tốc |
| `pose_acceleration` | 198 | Pose + gia tốc |
| `pose_velocity_acceleration` | 297 | Pose + vận tốc + gia tốc |

Nếu bật `use_normalization=True`, pose sẽ được chuẩn hóa theo tâm hông và scale theo khoảng cách vai hoặc hông tùy `scale_type`.

## Huấn luyện mô hình

Chạy từ thư mục `train`:

```bash
python scripts/train_wconfig.py --config configs.final_config
```

Script sẽ:

- Đọc dữ liệu train/test từ config.
- Tạo chuỗi frame theo `window_size` và `stride`.
- Bỏ các window chứa nhiều video hoặc nhiều nhãn khác nhau.
- Huấn luyện mô hình BiLSTM.
- Lưu model, classification report, confusion matrix, training history và biểu đồ huấn luyện nếu được bật trong config.

Kết quả được lưu vào `output_dir` trong config, ví dụ:

```text
experiments/domain_split/model_DVFHAR_HUYHAR/
```

## Đánh giá trên dữ liệu isolated

Chạy:

```bash
python scripts/test_isoluted_wconfig.py --config configs.isoluted
```

Script sẽ:

- Đọc file test CSV.
- Tạo sequence theo từng video.
- Load model đã huấn luyện.
- Dự đoán nhãn cho từng sequence.
- Lưu classification report, confusion matrix và file dự đoán.

Kết quả thường nằm trong:

```text
results/isolated_evaluation/
```

## Đánh giá trên dữ liệu continuous

Chạy:

```bash
python scripts/test_continuous_wconfig.py --config configs.continuous
```

Script sẽ:

- Đọc CSV continuous test.
- Tạo cửa sổ trượt liên tục theo frame.
- Dự đoán nhãn cho từng window.
- Làm mượt kết quả nếu bật `use_smoothing`.
- Gộp các frame liên tiếp thành segment hành động.
- Lưu frame prediction, segment prediction, classification report và confusion matrix.

Kết quả thường nằm trong:

```text
results/continuous_evalution/
results/outputs/
```

## Tính overlap score

Chạy:

```bash
python tools/overlap_score_wconfig.py --config configs.overlap
```

Script này so sánh segment ground truth và segment dự đoán. Các file đầu vào được khai báo trong config:

```text
gt_file
pred_file
```

Kết quả gồm overlap score và chi tiết segment match, thường được lưu trong:

```text
results/overlap/
```

## Chạy mô phỏng realtime

Chạy:

```bash
python scripts/mo_phong_wconfig.py --config configs.mo_phong
```

Script sẽ mở camera, chạy MediaPipe Pose, tạo chuỗi keypoint realtime, dự đoán hành động bằng model đã huấn luyện và lưu kết quả nếu được bật trong config.

Các kết quả realtime có thể gồm:

- Video output.
- File dự đoán theo frame.
- File segment hành động.
- File segment đã làm sạch.

Kết quả thường nằm trong:

```text
results/realtime/
```

## Output chính

Các output quan trọng gồm:

- `model.keras`: mô hình đã huấn luyện.
- `training_history.csv`: lịch sử huấn luyện.
- `classification_report.txt`: báo cáo precision, recall, f1-score.
- `confusion_matrix.png`: ma trận nhầm lẫn.
- `isolated_predictions.csv`: dự đoán trên isolated test.
- `continuous_frame_predictions.csv`: dự đoán theo frame/window trên continuous test.
- `continuous_prediction_segments.csv`: segment dự đoán.
- `continuous_groundtruth_segments.csv`: segment ground truth.
- `overlap_score_result.csv`: kết quả overlap score.

## Quy trình chạy đề xuất

```bash
python scripts/train_wconfig.py --config configs.final_config
python scripts/test_isoluted_wconfig.py --config configs.isoluted
python scripts/test_continuous_wconfig.py --config configs.continuous
python tools/overlap_score_wconfig.py --config configs.overlap
```

Nếu cần chạy thử realtime:

```bash
python scripts/mo_phong_wconfig.py --config configs.mo_phong
```

## Lưu ý

- Các config hiện dùng nhiều đường dẫn tuyệt đối theo máy local. Khi chuyển sang máy khác cần sửa lại đường dẫn trong `configs/*.py`.
- Cần đảm bảo `feature_type` và `input_dim` khớp nhau. Ví dụ `pose_velocity_acceleration` phải đi với `input_dim=297`.
- Cần đảm bảo `window_size` trong config đánh giá giống với lúc huấn luyện model.
- Không nên để dữ liệu từ cùng một video xuất hiện đồng thời ở train và test.
- Thư mục `venv/`, `__pycache__/`, file model lớn và output thử nghiệm nên được cân nhắc trước khi đưa lên GitHub.
