## Predict bằng file picker

Chạy lệnh sau để mở filesystem manager, chọn ảnh, predict và hiện kết quả:

```bash
./predict_image.sh
```

Hoặc dùng `make`:

```bash
make predict
```

Script `.sh` sẽ chọn ảnh bằng filesystem manager, truyền ảnh đó cho predict CLI, lưu mỗi kết quả thành một file riêng theo thời gian trong `outputs/`, thông báo khi predict xong, rồi mở ảnh bằng ứng dụng xem ảnh mặc định của hệ điều hành.

Kết quả mặc định được lưu tại:

```text
outputs/prediction.jpg
```

Nếu muốn tự truyền đường dẫn ảnh, dùng:

```bash
make predict-file IMAGE=path/to/image.jpg
```

Hoặc chạy trực tiếp:

```bash
PYTHONPATH=src uv run python -m build_yolo.cli.predict --image path/to/image.jpg
```

Nếu muốn truyền thêm tham số cho predict CLI:

```bash
make predict ARGS="--device cpu --threshold 0.1"
```

Nếu muốn debug box tốt nhất kể cả khi confidence thấp, thêm:

```bash
make predict ARGS="--always-draw-best"
```

Predict CLI chỉ nhận ảnh qua `--image`; nếu muốn chọn ảnh bằng giao diện, dùng `./predict_image.sh` hoặc `make predict`.

Nếu hệ thống báo thiếu `tkinter` trên Ubuntu/Debian, cài thêm:

```bash
sudo apt install python3-tk
```

## Train

Train với toàn bộ file `train.csv`:

```bash
PYTHONPATH=src uv run python -m build_yolo.cli.train --data-dir data/pascalvoc-yolo-full --csv-file train.csv --epochs 50 --batch-size 16 --device cuda
```

Nếu chỉ muốn smoke test nhanh:

```bash
PYTHONPATH=src uv run python -m build_yolo.cli.train --data-dir data/pascalvoc-yolo-full --csv-file 100examples.csv --limit 100 --epochs 1
```

## Evaluate trên COCO val2017

Model hiện train theo 20 lớp Pascal VOC. Module `build_yolo.cli.eval_coco` đánh giá checkpoint trên COCO val2017 bằng cách chỉ giữ các lớp COCO tương ứng với VOC, ví dụ `airplane -> aeroplane`, `motorcycle -> motorbike`, `couch -> sofa`, `tv -> tvmonitor`.

Cấu trúc dữ liệu mặc định:

```text
data/coco/
  annotations/instances_val2017.json
  val2017/*.jpg
```

Smoke test nhanh:

```bash
make eval-coco ARGS="--limit 100 --device cpu"
```

Nếu muốn lưu ảnh minh họa TP/FP/FN:

```bash
make eval-coco ARGS="--limit 100 --device cpu --save-samples outputs/eval_samples"
```

Chạy full validation set:

```bash
make eval-coco ARGS="--checkpoint model/detector.pth --device cuda --batch-size 16"
```

Kết quả được lưu trong `reports/`:

```text
reports/coco_val2017_metrics.json
reports/coco_val2017_per_class.csv
reports/coco_val2017_summary.txt
```

## Evaluate giống YOLOv1 gốc trên VOC2007 test

YOLOv1 gốc báo cáo benchmark chính trên PASCAL VOC 2007 test, metric mAP tại IoU 0.5 theo VOC2007 11-point AP. Module `build_yolo.cli.eval_voc` dùng cùng điều kiện metric đó.

Cấu trúc dữ liệu mặc định:

```text
data/VOCdevkit/VOC2007/
  Annotations/*.xml
  JPEGImages/*.jpg
  ImageSets/Main/test.txt
```

Chạy eval:

```bash
make eval-voc ARGS="--checkpoint model/detector.pth --device cuda --batch-size 16"
```

Kết quả được lưu trong:

```text
reports/voc2007_test/voc2007_test_summary.txt
reports/voc2007_test/voc2007_test_per_class.csv
reports/voc2007_test/voc2007_test_metrics.json
```

## Tình trạng hiện tại và vấn đề cần debug

Checkpoint hiện tại `model/detector.pth` vẫn còn yếu trên VOC2007 test. Kết quả full eval gần nhất:

```text
score_threshold=0.001
mAP@0.50: 0.086654
precision@threshold: 0.013533
recall@threshold: 0.248421
f1@threshold: 0.025668

score_threshold=0.05
mAP@0.50: 0.085105
precision@threshold: 0.080135
recall@threshold: 0.191739
f1@threshold: 0.113030
```

Triệu chứng khi predict ảnh thật:

- Model tạo nhiều box chồng lên cùng một object.
- Class dễ bị sai, ví dụ ảnh chó nhưng predict thành `person`, `bird`, hoặc class VOC khác.
- Tăng `--score-threshold` giúp giảm false positive và tăng F1, nhưng mAP vẫn thấp.

Các nghi vấn chính:

- Model/checkpoint chưa train đủ hoặc hyperparameter chưa tốt.
- Confidence calibration còn yếu: nhiều box rác có confidence đủ cao để được vẽ.
- Class head học chưa tốt, cần kiểm tra label mapping, phân bố class, và class loss.
- Object loss hiện cho confidence học theo IoU của box tốt nhất. Có thể thử biến thể cho confidence học về `1.0` ở cell có object giống một số implementation YOLOv1 phổ biến để so sánh.

Các lệnh debug nên chạy tiếp:

```bash
uv run yolo-eval-voc --checkpoint model/detector.pth --score-threshold 0.05 --save-samples outputs/eval_samples --num-samples 30
make predict ARGS="--threshold 0.3 --nms-threshold 0.4"
```

Mục tiêu debug tiếp theo là xem ảnh trong `outputs/eval_samples`: nếu box đúng vị trí nhưng class sai thì tập trung vào class loss/label mapping; nếu box lệch nhiều thì kiểm tra target encode, decode, IoU/loss box và quá trình train.

Hiện tại tôi đang lập trình từ đầu mô hình thị giác máy tính của mình với tác vụ phát hiện vật thể (Object Detection) tương tự YOLOv1. Tôi đã hoàn thiện cấu trúc mô hình rồi, bước tiếp theo tôi cần phải tạo một hàm loss tính IoU để mô hình có thể hội tụ. Mỗi ảnh được chia thành một lưới 7×7.

1. Đầu ra của mô hình (Predictions) có shape là (Batch_size, 7, 7, 30):

    Trong đó, 30 phần tử cuối cùng là dự đoán cho mỗi ô lưới:

    [0:4] (chỉ số 0, 1, 2, 3): Là tọa độ (x1,y1,w1,h1) của Box 1 (tâm x, tâm y, chiều rộng, chiều cao).

    [4]: Là điểm tự tin (Confidence) của Box 1 (nhận giá trị liên tục, hướng tới 1 nếu có vật thể, 0 nếu không).

    [5:9] (chỉ số 5, 6, 7, 8): Là tọa độ (x2,y2,w2,h2) của Box 2.

    [9]: Là điểm tự tin (Confidence) của Box 2.

    [10:30] (chỉ số 10 đến 29): Là xác suất của 20 lớp đối tượng (2 Box này dùng chung một nhãn phân lớp này).

2. Nhãn thật (Ground Truth Labels) có shape là (Batch_size, 7, 7, 25):

    [0:4] (chỉ số 0, 1, 2, 3): Là tọa độ thật (x,y,w,h) của vật thể duy nhất trong ô lưới đó.

    [4]: Khóa Objectness (bằng 1 nếu ô lưới chứa tâm vật thể, bằng 0 nếu là nền trống).

    [5:25] (chỉ số 5 đến 24): Là nhãn One-hot tương ứng với 20 lớp đối tượng.

Hãy lên kế hoạch chi tiết từng bước logic và giúp tôi lập trình hàm Loss này bằng PyTorch sao cho có tính toán IoU để chọn ra Box tốt nhất chịu trách nhiệm tối ưu nhé. Tôi muốn tự viết thuật toán tính IoU dạng Vector hóa (Vectorized) chứ không dùng vòng lặp.
