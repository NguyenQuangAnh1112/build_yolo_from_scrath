import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader

from build_yolo.data.coco import CocoImageDataset, load_coco_ground_truth
from build_yolo.data.voc_yolo import VOC_CLASSES
from build_yolo.inference import decode_predictions, load_model
from build_yolo.metrics import evaluate_class
from build_yolo.utils import auto_device


def collect_predictions(model, loader, device, args):
    predictions_by_class = defaultdict(list)
    predictions_by_image = defaultdict(list)
    model.eval()
    with torch.no_grad():
        for batch_index, batch in enumerate(loader, start=1):
            outputs = model(batch["image"].to(device, non_blocking=True))
            for item_index in range(outputs.shape[0]):
                image_id = int(batch["image_id"][item_index])
                width = int(batch["width"][item_index])
                height = int(batch["height"][item_index])
                boxes = decode_predictions(
                    outputs[item_index : item_index + 1],
                    width,
                    height,
                    S=args.S,
                    C=args.C,
                    threshold=args.score_threshold,
                    max_boxes=args.max_boxes,
                    nms_threshold=args.nms_threshold,
                    min_box_size=0.0,
                )
                for box in boxes:
                    prediction = {
                        "image_id": image_id,
                        "bbox": [float(value) for value in box["corners"]],
                        "score": float(box["score"]),
                        "class_id": int(box["class_id"]),
                    }
                    predictions_by_class[prediction["class_id"]].append(prediction)
                    predictions_by_image[image_id].append(prediction)

            if args.log_every and batch_index % args.log_every == 0:
                print(f"processed_batches={batch_index}/{len(loader)}", flush=True)
    return predictions_by_class, predictions_by_image


def draw_labeled_box(draw, bbox, label, color, font):
    x1, y1, x2, y2 = bbox
    draw.rectangle((x1, y1, x2, y2), outline=color, width=3)
    text_bbox = draw.textbbox((x1, y1), label, font=font)
    text_width = text_bbox[2] - text_bbox[0]
    text_height = text_bbox[3] - text_bbox[1]
    label_y = max(0, y1 - text_height - 4)
    draw.rectangle(
        (x1, label_y, x1 + text_width + 6, label_y + text_height + 4),
        fill=color,
    )
    draw.text((x1 + 3, label_y + 2), label, fill="black", font=font)


def draw_eval_sample(image_path, predictions, ground_truth, output_path):
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    for prediction in predictions:
        label = f"{VOC_CLASSES[prediction['class_id']]} {prediction['score']:.2f}"
        draw_labeled_box(draw, prediction["bbox"], label, "#e6194b", font)
    for class_id, boxes in ground_truth.items():
        for box in boxes:
            draw_labeled_box(draw, box["bbox"], VOC_CLASSES[class_id], "#3cb44b", font)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def evaluate_predictions(predictions_by_class, gt_by_image_class, iou_threshold):
    per_class = {}
    aps = []
    for class_id, class_name in enumerate(VOC_CLASSES):
        metrics = evaluate_class(
            predictions_by_class,
            gt_by_image_class,
            class_id,
            iou_threshold,
            use_2007_metric=True,
        )
        per_class[class_name] = metrics
        if metrics["ap"] is not None:
            aps.append(metrics["ap"])
    return {
        "mAP": sum(aps) / len(aps) if aps else 0.0,
        "per_class": per_class,
    }


def save_reports(metrics, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "coco_val2017_metrics.json").write_text(
        json.dumps(metrics, indent=2)
    )

    with (output_dir / "coco_val2017_per_class.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["class", "ap", "precision", "recall", "f1", "tp", "fp", "num_gt"])
        for class_name, values in metrics["per_class"].items():
            writer.writerow(
                [
                    class_name,
                    values["ap"],
                    values["precision"],
                    values["recall"],
                    values["f1"],
                    values["tp"],
                    values["fp"],
                    values["num_gt"],
                ]
            )

    summary = f"mAP@0.50: {metrics['mAP']:.6f}\n"
    (output_dir / "coco_val2017_summary.txt").write_text(summary)
    print(summary.strip())


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate VOC-class detector on COCO.")
    parser.add_argument("--checkpoint", default="model/detector.pth")
    parser.add_argument("--image-dir", default="data/coco/val2017")
    parser.add_argument("--annotation-file", default="data/coco/annotations/instances_val2017.json")
    parser.add_argument("--output-dir", default="reports")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--score-threshold", type=float, default=0.1)
    parser.add_argument("--nms-threshold", type=float, default=0.5)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--max-boxes", type=int, default=20)
    parser.add_argument("--image-size", type=int, default=448)
    parser.add_argument("--S", type=int, default=7)
    parser.add_argument("--B", type=int, default=2)
    parser.add_argument("--C", type=int, default=20)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--log-every", type=int, default=20)
    return parser.parse_args()


def main():
    args = parse_args()
    device = auto_device(args.device)
    images, gt_by_image_class, stats = load_coco_ground_truth(
        args.annotation_file,
        limit=args.limit,
    )
    print(f"images={stats['images']} kept_annotations={stats['kept_annotations']}")

    model = load_model(args.checkpoint, device, args.S, args.B, args.C)
    dataset = CocoImageDataset(args.image_dir, images, image_size=args.image_size)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    predictions_by_class, _ = collect_predictions(model, loader, device, args)
    metrics = evaluate_predictions(
        predictions_by_class,
        gt_by_image_class,
        args.iou_threshold,
    )
    save_reports(metrics, args.output_dir)


if __name__ == "__main__":
    main()
