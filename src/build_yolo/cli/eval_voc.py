import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader

from build_yolo.data.voc import VocImageDataset, load_voc_ground_truth
from build_yolo.data.voc_yolo import VOC_CLASSES
from build_yolo.inference import decode_predictions, draw_labeled_box, load_model
from build_yolo.metrics import corner_iou, evaluate_class, index_predictions_by_image
from build_yolo.utils import auto_device


def collect_predictions(model, loader, device, args):
    predictions_by_class = defaultdict(list)
    model.eval()
    with torch.no_grad():
        for batch_index, batch in enumerate(loader, start=1):
            images = batch["image"].to(device, non_blocking=True)
            outputs = model(images)

            for item_index in range(images.shape[0]):
                image_id = batch["image_id"][item_index]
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
                    predictions_by_class[box["class_id"]].append(
                        {
                            "image_id": image_id,
                            "bbox": [float(value) for value in box["corners"]],
                            "score": float(box["score"]),
                        }
                    )

            if args.log_every and batch_index % args.log_every == 0:
                print(f"processed_batches={batch_index}/{len(loader)}", flush=True)
    return predictions_by_class


def evaluate_predictions(predictions, gt_by_image_class, args):
    per_class = {}
    aps = []
    for class_id, class_name in enumerate(VOC_CLASSES):
        metrics = evaluate_class(
            predictions,
            gt_by_image_class,
            class_id,
            args.iou_threshold,
            args.use_2007_metric,
        )
        per_class[class_name] = metrics
        if metrics["ap"] is not None:
            aps.append(metrics["ap"])
    return {
        "mAP": sum(aps) / len(aps) if aps else 0.0,
        "per_class": per_class,
    }


def summarize_metrics(metrics):
    class_metrics = metrics["per_class"]
    total_tp = sum(item["tp"] for item in class_metrics.values())
    total_fp = sum(item["fp"] for item in class_metrics.values())
    total_gt = sum(item["num_gt"] for item in class_metrics.values())
    precision = total_tp / max(total_tp + total_fp, 1)
    recall = total_tp / max(total_gt, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "mAP@0.50": metrics["mAP"],
        "precision@threshold": precision,
        "recall@threshold": recall,
        "f1@threshold": f1,
        "tp@0.50": total_tp,
        "fp@0.50": total_fp,
        "gt": total_gt,
    }


def save_evaluation_samples(
    voc_root,
    image_ids,
    predictions_by_class,
    gt_by_image_class,
    output_dir,
    max_samples,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_by_image = index_predictions_by_image(predictions_by_class)
    font = ImageFont.load_default()
    saved = 0

    for image_id in image_ids:
        image_predictions = predictions_by_image.get(image_id, [])
        image_gt = gt_by_image_class.get(image_id, {})
        if not image_predictions and not image_gt:
            continue

        gt_copy = {
            class_id: [{"bbox": box["bbox"], "used": False} for box in boxes]
            for class_id, boxes in image_gt.items()
        }
        image = Image.open(Path(voc_root) / "JPEGImages" / f"{image_id}.jpg").convert("RGB")
        draw = ImageDraw.Draw(image)

        for prediction in sorted(
            image_predictions, key=lambda item: item["score"], reverse=True
        ):
            class_id = prediction["class_id"]
            best_iou = 0.0
            best_gt = None
            for candidate in gt_copy.get(class_id, []):
                iou = corner_iou(prediction["bbox"], candidate["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_gt = candidate

            is_tp = best_iou >= 0.5 and best_gt is not None and not best_gt["used"]
            if is_tp:
                best_gt["used"] = True
            prefix = "TP" if is_tp else "FP"
            color = "#2ca02c" if is_tp else "#d62728"
            label = f"{prefix} {VOC_CLASSES[class_id]} {prediction['score']:.2f}"
            draw_labeled_box(draw, prediction["bbox"], label, color, font)

        for class_id, boxes in gt_copy.items():
            for box in boxes:
                if box["used"]:
                    continue
                draw_labeled_box(draw, box["bbox"], f"FN {VOC_CLASSES[class_id]}", "#ffbf00", font)

        image.save(output_dir / f"{image_id}.jpg")
        saved += 1
        if saved >= max_samples:
            break
    return saved


def write_reports(output_dir, metrics, summary, stats, args):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "args": vars(args),
        "dataset_stats": stats,
        "summary": summary,
        "metrics": metrics,
    }
    json_path = output_dir / "voc2007_test_metrics.json"
    with json_path.open("w") as file:
        json.dump(report, file, indent=2)

    csv_path = output_dir / "voc2007_test_per_class.csv"
    with csv_path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["class", "ap50", "precision50", "recall50", "f1_50", "gt", "predictions"])
        for class_name, item in metrics["per_class"].items():
            writer.writerow(
                [
                    class_name,
                    "" if item["ap"] is None else f"{item['ap']:.6f}",
                    f"{item['precision']:.6f}",
                    f"{item['recall']:.6f}",
                    f"{item['f1']:.6f}",
                    item["num_gt"],
                    item["num_predictions"],
                ]
            )

    summary_path = output_dir / "voc2007_test_summary.txt"
    with summary_path.open("w") as file:
        file.write("PASCAL VOC 2007 test evaluation\n")
        file.write(f"checkpoint: {args.checkpoint}\n")
        file.write(f"images: {stats['images']}\n")
        file.write(f"kept_annotations: {stats['kept_annotations']}\n")
        file.write(f"metric: {'VOC2007 11-point AP' if args.use_2007_metric else 'continuous AP'}\n")
        for key, value in summary.items():
            file.write(
                f"{key}: {value:.6f}\n"
                if isinstance(value, float)
                else f"{key}: {value}\n"
            )
    return json_path, csv_path, summary_path


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate YOLOv1 checkpoint on PASCAL VOC 2007 test.")
    parser.add_argument("--voc-root", default="data/VOCdevkit/VOC2007")
    parser.add_argument("--image-set", default="test")
    parser.add_argument("--checkpoint", default="model/detector.pth")
    parser.add_argument("--output-dir", default="reports/voc2007_test")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=448)
    parser.add_argument("--score-threshold", type=float, default=0.001)
    parser.add_argument("--nms-threshold", type=float, default=0.5)
    parser.add_argument("--max-boxes", type=int, default=100)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--use-2007-metric", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--keep-difficult", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--save-samples", default=None)
    parser.add_argument("--num-samples", type=int, default=12)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--S", type=int, default=7)
    parser.add_argument("--B", type=int, default=2)
    parser.add_argument("--C", type=int, default=20)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.B != 2:
        raise ValueError("The current decoder expects B=2.")
    if args.C != len(VOC_CLASSES):
        raise ValueError(f"The current VOC class list expects C={len(VOC_CLASSES)}.")

    image_ids, gt_by_image_class, stats = load_voc_ground_truth(
        args.voc_root,
        image_set=args.image_set,
        keep_difficult=args.keep_difficult,
        limit=args.limit,
    )
    device = auto_device(args.device)
    dataset = VocImageDataset(args.voc_root, image_ids, args.image_size)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    print(f"device: {device}", flush=True)
    print(f"images: {len(dataset)}", flush=True)
    print(f"kept_annotations: {stats['kept_annotations']}", flush=True)
    print(
        f"metric: {'VOC2007 11-point AP' if args.use_2007_metric else 'continuous AP'}",
        flush=True,
    )

    model = load_model(args.checkpoint, device, args.S, args.B, args.C)
    predictions = collect_predictions(model, loader, device, args)
    metrics = evaluate_predictions(predictions, gt_by_image_class, args)
    summary = summarize_metrics(metrics)
    json_path, csv_path, summary_path = write_reports(
        args.output_dir, metrics, summary, stats, args
    )
    if args.save_samples:
        saved = save_evaluation_samples(
            args.voc_root,
            image_ids,
            predictions,
            gt_by_image_class,
            args.save_samples,
            args.num_samples,
        )
        print(f"saved_sample_images: {saved}", flush=True)

    print(f"mAP@0.50: {summary['mAP@0.50']:.6f}", flush=True)
    print(f"precision@threshold: {summary['precision@threshold']:.6f}", flush=True)
    print(f"recall@threshold: {summary['recall@threshold']:.6f}", flush=True)
    print(f"f1@threshold: {summary['f1@threshold']:.6f}", flush=True)
    print(f"saved: {json_path}", flush=True)
    print(f"saved: {csv_path}", flush=True)
    print(f"saved: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
