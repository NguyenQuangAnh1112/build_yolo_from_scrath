from pathlib import Path

import torch
from PIL import ImageDraw, ImageFont

from build_yolo.data.voc_yolo import VOC_CLASSES
from build_yolo.metrics import corner_iou
from build_yolo.model import YOLOv1


BOX_COLORS = [
    "#e6194b",
    "#3cb44b",
    "#ffe119",
    "#4363d8",
    "#f58231",
    "#911eb4",
    "#46f0f0",
    "#f032e6",
    "#bcf60c",
    "#fabebe",
    "#008080",
    "#e6beff",
    "#9a6324",
    "#fffac8",
    "#800000",
    "#aaffc3",
    "#808000",
    "#ffd8b1",
    "#000075",
    "#808080",
]


def clamp(value, low=0.0, high=1.0):
    return max(low, min(high, float(value)))


def center_to_corners(box, image_width, image_height, min_pixels=8):
    x, y, width, height = box
    width = max(float(width), min_pixels / image_width)
    height = max(float(height), min_pixels / image_height)

    center_x = int(float(x) * image_width)
    center_y = int(float(y) * image_height)
    box_width = max(min_pixels, int(width * image_width))
    box_height = max(min_pixels, int(height * image_height))

    x1 = center_x - box_width // 2
    y1 = center_y - box_height // 2
    x2 = x1 + box_width
    y2 = y1 + box_height

    if x1 < 0:
        x2 -= x1
        x1 = 0
    if y1 < 0:
        y2 -= y1
        y1 = 0
    if x2 > image_width - 1:
        x1 -= x2 - (image_width - 1)
        x2 = image_width - 1
    if y2 > image_height - 1:
        y1 -= y2 - (image_height - 1)
        y2 = image_height - 1

    x1 = max(0, min(image_width - 1, x1))
    y1 = max(0, min(image_height - 1, y1))
    x2 = max(0, min(image_width - 1, x2))
    y2 = max(0, min(image_height - 1, y2))
    return x1, y1, x2, y2


def non_max_suppression(boxes, iou_threshold):
    kept = []
    for candidate in sorted(boxes, key=lambda item: item["score"], reverse=True):
        same_class_overlap = any(
            corner_iou(candidate["corners"], box["corners"]) > iou_threshold
            for box in kept
            if box["class_id"] == candidate["class_id"]
        )
        if not same_class_overlap:
            kept.append(candidate)
    return kept


def make_candidate(
    box,
    confidence,
    class_id,
    class_score,
    row,
    col,
    S,
    image_width,
    image_height,
    min_box_size,
):
    confidence = clamp(confidence)
    score = confidence * float(class_score)

    x_cell = clamp(box[0])
    y_cell = clamp(box[1])
    width = max(clamp(box[2]), min_box_size)
    height = max(clamp(box[3]), min_box_size)
    x = (col + x_cell) / S
    y = (row + y_cell) / S

    normalized_box = [x, y, width, height]
    return {
        "box": normalized_box,
        "corners": center_to_corners(normalized_box, image_width, image_height),
        "class_id": int(class_id),
        "score": score,
    }


def decode_predictions(
    predictions,
    image_width,
    image_height,
    S=7,
    C=20,
    threshold=0.10,
    max_boxes=20,
    nms_threshold=0.5,
    always_draw_best=False,
    min_box_size=0.18,
):
    predictions = predictions.detach().cpu()[0]
    boxes = []
    best_candidate = None

    for row in range(S):
        for col in range(S):
            cell = predictions[row, col]
            class_scores = torch.clamp(cell[10 : 10 + C], min=0.0, max=1.0)
            class_score, class_id = torch.max(class_scores, dim=0)

            for box, confidence in ((cell[0:4], cell[4]), (cell[5:9], cell[9])):
                candidate = make_candidate(
                    box,
                    confidence,
                    class_id,
                    class_score,
                    row,
                    col,
                    S,
                    image_width,
                    image_height,
                    min_box_size,
                )
                if best_candidate is None or candidate["score"] > best_candidate["score"]:
                    best_candidate = candidate
                if candidate["score"] >= threshold:
                    boxes.append(candidate)

    boxes = non_max_suppression(boxes, nms_threshold)
    if not boxes and always_draw_best and best_candidate is not None:
        boxes = [best_candidate]
    return boxes[:max_boxes]


def draw_boxes(image, boxes):
    image = image.convert("RGB").copy()
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    image_width, image_height = image.size

    for item in boxes:
        color = BOX_COLORS[item["class_id"] % len(BOX_COLORS)]
        x1, y1, x2, y2 = item.get("corners") or center_to_corners(
            item["box"], image_width, image_height
        )
        label = f"{VOC_CLASSES[item['class_id']]} {item['score']:.2f}"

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
    return image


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


def load_model(checkpoint_path, device, S, B, C):
    model = YOLOv1(split_size=S, num_boxes=B, num_classes=C).to(device)
    checkpoint = torch.load(Path(checkpoint_path), map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)
    model.eval()
    return model
