def corner_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter_area
    if union <= 0:
        return 0.0
    return inter_area / union


def voc_ap_2007(precisions, recalls):
    ap = 0.0
    for threshold in [value / 10 for value in range(11)]:
        precision_at_recall = [
            precision for precision, recall in zip(precisions, recalls) if recall >= threshold
        ]
        ap += max(precision_at_recall) if precision_at_recall else 0.0
    return ap / 11


def voc_ap_continuous(precisions, recalls):
    if not precisions:
        return 0.0
    mpre = [0.0, *precisions, 0.0]
    mrec = [0.0, *recalls, 1.0]
    for index in range(len(mpre) - 2, -1, -1):
        mpre[index] = max(mpre[index], mpre[index + 1])

    ap = 0.0
    for index in range(1, len(mrec)):
        if mrec[index] != mrec[index - 1]:
            ap += (mrec[index] - mrec[index - 1]) * mpre[index]
    return ap


def reset_ground_truth_usage(gt_by_image_class):
    for by_class in gt_by_image_class.values():
        for boxes in by_class.values():
            for box in boxes:
                box["used"] = False


def evaluate_class(
    predictions,
    gt_by_image_class,
    class_id,
    iou_threshold,
    use_2007_metric=True,
):
    reset_ground_truth_usage(gt_by_image_class)
    class_predictions = sorted(
        predictions.get(class_id, []), key=lambda item: item["score"], reverse=True
    )
    total_ground_truth = sum(
        len(by_class.get(class_id, [])) for by_class in gt_by_image_class.values()
    )
    if total_ground_truth == 0:
        return {
            "ap": None,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "tp": 0,
            "fp": len(class_predictions),
            "num_gt": 0,
            "num_predictions": len(class_predictions),
        }

    true_positives = []
    false_positives = []
    for prediction in class_predictions:
        candidates = gt_by_image_class.get(prediction["image_id"], {}).get(class_id, [])
        best_iou = 0.0
        best_candidate = None
        for candidate in candidates:
            iou = corner_iou(prediction["bbox"], candidate["bbox"])
            if iou > best_iou:
                best_iou = iou
                best_candidate = candidate

        if (
            best_iou >= iou_threshold
            and best_candidate is not None
            and not best_candidate["used"]
        ):
            best_candidate["used"] = True
            true_positives.append(1)
            false_positives.append(0)
        else:
            true_positives.append(0)
            false_positives.append(1)

    tp_cumsum = []
    fp_cumsum = []
    running_tp = 0
    running_fp = 0
    for tp, fp in zip(true_positives, false_positives):
        running_tp += tp
        running_fp += fp
        tp_cumsum.append(running_tp)
        fp_cumsum.append(running_fp)

    precisions = [tp / max(tp + fp, 1) for tp, fp in zip(tp_cumsum, fp_cumsum)]
    recalls = [tp / total_ground_truth for tp in tp_cumsum]
    ap = (
        voc_ap_2007(precisions, recalls)
        if use_2007_metric
        else voc_ap_continuous(precisions, recalls)
    )

    tp_total = tp_cumsum[-1] if tp_cumsum else 0
    fp_total = fp_cumsum[-1] if fp_cumsum else 0
    precision = tp_total / max(tp_total + fp_total, 1)
    recall = tp_total / total_ground_truth
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "ap": ap,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp_total,
        "fp": fp_total,
        "num_gt": total_ground_truth,
        "num_predictions": len(class_predictions),
    }


def index_predictions_by_image(predictions_by_class):
    by_image = {}
    for class_id, predictions in predictions_by_class.items():
        for prediction in predictions:
            item = dict(prediction)
            item.setdefault("class_id", class_id)
            by_image.setdefault(item["image_id"], []).append(item)
    return by_image

