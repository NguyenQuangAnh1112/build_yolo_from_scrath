import torch
import torch.nn as nn


def cell_to_global_boxes(boxes, S, eps=1e-6):
    """Convert YOLO cell-relative boxes to image-relative center boxes."""
    if boxes.shape[-1] != 4:
        raise ValueError("boxes must have last dimension 4")
    if boxes.shape[-3:-1] != (S, S):
        raise ValueError(f"boxes must have grid dimensions ({S}, {S})")

    device = boxes.device
    dtype = boxes.dtype
    rows = torch.arange(S, device=device, dtype=dtype).view(1, S, 1, 1)
    cols = torch.arange(S, device=device, dtype=dtype).view(1, 1, S, 1)

    x = (cols + boxes[..., 0:1]) / S
    y = (rows + boxes[..., 1:2]) / S
    width_height = boxes[..., 2:4].clamp(min=eps)
    return torch.cat((x, y, width_height), dim=-1)


def intersection_over_union(boxes_preds, boxes_labels, eps=1e-6):
    """Vectorized IoU for boxes in (x, y, w, h) center format."""
    if boxes_preds.shape[-1] != 4 or boxes_labels.shape[-1] != 4:
        raise ValueError("boxes_preds and boxes_labels must have last dimension 4")

    # Convert center-format boxes into two opposite corners of each rectangle.
    pred_x1 = boxes_preds[..., 0:1] - boxes_preds[..., 2:3] / 2
    pred_y1 = boxes_preds[..., 1:2] - boxes_preds[..., 3:4] / 2
    pred_x2 = boxes_preds[..., 0:1] + boxes_preds[..., 2:3] / 2
    pred_y2 = boxes_preds[..., 1:2] + boxes_preds[..., 3:4] / 2

    label_x1 = boxes_labels[..., 0:1] - boxes_labels[..., 2:3] / 2
    label_y1 = boxes_labels[..., 1:2] - boxes_labels[..., 3:4] / 2
    label_x2 = boxes_labels[..., 0:1] + boxes_labels[..., 2:3] / 2
    label_y2 = boxes_labels[..., 1:2] + boxes_labels[..., 3:4] / 2

    # The overlap rectangle starts at the larger top-left corner and ends at
    # the smaller bottom-right corner.
    x1 = torch.max(pred_x1, label_x1)
    y1 = torch.max(pred_y1, label_y1)
    x2 = torch.min(pred_x2, label_x2)
    y2 = torch.min(pred_y2, label_y2)

    # Negative width/height means the boxes do not overlap on that axis.
    intersection = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    pred_area = (pred_x2 - pred_x1).clamp(min=0) * (pred_y2 - pred_y1).clamp(min=0)
    label_area = (label_x2 - label_x1).clamp(min=0) * (label_y2 - label_y1).clamp(min=0)

    # Union is both rectangle areas minus the part counted twice.
    union = pred_area + label_area - intersection
    return intersection / union.clamp(min=eps)


class YOLOLoss(nn.Module):
    def __init__(
        self,
        S=7,
        B=2,
        C=20,
        lambda_box=5.0,
        lambda_obj=1.0,
        lambda_noobj=0.5,
        lambda_class=1.0,
        eps=1e-6,
    ):
        super().__init__()
        self.S = S
        self.B = B
        self.C = C
        self.lambda_box = lambda_box
        self.lambda_obj = lambda_obj
        self.lambda_noobj = lambda_noobj
        self.lambda_class = lambda_class
        self.eps = eps
        self.mse = nn.MSELoss(reduction="sum")

    def coordinate_loss(self, object_mask, boxes_pred, boxes_target):
        xy_loss = self.mse(
            object_mask * boxes_pred[..., 0:2],
            object_mask * boxes_target[..., 0:2],
        )

        pred_wh = boxes_pred[..., 2:4]
        target_wh = boxes_target[..., 2:4].clamp(min=self.eps)
        pred_wh_sqrt = torch.sign(pred_wh) * torch.sqrt(torch.abs(pred_wh) + self.eps)
        target_wh_sqrt = torch.sqrt(target_wh)
        wh_loss = self.mse(
            object_mask * pred_wh_sqrt,
            object_mask * target_wh_sqrt,
        )
        return xy_loss + wh_loss

    def forward(self, predictions, targets):
        expected_pred_dim = self.B * 5 + self.C
        expected_target_dim = 5 + self.C

        if predictions.shape[-3:] != (self.S, self.S, expected_pred_dim):
            raise ValueError(
                "predictions must have shape "
                f"(N, {self.S}, {self.S}, {expected_pred_dim})"
            )
        if targets.shape[-3:] != (self.S, self.S, expected_target_dim):
            raise ValueError(
                "targets must have shape "
                f"(N, {self.S}, {self.S}, {expected_target_dim})"
            )
        if predictions.shape[0] != targets.shape[0]:
            raise ValueError("predictions and targets must use the same batch size")
        if self.B != 2:
            raise ValueError(
                "This loss currently expects exactly 2 boxes per grid cell"
            )

        box1 = predictions[..., 0:4]
        conf1 = predictions[..., 4:5]
        box2 = predictions[..., 5:9]
        conf2 = predictions[..., 9:10]
        class_preds = predictions[..., 10 : 10 + self.C]

        target_box = targets[..., 0:4]
        object_mask = targets[..., 4:5]
        class_targets = targets[..., 5 : 5 + self.C]

        # IoU must be computed in image-relative coordinates. The dataset
        # stores x/y relative to the grid cell and w/h relative to the image.
        global_box1 = cell_to_global_boxes(box1, self.S, eps=self.eps)
        global_box2 = cell_to_global_boxes(box2, self.S, eps=self.eps)
        global_target_box = cell_to_global_boxes(target_box, self.S, eps=self.eps)
        iou_box1 = intersection_over_union(global_box1, global_target_box, eps=self.eps)
        iou_box2 = intersection_over_union(global_box2, global_target_box, eps=self.eps)

        # The box with larger IoU becomes responsible for localization and
        # object-confidence learning in that cell.
        box1_is_better = iou_box1 > iou_box2
        best_box = torch.where(box1_is_better, box1, box2)
        best_conf = torch.where(box1_is_better, conf1, conf2)
        best_iou = torch.where(box1_is_better, iou_box1, iou_box2)

        # Empty cells have object_mask = 0, so they do not affect box fitting.
        box_loss = self.coordinate_loss(object_mask, best_box, target_box)

        # Confidence for responsible object boxes learns the detached IoU score.
        object_loss = self.mse(
            object_mask * best_conf,
            object_mask * best_iou.detach(),
        )

        # Background cells push both confidence heads toward zero.
        no_object_mask = 1 - object_mask
        no_object_loss = self.mse(no_object_mask * conf1, torch.zeros_like(conf1))
        no_object_loss += self.mse(no_object_mask * conf2, torch.zeros_like(conf2))

        # Class probabilities are shared by the two boxes and only trained on
        # cells that actually contain an object center.
        class_loss = self.mse(
            object_mask * class_preds,
            object_mask * class_targets,
        )

        total_loss = (
            self.lambda_box * box_loss
            + self.lambda_obj * object_loss
            + self.lambda_noobj * no_object_loss
            + self.lambda_class * class_loss
        )
        return total_loss / predictions.shape[0]
