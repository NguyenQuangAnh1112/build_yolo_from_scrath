import unittest

import torch

from build_yolo.loss import YOLOLoss, cell_to_global_boxes, intersection_over_union


class YoloLossTest(unittest.TestCase):
    def test_cell_to_global_boxes_converts_xy_and_preserves_wh(self):
        boxes = torch.zeros(1, 7, 7, 4)
        boxes[0, 3, 2] = torch.tensor([0.5, 0.5, 0.25, 0.75])

        global_boxes = cell_to_global_boxes(boxes, S=7)

        self.assertAlmostEqual(global_boxes[0, 3, 2, 0].item(), 2.5 / 7)
        self.assertAlmostEqual(global_boxes[0, 3, 2, 1].item(), 3.5 / 7)
        self.assertAlmostEqual(global_boxes[0, 3, 2, 2].item(), 0.25)
        self.assertAlmostEqual(global_boxes[0, 3, 2, 3].item(), 0.75)

    def test_iou_uses_global_cell_position(self):
        boxes_a = torch.zeros(1, 7, 7, 4)
        boxes_b = torch.zeros(1, 7, 7, 4)
        boxes_a[0, 0, 0] = torch.tensor([0.5, 0.5, 0.1, 0.1])
        boxes_b[0, 1, 1] = torch.tensor([0.5, 0.5, 0.1, 0.1])

        global_a = cell_to_global_boxes(boxes_a, S=7)[0, 0, 0]
        global_b = cell_to_global_boxes(boxes_b, S=7)[0, 1, 1]
        iou = intersection_over_union(global_a, global_b)

        self.assertAlmostEqual(iou.item(), 0.0)

    def test_responsible_box_uses_higher_global_iou(self):
        predictions = torch.zeros(1, 7, 7, 30)
        targets = torch.zeros(1, 7, 7, 25)
        row, col = 3, 2
        target_box = torch.tensor([0.5, 0.5, 0.2, 0.2])

        predictions[0, row, col, 0:4] = torch.tensor([0.0, 0.0, 0.05, 0.05])
        predictions[0, row, col, 4] = 0.0
        predictions[0, row, col, 5:9] = target_box
        predictions[0, row, col, 9] = 1.0
        targets[0, row, col, 0:4] = target_box
        targets[0, row, col, 4] = 1.0

        criterion = YOLOLoss(lambda_box=0.0, lambda_obj=1.0, lambda_noobj=0.0, lambda_class=0.0)
        loss = criterion(predictions, targets)

        self.assertAlmostEqual(loss.item(), 0.0, places=5)

    def test_loss_is_finite_with_negative_predicted_width_height(self):
        predictions = torch.zeros(1, 7, 7, 30)
        targets = torch.zeros(1, 7, 7, 25)
        row, col = 3, 2

        predictions[0, row, col, 0:4] = torch.tensor([0.5, 0.5, -0.2, -0.3])
        predictions[0, row, col, 4] = 0.5
        targets[0, row, col, 0:4] = torch.tensor([0.5, 0.5, 0.2, 0.3])
        targets[0, row, col, 4] = 1.0
        targets[0, row, col, 5] = 1.0

        loss = YOLOLoss()(predictions, targets)

        self.assertTrue(torch.isfinite(loss).item())

    def test_loss_is_lower_for_predictions_close_to_target(self):
        targets = torch.zeros(1, 7, 7, 25)
        row, col = 3, 2
        targets[0, row, col, 0:4] = torch.tensor([0.5, 0.5, 0.25, 0.3])
        targets[0, row, col, 4] = 1.0
        targets[0, row, col, 5] = 1.0

        close_predictions = torch.zeros(1, 7, 7, 30)
        close_predictions[0, row, col, 0:4] = targets[0, row, col, 0:4]
        close_predictions[0, row, col, 4] = 1.0
        close_predictions[0, row, col, 10] = 1.0

        far_predictions = torch.zeros(1, 7, 7, 30)
        far_predictions[0, row, col, 0:4] = torch.tensor([0.0, 0.0, 0.05, 0.05])

        criterion = YOLOLoss()
        close_loss = criterion(close_predictions, targets)
        far_loss = criterion(far_predictions, targets)

        self.assertLess(close_loss.item(), far_loss.item())


if __name__ == "__main__":
    unittest.main()
