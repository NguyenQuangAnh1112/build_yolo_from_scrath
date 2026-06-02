import unittest
from collections import defaultdict

from build_yolo.data.coco import (
    build_category_mapping,
    coco_bbox_to_corners,
    filter_ground_truth,
)
from build_yolo.data.voc_yolo import VOC_CLASSES
from build_yolo.metrics import corner_iou, evaluate_class


class EvalCocoTest(unittest.TestCase):
    def test_corner_iou(self):
        self.assertAlmostEqual(corner_iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)
        self.assertAlmostEqual(corner_iou([0, 0, 10, 10], [20, 20, 30, 30]), 0.0)
        self.assertAlmostEqual(
            corner_iou([0, 0, 10, 10], [5, 5, 15, 15]),
            25 / 175,
        )

    def test_coco_bbox_to_corners(self):
        self.assertEqual(coco_bbox_to_corners([10, 20, 30, 40]), [10, 20, 40, 60])

    def test_build_category_mapping_uses_voc_aliases(self):
        mapping = build_category_mapping(
            [
                {"id": 1, "name": "airplane"},
                {"id": 2, "name": "motorcycle"},
                {"id": 3, "name": "dining table"},
                {"id": 4, "name": "couch"},
                {"id": 5, "name": "tv"},
                {"id": 6, "name": "skateboard"},
            ]
        )
        self.assertEqual(mapping[1], VOC_CLASSES.index("aeroplane"))
        self.assertEqual(mapping[2], VOC_CLASSES.index("motorbike"))
        self.assertEqual(mapping[3], VOC_CLASSES.index("diningtable"))
        self.assertEqual(mapping[4], VOC_CLASSES.index("sofa"))
        self.assertEqual(mapping[5], VOC_CLASSES.index("tvmonitor"))
        self.assertNotIn(6, mapping)

    def test_evaluate_class_counts_duplicate_prediction_as_fp(self):
        class_id = VOC_CLASSES.index("dog")
        gt = defaultdict(lambda: defaultdict(list))
        gt[1][class_id].append({"bbox": [0, 0, 10, 10], "used": False})
        predictions = {
            class_id: [
                {"image_id": 1, "bbox": [0, 0, 10, 10], "score": 0.9},
                {"image_id": 1, "bbox": [0, 0, 10, 10], "score": 0.8},
            ]
        }

        metrics = evaluate_class(predictions, gt, class_id, 0.5)

        self.assertAlmostEqual(metrics["ap"], 1.0)
        self.assertEqual(metrics["tp"], 1)
        self.assertEqual(metrics["fp"], 1)
        self.assertEqual(metrics["num_gt"], 1)

    def test_filter_ground_truth_keeps_only_selected_images(self):
        gt = defaultdict(lambda: defaultdict(list))
        gt[1][0].append({"bbox": [0, 0, 1, 1], "used": True})
        gt[2][0].append({"bbox": [1, 1, 2, 2], "used": False})

        filtered = filter_ground_truth(gt, [2])

        self.assertNotIn(1, filtered)
        self.assertEqual(filtered[2][0][0]["bbox"], [1, 1, 2, 2])
        self.assertFalse(filtered[2][0][0]["used"])


if __name__ == "__main__":
    unittest.main()
