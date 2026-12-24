"""Small CPU checks using only synthetic boxes. No competition data required."""
from io import BytesIO
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from kernels import diversity110, export49, mixture112, modes111


def pair(overlap, first=0, second=0):
    """Two unit-normalized boxes with equal heights and a chosen IoU."""
    dx = 0.2 * (1 - overlap) / (1 + overlap)
    return np.array([[[first, 0.5, 0.5, 0.2, 0.2, 0.4],
                      [second, 0.5 + dx, 0.5, 0.2, 0.2, 0.04]]])


def rerank(boxes):
    delta = diversity110.evidence(boxes, True)["balance"]
    return mixture112.apply(boxes, delta)


class FinalStageTest(unittest.TestCase):
    def test_moderate_overlap_and_near_duplicates(self):
        for iou, expected in [(0.65, 0.05205982841878837), (0.95, 0.023925705409722792)]:
            with self.subTest(iou=iou):
                original = pair(iou)
                result = rerank(original)
                np.testing.assert_array_equal(result[:, :, :5], original[:, :, :5])
                self.assertEqual(result[0, 0, 5], 0.4)
                self.assertAlmostEqual(result[0, 1, 5], expected, places=12)

    def test_different_or_protected_classes(self):
        for classes in [(0, 1), (7, 7), (11, 11)]:
            boxes = pair(0.98, *classes)
            np.testing.assert_array_equal(rerank(boxes), boxes)

    def test_no_mirrored_evidence(self):
        boxes = pair(0.7)[0]
        views = np.zeros((12, 100, 7))
        views[:, :, 1:5] = [0.5, 0.5, 0.2, 0.2]
        regions = np.tile([0., 0., 1., 1.], (12, 1))
        evidence = modes111.detect(boxes, views, regions, True)
        result, count = modes111.insert(boxes, evidence, True, "single")
        self.assertEqual(count, 0)
        np.testing.assert_array_equal(result, boxes)

    def test_stable_sort_and_export(self):
        boxes = pair(0.9, 0, 1)
        boxes[0, :, 5] = 0.3
        np.testing.assert_array_equal(rerank(boxes), boxes)
        ranked = mixture112.apply(boxes, np.array([[0., 0.4]]))
        self.assertEqual(ranked[0, 0, 0], 1)
        rows = np.array([[i % 12, 0.1 + (i % 10) * 0.08, 0.1 + (i // 10) * 0.08,
                          0.04, 0.04, 0.99 - 0.009 * i] for i in range(100)])
        names = ["synthetic.png"]
        batch = rows[None, ...]
        blob = export49.make(names, batch)
        decoded = export49.readback(BytesIO(blob), names, batch)
        np.testing.assert_allclose(decoded, batch, atol=1e-12, rtol=0)


if __name__ == "__main__":
    unittest.main()
