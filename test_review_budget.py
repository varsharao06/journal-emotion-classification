"""Check the historical workload calculation using the repository aggregates."""

import json
import unittest

from review_budget import METRICS, Point, audit, under_budget


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(METRICS.read_text(encoding="utf-8"))
        self.points = audit(self.data)

    def test_original(self):
        p = self.points[40]
        self.assertEqual(p, Point(40, 490, 333, 710, 83))
        self.assertAlmostEqual(p.retained_accuracy, 627 / 710)

    def test_conservation(self):
        for p in self.points:
            self.assertEqual(p.kept + p.flagged, 1200)
            self.assertEqual(p.kept_errors + p.flagged_errors, 416)
            self.assertEqual(p.flagged_correct + p.kept - p.kept_errors, 784)

    def test_cap_and_threshold_step(self):
        self.assertEqual(under_budget(self.points, 480), Point(39, 469, 318, 731, 98))
        self.assertEqual(under_budget(self.points, 489).percent, 39)
        self.assertEqual(under_budget(self.points, 490).percent, 40)

    def test_marginal_counts(self):
        a, b = self.points[40], self.points[50]
        self.assertEqual(b.flagged - a.flagged, 171)
        self.assertEqual(b.flagged_errors - a.flagged_errors, 57)
        self.assertEqual(b.flagged_correct - a.flagged_correct, 114)

    def test_tie_breaks(self):
        self.assertEqual(under_budget(self.points, 0).percent, 0)
        self.assertEqual(under_budget(self.points, 1200).percent, 64)

    def test_every_capacity(self):
        for cap in range(1201):
            p = under_budget(self.points, cap)
            self.assertLessEqual(p.flagged, cap)
            self.assertEqual(
                p.kept_errors,
                min(q.kept_errors for q in self.points if q.flagged <= cap),
            )

    def test_empty_retained_group(self):
        self.assertIsNone(self.points[100].retained_accuracy)

    def test_bad_capacity(self):
        for value in [-1, 1201, True, 2.5]:
            with self.assertRaises(ValueError):
                under_budget(self.points, value)

    def test_incomplete_grid(self):
        self.data["thresholds"].pop()
        with self.assertRaisesRegex(ValueError, "101"):
            audit(self.data)

    def test_increasing_retained_errors(self):
        self.data["thresholds"][40][1] -= 16
        with self.assertRaisesRegex(ValueError, "retained counts"):
            audit(self.data)

    def test_bad_matrix(self):
        self.data["matrix"][0][0] -= 1
        with self.assertRaisesRegex(ValueError, "matrix"):
            audit(self.data)


if __name__ == "__main__":
    unittest.main()
