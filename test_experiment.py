"""Run with python -m unittest -v. Workbook integration checks are optional."""
from pathlib import Path
import json
import unittest

import numpy as np
import pandas as pd
from experiment import (TRAIN, TEST, STATE, TEXT, NUM, RULES, LABELS, LIMIT,
                        read, folds, normalized, groups, fit, batch, predict)

REPORT = json.loads(Path("metrics.json").read_text())


class ReportTests(unittest.TestCase):
    def test_matrix(self):
        cm = np.asarray(REPORT["matrix"])
        np.testing.assert_array_equal(cm.sum(axis=1), [REPORT["counts"][s] for s in LABELS])
        self.assertEqual(cm.trace(), REPORT["correct"])
        self.assertAlmostEqual(cm.trace() / cm.sum(), REPORT["combined"]["accuracy"])
        f1 = 2 * cm.diagonal() / (cm.sum(axis=0) + cm.sum(axis=1))
        self.assertAlmostEqual(f1.mean(), REPORT["combined"]["macro_f1"])

    def test_threshold(self):
        t = np.array(REPORT["thresholds"])
        self.assertEqual(t.shape, (101, 2))
        self.assertTrue((t[:, 0] >= t[:, 1]).all())
        self.assertTrue((np.diff(t, axis=0) <= 0).all())
        self.assertEqual(t[0].tolist(), [REPORT["n"], REPORT["correct"]])

    def test_rule_coverage(self):
        self.assertEqual(set(RULES), set(LABELS))

    def test_clean_notebook(self):
        nb = json.loads(Path("experiment.ipynb").read_text())
        for c in nb["cells"]:
            self.assertFalse(c.get("attachments") or c.get("outputs"))


@unittest.skipUnless(TRAIN.exists(), "Requires original training workbook")
class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = read(TRAIN, True)

    def test_reference_data(self):
        self.assertEqual(self.d[STATE].value_counts().to_dict(), REPORT["counts"])
        self.assertEqual(len(set(groups(self.d))), REPORT["groups"])

    def test_exclusive_groups(self):
        seen = []
        for a, b in folds(self.d):
            train, valid = self.d.iloc[a], self.d.iloc[b]
            self.assertTrue(set(train.id).isdisjoint(valid.id))
            self.assertTrue(set(normalized(train)).isdisjoint(normalized(valid)))
            seen.extend(b)
        self.assertEqual(sorted(seen), list(range(len(self.d))))

    def test_first_fold_metrics(self):
        a, b = folds(self.d)[0]
        valid = self.d.iloc[b]
        states, levels, _ = predict(fit(self.d.iloc[a]), valid)
        self.assertAlmostEqual(np.mean(states == valid[STATE]), REPORT["folds"][0]["accuracy"])
        self.assertAlmostEqual(np.abs(levels - valid.intensity).mean(), REPORT["folds"][0]["mae"])

    @unittest.skipUnless(TEST.exists(), "Requires original input workbook")
    def test_batch_schema_and_score(self):
        q = read(TEST)
        model = fit(self.d)
        results = batch(model, q)
        self.assertEqual(len(results), len(q))
        self.assertEqual(results.id.tolist(), q.id.tolist())
        self.assertTrue(results.predicted_intensity.isin(range(1, 6)).all())
        self.assertFalse(set(results).intersection([TEXT, *NUM]))
        states, _, scores = predict(model, q[[TEXT, *NUM]])
        np.testing.assert_array_equal(states, results.predicted_state)
        np.testing.assert_array_equal(scores < LIMIT, results.uncertain_flag)


if __name__ == "__main__":
    unittest.main()
