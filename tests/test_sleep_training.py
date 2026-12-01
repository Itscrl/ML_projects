import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from sleep_classifier.contract import FEATURES
from sleep_classifier.train import load_data, split_and_scale


class SleepTraining(unittest.TestCase):
    def test_none_is_a_class_and_empty_targets_are_rejected(self):
        row = {name: 1 for name in FEATURES if name not in ("Systolic_BP", "Diastolic_BP")}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sleep.csv"
            pd.DataFrame([{**row, "Blood Pressure": "120/80", "Sleep Disorder": "None"}]).to_csv(path, index=False)
            features, labels = load_data(path)
            self.assertEqual(labels.tolist(), ["None"])
            self.assertEqual(features["Systolic_BP"].iloc[0], 120)
            pd.DataFrame([{**row, "Blood Pressure": "120/80", "Sleep Disorder": target} for target in ("None", "")]).to_csv(path, index=False)
            features, labels = load_data(path)
            self.assertEqual(labels.tolist(), ["None"])
            self.assertEqual(features.attrs["excluded_unlabeled_rows"], 1)
            for target in ("", "unknown"):
                pd.DataFrame([{**row, "Blood Pressure": "120/80", "Sleep Disorder": target}]).to_csv(path, index=False)
                with self.assertRaises(ValueError):
                    load_data(path)

    def test_scaler_statistics_use_training_rows_only(self):
        frame = pd.DataFrame(np.arange(270).reshape(30, 9), columns=FEATURES)
        labels = pd.Series(["None", "Insomnia", "Sleep Apnea"] * 10)
        scaler, _, train, test, y_train, y_test = split_and_scale(frame, labels)
        np.testing.assert_array_equal(scaler.data_max_, frame.loc[y_train.index].max())
        np.testing.assert_array_equal(scaler.data_min_, frame.loc[y_train.index].min())
        self.assertTrue(set(y_train.index).isdisjoint(y_test.index))
        self.assertEqual(len(train) + len(test), 30)
