import csv
import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from data_collection import CSV_COLUMNS
from train_model import load_dataset, split_by_class, train_model


class TrainingTests(unittest.TestCase):
    def test_split_keeps_each_class_in_both_sets(self):
        labels = np.array(["A"] * 3 + ["B"] * 10)
        train, test = split_by_class(labels)
        self.assertFalse(set(train) & set(test))
        self.assertEqual(set(labels[train]), {"A", "B"})
        self.assertEqual(set(labels[test]), {"A", "B"})
        with self.assertRaises(ValueError):
            split_by_class(np.array(["A", "A", "B"]))

    def test_training_and_persistence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.csv"
            with path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(CSV_COLUMNS)
                for label, value in (("A", 0), ("B", 1)):
                    for index in range(5):
                        writer.writerow([label, *([value + index * 0.01] * 63)])
            features, labels = load_dataset(path)
            bundle, report = train_model(features, labels)
            model_path = Path(directory) / "model.joblib"
            joblib.dump(bundle, model_path)
            loaded = joblib.load(model_path)
            self.assertEqual(loaded["model"].predict(features).shape, (10,))
            self.assertEqual(report["train_samples"] + report["test_samples"], 10)

    def test_external_test_is_excluded_from_fit(self):
        features = np.array([[0.0] * 63, [1.0] * 63])
        labels = np.array(["A", "B"])
        external = (np.array([[100.0] * 63, [101.0] * 63]), labels)
        bundle, report = train_model(features, labels, test_data=external)
        scaler = bundle["model"].named_steps["standardscaler"]
        np.testing.assert_allclose(scaler.mean_, 0.5)
        self.assertEqual(report["test_source"], "external_csv")


if __name__ == "__main__":
    unittest.main()
