import csv
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from hand_tracking import extract_hand_landmarks, normalize_hand_landmarks
from data_collection import CSV_COLUMNS, save_sample


def make_hand(scale=1, offset=(0, 0, 0)):
    return [SimpleNamespace(x=offset[0] + scale * i / 20,
                            y=offset[1] + scale * i / 40,
                            z=offset[2] - scale * i / 80)
            for i in range(21)]


class LandmarkTests(unittest.TestCase):
    def test_normalization(self):
        hand = make_hand()
        self.assertEqual(len(extract_hand_landmarks(hand)), 63)
        normalized = normalize_hand_landmarks(hand)
        shifted = normalize_hand_landmarks(make_hand(3, (2, -1, 4)))
        self.assertEqual(normalized[:3], [0, 0, 0])
        for a, b in zip(normalized, shifted):
            self.assertAlmostEqual(a, b)

    def test_invalid_hand(self):
        with self.assertRaises(ValueError):
            normalize_hand_landmarks(make_hand()[:20])
        with self.assertRaises(ValueError):
            normalize_hand_landmarks(make_hand(0))

    def test_csv_append(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples.csv"
            save_sample(path, "A", make_hand())
            save_sample(path, "B", make_hand())
            with path.open(newline="", encoding="utf-8") as file:
                rows = list(csv.reader(file))
            self.assertEqual(rows[0], CSV_COLUMNS)
            self.assertEqual(len(rows), 3)
            self.assertEqual(len(rows[1]), 64)
            self.assertEqual(rows[2][0], "B")


if __name__ == "__main__":
    unittest.main()
