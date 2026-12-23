import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from realtime import NO_SIGNAL, RealtimePredictor


class FakeModel:
    classes_ = np.array(["A", "B", "C"])

    def predict(self, features):
        return np.array(["A"])

    def decision_function(self, features):
        return np.array([[2.0, 1.0, 0.0]])


def hand():
    return [SimpleNamespace(x=i / 20, y=i / 40, z=0) for i in range(21)]


class RealtimeTests(unittest.TestCase):
    def test_stabilization_and_reset(self):
        predictor = RealtimePredictor(FakeModel(), window=3, votes=2)
        self.assertEqual(predictor.update([hand()], 1000), NO_SIGNAL)
        self.assertEqual(predictor.update([hand()], 1000), NO_SIGNAL)
        self.assertEqual(predictor.update([hand()], 1100), "Letra reconhecida: A")
        self.assertEqual(predictor.update([], 1200), NO_SIGNAL)
        self.assertEqual(predictor.update([hand()], 1300), NO_SIGNAL)

    def test_margin_rejection(self):
        predictor = RealtimePredictor(FakeModel(), min_margin=2, votes=1)
        self.assertEqual(predictor.update([hand()], 1000), NO_SIGNAL)


if __name__ == "__main__":
    unittest.main()
