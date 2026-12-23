"""Reconhecimento de sinais estáticos pela webcam com o SVM treinado."""

import argparse
from collections import Counter, deque
from pathlib import Path

import joblib
import numpy as np

from data_collection import FEATURE_COLUMNS
from hand_tracking import normalize_hand_landmarks


DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "models" / "libras_dataset.joblib"
NO_SIGNAL = "Nenhum sinal reconhecido"


class RealtimePredictor:
    def __init__(self, model, min_margin=0.2, window=7, votes=5, interval_ms=100):
        if not 1 <= votes <= window or min_margin < 0 or interval_ms < 0:
            raise ValueError("Parâmetros de estabilização inválidos.")
        self.model = model
        self.min_margin = min_margin
        self.votes = votes
        self.interval_ms = interval_ms
        self.history = deque(maxlen=window)
        self.last_timestamp = None
        self.status = NO_SIGNAL

    def reset(self):
        self.history.clear()
        self.last_timestamp = None
        self.status = NO_SIGNAL
        return self.status

    def update(self, hands, timestamp_ms):
        if timestamp_ms is None or len(hands) != 1:
            return self.reset()
        if self.last_timestamp is not None:
            if timestamp_ms < self.last_timestamp or timestamp_ms - self.last_timestamp > 500:
                self.reset()
            elif timestamp_ms - self.last_timestamp < self.interval_ms or timestamp_ms == self.last_timestamp:
                return self.status
        self.last_timestamp = timestamp_ms
        try:
            features = np.asarray([normalize_hand_landmarks(hands[0])])
        except ValueError:
            return self.reset()

        label = self.model.predict(features)[0]
        scores = np.asarray(self.model.decision_function(features))
        if len(self.model.classes_) == 2:
            margin = abs(float(scores.ravel()[0]))
        else:
            scores = scores[0]
            index = int(np.flatnonzero(self.model.classes_ == label)[0])
            margin = float(scores[index] - np.max(np.delete(scores, index)))
        if not np.isfinite(margin) or margin < self.min_margin:
            self.history.clear()
            self.status = NO_SIGNAL
            return self.status

        self.history.append(str(label))
        winner, count = Counter(self.history).most_common(1)[0]
        self.status = f"Letra reconhecida: {winner}" if count >= self.votes else NO_SIGNAL
        return self.status


def load_model(path):
    """Carregue somente arquivos Joblib gerados por uma fonte confiável."""
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or bundle.get("feature_columns") != FEATURE_COLUMNS:
        raise ValueError("O modelo não corresponde às 63 características esperadas.")
    model = bundle["model"]
    if not hasattr(model, "decision_function") or not hasattr(model, "classes_"):
        raise ValueError("O modelo precisa fornecer classes e decision_function.")
    return model


def main():
    parser = argparse.ArgumentParser(description="Reconhece letras de Libras pela webcam.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--min-margin", type=float, default=0.2, help="Margem mínima do SVM, sem escala de probabilidade")
    parser.add_argument("--window", type=int, default=7)
    parser.add_argument("--votes", type=int, default=5)
    parser.add_argument("--interval-ms", type=int, default=100)
    args = parser.parse_args()
    try:
        predictor = RealtimePredictor(load_model(args.model), args.min_margin, args.window,
                                      args.votes, args.interval_ms)
        from camera import stream_webcam
        stream_webcam(camera_index=args.camera, num_hands=2, on_prediction=predictor.update)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Erro: {error}\n")


if __name__ == "__main__":
    main()
