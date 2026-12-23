"""Extração e normalização de landmarks de uma mão."""

import numpy as np


def extract_hand_landmarks(hand_landmarks):
    """Retorna X, Y e Z dos 21 pontos, nessa ordem."""
    return [
        coordinate
        for landmark in hand_landmarks
        for coordinate in (landmark.x, landmark.y, landmark.z)
    ]


def normalize_hand_landmarks(hand_landmarks):
    """Centraliza no pulso e divide pela distância até a base do dedo médio."""
    coordinates = np.asarray(extract_hand_landmarks(hand_landmarks), dtype=float)
    if coordinates.size != 63 or not np.isfinite(coordinates).all():
        raise ValueError("A mão deve conter 21 landmarks com coordenadas finitas.")

    points = coordinates.reshape(21, 3)
    centered = points - points[0]
    scale = np.linalg.norm(centered[9])
    if scale < 1e-8:
        raise ValueError("Não foi possível calcular o tamanho da palma.")

    return (centered / scale).reshape(-1).tolist()
