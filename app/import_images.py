"""Converte pastas de imagens por classe em CSVs de landmarks."""

import argparse
import csv
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import cv2 as cv
import mediapipe as mp
import numpy as np

from data_collection import CSV_COLUMNS
from hand_tracking import normalize_hand_landmarks


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "hand_landmarker.task"
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def read_image(path):
    try:
        data = np.fromfile(path, dtype=np.uint8)
        return cv.imdecode(data, cv.IMREAD_COLOR) if data.size else None
    except (OSError, cv.error):
        return None


def convert_split(source, destination, detector, limit=None, overwrite=False):
    source, destination = Path(source), Path(destination)
    if not source.is_dir():
        raise ValueError(f"Pasta não encontrada: {source}")
    if destination.exists() and not overwrite:
        raise FileExistsError(f"{destination} já existe. Use --overwrite para substituir.")
    classes = sorted(path for path in source.iterdir() if path.is_dir())
    if not classes:
        raise ValueError(f"Nenhuma pasta de classe em {source}.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    counts = {}
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", newline="", encoding="utf-8", dir=destination.parent,
                                         suffix=".tmp", delete=False) as file:
            temporary = Path(file.name)
            writer = csv.writer(file)
            writer.writerow(CSV_COLUMNS)
            for folder in classes:
                stats = Counter()
                files = sorted(path for path in folder.rglob("*") if path.is_file() and path.suffix.lower() in EXTENSIONS)
                if limit is not None:
                    files = files[:limit]
                for path in files:
                    frame = read_image(path)
                    if frame is None:
                        stats["unreadable"] += 1
                        continue
                    rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
                    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                    hands = result.hand_landmarks
                    if len(hands) != 1:
                        stats["no_hand" if not hands else "multiple_hands"] += 1
                        continue
                    try:
                        values = normalize_hand_landmarks(hands[0])
                    except ValueError:
                        stats["invalid_landmarks"] += 1
                        continue
                    writer.writerow([folder.name, *values])
                    stats["saved"] += 1
                counts[folder.name] = dict(stats)
                print(f"{folder.name}: {dict(stats)}", flush=True)
        os.replace(temporary, destination)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return counts


def main():
    parser = argparse.ArgumentParser(description="Extrai landmarks de dataset/train e dataset/test.")
    parser.add_argument("--source", type=Path, default=ROOT / "dataset")
    parser.add_argument("--output", type=Path, default=ROOT / "dataset" / "landmarks")
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--split", choices=("train", "test", "all"), default="all")
    parser.add_argument("--limit", type=int, help="Limite de imagens por classe para um teste rápido")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit deve ser positivo.")
    splits = ("train", "test") if args.split == "all" else (args.split,)
    try:
        for split in splits:
            if not (args.source / split).is_dir():
                raise ValueError(f"Pasta não encontrada: {args.source / split}")
            if (args.output / f"{split}.csv").exists() and not args.overwrite:
                raise FileExistsError("CSV de destino já existe. Use --overwrite para substituir.")
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(args.model)), num_hands=2)
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
            for split in splits:
                counts = convert_split(args.source / split, args.output / f"{split}.csv", detector,
                                       args.limit, args.overwrite)
                report = args.output / f"{split}.counts.json"
                report.write_text(json.dumps(counts, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"CSV salvo em {args.output / f'{split}.csv'}")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Erro: {error}\n")


if __name__ == "__main__":
    main()
