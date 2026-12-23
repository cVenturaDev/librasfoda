"""Coleta exemplos estáticos normalizados em CSV."""

import argparse
import csv
from pathlib import Path

from hand_tracking import normalize_hand_landmarks


DEFAULT_CSV = Path(__file__).resolve().parents[1] / "dataset" / "static" / "landmarks.csv"
FEATURE_COLUMNS = [f"{axis}_{index}" for index in range(21) for axis in ("x", "y", "z")]
CSV_COLUMNS = ["label", *FEATURE_COLUMNS]


def save_sample(path, label, landmarks):
    label = label.strip()
    if not label:
        raise ValueError("Informe um nome para o sinal.")
    coordinates = normalize_hand_landmarks(landmarks)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    has_data = path.exists() and path.stat().st_size > 0
    if has_data:
        with path.open("r", newline="", encoding="utf-8") as file:
            if next(csv.reader(file), None) != CSV_COLUMNS:
                raise ValueError("O cabeçalho do CSV existente é incompatível.")
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if not has_data:
            writer.writerow(CSV_COLUMNS)
        writer.writerow([label, *coordinates])


def main():
    parser = argparse.ArgumentParser(description="Coleta sinais estáticos de uma mão.")
    parser.add_argument("--label", required=True, help="Nome do sinal coletado")
    parser.add_argument("--camera", type=int, default=0, help="Índice da webcam")
    parser.add_argument("--output", type=Path, default=DEFAULT_CSV, help="Arquivo CSV de destino")
    args = parser.parse_args()
    if not args.label.strip():
        parser.error("O nome do sinal não pode estar vazio.")

    from camera import stream_webcam

    count = 0

    def capture(hand):
        nonlocal count
        try:
            save_sample(args.output, args.label, hand)
        except ValueError as error:
            print(f"Exemplo não salvo: {error}")
            return
        count += 1
        print(f"{args.label}: {count} exemplo(s) salvo(s) nesta sessão.")

    print("Pressione Espaço para salvar e Esc para sair.")
    stream_webcam(args.camera, on_capture=capture, label=args.label, num_hands=1)


if __name__ == "__main__":
    main()
