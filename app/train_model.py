"""Treina e avalia um classificador para sinais estáticos de Libras."""

import argparse
import csv
import json
import math
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from data_collection import CSV_COLUMNS, DEFAULT_CSV, FEATURE_COLUMNS


DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "models" / "libras_static.joblib"


def load_dataset(path):
    """Lê o formato produzido pelo coletor e valida cada linha."""
    features, labels = [], []
    with Path(path).open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.reader(file)
        if next(reader, None) != CSV_COLUMNS:
            raise ValueError("O cabeçalho do CSV deve corresponder ao formato do coletor.")
        for line, row in enumerate(reader, start=2):
            if not row:
                continue
            if len(row) != len(CSV_COLUMNS) or not row[0].strip():
                raise ValueError(f"Linha {line}: rótulo ou número de colunas inválido.")
            try:
                values = np.asarray(row[1:], dtype=float)
            except ValueError as error:
                raise ValueError(f"Linha {line}: coordenadas inválidas.") from error
            if not np.isfinite(values).all():
                raise ValueError(f"Linha {line}: coordenadas devem ser finitas.")
            features.append(values)
            labels.append(row[0].strip())
    if not features:
        raise ValueError("O CSV não contém exemplos.")
    return np.asarray(features), np.asarray(labels)


def split_by_class(labels, test_fraction=0.2, seed=42):
    """Reserva ao menos um exemplo de cada classe para treino e teste."""
    if not 0 < test_fraction < 1:
        raise ValueError("A fração de teste deve estar entre 0 e 1.")
    classes = np.unique(labels)
    if len(classes) < 2:
        raise ValueError("Colete exemplos de pelo menos dois sinais.")
    rng = np.random.default_rng(seed)
    train, test = [], []
    for label in classes:
        indices = rng.permutation(np.flatnonzero(labels == label))
        if len(indices) < 2:
            raise ValueError(f"O sinal {label!r} precisa de pelo menos dois exemplos.")
        test_count = min(len(indices) - 1, max(1, math.ceil(len(indices) * test_fraction)))
        test.extend(indices[:test_count])
        train.extend(indices[test_count:])
    return np.asarray(train), np.asarray(test)


def train_model(features, labels, test_fraction=0.2, seed=42, test_data=None):
    if test_data is None:
        train, test = split_by_class(labels, test_fraction, seed)
        train_features, train_labels = features[train], labels[train]
        test_features, test_labels = features[test], labels[test]
    else:
        train_features, train_labels = features, labels
        test_features, test_labels = test_data
        if len(np.unique(train_labels)) < 2:
            raise ValueError("O treino precisa conter pelo menos dois sinais.")
        if set(train_labels) != set(test_labels):
            raise ValueError("Treino e teste devem conter as mesmas classes após a conversão.")
    estimator = make_pipeline(StandardScaler(), SVC(kernel="rbf"))
    estimator.fit(train_features, train_labels)
    predictions = estimator.predict(test_features)
    classes, counts = np.unique(labels, return_counts=True)
    report = {
        "seed": seed,
        "test_fraction_requested": test_fraction if test_data is None else None,
        "test_source": "random_split" if test_data is None else "external_csv",
        "train_samples": len(train_labels),
        "test_samples": len(test_labels),
        "samples_per_class": dict(zip(classes.tolist(), counts.tolist())),
        "classes": classes.tolist(),
        "accuracy": float(accuracy_score(test_labels, predictions)),
        "classification_report": classification_report(test_labels, predictions, labels=classes,
                                                        output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(test_labels, predictions, labels=classes).tolist(),
    }
    # O modelo final usa todos os dados de treino. O teste externo permanece separado.
    final_model = clone(estimator).fit(features, labels)
    bundle = {"model": final_model, "feature_columns": FEATURE_COLUMNS,
              "classes": classes.tolist(), "format_version": 1}
    return bundle, report


def main():
    parser = argparse.ArgumentParser(description="Treina um SVM para sinais estáticos.")
    parser.add_argument("--data", type=Path, default=DEFAULT_CSV, help="CSV produzido pelo coletor")
    parser.add_argument("--test-data", type=Path, help="CSV de teste externo, mantido fora do treino")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Destino do modelo Joblib")
    parser.add_argument("--test-fraction", type=float, default=0.2, help="Fração de teste por classe")
    parser.add_argument("--seed", type=int, default=42, help="Semente da divisão")
    args = parser.parse_args()
    try:
        features, labels = load_dataset(args.data)
        test_data = load_dataset(args.test_data) if args.test_data else None
        bundle, report = train_model(features, labels, args.test_fraction, args.seed, test_data)
        args.model.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, args.model)
        report_path = args.model.with_suffix(".metrics.json")
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Erro: {error}\n")
    print(f"Acurácia no teste: {report['accuracy']:.2%}")
    print(f"Modelo salvo em {args.model}")
    print(f"Métricas salvas em {report_path}")


if __name__ == "__main__":
    main()
