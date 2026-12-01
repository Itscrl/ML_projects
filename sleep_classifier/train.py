"""Retrain the nine-input coursework model without fitting on held-out rows."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

from .contract import FEATURES, training_features, validate_artifacts


def load_data(path):
    # pandas' default NA list includes the valid class named "None".
    frame = pd.read_csv(path, keep_default_na=False)
    if "Sleep Disorder" not in frame or "Blood Pressure" not in frame:
        raise ValueError("Expected Sleep Disorder and Blood Pressure columns")
    labels = frame["Sleep Disorder"].astype(str).str.strip()
    if not labels.isin(["None", "Insomnia", "Sleep Apnea", ""]).all():
        raise ValueError("Unknown sleep target label")
    excluded = int(labels.eq("").sum())
    source_rows = len(frame)
    frame, labels = frame.loc[labels.ne("")].copy(), labels.loc[labels.ne("")]
    if frame.empty:
        raise ValueError("No labeled sleep rows remain")
    bp = frame["Blood Pressure"].str.extract(r"^(\d+)/(\d+)$")
    frame["Systolic_BP"], frame["Diastolic_BP"] = bp[0], bp[1]
    features = training_features(frame).apply(pd.to_numeric, errors="raise")
    values = features.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Features must be finite nonnegative numbers")
    features.attrs["source_rows"] = source_rows
    features.attrs["excluded_unlabeled_rows"] = excluded
    return features, labels


def split_and_scale(features, labels):
    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, random_state=42, stratify=labels
    )
    encoder = LabelEncoder().fit(y_train)
    scaler = MinMaxScaler().fit(x_train)
    return scaler, encoder, scaler.transform(x_train), scaler.transform(x_test), y_train, y_test


def train(csv_path, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Choose a new output directory; existing bundles are never overwritten")
    import joblib
    import tensorflow as tf

    tf.keras.utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()
    features, labels = load_data(csv_path)
    scaler, encoder, x_train, x_test, y_train, y_test = split_and_scale(features, labels)
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(len(FEATURES),)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(len(encoder.classes_), activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
    # Fixed training budget: held-out rows never select epochs or preprocessing.
    model.fit(x_train, encoder.transform(y_train), epochs=60, batch_size=16, verbose=0)
    predicted = model.predict(x_test, verbose=0).argmax(axis=1)
    actual = encoder.transform(y_test)
    majority = y_train.mode().iloc[0]
    report = {
        "seed": 42, "epochs": 60, "rows": len(features), "train_rows": len(y_train),
        "source_rows": features.attrs["source_rows"],
        "excluded_unlabeled_rows": features.attrs["excluded_unlabeled_rows"],
        "test_rows": len(y_test), "labels": encoder.classes_.tolist(),
        "class_counts": labels.value_counts().to_dict(),
        "accuracy": accuracy_score(actual, predicted),
        "majority_accuracy": float((y_test == majority).mean()),
        "confusion_matrix": confusion_matrix(actual, predicted, labels=range(len(encoder.classes_))).tolist(),
        "classification_report": classification_report(actual, predicted, labels=range(len(encoder.classes_)), target_names=encoder.classes_, output_dict=True, zero_division=0),
        "source_sha256": hashlib.sha256(Path(csv_path).read_bytes()).hexdigest(),
        "tensorflow_version": tf.__version__,
        "scope": "Academic random-row split; not clinical validation or a future-patient test.",
    }
    validate_artifacts(model, scaler, encoder)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    model.save(output / "model.keras")
    joblib.dump(scaler, output / "scaler.joblib")
    joblib.dump(encoder, output / "labels.joblib")
    hashes = {name: hashlib.sha256((output / name).read_bytes()).hexdigest() for name in ["model.keras", "scaler.joblib", "labels.joblib"]}
    (output / "manifest.json").write_text(json.dumps({"features": FEATURES, "labels": report["labels"], "sha256": hashes}, indent=2) + "\n", encoding="utf-8")
    (output / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "models/sleep")
    args = parser.parse_args()
    train(args.csv, args.output)
