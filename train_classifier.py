"""Train and save the project's MediaPipe-landmark Random Forest classifier.

Run from the project folder with:
    .\.venv\Scripts\python.exe train_classifier.py

This script overwrites model.p with a newly trained model and training
metadata. It uses an 80/20 stratified train/test split and records a fixed seed.
"""

from __future__ import annotations

import json
import pickle
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, log_loss
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data.pickle"
MODEL_PATH = ROOT / "model.p"
METRICS_PATH = ROOT / "training_metrics.json"
RANDOM_SEED = 42
TEST_SIZE = 0.20


def main() -> None:
    with DATA_PATH.open("rb") as data_file:
        dataset = pickle.load(data_file)
    if not isinstance(dataset, dict) or not {"data", "labels"}.issubset(dataset):
        raise ValueError("data.pickle must contain 'data' and 'labels'.")

    features = np.stack(
        [np.asarray(sample, dtype=np.float32).reshape(-1) for sample in dataset["data"]]
    )
    labels = np.asarray([str(label) for label in dataset["labels"]], dtype=str)
    if len(features) != len(labels):
        raise ValueError("Sample and label counts differ in data.pickle.")
    if not np.isfinite(features).all():
        raise ValueError("Feature data contains NaN or infinite values.")

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=TEST_SIZE,
        shuffle=True,
        stratify=labels,
        random_state=RANDOM_SEED,
    )

    # Same sklearn defaults as the original training script, with a fixed seed.
    model = RandomForestClassifier(random_state=RANDOM_SEED)
    model.fit(x_train, y_train)
    y_train_pred = model.predict(x_train)
    y_test_pred = model.predict(x_test)
    train_probabilities = model.predict_proba(x_train)
    test_probabilities = model.predict_proba(x_test)

    metrics = {
        "train_accuracy": float(accuracy_score(y_train, y_train_pred)),
        "test_accuracy": float(accuracy_score(y_test, y_test_pred)),
        "train_log_loss": float(log_loss(y_train, train_probabilities, labels=model.classes_)),
        "test_log_loss": float(log_loss(y_test, test_probabilities, labels=model.classes_)),
        "test_classification_report": classification_report(
            y_test,
            y_test_pred,
            labels=model.classes_,
            output_dict=True,
            zero_division=0,
        ),
        "test_confusion_matrix": confusion_matrix(
            y_test,
            y_test_pred,
            labels=model.classes_,
        ).tolist(),
    }
    metadata = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "algorithm": "sklearn.ensemble.RandomForestClassifier",
        "feature_description": "MediaPipe hand landmarks: 21 points × normalized x/y = 42 values",
        "n_samples": int(len(labels)),
        "n_features": int(features.shape[1]),
        "classes": [str(value) for value in model.classes_],
        "split": {
            "test_size": TEST_SIZE,
            "train_samples": int(len(y_train)),
            "test_samples": int(len(y_test)),
            "stratified": True,
            "random_state": RANDOM_SEED,
        },
        "parameters": model.get_params(deep=False),
        "metrics": metrics,
    }

    with MODEL_PATH.open("wb") as model_file:
        pickle.dump({"model": model, "metadata": metadata}, model_file)
    METRICS_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Algorithm: {metadata['algorithm']}")
    print(f"Features: {features.shape[1]}; classes: {len(model.classes_)}")
    print(f"Train samples: {len(y_train)}; test samples: {len(y_test)}")
    print(f"Train accuracy: {metrics['train_accuracy']:.4f}")
    print(f"Test accuracy:  {metrics['test_accuracy']:.4f}")
    print(f"Test log loss:  {metrics['test_log_loss']:.4f}")
    print(f"Saved model and metadata to {MODEL_PATH}")
    print(f"Saved detailed metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()
