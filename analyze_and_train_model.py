"""
Sign-language Random Forest model trainer and evaluator.

Expected input:
    data.pickle -> {"data": [...], "labels": [...]}

Each row in data is a numeric feature vector. The supplied data.pickle has
42 features per sample and 33 string-labelled classes.

Run:
    python analyze_and_train_model.py

Outputs:
    outputs/model_retrained.p
    outputs/model_report.txt
    outputs/confusion_matrix.png
    outputs/metrics_graph.png
    outputs/feature_importance.png
    outputs/classification_report.txt
"""

import os
import pickle
import json
import warnings

import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    log_loss,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
)

DATA_FILE = "data.pickle"
OUTPUT_DIR = "outputs"
RANDOM_STATE = 42

# These are the settings found in the uploaded model.p.
MODEL_SETTINGS = {
    "n_estimators": 100,
    "criterion": "gini",
    "max_features": "sqrt",
    "bootstrap": True,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}


def load_dataset(path):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Could not find {path}. Put this script in the same folder "
            "as data.pickle, or change DATA_FILE."
        )

    with open(path, "rb") as file:
        dataset = pickle.load(file)

    X = np.asarray(dataset["data"], dtype=np.float64)
    y = np.asarray(dataset["labels"]).astype(str)

    if X.ndim != 2:
        raise ValueError(f"Expected a 2-D feature matrix; got shape {X.shape}")
    if len(X) != len(y):
        raise ValueError("Number of feature rows and labels do not match.")
    if not np.isfinite(X).all():
        raise ValueError("Features contain NaN or infinite values.")

    return X, y


def safe_log_loss(model, X, y):
    """Probability-based loss; Random Forest does not have epoch loss."""
    probabilities = model.predict_proba(X)
    return log_loss(y, probabilities, labels=model.classes_)


def save_model(model, path):
    # Keep the same dictionary format used by the original model.p.
    with open(path, "wb") as file:
        pickle.dump({"model": model}, file)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    X, y = load_dataset(DATA_FILE)

    classes, counts = np.unique(y, return_counts=True)
    print("\n========== DATASET INFORMATION ==========")
    print(f"Total samples       : {len(X)}")
    print(f"Number of features  : {X.shape[1]}")
    print(f"Number of classes   : {len(classes)}")
    print(f"Feature shape       : {X.shape}")
    print("\nSamples per class:")
    for class_name, count in zip(classes, counts):
        print(f"  Class {class_name:>4}: {count}")

    # 70% training, 15% validation, 15% test.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=RANDOM_STATE, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50,
        random_state=RANDOM_STATE, stratify=y_temp
    )

    print("\n========== DATA SPLIT ==========")
    print(f"Training samples   : {len(X_train)} ({len(X_train)/len(X):.1%})")
    print(f"Validation samples : {len(X_val)} ({len(X_val)/len(X):.1%})")
    print(f"Testing samples    : {len(X_test)} ({len(X_test)/len(X):.1%})")

    model = RandomForestClassifier(**MODEL_SETTINGS)
    print("\nTraining Random Forest model...")
    model.fit(X_train, y_train)
    print("Training completed.")

    splits = {
        "Training": (X_train, y_train),
        "Validation": (X_val, y_val),
        "Testing": (X_test, y_test),
    }

    metrics = {}
    print("\n========== MODEL PERFORMANCE ==========")
    for split_name, (features, labels) in splits.items():
        predictions = model.predict(features)
        acc = accuracy_score(labels, predictions)
        loss = safe_log_loss(model, features, labels)
        metrics[split_name] = {
            "samples": int(len(labels)),
            "accuracy": float(acc),
            "log_loss": float(loss),
        }
        print(
            f"{split_name:10s} | samples={len(labels):4d} "
            f"| accuracy={acc:.4f} ({acc*100:.2f}%) "
            f"| log_loss={loss:.6f}"
        )

    print("\n========== RANDOM FOREST PARAMETERS ==========")
    for key, value in model.get_params().items():
        print(f"{key}: {value}")

    # Classification report and confusion matrix use the held-out test set.
    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred, zero_division=0)
    with open(os.path.join(OUTPUT_DIR, "classification_report.txt"), "w") as f:
        f.write(report)
    print("\n========== TEST CLASSIFICATION REPORT ==========")
    print(report)

    labels_order = model.classes_
    cm = confusion_matrix(y_test, y_pred, labels=labels_order)
    fig, ax = plt.subplots(figsize=(14, 12))
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=labels_order
    )
    display.plot(
        ax=ax, cmap="Blues", xticks_rotation=90,
        colorbar=False, values_format="d"
    )
    ax.set_title("Random Forest - Test Confusion Matrix")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=200)
    plt.close(fig)

    # Accuracy and log-loss are comparable across the three data splits.
    names = list(metrics.keys())
    accuracy_values = [metrics[n]["accuracy"] * 100 for n in names]
    loss_values = [metrics[n]["log_loss"] for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(names, accuracy_values)
    axes[0].set_title("Accuracy by data split")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_ylim(0, 105)
    axes[1].bar(names, loss_values)
    axes[1].set_title("Log loss by data split")
    axes[1].set_ylabel("Log loss (lower is better)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "metrics_graph.png"), dpi=200)
    plt.close(fig)

    # Feature importances show which input columns contributed most to splits.
    importances = model.feature_importances_
    top_indices = np.argsort(importances)[-20:]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh([f"Feature {i}" for i in top_indices], importances[top_indices])
    ax.set_title("Top 20 Random Forest Feature Importances")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "feature_importance.png"), dpi=200)
    plt.close(fig)

    model_path = os.path.join(OUTPUT_DIR, "model_retrained.p")
    save_model(model, model_path)

    metadata = {
        "algorithm": "RandomForestClassifier",
        "input_file": DATA_FILE,
        "total_samples": int(len(X)),
        "number_of_features": int(X.shape[1]),
        "number_of_classes": int(len(classes)),
        "class_labels": classes.tolist(),
        "split": {"train": len(X_train), "validation": len(X_val), "test": len(X_test)},
        "parameters": model.get_params(),
        "metrics": metrics,
        "test_confusion_matrix_labels": labels_order.tolist(),
        "test_confusion_matrix": cm.tolist(),
        "note": (
            "Random Forest does not train in neural-network epochs and does not "
            "produce val_accuracy/val_loss history. The reported log_loss is "
            "computed from predict_proba on each split."
        ),
    }
    with open(os.path.join(OUTPUT_DIR, "model_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=4, default=str)

    report_text = [
        "SIGN LANGUAGE MODEL TRAINING REPORT",
        "=" * 45,
        f"Algorithm: RandomForestClassifier",
        f"Samples: {len(X)}",
        f"Features per sample: {X.shape[1]}",
        f"Classes: {len(classes)}",
        f"Training samples: {len(X_train)}",
        f"Validation samples: {len(X_val)}",
        f"Testing samples: {len(X_test)}",
        "",
        "PARAMETERS",
        "-" * 45,
    ]
    report_text.extend(f"{k}: {v}" for k, v in model.get_params().items())
    report_text += ["", "METRICS", "-" * 45]
    for split_name, values in metrics.items():
        report_text.append(
            f"{split_name}: accuracy={values['accuracy']:.6f}, "
            f"log_loss={values['log_loss']:.6f}, samples={values['samples']}"
        )
    report_text += [
        "",
        "IMPORTANT:",
        "The original model file does not record its original train/validation/test split.",
        "These metrics belong to the reproducible 70/15/15 split created by this script.",
        "Random Forest has no epoch-based training history; log_loss is used instead.",
        "The 42 feature columns are numeric input features. Their exact landmark-to-column",
        "mapping must be checked in the project's feature extraction code.",
    ]
    with open(os.path.join(OUTPUT_DIR, "model_report.txt"), "w") as f:
        f.write("\n".join(report_text))

    print("\n========== FILES CREATED ==========")
    for filename in [
        "model_retrained.p",
        "model_metadata.json",
        "model_report.txt",
        "classification_report.txt",
        "confusion_matrix.png",
        "metrics_graph.png",
        "feature_importance.png",
    ]:
        print(os.path.join(OUTPUT_DIR, filename))

    print("\nDone. Use outputs/model_retrained.p for inference after backing up your old model.")


if __name__ == "__main__":
    main()
