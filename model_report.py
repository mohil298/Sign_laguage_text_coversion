"""Inspect the saved sign model and produce a reproducible diagnostic report.

Run from the project folder with:
    .\.venv\Scripts\python.exe model_report.py

The saved model does not contain its original split indices or training logs.
This script therefore retrains a diagnostic forest with the saved model's
hyperparameters (and a fixed seed) to calculate fresh train/validation/test
metrics. Those metrics are clearly labeled as a new run, not historical scores.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    log_loss,
)
from sklearn.model_selection import train_test_split

from sign_recognition import LABELS


ROOT = Path(__file__).resolve().parent


def load_samples(data_path: Path) -> tuple[np.ndarray, np.ndarray]:
    with data_path.open("rb") as data_file:
        dataset = pickle.load(data_file)
    if not isinstance(dataset, dict) or not {"data", "labels"}.issubset(dataset):
        raise ValueError(f"{data_path} must contain a dictionary with 'data' and 'labels'.")

    rows = [np.asarray(sample, dtype=np.float32).reshape(-1) for sample in dataset["data"]]
    labels = np.asarray([str(label) for label in dataset["labels"]], dtype=str)
    if not rows or len(rows) != len(labels):
        raise ValueError("Dataset has no samples or its sample and label counts differ.")
    lengths = {len(row) for row in rows}
    if len(lengths) != 1:
        raise ValueError(f"Samples have inconsistent feature counts: {sorted(lengths)}")
    features = np.stack(rows)
    if not np.isfinite(features).all():
        raise ValueError("Feature data contains NaN or infinite values.")
    return features, labels


def load_model(model_path: Path):
    with model_path.open("rb") as model_file:
        bundle = pickle.load(model_file)
    model = bundle.get("model") if isinstance(bundle, dict) else bundle
    if not isinstance(model, RandomForestClassifier):
        raise TypeError(
            "Expected a scikit-learn RandomForestClassifier in model.p; "
            f"found {type(model).__module__}.{type(model).__name__}."
        )
    return model, (bundle.get("metadata") if isinstance(bundle, dict) else None)


def sign_name(class_id: str | int) -> str:
    try:
        return LABELS.get(int(class_id), str(class_id))
    except (TypeError, ValueError):
        return str(class_id)


def class_counts(labels: np.ndarray, classes: np.ndarray) -> dict[str, int]:
    counts = Counter(str(item) for item in labels)
    return {str(class_id): int(counts.get(str(class_id), 0)) for class_id in classes}


def evaluate(model, features: np.ndarray, labels: np.ndarray, classes: np.ndarray) -> dict[str, Any]:
    predicted = model.predict(features)
    probabilities = model.predict_proba(features)
    return {
        "accuracy": float(accuracy_score(labels, predicted)),
        "log_loss": float(log_loss(labels, probabilities, labels=classes)),
        "predicted": predicted,
        "probabilities": probabilities,
        "classification_report": classification_report(
            labels,
            predicted,
            labels=classes,
            target_names=[sign_name(class_id) for class_id in classes],
            output_dict=True,
            zero_division=0,
        ),
    }


def write_class_counts(path: Path, splits: dict[str, np.ndarray], classes: np.ndarray) -> None:
    with path.open("w", newline="", encoding="utf-8") as out_file:
        writer = csv.DictWriter(out_file, fieldnames=["split", "class_id", "sign", "samples"])
        writer.writeheader()
        for split_name, labels in splits.items():
            counts = class_counts(labels, classes)
            for class_id in classes:
                class_id = str(class_id)
                writer.writerow(
                    {
                        "split": split_name,
                        "class_id": class_id,
                        "sign": sign_name(class_id),
                        "samples": counts[class_id],
                    }
                )


def write_confusion_matrix(path: Path, matrix: np.ndarray, classes: np.ndarray) -> None:
    names = [sign_name(class_id) for class_id in classes]
    with path.open("w", newline="", encoding="utf-8") as out_file:
        writer = csv.writer(out_file)
        writer.writerow(["actual / predicted", *names])
        for name, row in zip(names, matrix):
            writer.writerow([name, *row.astype(int).tolist()])


def make_chart(
    path: Path,
    classes: np.ndarray,
    test_matrix: np.ndarray,
    metrics: dict[str, dict[str, Any]],
    fresh_model: RandomForestClassifier,
) -> None:
    names = [sign_name(class_id) for class_id in classes]
    fig, axes = plt.subplots(2, 2, figsize=(17, 13), constrained_layout=True)

    ax = axes[0, 0]
    image = ax.imshow(test_matrix, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        title="Fresh held-out test confusion matrix",
        xlabel="Predicted sign",
        ylabel="Actual sign",
        xticks=np.arange(len(names)),
        yticks=np.arange(len(names)),
        xticklabels=names,
        yticklabels=names,
    )
    ax.tick_params(axis="x", labelrotation=90, labelsize=7)
    ax.tick_params(axis="y", labelsize=7)

    ax = axes[0, 1]
    importances = fresh_model.feature_importances_
    top = np.argsort(importances)[-12:]
    feature_names = [f"landmark {index // 2} {'x' if index % 2 == 0 else 'y'}" for index in top]
    ax.barh(feature_names, importances[top], color="#3267a8")
    ax.set(title="Top 12 landmark features", xlabel="Random forest feature importance")

    split_names = ["train", "validation", "test"]
    ax = axes[1, 0]
    ax.bar(split_names, [metrics[name]["accuracy"] for name in split_names], color="#2a9d8f")
    ax.set_ylim(0, 1.05)
    ax.set(title="Accuracy by split", ylabel="Accuracy")
    ax.grid(axis="y", alpha=0.2)
    for index, name in enumerate(split_names):
        ax.text(index, metrics[name]["accuracy"] + 0.015, f"{metrics[name]['accuracy']:.3f}", ha="center")

    ax = axes[1, 1]
    ax.bar(split_names, [metrics[name]["log_loss"] for name in split_names], color="#e09f3e")
    ax.set(title="Log loss by split (lower is better)", ylabel="Log loss")
    ax.grid(axis="y", alpha=0.2)
    for index, name in enumerate(split_names):
        ax.text(index, metrics[name]["log_loss"], f"{metrics[name]['log_loss']:.3f}", ha="center", va="bottom")

    fig.suptitle("Sign classifier diagnostics — fresh reproducible run", fontsize=16)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data.pickle")
    parser.add_argument("--model", type=Path, default=ROOT / "model.p")
    parser.add_argument("--output", type=Path, default=ROOT / "model_report")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    features, labels = load_samples(args.data)
    saved_model, saved_metadata = load_model(args.model)
    if saved_model.n_features_in_ != features.shape[1]:
        raise ValueError(
            f"Model expects {saved_model.n_features_in_} features, but dataset has {features.shape[1]}."
        )

    classes = np.asarray(sorted(set(labels), key=lambda item: int(item)))
    x_train, x_holdout, y_train, y_holdout = train_test_split(
        features,
        labels,
        test_size=0.30,
        stratify=labels,
        random_state=args.seed,
    )
    x_validation, x_test, y_validation, y_test = train_test_split(
        x_holdout,
        y_holdout,
        test_size=0.50,
        stratify=y_holdout,
        random_state=args.seed,
    )

    params = saved_model.get_params(deep=False)
    params["random_state"] = args.seed
    fresh_model = RandomForestClassifier(**params)
    fresh_model.fit(x_train, y_train)
    splits = {
        "train": (x_train, y_train),
        "validation": (x_validation, y_validation),
        "test": (x_test, y_test),
    }
    metrics = {
        name: evaluate(fresh_model, split_x, split_y, classes)
        for name, (split_x, split_y) in splits.items()
    }
    test_matrix = confusion_matrix(y_test, metrics["test"]["predicted"], labels=classes)
    report_payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "historical_saved_model_metadata_available": saved_metadata is not None,
        "historical_saved_model_test_metrics_available": bool(
            saved_metadata and saved_metadata.get("metrics")
        ),
        "saved_model": {
            "type": f"{type(saved_model).__module__}.{type(saved_model).__name__}",
            "n_features": int(saved_model.n_features_in_),
            "n_classes": int(len(saved_model.classes_)),
            "classes": [str(value) for value in saved_model.classes_],
            "n_trees": int(len(saved_model.estimators_)),
            "tree_depth_min": int(min(tree.tree_.max_depth for tree in saved_model.estimators_)),
            "tree_depth_median": float(np.median([tree.tree_.max_depth for tree in saved_model.estimators_])),
            "tree_depth_max": int(max(tree.tree_.max_depth for tree in saved_model.estimators_)),
            "parameters": params | {"random_state": saved_model.random_state},
        },
        "dataset": {
            "file": str(args.data),
            "samples": int(len(labels)),
            "features_per_sample": int(features.shape[1]),
            "class_count": int(len(classes)),
            "class_counts": class_counts(labels, classes),
            "feature_description": "MediaPipe hand landmarks: 21 points × normalized x/y = 42 values",
        },
        "fresh_reproducible_run": {
            "warning": "These are new metrics from a seeded retrain, not the unrecorded historical split used for model.p.",
            "random_seed": int(args.seed),
            "split_percent": {"train": 70, "validation": 15, "test": 15},
            "split_counts": {name: int(len(y)) for name, (_, y) in splits.items()},
            "metrics": {
                name: {"accuracy": result["accuracy"], "log_loss": result["log_loss"]}
                for name, result in metrics.items()
            },
            "test_classification_report": metrics["test"]["classification_report"],
        },
        "loss_note": (
            "Random forests do not train over epochs and do not have epoch-based training/validation loss curves. "
            "The plotted log loss is a probability-based diagnostic computed once for each split."
        ),
        "split_limitations": (
            "The diagnostic split is sample-level and stratified. It does not group by signer, recording, or video; "
            "similar frames can occur across splits, so these metrics may overestimate performance on new people or sessions."
        ),
    }

    counts_path = args.output / "split_class_counts.csv"
    matrix_path = args.output / "test_confusion_matrix.csv"
    chart_path = args.output / "model_diagnostics.png"
    json_path = args.output / "model_report.json"
    md_path = args.output / "model_report.md"
    write_class_counts(counts_path, {name: y for name, (_, y) in splits.items()}, classes)
    write_confusion_matrix(matrix_path, test_matrix, classes)
    make_chart(chart_path, classes, test_matrix, metrics, fresh_model)
    json_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")

    md = [
        "# Sign model training and evaluation report",
        "",
        "> **Metric provenance:** The original `model.p` contains a fitted model but no split indices or historical score log. Metrics below come from a new, reproducible retraining run using the saved model's hyperparameters and the selected seed.",
        "",
        "## Model",
        "",
        f"- Method: `{report_payload['saved_model']['type']}` (multiclass classification)",
        f"- Features: {features.shape[1]} normalized hand-landmark values (21 x/y points)",
        f"- Classes: {len(classes)}",
        f"- Trees: {len(saved_model.estimators_)}",
        f"- Original training metadata in model file: {'yes' if saved_metadata else 'no'}",
        "- Training loss / validation-loss history: not stored and not applicable as epoch curves for a random forest.",
        "- Diagnostic log loss: computed from predicted class probabilities on each split.",
        "- Historical run: the earlier training code used a stratified 80/20 split, no fixed random seed, and printed only accuracy. `model.p` has no split indices or recorded score, so its exact historical test score cannot be reconstructed.",
        "",
        "## Fresh split metrics",
        "",
        f"Seed: `{args.seed}`. Split: 70% train ({len(y_train)}), 15% validation ({len(y_validation)}), 15% test ({len(y_test)}).",
        "",
        "| Split | Accuracy | Log loss | Samples |",
        "|---|---:|---:|---:|",
    ]
    for name, (_, y) in splits.items():
        md.append(f"| {name.title()} | {metrics[name]['accuracy']:.4f} | {metrics[name]['log_loss']:.4f} | {len(y)} |")
    md.extend(
        [
            "",
            "## Files",
            "",
            "- `model_diagnostics.png` — test confusion matrix, top feature importances, split accuracies, and split log losses.",
            "- `split_class_counts.csv` — per-class counts for each split.",
            "- `test_confusion_matrix.csv` — numeric test confusion matrix.",
            "- `model_report.json` — full model parameters and classwise test metrics.",
            "",
            "## Evaluation limitation",
            "",
            "The diagnostic split is random and sample-level, not signer/video-level. Near-duplicate frames can cross splits, so these metrics may overestimate performance on new people or recording sessions.",
            "",
            "## Saved model parameters",
            "",
            "```json",
            json.dumps(saved_model.get_params(deep=False), indent=2, default=str),
            "```",
            "",
        ]
    )
    md_path.write_text("\n".join(md), encoding="utf-8")

    print(f"Saved model: {type(saved_model).__name__}; {len(saved_model.estimators_)} trees")
    print(f"Dataset: {len(labels)} samples, {features.shape[1]} features, {len(classes)} classes")
    print(f"Fresh seeded split: train={len(y_train)}, validation={len(y_validation)}, test={len(y_test)}")
    for name, result in metrics.items():
        print(f"{name.title():10s} accuracy={result['accuracy']:.4f}  log_loss={result['log_loss']:.4f}")
    print(f"\nReport files: {args.output}")


if __name__ == "__main__":
    main()
