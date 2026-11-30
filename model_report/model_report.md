# Sign model training and evaluation report

> **Metric provenance:** The original `model.p` contains a fitted model but no split indices or historical score log. Metrics below come from a new, reproducible retraining run using the saved model's hyperparameters and the selected seed.

## Model

- Method: `sklearn.ensemble._forest.RandomForestClassifier` (multiclass classification)
- Features: 42 normalized hand-landmark values (21 x/y points)
- Classes: 33
- Trees: 100
- Original training metadata in model file: no
- Training loss / validation-loss history: not stored and not applicable as epoch curves for a random forest.
- Diagnostic log loss: computed from predicted class probabilities on each split.
- Historical run: the earlier training code used a stratified 80/20 split, no fixed random seed, and printed only accuracy. `model.p` has no split indices or recorded score, so its exact historical test score cannot be reconstructed.

## Fresh split metrics

Seed: `42`. Split: 70% train (1994), 15% validation (427), 15% test (428).

| Split | Accuracy | Log loss | Samples |
|---|---:|---:|---:|
| Train | 1.0000 | 0.0090 | 1994 |
| Validation | 1.0000 | 0.0181 | 427 |
| Test | 0.9977 | 0.1080 | 428 |

## Files

- `model_diagnostics.png` — test confusion matrix, top feature importances, split accuracies, and split log losses.
- `split_class_counts.csv` — per-class counts for each split.
- `test_confusion_matrix.csv` — numeric test confusion matrix.
- `model_report.json` — full model parameters and classwise test metrics.

## Evaluation limitation

The diagnostic split is random and sample-level, not signer/video-level. Near-duplicate frames can cross splits, so these metrics may overestimate performance on new people or recording sessions.

## Saved model parameters

```json
{
  "bootstrap": true,
  "ccp_alpha": 0.0,
  "class_weight": null,
  "criterion": "gini",
  "max_depth": null,
  "max_features": "sqrt",
  "max_leaf_nodes": null,
  "max_samples": null,
  "min_impurity_decrease": 0.0,
  "min_samples_leaf": 1,
  "min_samples_split": 2,
  "min_weight_fraction_leaf": 0.0,
  "monotonic_cst": null,
  "n_estimators": 100,
  "n_jobs": null,
  "oob_score": false,
  "random_state": null,
  "verbose": 0,
  "warm_start": false
}
```
