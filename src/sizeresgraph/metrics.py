from __future__ import annotations

import math

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    spearman = spearmanr(y_true, y_pred).statistic if len(np.unique(y_true)) > 1 and len(np.unique(y_pred)) > 1 else math.nan
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "r2": float(r2_score(y_true, y_pred)) if y_true.size > 1 else math.nan,
        "spearman": float(spearman),
    }


def low_gap_thresholds(y_train: np.ndarray, quantiles: list[float]) -> dict[str, float]:
    thresholds: dict[str, float] = {}
    for quantile in quantiles:
        if not 0.0 < float(quantile) < 1.0:
            raise ValueError(f"Low-gap quantile must be between 0 and 1, got {quantile}")
        key = f"q{int(round(float(quantile) * 100)):02d}"
        thresholds[key] = float(np.quantile(np.asarray(y_train, dtype=float), float(quantile)))
    return thresholds


def low_gap_metrics(y_true: np.ndarray, y_pred: np.ndarray, thresholds: dict[str, float], top_k: list[int]) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rows: dict[str, float] = {}
    order = np.argsort(y_pred)
    for key, threshold in thresholds.items():
        labels = (y_true <= float(threshold)).astype(int)
        scores = -y_pred
        rows[f"{key}_true_count"] = float(labels.sum())
        rows[f"{key}_auprc"] = float(average_precision_score(labels, scores)) if labels.min() != labels.max() else math.nan
        rows[f"{key}_auroc"] = float(roc_auc_score(labels, scores)) if labels.min() != labels.max() else math.nan
        tail = labels.astype(bool)
        rows[f"{key}_mae"] = float(mean_absolute_error(y_true[tail], y_pred[tail])) if bool(tail.any()) else math.nan
        for k_value in top_k:
            k = min(int(k_value), y_true.shape[0])
            rows[f"{key}_top{k}_precision"] = float(labels[order[:k]].mean()) if k > 0 else math.nan
    return rows

