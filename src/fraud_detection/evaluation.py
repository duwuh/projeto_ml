"""Escolha de limiar e métricas de avaliação."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, fbeta_score, precision_recall_curve, precision_score, recall_score


def best_fbeta_threshold(y_true, scores, beta: int = 3) -> tuple[float, float]:
    """Encontra o limiar que maximiza F-beta na validação."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    beta_squared = beta**2
    with np.errstate(divide="ignore", invalid="ignore"):
        fbeta = (1 + beta_squared) * precision * recall / (beta_squared * precision + recall)
    index = int(np.nanargmax(fbeta[:-1]))
    return float(thresholds[index]), float(fbeta[index])


def evaluate(y_true, scores, threshold: float, model: str) -> dict[str, float | int | str]:
    predictions = (np.asarray(scores) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions).ravel()
    return {
        "model": model,
        "threshold": threshold,
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f3": fbeta_score(y_true, predictions, beta=3, zero_division=0),
        "pr_auc": average_precision_score(y_true, scores),
        "false_positives": int(fp), "false_negatives": int(fn), "true_positives": int(tp),
    }


def threshold_options(y_true, scores) -> pd.DataFrame:
    """Retorna alternativas operacionais baseadas em recall desejado."""
    threshold, _ = best_fbeta_threshold(y_true, scores)
    options = [("max_f3", threshold)]
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    for target in (0.80, 0.85, 0.90):
        eligible = np.flatnonzero(recall[:-1] >= target)
        if eligible.size:
            options.append((f"recall_{int(target * 100)}", float(thresholds[eligible[-1]])))
    return pd.DataFrame([evaluate(y_true, scores, value, label) for label, value in options])
