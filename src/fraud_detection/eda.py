"""Funções de análise exploratória extraídas do notebook original."""
from __future__ import annotations

import pandas as pd
from scipy.stats import kruskal

from .data import OUTLIER_COLUMNS


def structural_report(frame: pd.DataFrame) -> dict[str, object]:
    """Resume dimensões, ausências, duplicatas e distribuição da classe."""
    counts = frame["Class"].value_counts().sort_index()
    return {
        "rows": len(frame),
        "columns": len(frame.columns),
        "missing_values": int(frame.isna().sum().sum()),
        "duplicate_rows": int(frame.duplicated().sum()),
        "legitimate_transactions": int(counts.get(0, 0)),
        "fraud_transactions": int(counts.get(1, 0)),
        "fraud_rate": float(frame["Class"].mean()),
    }


def outlier_report(frame: pd.DataFrame, multiplier: float = 3.0) -> pd.DataFrame:
    """Conta outliers por IQR entre as transações legítimas, sem removê-los."""
    rows = []
    for column in OUTLIER_COLUMNS:
        normal = frame.loc[frame["Class"] == 0, column]
        q1, q3 = normal.quantile([0.25, 0.75])
        lower, upper = q1 - multiplier * (q3 - q1), q3 + multiplier * (q3 - q1)
        count = int(((frame["Class"] == 0) & ~frame[column].between(lower, upper)).sum())
        rows.append({"feature": column, "lower_bound": lower, "upper_bound": upper, "normal_outliers": count})
    return pd.DataFrame(rows)


def correlation_report(frame: pd.DataFrame) -> pd.Series:
    """Ordena as correlações de Pearson com a classe alvo."""
    return frame.corr(numeric_only=True)["Class"].sort_values(ascending=False)


def kruskal_report(frame: pd.DataFrame, features: tuple[str, ...] = ("V17", "V14", "V12", "V10", "Amount", "Time")) -> pd.DataFrame:
    """Testa se as distribuições de fraudes e legítimas diferem por atributo."""
    rows = []
    for feature in features:
        statistic, p_value = kruskal(frame.loc[frame["Class"] == 0, feature], frame.loc[frame["Class"] == 1, feature])
        rows.append({"feature": feature, "statistic": statistic, "p_value": p_value, "significant_at_5pct": p_value < 0.05})
    return pd.DataFrame(rows)
