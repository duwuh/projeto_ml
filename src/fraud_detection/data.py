"""Carga, limpeza e preparação dos dados."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler


RANDOM_STATE = 42
OUTLIER_COLUMNS = ("V17", "V14", "V12", "V10")


@dataclass
class Splits:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series
    features: list[str]


def load_data(path: str | Path) -> pd.DataFrame:
    """Lê o CSV do Kaggle e valida as colunas necessárias."""
    frame = pd.read_csv(path)
    required = {"Class", "Amount", "Time"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"CSV sem as colunas obrigatórias: {sorted(missing)}")
    return frame


def clean_data(frame: pd.DataFrame, iqr_multiplier: float = 3.0) -> pd.DataFrame:
    """Remove duplicatas e outliers extremos somente entre transações legítimas."""
    data = frame.drop_duplicates().copy()
    for column in OUTLIER_COLUMNS:
        normal = data.loc[data["Class"] == 0, column]
        q1, q3 = normal.quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - iqr_multiplier * iqr, q3 + iqr_multiplier * iqr
        extreme_normal = (data["Class"] == 0) & ~data[column].between(lower, upper)
        data = data.loc[~extreme_normal].copy()
    data["amount_to_mean_ratio"] = data["Amount"] / data["Amount"].mean()
    return data


def prepare_splits(frame: pd.DataFrame, correlation_threshold: float = 0.01) -> Splits:
    """Cria divisão 60/20/20, escala sem vazamento e seleciona atributos."""
    X, y = frame.drop(columns="Class"), frame["Class"].astype(int)
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.25, stratify=y_train_val,
        random_state=RANDOM_STATE,
    )
    for column in ("Amount", "Time"):
        scaler = RobustScaler()
        scaled_name = f"scaled_{column.lower()}"
        X_train[scaled_name] = scaler.fit_transform(X_train[[column]])
        X_val[scaled_name] = scaler.transform(X_val[[column]])
        X_test[scaled_name] = scaler.transform(X_test[[column]])
    X_train, X_val, X_test = (x.drop(columns=["Amount", "Time"]) for x in (X_train, X_val, X_test))

    correlations = pd.concat([X_train, y_train], axis=1).corr(numeric_only=True)["Class"].abs()
    features = correlations[correlations >= correlation_threshold].index.drop("Class").tolist()
    for feature in ("amount_to_mean_ratio", "scaled_amount", "scaled_time"):
        if feature in X_train and feature not in features:
            features.append(feature)
    return Splits(X_train[features], X_val[features], X_test[features], y_train, y_val, y_test, features)
