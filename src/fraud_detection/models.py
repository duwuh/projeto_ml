"""Treinamento e busca de hiperparâmetros dos três detectores."""
from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

from .data import RANDOM_STATE
from .evaluation import best_fbeta_threshold


def _normal_train(X_train: pd.DataFrame, y_train: pd.Series) -> np.ndarray:
    return X_train.loc[y_train == 0].to_numpy()


def tune_lof(X_train, y_train, X_val, y_val, quick: bool = False):
    candidates = [20, 50] if quick else [10, 20, 30, 50, 100, 150]
    normal, validation = _normal_train(X_train, y_train), X_val.to_numpy()
    rows = []
    for neighbors in candidates:
        model = LocalOutlierFactor(n_neighbors=neighbors, metric="euclidean", novelty=True, n_jobs=-1).fit(normal)
        threshold, f3 = best_fbeta_threshold(y_val, -model.score_samples(validation))
        rows.append({"n_neighbors": neighbors, "metric": "euclidean", "threshold": threshold, "f3": f3})
    report = pd.DataFrame(rows).sort_values("f3", ascending=False).reset_index(drop=True)
    params = report.iloc[0][["n_neighbors", "metric"]].to_dict()
    params["n_neighbors"] = int(params["n_neighbors"])
    champion = LocalOutlierFactor(**params, novelty=True, n_jobs=-1).fit(normal)
    return champion, report


def tune_isolation_forest(X_train, y_train, X_val, y_val, quick: bool = False):
    grid = ([100, 200], [256, 512], [0.7, 1.0]) if quick else ([100, 150, 200, 300], [256, 512, 1024], [0.5, 0.7, 0.85, 1.0])
    normal = _normal_train(X_train, y_train)
    rows = []
    for estimators, samples, features in product(*grid):
        params = {"n_estimators": estimators, "max_samples": samples, "max_features": features}
        model = IsolationForest(**params, random_state=RANDOM_STATE, n_jobs=-1).fit(normal)
        threshold, f3 = best_fbeta_threshold(y_val, -model.score_samples(X_val))
        rows.append({**params, "threshold": threshold, "f3": f3})
    report = pd.DataFrame(rows).sort_values("f3", ascending=False).reset_index(drop=True)
    params = report.iloc[0][["n_estimators", "max_samples", "max_features"]].to_dict()
    params["n_estimators"] = int(params["n_estimators"])
    params["max_samples"] = int(params["max_samples"])
    params["max_features"] = float(params["max_features"])
    champion = IsolationForest(**params, random_state=RANDOM_STATE, n_jobs=-1).fit(normal)
    return champion, report


def tune_autoencoder(X_train, y_train, X_val, y_val, quick: bool = False):
    """Busca a arquitetura por PR-AUC; TensorFlow é importado apenas quando necessário."""
    import tensorflow as tf
    from sklearn.metrics import average_precision_score

    tf.keras.utils.set_random_seed(RANDOM_STATE)
    normal, validation = _normal_train(X_train, y_train), X_val.to_numpy()
    grid = ([8], [18], ["tanh"], [0.001]) if quick else ([4, 8, 12], [14, 18], ["tanh", "elu", "relu"], [0.001, 0.0005])
    rows, best_model = [], None
    for bottleneck, hidden, activation, rate in product(*grid):
        inputs = tf.keras.Input(shape=(normal.shape[1],))
        encoded = tf.keras.layers.Dense(hidden, activation=activation)(inputs)
        compressed = tf.keras.layers.Dense(bottleneck, activation=activation)(encoded)
        decoded = tf.keras.layers.Dense(hidden, activation=activation)(compressed)
        outputs = tf.keras.layers.Dense(normal.shape[1], activation="linear")(decoded)
        model = tf.keras.Model(inputs, outputs)
        model.compile(optimizer=tf.keras.optimizers.Adam(rate), loss="mse")
        stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
        model.fit(normal, normal, validation_split=0.15, epochs=50, batch_size=512, callbacks=[stop], verbose=0)
        scores = np.mean((validation - model.predict(validation, verbose=0)) ** 2, axis=1)
        pr_auc = average_precision_score(y_val, scores)
        row = {"bottleneck_dim": bottleneck, "hidden_dim": hidden, "activation": activation, "learning_rate": rate, "pr_auc": pr_auc}
        rows.append(row)
        if best_model is None or pr_auc > max(item["pr_auc"] for item in rows[:-1]):
            best_model = model
    report = pd.DataFrame(rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)
    return best_model, report
