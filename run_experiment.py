"""Executa o experimento reprodutível de detecção de fraudes."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.fraud_detection.data import clean_data, load_data, prepare_splits
from src.fraud_detection.eda import structural_report
from src.fraud_detection.evaluation import best_fbeta_threshold, evaluate, threshold_options
from src.fraud_detection.models import tune_autoencoder, tune_isolation_forest, tune_lof


def save_report(report: pd.DataFrame, name: str, directory: Path) -> None:
    report.to_csv(directory / name, index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Caminho para creditcard.csv")
    parser.add_argument("--results", default="results", help="Diretório de saída")
    parser.add_argument("--quick", action="store_true", help="Usa grades reduzidas")
    parser.add_argument("--skip-autoencoder", action="store_true")
    args = parser.parse_args()
    output = Path(args.results)
    output.mkdir(parents=True, exist_ok=True)

    raw = load_data(args.data)
    pd.DataFrame([structural_report(raw)]).to_csv(output / "data_quality_report.csv", index=False)
    cleaned = clean_data(raw)
    splits = prepare_splits(cleaned)
    pd.DataFrame({"feature": splits.features}).to_csv(output / "selected_features.csv", index=False)
    print(f"Dados: {len(raw):,} linhas originais; {len(cleaned):,} após limpeza.")

    results = []
    lof, lof_report = tune_lof(splits.X_train, splits.y_train, splits.X_val, splits.y_val, args.quick)
    save_report(lof_report, "lof_search.csv", output)
    lof_threshold, _ = best_fbeta_threshold(splits.y_val, -lof.score_samples(splits.X_val.to_numpy()))
    results.append(evaluate(splits.y_test, -lof.score_samples(splits.X_test.to_numpy()), lof_threshold, "LOF"))

    isolation, iso_report = tune_isolation_forest(splits.X_train, splits.y_train, splits.X_val, splits.y_val, args.quick)
    save_report(iso_report, "isolation_forest_search.csv", output)
    iso_scores_val = -isolation.score_samples(splits.X_val)
    iso_threshold, _ = best_fbeta_threshold(splits.y_val, iso_scores_val)
    results.append(evaluate(splits.y_test, -isolation.score_samples(splits.X_test), iso_threshold, "Isolation Forest"))
    save_report(threshold_options(splits.y_val, iso_scores_val), "isolation_threshold_options.csv", output)

    if not args.skip_autoencoder:
        autoencoder, ae_report = tune_autoencoder(splits.X_train, splits.y_train, splits.X_val, splits.y_val, args.quick)
        save_report(ae_report, "autoencoder_search.csv", output)
        val = splits.X_val.to_numpy()
        test = splits.X_test.to_numpy()
        ae_threshold, _ = best_fbeta_threshold(splits.y_val, ((val - autoencoder.predict(val, verbose=0)) ** 2).mean(axis=1))
        results.append(evaluate(splits.y_test, ((test - autoencoder.predict(test, verbose=0)) ** 2).mean(axis=1), ae_threshold, "Autoencoder"))

    final = pd.DataFrame(results).sort_values("f3", ascending=False)
    save_report(final, "test_results.csv", output)
    print(final.to_string(index=False))


if __name__ == "__main__":
    main()
