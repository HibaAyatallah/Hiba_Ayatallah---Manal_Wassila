#!/usr/bin/env python
"""Sélectionne le meilleur run terminé et place son modèle en alias champion."""
import sys
from pathlib import Path

import mlflow
import yaml
from mlflow.tracking import MlflowClient

RACINE = Path(__file__).resolve().parents[1]
PARAMS = RACINE / "params.yaml"
EXPERIMENT = "sentiment-app"
MODEL_NAME = "sentiment"


def promouvoir(min_f1: float) -> int:
    experiment = mlflow.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        print("Aucune expérience sentiment-app.")
        return 1
    runs = mlflow.search_runs(
        experiment_names=[EXPERIMENT],
        filter_string="attribute.status = 'FINISHED'",
        order_by=["metrics.f1_macro DESC"],
        max_results=1,
    )
    if runs.empty:
        print("Aucun run terminé.")
        return 1
    row = runs.iloc[0]
    run_id = str(row["run_id"])
    f1 = float(row["metrics.f1_macro"])
    if f1 < min_f1:
        print(f"Refusé : F1 {f1:.4f} < seuil {min_f1:.2f} (run {run_id})")
        return 1

    source = f"runs:/<RUN_ID>/model".replace("<RUN_ID>", run_id)
    try:
        registered = mlflow.register_model(source, MODEL_NAME)
        MlflowClient().set_registered_model_alias(MODEL_NAME, "champion", registered.version)
    except Exception as exc:
        print(f"Promotion impossible : {exc}")
        return 1
    print(f"Promu : version {registered.version} (F1 {f1:.4f}, run {run_id})")
    return 0


def main() -> int:
    params = yaml.safe_load(PARAMS.read_text(encoding="utf-8"))
    return promouvoir(float(params["promote"]["min_f1"]))


if __name__ == "__main__":
    raise SystemExit(main())
