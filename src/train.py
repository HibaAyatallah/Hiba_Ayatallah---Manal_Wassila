#!/usr/bin/env python
"""Entraîne le modèle de sentiment et journalise l'expérience dans MLflow."""
import argparse
import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline

RACINE = Path(__file__).resolve().parents[1]
PARAMS = RACINE / "params.yaml"
TRAIN = RACINE / "data" / "prepared" / "train.csv"
TEST = RACINE / "data" / "prepared" / "test.csv"
MODELE = RACINE / "models" / "sentiment.joblib"
METRIQUES = RACINE / "models" / "metrics.json"


def lire_parametres(ngram_max: int | None = None, min_df: int | None = None) -> dict:
    params = yaml.safe_load(PARAMS.read_text(encoding="utf-8"))["train"]
    if ngram_max is not None:
        params["ngram_max"] = ngram_max
    if min_df is not None:
        params["min_df"] = min_df
    return params


def construire_pipeline(ngram_max: int, min_df: int, seed: int) -> Pipeline:
    if ngram_max < 1:
        raise ValueError("ngram_max doit être supérieur ou égal à 1")
    if min_df < 1:
        raise ValueError("min_df doit être supérieur ou égal à 1")
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, ngram_max),
            min_df=min_df,
            sublinear_tf=True,
        )),
        ("clf", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=seed,
        )),
    ])


def entrainer(params: dict) -> tuple[Pipeline, float, str]:
    train = pd.read_csv(TRAIN)
    test = pd.read_csv(TEST)
    pipeline = construire_pipeline(
        int(params["ngram_max"]),
        int(params["min_df"]),
        int(params["seed"]),
    )
    pipeline.fit(train["review"], train["label"])
    rapport = classification_report(
        test["label"],
        pipeline.predict(test["review"]),
        output_dict=True,
        zero_division=0,
    )
    f1 = float(rapport["macro avg"]["f1-score"])

    MODELE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODELE)
    METRIQUES.write_text(json.dumps({
        "source": "demo",
        "n_train": len(train),
        "n_test": len(test),
        "f1_macro": round(f1, 4),
        "accuracy": round(float(rapport["accuracy"]), 4),
        "recall_negative": round(float(rapport["negative"]["recall"]), 4),
        "recall_positive": round(float(rapport["positive"]["recall"]), 4),
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    mlflow.set_experiment("sentiment-app")
    with mlflow.start_run(run_name=f"tfidf-logreg-ngram{params['ngram_max']}") as run:
        mlflow.log_params({
            "ngram_max": int(params["ngram_max"]),
            "min_df": int(params["min_df"]),
            "seed": int(params["seed"]),
        })
        mlflow.log_metric("f1_macro", f1)
        mlflow.log_artifact(str(METRIQUES))
        mlflow.sklearn.log_model(pipeline, name="model")
    return pipeline, f1, run.info.run_id


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ngram-max", type=int)
    parser.add_argument("--min-df", type=int)
    args = parser.parse_args()
    params = lire_parametres(args.ngram_max, args.min_df)
    _, f1, run_id = entrainer(params)
    print(f"F1 macro (test) : {f1:.4f} | run MLflow : {run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
