#!/usr/bin/env python
"""Prédiction unitaire : la fonction que l'API de la semaine 3 appellera.

Usage :
  python src/predict.py "Livraison rapide, très satisfait"
  >>> from predict import predict ; predict("texte")
"""
import os
import sys
import argparse
from functools import lru_cache
from pathlib import Path
from typing import TypedDict

import joblib
import mlflow.pyfunc

RACINE = Path(__file__).resolve().parents[1]


def chemin_modele() -> Path:
    """SENTIMENT_MODELE si elle est définie, sinon le modèle entraîné dans le dépôt."""
    return Path(os.environ.get("SENTIMENT_MODELE") or RACINE / "models" / "sentiment.joblib")


MODELE = chemin_modele()
URI_REGISTRE = "models:/sentiment@champion"


class Resultat(TypedDict):
    """Ce que predict() renvoie : un type précis, que mypy peut suivre (TP4, étape E)."""

    label: str
    score: float


@lru_cache(maxsize=1)
def charger_modele():
    """Chargé une seule fois par processus, pas à chaque appel."""
    if not MODELE.exists():
        raise FileNotFoundError(
            f"modèle introuvable : {MODELE}. Lancez python src/train.py, ou indiquez son chemin dans la variable SENTIMENT_MODELE"
        )
    return joblib.load(MODELE)


def predict(texte: str) -> Resultat:
    """Renvoie {'label': 'positive'|'negative', 'score': float}."""
    if not isinstance(texte, str) or not texte.strip():
        raise ValueError("texte vide")
    pipeline = charger_modele()
    etiquette = pipeline.predict([texte])[0]
    score = float(pipeline.predict_proba([texte]).max())
    return {"label": str(etiquette), "score": round(score, 4)}


@lru_cache(maxsize=1)
def charger_registre():
    """Charge le modèle servi depuis l'alias champion du registre MLflow."""
    return mlflow.pyfunc.load_model(URI_REGISTRE)


def predire(texte: str, registre: bool = False) -> Resultat:
    if not isinstance(texte, str) or not texte.strip():
        raise ValueError("texte vide")
    if registre:
        modele = charger_registre()
        resultat = modele.predict([texte])
        etiquette = str(resultat[0])
        return {"label": etiquette, "score": 1.0}
    return predict(texte)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("textes", nargs="*", help="avis à prédire")
    parser.add_argument("--registre", action="store_true", help="charger models:/sentiment@champion")
    args = parser.parse_args()
    textes = args.textes
    if not textes:
        parser.print_help()
        return 2
    for texte in textes:
        resultat = predire(texte, args.registre)
        print(f"{resultat['label']} {texte}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
