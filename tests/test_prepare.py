from pathlib import Path

import pandas as pd

from src.prepare import nettoyer, preparer

RACINE = Path(__file__).resolve().parents[1]


def test_nettoyage_vide_dedoublonne():
    df = pd.DataFrame({
        "review": ["Bonjour", "  ", None, "Bonjour"],
        "label": ["positive", "positive", "negative", "negative"],
    })
    cleaned = nettoyer(df)
    assert len(cleaned) == 1
    assert cleaned.iloc[0]["review"] == "Bonjour"


def test_decoupage_sans_recouvrement(tmp_path):
    source = tmp_path / "reviews.csv"
    pd.DataFrame({
        "review": [f"avis {i}" for i in range(40)],
        "label": ["positive"] * 20 + ["negative"] * 20,
    }).to_csv(source, index=False)
    n_train, n_test = preparer(source, seed=42, test_size=0.25)
    train = pd.read_csv(RACINE / "data" / "prepared" / "train.csv")
    test = pd.read_csv(RACINE / "data" / "prepared" / "test.csv")
    assert n_train + n_test == 40
    assert set(train["review"]).isdisjoint(test["review"])
