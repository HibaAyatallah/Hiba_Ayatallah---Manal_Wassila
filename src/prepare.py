#!/usr/bin/env python
"""Nettoie le jeu d'avis et produit des jeux train/test reproductibles."""
import argparse
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

RACINE = Path(__file__).resolve().parents[1]
PARAMS = RACINE / "params.yaml"
SORTIE = RACINE / "data" / "prepared"


def nettoyer(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.dropna(subset=["review", "label"])
        .loc[df["review"].str.strip().ne("")]
        .drop_duplicates(subset=["review"])
        .reset_index(drop=True)
    )


def preparer(source: Path, seed: int, test_size: float) -> tuple[int, int]:
    df = nettoyer(pd.read_csv(source))
    train, test = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=df["label"],
    )
    SORTIE.mkdir(parents=True, exist_ok=True)
    train.to_csv(SORTIE / "train.csv", index=False)
    test.to_csv(SORTIE / "test.csv", index=False)
    return len(train), len(test)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    params = yaml.safe_load(PARAMS.read_text(encoding="utf-8"))
    n_train, n_test = preparer(
        args.source,
        seed=int(params["prepare"]["seed"]),
        test_size=float(params["prepare"]["test_size"]),
    )
    print(f"train : {n_train} avis")
    print(f"test : {n_test} avis")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
