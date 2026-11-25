import csv
from pathlib import Path

from src import make_demo

RACINE = Path(__file__).resolve().parents[1]
CSV = RACINE / "data" / "demo_reviews.csv"


def test_demo_est_reproductible():
    make_demo.main()
    before = CSV.read_bytes()
    make_demo.main()
    assert CSV.read_bytes() == before


def test_demo_290_avis_uniques_et_labels_valides():
    make_demo.main()
    with CSV.open(encoding="utf-8", newline="") as fichier:
        lignes = list(csv.DictReader(fichier))
    assert len(lignes) == 290
    assert len({ligne["review"] for ligne in lignes}) == len(lignes)
    assert set(ligne["label"] for ligne in lignes) <= {"positive", "negative"}
