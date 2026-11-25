from pathlib import Path

import yaml

RACINE = Path(__file__).resolve().parents[1]


def test_fichiers_pipeline_coherents():
    dvc = yaml.safe_load((RACINE / "dvc.yaml").read_text(encoding="utf-8"))
    params = yaml.safe_load((RACINE / "params.yaml").read_text(encoding="utf-8"))
    mlproject = (RACINE / "MLproject").read_text(encoding="utf-8")
    assert "prepare" in dvc["stages"] and "train" in dvc["stages"]
    assert params["train"]["ngram_max"] in (1, 2, 3)
    assert "ngram_max" in mlproject
