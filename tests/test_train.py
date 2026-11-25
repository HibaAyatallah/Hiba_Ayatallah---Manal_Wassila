import pytest

from src.train import construire_pipeline


def test_ngram_inferieur_a_un_refuse():
    with pytest.raises(ValueError, match="ngram_max"):
        construire_pipeline(0, 2, 42)


def test_min_df_inferieur_a_un_refuse():
    with pytest.raises(ValueError, match="min_df"):
        construire_pipeline(2, 0, 42)
