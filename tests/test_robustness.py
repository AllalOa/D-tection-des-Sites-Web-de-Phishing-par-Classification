"""
tests/test_robustness.py — Vérification des expérimentations de robustesse,
sensibilité syntaxique, G2, calibration indépendante et sensibilité par hôte.
"""

import pandas as pd
import pytest

from src.config import TABLES_DIR
from src.robustness import (
    _subgroup_masks,
    _transform_force_https,
    _transform_strip_www,
    _transform_toggle_root_slash,
    _transform_uppercase_host,
)


class TestUrlTransformsAndSubgroups:
    def test_subgroup_masks_g1_g2(self):
        urls = pd.Series([
            "https://www.python.org",
            "https://www.python.org/",
            "https://www.github.com/settings/profile",
            "http://www.example.com",
        ])
        g1, g2 = _subgroup_masks(urls)
        assert list(g1) == [True, True, True, False]
        assert list(g2) == [True, True, False, False]

    def test_url_transformations_behaviour(self):
        assert _transform_uppercase_host("https://www.example.com/a") == "https://WWW.EXAMPLE.COM/a"
        assert _transform_toggle_root_slash("https://www.example.com") == "https://www.example.com/"
        assert _transform_toggle_root_slash("https://www.example.com/") == "https://www.example.com"
        assert _transform_strip_www("https://www.example.com/a") == "https://example.com/a"
        assert _transform_force_https("http://example.com/a") == "https://example.com/a"


class TestGeneratedScientificTables:
    @pytest.mark.parametrize("filename", [
        "feature_ablation_results.csv",
        "url_sensitivity_results.csv",
        "subgroup_g2_detailed.csv",
        "domain_generalization_splits.csv",
        "calibration_independent_check.csv",
        "statistical_host_sensitivity.csv",
    ])
    def test_robustness_tables_valid(self, filename):
        path = TABLES_DIR / filename
        if not path.is_file():
            pytest.skip(f"{filename} non généré.")
        df = pd.read_csv(path)
        assert not df.empty

    def test_independent_calibration_reduces_ece_on_c(self):
        path = TABLES_DIR / "calibration_independent_check.csv"
        if not path.is_file():
            pytest.skip("calibration_independent_check.csv non généré.")
        df = pd.read_csv(path)
        for model in ("RandomForest", "HistGradientBoosting"):
            sub = df[(df["experiment"] == "C") & (df["model"] == model)]
            raw_ece = float(sub[sub["calibration"] == "Raw"]["indep_oof_val_ece"].iloc[0])
            iso_ece = float(sub[sub["calibration"] == "Isotonic"]["indep_oof_val_ece"].iloc[0])
            assert iso_ece < raw_ece
