"""
tests/test_explain.py — Tests unitaires de l'explicabilité locale et globale SHAP.
Équipe : PROJ-IASD01 (IASD15 / SIAD14)
Projet : PROJ-IASD01 — Détection des sites de phishing par classification
"""

import time
import pytest
from src.explain import PhishExplainer, get_explainer, explain_url
from src.predict import InvalidURLError


@pytest.fixture(scope="module")
def explainer_c():
    """Initialise une fois l'explainer pour l'expérience C."""
    return get_explainer("C")


class TestPhishExplainerInit:
    def test_explainer_initialization_c(self, explainer_c):
        """Vérifie l'initialisation correcte de TreeExplainer sur l'expérience C."""
        assert explainer_c.experiment == "C"
        assert len(explainer_c.feature_names) == 18
        assert explainer_c.classifier is not None
        assert explainer_c.explainer is not None
        assert 0.0 <= explainer_c.base_value <= 1.0

    def test_explainer_initialization_d(self):
        """Vérifie l'initialisation sur l'expérience D."""
        exp_d = get_explainer("D")
        assert exp_d.experiment == "D"
        assert len(exp_d.feature_names) == 10
        assert 0.0 <= exp_d.base_value <= 1.0


class TestShapAdditivityAndValues:
    @pytest.mark.parametrize("url", [
        "https://www.google.com/",
        "https://www.service-login.com/",
        "https://secure-banking-alert.account-update.xyz/login.php",
    ])
    def test_exact_local_additivity(self, explainer_c, url):
        """
        Vérifie la propriété fondamentale de Shapley (Efficience / Additivité locale) :
        phi_0 + sum(phi_i) == f(x) (erreur < 1e-4)
        """
        res = explainer_c.explain(url)
        assert res["success"] is True
        assert res["additivity_valid"] is True
        assert res["additivity_error"] < 1e-4
        assert abs(res["predicted_proba"] - res["reconstructed_proba"]) < 1e-4

    def test_top_factors_ordering(self, explainer_c):
        """Vérifie que les facteurs de risque sont correctement triés par amplitude."""
        res = explainer_c.explain("https://www.service-login.com/")
        
        # Facteurs phishing triés par shap_value décroissante
        phish_vals = [f["shap_value"] for f in res["top_phishing_factors"]]
        assert phish_vals == sorted(phish_vals, reverse=True)
        
        # Facteurs légitimes triés par shap_value croissante (les plus négatifs d'abord)
        legit_vals = [f["shap_value"] for f in res["top_legitimate_factors"]]
        assert legit_vals == sorted(legit_vals)


class TestInputValidationAndPerformance:
    @pytest.mark.parametrize("invalid_url", [
        "",
        "   ",
        "not_a_valid_url",
        "ftp://invalid-scheme.com",
        "http://",
        "https://",
    ])
    def test_invalid_url_raises(self, explainer_c, invalid_url):
        """Vérifie que les entrées malformées déclenchent InvalidURLError ou ValueError."""
        with pytest.raises((InvalidURLError, ValueError)):
            explainer_c.explain(invalid_url)

    def test_computation_latency_under_300ms(self, explainer_c):
        """Vérifie que l'explication locale s'exécute en moins de 300 ms en mode chaud."""
        # Appel à chaud
        url = "https://www.service-login.com/"
        _ = explainer_c.explain(url)

        t0 = time.perf_counter()
        res = explainer_c.explain(url)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        assert elapsed_ms < 300.0, f"Temps d'exécution excessif : {elapsed_ms:.2f} ms"
        assert res["latency_ms"] < 300.0

    def test_missing_features_and_nan_fallback(self, explainer_c, monkeypatch):
        """
        Vérifie la robustesse face à des descripteurs manquants ou corrompus (NaN/None) :
        1. Clé absente du dictionnaire extrait -> repli automatique à 0.0 dans _extract_features_df.
        2. Valeur None ou NaN -> conversion robuste à 0.0 et maintien strict de l'additivité SHAP.
        """
        import src.explain as exp_mod
        orig_compute = exp_mod.compute_url_features

        # Cas 1 : clé absente
        def mock_missing_key(url):
            feats = orig_compute(url)
            feats.pop("URLLength", None)
            feats.pop("DomainLength", None)
            return feats

        monkeypatch.setattr(exp_mod, "compute_url_features", mock_missing_key)
        df_extracted = explainer_c._extract_features_df("https://www.service-login.com/")
        assert df_extracted["URLLength"].iloc[0] == 0.0
        assert df_extracted["DomainLength"].iloc[0] == 0.0

        res_missing = explainer_c.explain("https://www.service-login.com/")
        assert res_missing["success"] is True
        assert res_missing["additivity_valid"] is True
        assert res_missing["additivity_error"] < 1e-4

        # Cas 2 : valeur None ou NaN
        def mock_corrupted_values(url):
            feats = orig_compute(url)
            feats["URLLength"] = None
            feats["NoOfSubDomain"] = float("nan")
            return feats

        monkeypatch.setattr(exp_mod, "compute_url_features", mock_corrupted_values)
        df_corrupted = explainer_c._extract_features_df("https://www.service-login.com/")
        assert df_corrupted["URLLength"].iloc[0] == 0.0
        assert df_corrupted["NoOfSubDomain"].iloc[0] == 0.0

        res_corrupted = explainer_c.explain("https://www.service-login.com/")
        assert res_corrupted["success"] is True
        assert res_corrupted["additivity_valid"] is True
        assert res_corrupted["additivity_error"] < 1e-4
        assert set(res_corrupted["fallback_features_used"]) >= {"URLLength", "NoOfSubDomain"}


class TestAlignmentCalibrationAndGlobal:
    def test_transformed_feature_alignment_not_scrambled(self, explainer_c):
        """Vérifie que les noms transformés du ColumnTransformer correspondent exactement aux descripteurs."""
        assert set(explainer_c.transformed_feature_names) == set(explainer_c.feature_names)
        assert len(explainer_c.transformed_feature_names) == len(explainer_c.feature_names)
        # Vérifie que IsHTTPS change bien la contribution d'IsHTTPS et pas celle d'une autre colonne par permutation
        res_http = explainer_c.explain("http://www.example.org/login")
        res_https = explainer_c.explain("https://www.example.org/login")
        assert res_http["feature_order_verified"] is True
        assert res_http["contributions"]["IsHTTPS"] > res_https["contributions"]["IsHTTPS"]

    def test_schemeless_url_supported_in_exp_d(self):
        """L'expérience D (Host-only) accepte les noms d'hôtes sans schéma explicite."""
        exp_d = get_explainer("D")
        res = exp_d.explain("secure-banking-alert.xyz")
        assert res["success"] is True
        assert res["experiment"] == "D"
        assert res["additivity_valid"] is True
        assert res["additivity_error"] < 1e-4

    def test_risk_summary_and_interpretations_present(self, explainer_c):
        res = explainer_c.explain("https://www.google.com/")
        assert "raw_model_score" in res
        assert "risk_level" in res
        assert res["risk_level"] in ("Faible", "Modéré", "Élevé", "Critique")
        assert isinstance(res["human_summary"], str) and len(res["human_summary"]) > 20
        assert res["fallback_features_used"] == []
        for factor in res["top_phishing_factors"] + res["top_legitimate_factors"]:
            assert "interpretation" in factor and factor["interpretation"]

    def test_explain_global_df(self, explainer_c):
        import pandas as pd
        from src.url_features import compute_url_features

        urls = [
            "https://www.google.com/",
            "http://192.168.1.1/login.php",
            "https://www.wikipedia.org/wiki/Data_mining",
            "http://secure-verify-account.xyz/auth?id=123",
        ]
        rows = [compute_url_features(u) for u in urls]
        df_in = pd.DataFrame(rows)[explainer_c.feature_names]
        df_imp = explainer_c.explain_global_df(df_in, max_samples=4)
        assert len(df_imp) == len(explainer_c.feature_names)
        assert df_imp["mean_abs_shap"].is_monotonic_decreasing
        assert (df_imp["mean_abs_shap"] >= 0).all()

    def test_non_tree_classifier_raises_clear_error(self, tmp_path):
        import joblib
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        import numpy as np

        pipe = Pipeline([("classifier", LogisticRegression().fit(np.array([[0, 1], [1, 0]]), [0, 1]))])
        bad_model = tmp_path / "lr_model.joblib"
        joblib.dump(pipe, bad_model)
        with pytest.raises(RuntimeError, match="compatible TreeExplainer"):
            PhishExplainer(experiment="C", model_path=bad_model)


class TestVisualizationAndHelper:
    def test_waterfall_plot_base64_generation(self, explainer_c):
        """Vérifie que la visualisation base64 est générée sans erreur."""
        b64 = explainer_c.generate_waterfall_plot_base64("https://www.service-login.com/")
        assert isinstance(b64, str)
        assert b64.startswith("data:image/png;base64,")
        assert len(b64) > 1000  # Image PNG valide et non vide

    def test_explain_url_helper_function(self):
        """Vérifie l'utilitaire top-level explain_url."""
        res = explain_url("https://www.google.com/")
        assert res["success"] is True
        assert res["verdict"] in ("phishing", "legitime")
        assert 0.0 <= res["predicted_proba"] <= 1.0
        assert "contributions" in res

    @pytest.mark.parametrize("exp", ["C", "D"])
    def test_hgb_tree_shap_log_odds_additivity(self, exp):
        """Vérifie TreeSHAP en espace log-odds sur HistGradientBoosting (C et D) + Waterfall."""
        target = "https://www.python.org" if exp == "C" else "secure-banking-alert.xyz"
        expl = get_explainer(experiment=exp, model_type="hist_gradient_boosting")
        res = expl.explain(target)
        assert res["success"] is True
        assert res["shap_space"] == "log_odds"
        assert res["additivity_valid"] is True
        assert res["additivity_error"] < 1e-4
        assert res["calibrated_risk"] is not None
        b64 = expl.generate_waterfall_plot_base64(target)
        assert b64.startswith("data:image/png;base64,")
