"""
src/robustness.py — Étude approfondie de robustesse face au biais du dataset PhiUSIIL.

Expérimentations reproductibles (graine RANDOM_STATE = 42, sans fuite de test) :
1. Ablation des caractéristiques (C complet 18 vars, sans IsHTTPS, sans raccourcis
   préfixe/longueur, ratios/structure lexicaux, D HOST_ONLY, PrefixRule).
2. Robustesse aux transformations syntaxiques d'URL (tests de sensibilité synthétiques
   sur échantillon stratifié : casse d'hôte, slash final racine, suppression www., HTTPS).
3. Analyse détaillée du sous-groupe difficile G2 (https://www.<domaine>/ sans chemin)
   et comparaison multi-modèles + SHAP G2.
4. Généralisation par domaine sur 5 seeds GroupShuffleSplit (Host vs RegistrableDomain_PSL).

Usage :
    python -u -m src.robustness
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    FIGURES_DIR,
    GROUP_COL,
    HOST_FEATURES,
    HOST_FEATURES_CSV,
    MODELS_DIR,
    RANDOM_STATE,
    TABLES_DIR,
    TARGET_COL,
    TEST_SIZE,
    URL_FEATURES_CSV,
    URL_ONLY_FEATURES,
)
from src.ml_benchmark import compute_full_classification_metrics
from src.preprocessing import build_pipeline
from src.research.psl import get_registrable_domain
from src.split import make_train_test_split
from src.url_features import compute_url_features


def _subgroup_masks(urls: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Retourne les masques booléens G1 (https://www.*) et G2 (G1 sans chemin/requête/fragment)."""
    u_str = urls.astype(str)
    g1 = u_str.str.startswith("https://www.")

    def _is_g2(val: str) -> bool:
        if not val.startswith("https://www."):
            return False
        try:
            parts = urlsplit(val)
        except ValueError:
            return False
        return parts.path in ("", "/") and not parts.query and not parts.fragment

    g2 = u_str.map(_is_g2)
    return g1, g2


def run_feature_ablation(
    df_c_train: pd.DataFrame,
    df_c_test: pd.DataFrame,
    df_d_train: pd.DataFrame,
    df_d_test: pd.DataFrame,
) -> pd.DataFrame:
    """Expérimentation 1 : Ablation des caractéristiques sur Global, G1 et G2."""
    print("[robustness] 1/4 Ablation des caractéristiques...")
    g1_mask, g2_mask = _subgroup_masks(df_c_test["URL"])
    y_test = df_c_test[TARGET_COL].to_numpy()
    y_g1 = y_test[g1_mask.to_numpy()]
    y_g2 = y_test[g2_mask.to_numpy()]

    specs: list[tuple[str, str, pd.DataFrame, pd.DataFrame, list[str], Any]] = [
        (
            "C_full_18 (RF)",
            "Modèle C complet (18 variables URL_ONLY)",
            df_c_train,
            df_c_test,
            list(URL_ONLY_FEATURES),
            RandomForestClassifier(n_estimators=200, max_depth=20, random_state=RANDOM_STATE, n_jobs=-1),
        ),
        (
            "C_full_18 (HistGB)",
            "Modèle C complet (HistGradientBoosting GridSearchCV)",
            df_c_train,
            df_c_test,
            list(URL_ONLY_FEATURES),
            HistGradientBoostingClassifier(max_iter=150, max_depth=12, learning_rate=0.1, random_state=RANDOM_STATE),
        ),
        (
            "C_no_IsHTTPS_17 (RF)",
            "Ablation du protocole IsHTTPS (17 variables)",
            df_c_train,
            df_c_test,
            [f for f in URL_ONLY_FEATURES if f != "IsHTTPS"],
            RandomForestClassifier(n_estimators=200, max_depth=20, random_state=RANDOM_STATE, n_jobs=-1),
        ),
        (
            "C_no_prefix_len_14 (RF)",
            "Sans IsHTTPS, URLLength, NoOfLettersInURL, LetterRatioInURL (14 vars)",
            df_c_train,
            df_c_test,
            [
                f for f in URL_ONLY_FEATURES
                if f not in {"IsHTTPS", "URLLength", "NoOfLettersInURL", "LetterRatioInURL"}
            ],
            RandomForestClassifier(n_estimators=200, max_depth=20, random_state=RANDOM_STATE, n_jobs=-1),
        ),
        (
            "C_lexical_ratios_10 (RF)",
            "Uniquement structure & ratios (sans longueurs brutes ni IsHTTPS, 10 vars)",
            df_c_train,
            df_c_test,
            [
                "IsDomainIP", "TLDLength", "NoOfSubDomain", "HasObfuscation",
                "ObfuscationRatio", "DegitRatioInURL", "NoOfEqualsInURL",
                "NoOfQMarkInURL", "NoOfAmpersandInURL", "SpacialCharRatioInURL",
            ],
            RandomForestClassifier(n_estimators=200, max_depth=20, random_state=RANDOM_STATE, n_jobs=-1),
        ),
        (
            "D_host_only_10 (RF)",
            "Modèle D HOST_ONLY (10 variables du nom d'hôte normalisé)",
            df_d_train,
            df_d_test,
            list(HOST_FEATURES),
            RandomForestClassifier(n_estimators=200, max_depth=20, random_state=RANDOM_STATE, n_jobs=-1),
        ),
    ]

    rows: list[dict[str, Any]] = []
    for name, desc, d_tr, d_te, cols, clf in specs:
        pipe = build_pipeline(cols, clf, use_tld=False, model_name=name)
        pipe.fit(d_tr[cols], d_tr[TARGET_COL].to_numpy())
        probs = pipe.predict_proba(d_te[cols])[:, 1]
        m_glob = compute_full_classification_metrics(y_test, probs, threshold=0.5)
        m_g1 = compute_full_classification_metrics(y_g1, probs[g1_mask.to_numpy()], threshold=0.5)
        m_g2 = compute_full_classification_metrics(y_g2, probs[g2_mask.to_numpy()], threshold=0.5)
        rows.append({
            "variant": name,
            "n_features": len(cols),
            "description": desc,
            "global_pr_auc": round(m_glob["pr_auc"], 6),
            "global_roc_auc": round(m_glob["roc_auc"], 6),
            "global_f1": round(m_glob["f1"], 6),
            "global_precision": round(m_glob["precision"], 6),
            "global_recall": round(m_glob["recall"], 6),
            "global_fp": m_glob["FP"],
            "global_fn": m_glob["FN"],
            "g1_pr_auc": round(m_g1["pr_auc"], 6),
            "g1_f1": round(m_g1["f1"], 6),
            "g2_pr_auc": round(m_g2["pr_auc"], 6),
            "g2_roc_auc": round(m_g2["roc_auc"], 6),
            "g2_f1": round(m_g2["f1"], 6),
            "g2_fp": m_g2["FP"],
            "g2_fn": m_g2["FN"],
        })
        print(f"  {name:26s} | Global PR-AUC={m_glob['pr_auc']:.4f} F1={m_glob['f1']:.4f} | G2 PR-AUC={m_g2['pr_auc']:.4f} F1={m_g2['f1']:.4f}")

    # Règle triviale PrefixRule
    prefix_scores = (~df_c_test["URL"].astype(str).str.startswith("https://www.")).astype(float).to_numpy()
    m_glob = compute_full_classification_metrics(y_test, prefix_scores, threshold=0.5, is_probability=False)
    m_g1 = compute_full_classification_metrics(y_g1, prefix_scores[g1_mask.to_numpy()], threshold=0.5, is_probability=False)
    m_g2 = compute_full_classification_metrics(y_g2, prefix_scores[g2_mask.to_numpy()], threshold=0.5, is_probability=False)
    rows.append({
        "variant": "PrefixRule_heuristic",
        "n_features": 1,
        "description": "Règle triviale : phishing=1 si URL ne débute pas par https://www.",
        "global_pr_auc": round(m_glob["pr_auc"], 6),
        "global_roc_auc": round(m_glob["roc_auc"], 6),
        "global_f1": round(m_glob["f1"], 6),
        "global_precision": round(m_glob["precision"], 6),
        "global_recall": round(m_glob["recall"], 6),
        "global_fp": m_glob["FP"],
        "global_fn": m_glob["FN"],
        "g1_pr_auc": round(m_g1["pr_auc"], 6),
        "g1_f1": round(m_g1["f1"], 6),
        "g2_pr_auc": round(m_g2["pr_auc"], 6),
        "g2_roc_auc": round(m_g2["roc_auc"], 6),
        "g2_f1": round(m_g2["f1"], 6),
        "g2_fp": m_g2["FP"],
        "g2_fn": m_g2["FN"],
    })

    df_out = pd.DataFrame(rows)
    df_out.to_csv(TABLES_DIR / "feature_ablation_results.csv", index=False)
    return df_out


def _transform_uppercase_host(url: str) -> str:
    p = urlsplit(url)
    return urlunsplit((p.scheme, p.netloc.upper(), p.path, p.query, p.fragment))


def _transform_toggle_root_slash(url: str) -> str:
    p = urlsplit(url)
    if p.path in ("", "/") and not p.query and not p.fragment:
        new_path = "/" if p.path == "" else ""
        return urlunsplit((p.scheme, p.netloc, new_path, p.query, p.fragment))
    return url


def _transform_strip_www(url: str) -> str:
    p = urlsplit(url)
    netloc = p.netloc[4:] if p.netloc.lower().startswith("www.") else p.netloc
    return urlunsplit((p.scheme, netloc, p.path, p.query, p.fragment))


def _transform_force_https(url: str) -> str:
    if url.lower().startswith("http://"):
        return "https://" + url[7:]
    return url


def run_url_sensitivity_tests(df_c_test: pd.DataFrame, sample_per_class: int = 500) -> pd.DataFrame:
    """Expérimentation 2 : Sensibilité synthétique aux transformations syntaxiques d'URL."""
    print("[robustness] 2/4 Tests de sensibilité aux transformations d'URL...")
    df_leg = df_c_test[df_c_test[TARGET_COL] == 0].sample(n=sample_per_class, random_state=RANDOM_STATE)
    df_phish = df_c_test[df_c_test[TARGET_COL] == 1].sample(n=sample_per_class, random_state=RANDOM_STATE)
    df_sample = pd.concat([df_leg, df_phish], ignore_index=True)

    rf_pipe = joblib.load(MODELS_DIR / "best_model_C.joblib")
    hgb_pipe = joblib.load(MODELS_DIR / "advanced" / "hgb_C.joblib")

    base_urls = df_sample["URL"].astype(str).tolist()
    X_base = pd.DataFrame([compute_url_features(u) for u in base_urls])[URL_ONLY_FEATURES]

    transforms = [
        ("uppercase_host", "Passage en majuscules du nom d'hôte (invariant sémantique DNS)", _transform_uppercase_host, None),
        ("toggle_root_slash", "Ajout/retrait du slash final '/' sur URLs racines uniquement", _transform_toggle_root_slash, lambda u: urlsplit(u).path in ("", "/")),
        ("strip_www_prefix", "Suppression du préfixe www. (test synthétique de dépendance au raccourci)", _transform_strip_www, lambda u: urlsplit(u).netloc.lower().startswith("www.")),
        ("force_https_scheme", "Remplacement http:// -> https:// sur URLs HTTP (test sensibilité protocole)", _transform_force_https, lambda u: u.lower().startswith("http://")),
    ]

    rows: list[dict[str, Any]] = []
    for m_name, pipe in [("RandomForest_C", rf_pipe), ("HistGradientBoosting_C", hgb_pipe)]:
        p_base = pipe.predict_proba(X_base)[:, 1]
        y_base = (p_base >= 0.5).astype(int)

        for t_name, t_desc, t_fn, filter_fn in transforms:
            idxs = [i for i, u in enumerate(base_urls) if filter_fn is None or filter_fn(u)]
            sub_urls = [t_fn(base_urls[i]) for i in idxs]
            X_mod = pd.DataFrame([compute_url_features(u) for u in sub_urls])[URL_ONLY_FEATURES]
            p_mod = pipe.predict_proba(X_mod)[:, 1]
            y_mod = (p_mod >= 0.5).astype(int)

            pb = p_base[idxs]
            yb = y_base[idxs]
            deltas = np.abs(p_mod - pb)
            flips = (y_mod != yb)
            legit_mask = (yb == 0)
            phish_mask = (yb == 1)
            rows.append({
                "model": m_name,
                "transformation": t_name,
                "note_type": "Test synthétique de sensibilité",
                "description": t_desc,
                "n_tested": len(idxs),
                "mean_abs_delta_score": round(float(np.mean(deltas)), 6),
                "max_abs_delta_score": round(float(np.max(deltas)), 6),
                "flip_count": int(np.sum(flips)),
                "flip_rate_pct": round(float(np.mean(flips) * 100.0), 3),
                "flip_legit_to_phish_pct": round(float(np.mean(flips[legit_mask]) * 100.0), 3) if np.any(legit_mask) else 0.0,
                "flip_phish_to_legit_pct": round(float(np.mean(flips[phish_mask]) * 100.0), 3) if np.any(phish_mask) else 0.0,
            })

    df_sens = pd.DataFrame(rows)
    df_sens.to_csv(TABLES_DIR / "url_sensitivity_results.csv", index=False)
    return df_sens


def run_g2_detailed_analysis(df_c_train: pd.DataFrame, df_c_test: pd.DataFrame) -> pd.DataFrame:
    """Expérimentation 3 : Analyse approfondie du sous-groupe difficile G2 (27 252 URLs)."""
    print("[robustness] 3/4 Analyse détaillée du sous-groupe G2...")
    _, g2_mask = _subgroup_masks(df_c_test["URL"])
    df_g2 = df_c_test[g2_mask].reset_index(drop=True)
    y_g2 = df_g2[TARGET_COL].to_numpy()

    rf_pipe = joblib.load(MODELS_DIR / "best_model_C.joblib")
    hgb_pipe = joblib.load(MODELS_DIR / "advanced" / "hgb_C.joblib")

    # Entraîner quelques baselines rapides comparables sur Train C pour comparaison G2 complète
    lr_pipe = build_pipeline(URL_ONLY_FEATURES, LogisticRegression(C=10.0, max_iter=1000, random_state=RANDOM_STATE), use_tld=False, model_name="LogisticRegression")
    lr_pipe.fit(df_c_train[URL_ONLY_FEATURES], df_c_train[TARGET_COL].to_numpy())
    dt_pipe = build_pipeline(URL_ONLY_FEATURES, DecisionTreeClassifier(max_depth=None, random_state=RANDOM_STATE), use_tld=False, model_name="DecisionTree")
    dt_pipe.fit(df_c_train[URL_ONLY_FEATURES], df_c_train[TARGET_COL].to_numpy())

    rows: list[dict[str, Any]] = []
    for m_name, pipe in [
        ("RandomForest (C)", rf_pipe),
        ("HistGradientBoosting (C)", hgb_pipe),
        ("DecisionTree (C)", dt_pipe),
        ("LogisticRegression (C)", lr_pipe),
    ]:
        probs = pipe.predict_proba(df_g2[URL_ONLY_FEATURES])[:, 1]
        m = compute_full_classification_metrics(y_g2, probs, threshold=0.5)
        rows.append({
            "model": m_name,
            "n_g2_total": len(df_g2),
            "n_g2_phishing": int(np.sum(y_g2 == 1)),
            "n_g2_legit": int(np.sum(y_g2 == 0)),
            "TP": m["TP"], "FP": m["FP"], "TN": m["TN"], "FN": m["FN"],
            "precision": round(m["precision"], 6),
            "recall": round(m["recall"], 6),
            "f1": round(m["f1"], 6),
            "pr_auc": round(m["pr_auc"], 6),
            "roc_auc": round(m["roc_auc"], 6),
        })

    # SHAP représentatif sur G2 (200 phishing + 200 legit)
    df_g2_p = df_g2[df_g2[TARGET_COL] == 1]
    df_g2_l = df_g2[df_g2[TARGET_COL] == 0].sample(n=len(df_g2_p), random_state=RANDOM_STATE)
    df_g2_bal = pd.concat([df_g2_p, df_g2_l], ignore_index=True)

    prep = rf_pipe.named_steps["preprocessor"]
    clf = rf_pipe.named_steps["classifier"]
    t_names = []
    for t_nm, _, cols in prep.transformers_:
        if t_nm != "remainder":
            t_names.extend([str(c) for c in cols])
    X_t = prep.transform(df_g2_bal[URL_ONLY_FEATURES])
    sv = shap.TreeExplainer(clf).shap_values(X_t)
    mat = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if sv.ndim == 3 else sv)
    g2_shap_rows = []
    for idx, feat in enumerate(t_names):
        g2_shap_rows.append({
            "feature": feat,
            "g2_mean_abs_shap": round(float(np.mean(np.abs(mat[:, idx]))), 6),
            "g2_phishing_mean_shap": round(float(np.mean(mat[:len(df_g2_p), idx])), 6),
            "g2_legit_mean_shap": round(float(np.mean(mat[len(df_g2_p):, idx])), 6),
        })
    pd.DataFrame(g2_shap_rows).sort_values("g2_mean_abs_shap", ascending=False).to_csv(
        TABLES_DIR / "subgroup_g2_shap_comparison.csv", index=False
    )

    df_g2_res = pd.DataFrame(rows)
    df_g2_res.to_csv(TABLES_DIR / "subgroup_g2_detailed.csv", index=False)
    return df_g2_res


def run_multi_seed_domain_generalization(df_c: pd.DataFrame, df_d: pd.DataFrame) -> pd.DataFrame:
    """Expérimentation 4 : Variabilité multi-splits Host vs RegistrableDomain_PSL (5 seeds)."""
    print("[robustness] 4/4 Généralisation multi-splits Host vs RegistrableDomain_PSL...")
    df_c = df_c.copy()
    df_c["RegistrableDomain"] = df_c[GROUP_COL].map(get_registrable_domain)
    df_d = df_d.copy()
    df_d["RegistrableDomain"] = df_c["RegistrableDomain"]

    rows: list[dict[str, Any]] = []
    seeds = [42, 101, 202, 303, 404]
    for exp, df_in, cols in [("C", df_c, URL_ONLY_FEATURES), ("D", df_d, HOST_FEATURES)]:
        for split_strat, grp_col in [("Host", GROUP_COL), ("RegistrableDomain_PSL", "RegistrableDomain")]:
            for seed in seeds:
                gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=seed)
                tr_idx, te_idx = next(gss.split(df_in, df_in[TARGET_COL], groups=df_in[grp_col].to_numpy()))
                d_tr = df_in.iloc[tr_idx]
                d_te = df_in.iloc[te_idx]
                pipe = build_pipeline(
                    cols,
                    RandomForestClassifier(n_estimators=100, max_depth=20, random_state=RANDOM_STATE, n_jobs=-1),
                    use_tld=False,
                    model_name="RF_100",
                )
                pipe.fit(d_tr[cols], d_tr[TARGET_COL].to_numpy())
                probs = pipe.predict_proba(d_te[cols])[:, 1]
                y_te = d_te[TARGET_COL].to_numpy()
                m = compute_full_classification_metrics(y_te, probs, threshold=0.5)
                rows.append({
                    "experiment": exp,
                    "split_strategy": split_strat,
                    "seed": seed,
                    "test_rows": len(d_te),
                    "test_phishing_pct": round(float(np.mean(y_te) * 100.0), 3),
                    "reg_domain_overlap": len(set(d_tr["RegistrableDomain"]) & set(d_te["RegistrableDomain"])),
                    "pr_auc": round(m["pr_auc"], 6),
                    "roc_auc": round(m["roc_auc"], 6),
                    "f1": round(m["f1"], 6),
                })
    df_gen = pd.DataFrame(rows)
    df_gen.to_csv(TABLES_DIR / "domain_generalization_splits.csv", index=False)
    return df_gen


def plot_bias_robustness_summary(
    df_abl: pd.DataFrame,
    df_sens: pd.DataFrame,
    df_g2: pd.DataFrame,
    df_gen: pd.DataFrame,
) -> None:
    """Génère la figure synthétique 4 panneaux bias_robustness_comparison.png."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=180)

    # Panel A: Ablation Global PR-AUC vs G2 PR-AUC
    x = np.arange(len(df_abl))
    w = 0.36
    axes[0, 0].bar(x - w / 2, df_abl["global_pr_auc"], width=w, color="#3b82f6", label="PR-AUC Global (46 878)")
    axes[0, 0].bar(x + w / 2, df_abl["g2_pr_auc"], width=w, color="#f59e0b", label="PR-AUC Sous-groupe G2 (27 252)")
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(df_abl["variant"], rotation=28, ha="right", fontsize=8)
    axes[0, 0].set_ylim(0, 1.08)
    axes[0, 0].set_ylabel("PR-AUC")
    axes[0, 0].set_title("A. Ablation des caractéristiques : Global vs G2", fontweight="bold")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(axis="y", alpha=0.3)

    # Panel B: URL transformation flip rate (RF vs HGB)
    piv = df_sens.pivot(index="transformation", columns="model", values="flip_rate_pct")
    x2 = np.arange(len(piv))
    axes[0, 1].bar(x2 - 0.18, piv["RandomForest_C"], width=0.35, color="#10b981", label="RandomForest (C)")
    axes[0, 1].bar(x2 + 0.18, piv["HistGradientBoosting_C"], width=0.35, color="#6366f1", label="HistGradientBoosting (C)")
    axes[0, 1].set_xticks(x2)
    axes[0, 1].set_xticklabels(piv.index, rotation=20, ha="right", fontsize=8.5)
    axes[0, 1].set_ylabel("Taux de changement de classe (%)")
    axes[0, 1].set_title("B. Sensibilité aux transformations syntaxiques (n=1000)", fontweight="bold")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(axis="y", alpha=0.3)

    # Panel C: Subgroup G2 performance
    x3 = np.arange(len(df_g2))
    axes[1, 0].bar(x3 - 0.18, df_g2["pr_auc"], width=0.35, color="#ef4444", label="PR-AUC (G2)")
    axes[1, 0].bar(x3 + 0.18, df_g2["f1"], width=0.35, color="#0ea5e9", label="F1-Score (G2)")
    axes[1, 0].set_xticks(x3)
    axes[1, 0].set_xticklabels(df_g2["model"], rotation=18, ha="right", fontsize=8.5)
    axes[1, 0].set_ylim(0, 1.0)
    axes[1, 0].set_ylabel("Score sur G2")
    axes[1, 0].set_title("C. Comparaison des modèles sur le sous-groupe nu G2", fontweight="bold")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(axis="y", alpha=0.3)

    # Panel D: Multi-seed Host vs PSL PR-AUC
    summary = df_gen.groupby(["experiment", "split_strategy"])["pr_auc"].agg(["mean", "std"]).reset_index()
    labels_d = [f"Exp {r.experiment} ({r.split_strategy})" for _, r in summary.iterrows()]
    axes[1, 1].bar(range(len(summary)), summary["mean"], yerr=summary["std"], capsize=5,
                   color=["#10b981", "#3b82f6", "#f59e0b", "#ef4444"])
    axes[1, 1].set_xticks(range(len(summary)))
    axes[1, 1].set_xticklabels(labels_d, rotation=15, ha="right", fontsize=8.5)
    axes[1, 1].set_ylim(0.75, 1.03)
    axes[1, 1].set_ylabel("PR-AUC moyen ± écart-type (5 seeds)")
    axes[1, 1].set_title("D. Variabilité multi-splits : Host vs PSL (eTLD+1)", fontweight="bold")
    axes[1, 1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "bias_robustness_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    df_c = pd.read_csv(URL_FEATURES_CSV)
    df_d = pd.read_csv(HOST_FEATURES_CSV)
    df_c_train, df_c_test = make_train_test_split(df_c)
    df_d_train, df_d_test = make_train_test_split(df_d)

    df_abl = run_feature_ablation(df_c_train, df_c_test, df_d_train, df_d_test)
    df_sens = run_url_sensitivity_tests(df_c_test)
    df_g2 = run_g2_detailed_analysis(df_c_train, df_c_test)
    df_gen = run_multi_seed_domain_generalization(df_c, df_d)
    plot_bias_robustness_summary(df_abl, df_sens, df_g2, df_gen)
    print("[robustness] Toutes les expérimentations et figures exportées avec succès.")


if __name__ == "__main__":
    main()
