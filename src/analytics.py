"""
analytics.py — Audit qualité des données, EDA reproductible et tests statistiques formels.

Calcule à partir des données réelles PhiUSIIL (235 370 URLs dédupliquées) :
1. Tableaux de qualité des données (valeurs aberrantes IQR, colinéarités, cohérence train vs inférence).
2. Tests statistiques formels avec hypothèses H0/H1, vérification d'hypothèses d'application,
   tailles d'effet rigoureuses et corrections multi-tests exactes (Bonferroni & Benjamini-Hochberg FDR).
3. Figures EDA haute résolution basées exclusivement sur les données réelles.

Usage :
    python -m src.analytics
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import seaborn as sns
from statsmodels.stats.multitest import multipletests

from src.config import (
    ALL_NUMERIC_FEATURES,
    COLUMN_SOURCES,
    DERIVED_FEATURES,
    FIGURES_DIR,
    HOST_FEATURES,
    HOST_FEATURES_CSV,
    PAGE_FEATURES,
    RANDOM_STATE,
    RAW_CSV,
    TABLES_DIR,
    TARGET_COL,
    URL_FEATURES_CSV,
    URL_ONLY_FEATURES,
)
from src.data_loader import load_data

log = logging.getLogger("phishguard.analytics")

# 19 variables binaires dans ALL_NUMERIC_FEATURES (vérifiées empiriquement nunique == 2)
BINARY_FEATURES = [
    "IsDomainIP", "HasObfuscation", "IsHTTPS",
    "HasTitle", "HasFavicon", "Robots", "IsResponsive",
    "NoOfURLRedirect", "NoOfSelfRedirect", "HasDescription",
    "HasExternalFormSubmit", "HasSocialNet", "HasSubmitButton",
    "HasHiddenFields", "HasPasswordField", "Bank", "Pay", "Crypto",
    "HasCopyrightInfo",
]
CONTINUOUS_FEATURES = [c for c in ALL_NUMERIC_FEATURES if c not in BINARY_FEATURES]


def _feature_family(col: str) -> str:
    if col in URL_ONLY_FEATURES:
        return "URL_ONLY"
    if col in PAGE_FEATURES:
        return "PAGE_FEATURES"
    if col in DERIVED_FEATURES:
        return "DERIVED_FEATURES"
    return "OTHER"


def _interpret_effect_r_or_v(val: float) -> str:
    if val >= 0.50:
        return "Fort (>= 0.50)"
    if val >= 0.30:
        return "Moyen [0.30, 0.50)"
    if val >= 0.10:
        return "Faible [0.10, 0.30)"
    return "Négligeable (< 0.10)"


def _interpret_eta_omega(val: float) -> str:
    if val >= 0.14:
        return "Fort (>= 0.14)"
    if val >= 0.06:
        return "Moyen [0.06, 0.14)"
    if val >= 0.01:
        return "Faible [0.01, 0.06)"
    return "Négligeable (< 0.01)"


def compute_data_quality_tables(
    df: pd.DataFrame,
    df_url: pd.DataFrame | None = None,
    df_host: pd.DataFrame | None = None,
    tables_dir: Path = TABLES_DIR,
) -> dict[str, pd.DataFrame]:
    """Calcule et exporte les tables d'audit qualité, cohérence et colinéarité."""
    tables_dir = Path(tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)

    # 1. Valeurs aberrantes IQR + asymétrie pour les 50 variables
    outlier_rows = []
    for col in ALL_NUMERIC_FEATURES:
        s = df[col].astype(float)
        q25 = float(s.quantile(0.25))
        med = float(s.quantile(0.50))
        q75 = float(s.quantile(0.75))
        iqr = q75 - q25
        upper_fence = q75 + 1.5 * iqr
        lower_fence = q25 - 1.5 * iqr
        mask = (s > upper_fence) | (s < lower_fence)
        outlier_rows.append({
            "feature": col,
            "family": _feature_family(col),
            "dtype": str(df[col].dtype),
            "n_unique": int(s.nunique()),
            "min": float(s.min()),
            "q25": q25,
            "median": med,
            "q75": q75,
            "max": float(s.max()),
            "iqr": iqr,
            "upper_fence": upper_fence,
            "n_outliers": int(mask.sum()),
            "pct_outliers": round(float(mask.mean() * 100.0), 2),
            "zero_pct": round(float((s == 0).mean() * 100.0), 2),
            "skewness": round(float(s.skew()), 3),
            "kurtosis": round(float(s.kurtosis()), 3),
        })
    df_outliers = pd.DataFrame(outlier_rows).sort_values("pct_outliers", ascending=False)
    df_outliers.to_csv(tables_dir / "data_quality_outliers.csv", index=False)

    # 2. Cohérence Train/Dataset vs Inférence hors-ligne
    consistency_rows = []
    for col in ALL_NUMERIC_FEATURES:
        fam = _feature_family(col)
        if col in URL_ONLY_FEATURES and df_url is not None and col in df_url.columns:
            raw_vals = df[col].astype(float).to_numpy()
            recalc_vals = df_url[col].astype(float).to_numpy()
            exact_match_pct = float(np.mean(np.isclose(raw_vals, recalc_vals, atol=1e-6)) * 100.0)
            mae = float(np.mean(np.abs(raw_vals - recalc_vals)))
            max_diff = float(np.max(np.abs(raw_vals - recalc_vals)))
            src_status = COLUMN_SOURCES.get(col, "RECALC")
            available_offline = True
            note = (
                "Reproduit de manière déterministe depuis l'URL"
                if src_status == "RECALC"
                else "Divergence documentée avec le CSV original (artefact s[:-1] / arrondi)"
            )
        else:
            exact_match_pct = np.nan
            mae = np.nan
            max_diff = np.nan
            src_status = "CSV_ONLY_PAGE_OR_DERIVED"
            available_offline = False
            note = (
                "Requiert le DOM HTML distant (indisponible hors-ligne sans scraping)"
                if fam == "PAGE_FEATURES"
                else "Variable dérivée opaque non reproductible hors-ligne"
            )
        consistency_rows.append({
            "feature": col,
            "family": fam,
            "available_offline": available_offline,
            "source_status": src_status,
            "exact_match_pct": round(exact_match_pct, 2) if not np.isnan(exact_match_pct) else None,
            "mae_vs_csv": round(mae, 6) if not np.isnan(mae) else None,
            "max_abs_diff": round(max_diff, 4) if not np.isnan(max_diff) else None,
            "note": note,
        })
    df_consistency = pd.DataFrame(consistency_rows)
    df_consistency.to_csv(tables_dir / "feature_consistency_audit.csv", index=False)

    # 3. Paires de colinéarité forte (|Spearman rho| >= 0.85)
    corr_mat = df[ALL_NUMERIC_FEATURES].corr(method="spearman")
    collinear_rows = []
    cols = list(ALL_NUMERIC_FEATURES)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            rho = float(corr_mat.iloc[i, j])
            if abs(rho) >= 0.85:
                collinear_rows.append({
                    "feature_1": cols[i],
                    "family_1": _feature_family(cols[i]),
                    "feature_2": cols[j],
                    "family_2": _feature_family(cols[j]),
                    "spearman_rho": round(rho, 4),
                    "abs_spearman": round(abs(rho), 4),
                })
    df_collinear = pd.DataFrame(collinear_rows).sort_values("abs_spearman", ascending=False)
    df_collinear.to_csv(tables_dir / "feature_collinearity_pairs.csv", index=False)

    # 4. Statistiques descriptives des 10 HOST_FEATURES (Expérience D)
    df_host_desc = pd.DataFrame()
    if df_host is not None:
        legit_mask = df_host[TARGET_COL] == 0
        phish_mask = df_host[TARGET_COL] == 1
        n0 = int(legit_mask.sum())
        n1 = int(phish_mask.sum())
        host_rows = []
        for col in HOST_FEATURES:
            s_all = df_host[col].astype(float)
            s_leg = s_all[legit_mask]
            s_phi = s_all[phish_mask]
            u_stat, p_val = stats.mannwhitneyu(s_leg, s_phi, alternative="two-sided")
            r_rb = abs(1.0 - (2.0 * float(u_stat)) / (n0 * n1))
            host_rows.append({
                "feature": col,
                "mean_global": round(float(s_all.mean()), 4),
                "std_global": round(float(s_all.std()), 4),
                "median_global": round(float(s_all.median()), 4),
                "mean_legit": round(float(s_leg.mean()), 4),
                "median_legit": round(float(s_leg.median()), 4),
                "mean_phish": round(float(s_phi.mean()), 4),
                "median_phish": round(float(s_phi.median()), 4),
                "skewness": round(float(s_all.skew()), 3),
                "mann_whitney_u": float(u_stat),
                "p_raw": float(p_val),
                "rank_biserial_r": round(r_rb, 4),
                "effect_magnitude": _interpret_effect_r_or_v(r_rb),
            })
        df_host_desc = pd.DataFrame(host_rows).sort_values("rank_biserial_r", ascending=False)
        df_host_desc.to_csv(tables_dir / "host_features_descriptive.csv", index=False)

    return {
        "outliers": df_outliers,
        "consistency": df_consistency,
        "collinearity": df_collinear,
        "host_descriptive": df_host_desc,
    }


def compute_formal_statistical_tests(
    df: pd.DataFrame,
    tables_dir: Path = TABLES_DIR,
) -> pd.DataFrame:
    """
    Calcule la suite complète de tests statistiques formels sur PhiUSIIL réel
    avec vérification d'hypothèses, tailles d'effet et corrections multi-tests exactes.
    """
    tables_dir = Path(tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    legit_mask = df[TARGET_COL] == 0
    phish_mask = df[TARGET_COL] == 1
    n_total = len(df)
    n0 = int(legit_mask.sum())
    n1 = int(phish_mask.sum())

    # ── Famille 1 : Tests de Normalité (Shapiro-Wilk n=5000 stratifié + D'Agostino-Pearson N=235370) ──
    rng_sw = np.random.RandomState(RANDOM_STATE)
    n_sw_leg = int(round(5000 * n0 / n_total))
    n_sw_phi = 5000 - n_sw_leg
    idx_leg = rng_sw.choice(df.index[legit_mask].to_numpy(), size=n_sw_leg, replace=False)
    idx_phi = rng_sw.choice(df.index[phish_mask].to_numpy(), size=n_sw_phi, replace=False)
    df_sample_5k = df.loc[np.concatenate([idx_leg, idx_phi])]

    for col in ["URLLength", "DomainLength", "URLSimilarityIndex", "LineOfCode"]:
        s_sub = df_sample_5k[col].astype(float)
        w_stat, p_sw = stats.shapiro(s_sub)
        skew_full = float(df[col].astype(float).skew())
        rows.append({
            "Variable": col,
            "Type_Variable": "Continue / Comptage",
            "Sample_Size_N": len(s_sub),
            "H0": f"La distribution de {col} suit une loi normale N(mu, sigma^2)",
            "H1": f"La distribution de {col} s'écarte significativement de la normalité",
            "Test_Utilise": "Shapiro-Wilk (test de normalité)",
            "Assumptions_Check": f"Échantillon stratifié n={len(s_sub)} (limite scipy n<=5000 ; rejet attendu sur grand N)",
            "Statistique_Nom": "W de Shapiro",
            "Statistique_Valeur": float(w_stat),
            "p_raw": float(p_sw),
            "Taille_Effet_Nom": "|Asymétrie (Skewness)|",
            "Taille_Effet_Valeur": round(abs(skew_full), 4),
            "Ampleur_Effet": "Forte asymétrie non-normale" if abs(skew_full) > 1.0 else "Écart modéré à la normalité",
        })

        # D'Agostino-Pearson K^2 sur le corpus complet N=235 370
        k2_stat, p_k2 = stats.normaltest(df[col].astype(float).to_numpy())
        rows.append({
            "Variable": f"{col}_complet",
            "Type_Variable": "Continue / Comptage",
            "Sample_Size_N": n_total,
            "H0": f"Asymétrie et aplatissement de {col} conformes à une loi normale",
            "H1": f"Asymétrie ou kurtosis de {col} dévie de la loi normale",
            "Test_Utilise": "D'Agostino-Pearson K2 (normalité grand échantillon)",
            "Assumptions_Check": f"Corpus complet N={n_total} (valide sans limite n<=5000)",
            "Statistique_Nom": "K2 de D'Agostino",
            "Statistique_Valeur": float(k2_stat),
            "p_raw": float(p_k2),
            "Taille_Effet_Nom": "|Asymétrie (Skewness)|",
            "Taille_Effet_Valeur": round(abs(skew_full), 4),
            "Ampleur_Effet": "Forte asymétrie non-normale" if abs(skew_full) > 1.0 else "Écart modéré à la normalité",
        })

    # ── Famille 2 : Multi-Groupes par Top 5 TLDs (Kruskal-Wallis + ANOVA + Levene) sur corpus complet ──
    top5_tlds = df["TLD"].value_counts().head(5).index.tolist()
    df_top5 = df[df["TLD"].isin(top5_tlds)]
    n_top5 = len(df_top5)
    k_groups = len(top5_tlds)
    for col in ["URLLength", "DomainLength"]:
        groups = [df_top5.loc[df_top5["TLD"] == t, col].astype(float).to_numpy() for t in top5_tlds]
        lev_stat, lev_p = stats.levene(*groups, center="median")
        h_stat, p_kw = stats.kruskal(*groups)
        eta2_h = max(0.0, float((h_stat - k_groups + 1) / (n_top5 - k_groups)))
        rows.append({
            "Variable": f"{col}_par_TLD",
            "Type_Variable": f"Multi-groupes (Top 5 TLDs : {', '.join(top5_tlds)})",
            "Sample_Size_N": n_top5,
            "H0": f"Les distributions de {col} sont identiques à travers les 5 TLDs majeurs",
            "H1": f"Au moins un TLD présente une distribution de {col} distincte",
            "Test_Utilise": "Kruskal-Wallis H (multi-groupes non-paramétrique)",
            "Assumptions_Check": f"Variables indépendantes par rang ; Levene p={lev_p:.2e} (hétéroscédasticité)",
            "Statistique_Nom": "H de Kruskal-Wallis",
            "Statistique_Valeur": float(h_stat),
            "p_raw": float(p_kw),
            "Taille_Effet_Nom": "Eta-carré (eta^2_H)",
            "Taille_Effet_Valeur": round(eta2_h, 4),
            "Ampleur_Effet": _interpret_eta_omega(eta2_h),
        })

        f_stat, p_anova = stats.f_oneway(*groups)
        # Calcul exact de omega^2
        all_vals = np.concatenate(groups)
        grand_mean = np.mean(all_vals)
        ss_between = sum(len(g) * (np.mean(g) - grand_mean) ** 2 for g in groups)
        ss_within = sum(np.sum((g - np.mean(g)) ** 2) for g in groups)
        ss_total = ss_between + ss_within
        ms_within = ss_within / (n_top5 - k_groups)
        omega2 = max(0.0, float((ss_between - (k_groups - 1) * ms_within) / (ss_total + ms_within)))
        rows.append({
            "Variable": f"{col}_Moyenne_par_TLD",
            "Type_Variable": f"Multi-groupes (Top 5 TLDs : {', '.join(top5_tlds)})",
            "Sample_Size_N": n_top5,
            "H0": f"Les moyennes de {col} sont égales entre les 5 TLDs majeurs",
            "H1": f"Au moins un TLD présente une moyenne de {col} différente",
            "Test_Utilise": "ANOVA à un facteur (F-test inter-groupes)",
            "Assumptions_Check": f"Levene F={lev_stat:.1f} (p={lev_p:.2e} : variances inégales) ; interpréter avec Kruskal-Wallis",
            "Statistique_Nom": "F de Snedecor",
            "Statistique_Valeur": float(f_stat),
            "p_raw": float(p_anova),
            "Taille_Effet_Nom": "Omega-carré (omega^2)",
            "Taille_Effet_Valeur": round(omega2, 4),
            "Ampleur_Effet": _interpret_eta_omega(omega2),
        })

    # ── Famille 3 : Mann-Whitney U (31 variables continues/comptages) ──
    for col in CONTINUOUS_FEATURES:
        s0 = df.loc[legit_mask, col].astype(float).to_numpy()
        s1 = df.loc[phish_mask, col].astype(float).to_numpy()
        u_stat, p_mw = stats.mannwhitneyu(s0, s1, alternative="two-sided")
        r_rb = abs(1.0 - (2.0 * float(u_stat)) / (n0 * n1))
        rows.append({
            "Variable": col,
            "Type_Variable": "Continue / Comptage",
            "Sample_Size_N": n_total,
            "H0": f"Les distributions de '{col}' en Légitime et Phishing sont identiques",
            "H1": f"Les distributions de '{col}' en Légitime et Phishing diffèrent significativement",
            "Test_Utilise": "Mann-Whitney U (bilatéral)",
            "Assumptions_Check": f"Non-paramétrique sur rangs (n0={n0}, n1={n1}) ; dépendance intra-hôte atténuée par split GroupKFold",
            "Statistique_Nom": "Mann-Whitney U",
            "Statistique_Valeur": float(u_stat),
            "p_raw": float(p_mw),
            "Taille_Effet_Nom": "|Rank-Biserial r|",
            "Taille_Effet_Valeur": round(r_rb, 4),
            "Ampleur_Effet": _interpret_effect_r_or_v(r_rb),
        })

    # ── Famille 4 : Chi-deux d'indépendance (19 variables binaires) ──
    for col in BINARY_FEATURES:
        ct = pd.crosstab(df[col], df[TARGET_COL])
        chi2, p_chi, dof, expected = stats.chi2_contingency(ct)
        cramer_v = float(np.sqrt(chi2 / n_total))
        min_exp = float(np.min(expected))
        rows.append({
            "Variable": col,
            "Type_Variable": "Binaire (0/1)",
            "Sample_Size_N": n_total,
            "H0": f"L'indicateur '{col}' est indépendant de la classe phishing",
            "H1": f"L'indicateur '{col}' est significativement associé à la classe phishing",
            "Test_Utilise": f"Chi-Square Test (dof={dof})",
            "Assumptions_Check": f"Effectif théorique min = {min_exp:.1f} (>= 5 : {'OK' if min_exp >= 5 else 'Attention'})",
            "Statistique_Nom": "Chi2",
            "Statistique_Valeur": float(chi2),
            "p_raw": float(p_chi),
            "Taille_Effet_Nom": "Cramer_V",
            "Taille_Effet_Valeur": round(cramer_v, 4),
            "Ampleur_Effet": _interpret_effect_r_or_v(cramer_v),
        })

    df_tests = pd.DataFrame(rows)
    # Corrections multi-tests EXACTES sur les m tests
    p_raw_arr = df_tests["p_raw"].to_numpy(dtype=float)
    _, p_bonf, _, _ = multipletests(p_raw_arr, alpha=0.01, method="bonferroni")
    _, p_fdr, _, _ = multipletests(p_raw_arr, alpha=0.01, method="fdr_bh")
    df_tests["p_bonferroni"] = p_bonf
    df_tests["p_fdr_bh"] = p_fdr
    df_tests["Significatif_Alpha_0.01"] = df_tests["p_fdr_bh"] < 0.01

    # Ordonner : Normalité + Multi-groupes d'abord, puis par taille d'effet décroissante
    is_meta_test = df_tests["Test_Utilise"].str.contains("Shapiro|D'Agostino|Kruskal|ANOVA")
    df_top = df_tests[is_meta_test].copy()
    df_rest = df_tests[~is_meta_test].sort_values("Taille_Effet_Valeur", ascending=False).copy()
    df_final = pd.concat([df_top, df_rest], ignore_index=True)

    df_final.to_csv(tables_dir / "phase4_hypothesis_tests.csv", index=False)
    df_final.to_csv(tables_dir / "formal_statistical_tests.csv", index=False)
    return df_final


def generate_eda_figures(
    df: pd.DataFrame,
    df_host: pd.DataFrame | None = None,
    figures_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """Génère et corrige les figures EDA à partir des données réelles."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    sns.set_theme(style="whitegrid")

    # 1. Correction de phase4_url_length_boxplot.png sur les DONNÉES RÉELLES PhiUSIIL
    df_plot = df[["URLLength", "DomainLength", TARGET_COL]].copy()
    df_plot["Classe"] = df_plot[TARGET_COL].map({0: "Légitime (0)", 1: "Phishing (1)"})
    # Troncature au 99e centile uniquement pour la lisibilité visuelle (mentionnée dans le titre)
    u99 = float(df_plot["URLLength"].quantile(0.99))
    d99 = float(df_plot["DomainLength"].quantile(0.99))

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), dpi=180)
    sns.boxplot(
        data=df_plot[df_plot["URLLength"] <= u99],
        x="Classe", y="URLLength", hue="Classe",
        palette={"Légitime (0)": "#10b981", "Phishing (1)": "#ef4444"},
        legend=False, ax=axes[0], showfliers=True, fliersize=2,
    )
    axes[0].set_title(f"URLLength par classe (N={len(df):,}, <= 99e centile)", fontweight="bold")
    axes[0].set_ylabel("Longueur URL (caractères)")
    axes[0].set_xlabel("")
    axes[0].text(0, df_plot.loc[df_plot[TARGET_COL] == 0, "URLLength"].median() + 2,
                 f"Méd={df_plot.loc[df_plot[TARGET_COL] == 0, 'URLLength'].median():.0f}",
                 ha="center", fontsize=9, fontweight="bold", color="#065f46")
    axes[0].text(1, df_plot.loc[df_plot[TARGET_COL] == 1, "URLLength"].median() + 2,
                 f"Méd={df_plot.loc[df_plot[TARGET_COL] == 1, 'URLLength'].median():.0f}",
                 ha="center", fontsize=9, fontweight="bold", color="#991b1b")

    sns.boxplot(
        data=df_plot[df_plot["DomainLength"] <= d99],
        x="Classe", y="DomainLength", hue="Classe",
        palette={"Légitime (0)": "#10b981", "Phishing (1)": "#ef4444"},
        legend=False, ax=axes[1], showfliers=True, fliersize=2,
    )
    axes[1].set_title(f"DomainLength par classe (<= 99e centile)", fontweight="bold")
    axes[1].set_ylabel("Longueur domaine (caractères)")
    axes[1].set_xlabel("")
    axes[1].text(0, df_plot.loc[df_plot[TARGET_COL] == 0, "DomainLength"].median() + 1,
                 f"Méd={df_plot.loc[df_plot[TARGET_COL] == 0, 'DomainLength'].median():.0f}",
                 ha="center", fontsize=9, fontweight="bold", color="#065f46")
    axes[1].text(1, df_plot.loc[df_plot[TARGET_COL] == 1, "DomainLength"].median() + 1,
                 f"Méd={df_plot.loc[df_plot[TARGET_COL] == 1, 'DomainLength'].median():.0f}",
                 ha="center", fontsize=9, fontweight="bold", color="#991b1b")

    fig.suptitle("Comparaison réelle de URLLength et DomainLength (PhiUSIIL dédupliqué)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    p1 = figures_dir / "phase4_url_length_boxplot.png"
    plt.savefig(p1, dpi=180, bbox_inches="tight")
    plt.close(fig)
    generated.append(p1)

    # 2. Correction de phase4_page_features_bias.png (réel : LineOfCode <= 20, NoOfImage == 0, HasDescription == 0, Robots == 1)
    indicators = [
        ("Code minimal\n(LineOfCode <= 20)", (df["LineOfCode"] <= 20)),
        ("Aucune image\n(NoOfImage == 0)", (df["NoOfImage"] == 0)),
        ("Sans description\n(HasDescription == 0)", (df["HasDescription"] == 0)),
        ("Robots.txt présent\n(Robots == 1)", (df["Robots"] == 1)),
    ]
    labels = [lbl for lbl, _ in indicators]
    leg_vals = [float(cond[df[TARGET_COL] == 0].mean() * 100.0) for _, cond in indicators]
    phi_vals = [float(cond[df[TARGET_COL] == 1].mean() * 100.0) for _, cond in indicators]

    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(10, 5), dpi=180)
    b1 = ax.bar(x - width / 2, leg_vals, width, label="Légitime (0)", color="#10b981", edgecolor="#064e3b")
    b2 = ax.bar(x + width / 2, phi_vals, width, label="Phishing (1)", color="#ef4444", edgecolor="#7f1d1d")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Pourcentage de la classe (%)")
    ax.set_title("Biais structurel des variables de page HTML (sites phishing hors-ligne / pages minimales)", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    p2 = figures_dir / "phase4_page_features_bias.png"
    plt.savefig(p2, dpi=180, bbox_inches="tight")
    plt.close(fig)
    generated.append(p2)

    # 3. Nouvelle figure : Histogrammes avant vs après log1p
    cols_hist = ["URLLength", "DomainLength", "LineOfCode", "NoOfImage"]
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5), dpi=180)
    for idx, col in enumerate(cols_hist):
        s_raw = df[col].astype(float)
        cap = float(s_raw.quantile(0.99))
        s_log = np.log1p(s_raw)
        axes[0, idx].hist(s_raw[s_raw <= cap], bins=35, color="#3b82f6", alpha=0.85, edgecolor="#1e3a8a")
        axes[0, idx].set_title(f"{col} (brut <= P99)\nSkew={s_raw.skew():.2f}", fontsize=9.5, fontweight="bold")
        axes[1, idx].hist(s_log, bins=35, color="#10b981", alpha=0.85, edgecolor="#064e3b")
        axes[1, idx].set_title(f"log1p({col})\nSkew={s_log.skew():.2f}", fontsize=9.5, fontweight="bold")
    axes[0, 0].set_ylabel("Fréquence (brut)")
    axes[1, 0].set_ylabel("Fréquence (log1p)")
    fig.suptitle("Effet de la transformation log1p(x) sur la stabilisation des distributions asymétriques", fontsize=12, fontweight="bold")
    plt.tight_layout()
    p3 = figures_dir / "eda_histograms_log1p.png"
    plt.savefig(p3, dpi=180, bbox_inches="tight")
    plt.close(fig)
    generated.append(p3)

    # 4. Nouvelle figure : Comparaison des 10 variables HOST_ONLY (Expérience D)
    if df_host is not None:
        leg_m = df_host[TARGET_COL] == 0
        phi_m = df_host[TARGET_COL] == 1
        n0, n1 = int(leg_m.sum()), int(phi_m.sum())
        r_vals = []
        for col in HOST_FEATURES:
            u_s, _ = stats.mannwhitneyu(df_host.loc[leg_m, col], df_host.loc[phi_m, col], alternative="two-sided")
            r_vals.append((col, abs(1.0 - (2.0 * float(u_s)) / (n0 * n1))))
        r_vals.sort(key=lambda t: t[1])

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=180)
        names = [t[0] for t in r_vals]
        vals = [t[1] for t in r_vals]
        axes[0].barh(names, vals, color="#f59e0b", edgecolor="#78350f")
        for i, v in enumerate(vals):
            axes[0].text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=8.5, fontweight="bold")
        axes[0].set_xlim(0, max(vals) * 1.25)
        axes[0].set_xlabel("|Rank-Biserial r| (Mann-Whitney)")
        axes[0].set_title("Pouvoir discriminant univarié (Exp. D - HOST_ONLY)", fontweight="bold")

        df_hplot = df_host[["HostLength", TARGET_COL]].copy()
        df_hplot["Classe"] = df_hplot[TARGET_COL].map({0: "Légitime (0)", 1: "Phishing (1)"})
        sns.boxplot(
            data=df_hplot[df_hplot["HostLength"] <= df_hplot["HostLength"].quantile(0.99)],
            x="Classe", y="HostLength", hue="Classe",
            palette={"Légitime (0)": "#10b981", "Phishing (1)": "#ef4444"},
            legend=False, ax=axes[1], fliersize=2,
        )
        axes[1].set_title("HostLength normalisé par classe (<= P99)", fontweight="bold")
        axes[1].set_xlabel("")
        axes[1].set_ylabel("Longueur de l'hôte (caractères)")
        fig.suptitle("Analyse exploratoire de l'espace HOST_ONLY (Expérience D — sans biais https://www.)", fontsize=11.5, fontweight="bold")
        plt.tight_layout()
        p4 = figures_dir / "eda_host_features_comparison.png"
        plt.savefig(p4, dpi=180, bbox_inches="tight")
        plt.close(fig)
        generated.append(p4)

    return generated


def compute_host_level_statistical_sensitivity(
    df: pd.DataFrame,
    tables_dir: Path = TABLES_DIR,
) -> pd.DataFrame:
    """
    Analyse de sensibilité au niveau des hôtes uniques (1 observation par Host)
    afin de vérifier si la dépendance intra-hôte (1,19 URL/hôte en phishing)
    affecte les tests Mann-Whitney U et Chi-deux.
    """
    from src.config import GROUP_COL
    df_dedup_host = df.drop_duplicates(subset=[GROUP_COL], keep="first").reset_index(drop=True)
    n_hosts = len(df_dedup_host)
    n0_h = int((df_dedup_host[TARGET_COL] == 0).sum())
    n1_h = int((df_dedup_host[TARGET_COL] == 1).sum())

    rows: list[dict[str, Any]] = []
    # Variables continues clés
    for col in ["URLSimilarityIndex", "LineOfCode", "NoOfImage", "URLLength", "NoOfDegitsInURL", "DomainLength"]:
        x0_all = df.loc[df[TARGET_COL] == 0, col].astype(float).to_numpy()
        x1_all = df.loc[df[TARGET_COL] == 1, col].astype(float).to_numpy()
        u_all, _ = stats.mannwhitneyu(x0_all, x1_all, alternative="two-sided")
        r_all = abs(1.0 - (2.0 * u_all) / (len(x0_all) * len(x1_all)))

        x0_h = df_dedup_host.loc[df_dedup_host[TARGET_COL] == 0, col].astype(float).to_numpy()
        x1_h = df_dedup_host.loc[df_dedup_host[TARGET_COL] == 1, col].astype(float).to_numpy()
        u_h, p_h = stats.mannwhitneyu(x0_h, x1_h, alternative="two-sided")
        r_h = abs(1.0 - (2.0 * u_h) / (n0_h * n1_h))

        rows.append({
            "variable": col,
            "test": "Mann-Whitney U",
            "n_full": len(df),
            "effect_full": round(float(r_all), 4),
            "n_unique_hosts": n_hosts,
            "effect_host_level": round(float(r_h), 4),
            "abs_diff_effect": round(abs(float(r_all) - float(r_h)), 4),
            "p_host_level": float(p_h),
        })

    # Variables binaires clés
    for col in ["IsHTTPS", "HasSocialNet", "HasCopyrightInfo", "HasDescription", "IsDomainIP"]:
        ct_all = pd.crosstab(df[col], df[TARGET_COL])
        chi2_all, _, _, _ = stats.chi2_contingency(ct_all)
        v_all = float(np.sqrt(chi2_all / len(df)))

        ct_h = pd.crosstab(df_dedup_host[col], df_dedup_host[TARGET_COL])
        chi2_h, p_h, _, _ = stats.chi2_contingency(ct_h)
        v_h = float(np.sqrt(chi2_h / n_hosts))

        rows.append({
            "variable": col,
            "test": "Chi-Square (V de Cramér)",
            "n_full": len(df),
            "effect_full": round(float(v_all), 4),
            "n_unique_hosts": n_hosts,
            "effect_host_level": round(float(v_h), 4),
            "abs_diff_effect": round(abs(float(v_all) - float(v_h)), 4),
            "p_host_level": float(p_h),
        })

    df_sens = pd.DataFrame(rows)
    df_sens.to_csv(Path(tables_dir) / "statistical_host_sensitivity.csv", index=False)
    return df_sens


def run_all_analytics() -> None:
    """Point d'entrée complet pour Phase 2 (Qualité) et Phase 3 (Statistiques & EDA)."""
    if not RAW_CSV.exists():
        raise FileNotFoundError(f"CSV brut introuvable : {RAW_CSV}")

    df = load_data(verbose=True)
    df_url = pd.read_csv(URL_FEATURES_CSV) if URL_FEATURES_CSV.exists() else None
    df_host = pd.read_csv(HOST_FEATURES_CSV) if HOST_FEATURES_CSV.exists() else None

    print("[analytics] Génération des tables de qualité et de cohérence...")
    tables = compute_data_quality_tables(df, df_url=df_url, df_host=df_host)
    for name, frame in tables.items():
        print(f"  -> {name}: {len(frame)} lignes")

    print("[analytics] Calcul des tests statistiques formels...")
    df_tests = compute_formal_statistical_tests(df)
    print(f"  -> {len(df_tests)} tests exportés dans phase4_hypothesis_tests.csv")

    print("[analytics] Analyse de sensibilité au niveau des hôtes uniques...")
    df_hs = compute_host_level_statistical_sensitivity(df)
    print(f"  -> {len(df_hs)} tests exportés dans statistical_host_sensitivity.csv")

    print("[analytics] Génération / correction des figures EDA...")
    figs = generate_eda_figures(df, df_host=df_host)
    for f in figs:
        print(f"  -> {f.name}")


if __name__ == "__main__":
    run_all_analytics()
