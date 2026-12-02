"""
build_tables.py - Génère automatiquement docs/latex/metrics.tex et les tableaux LaTeX
dans docs/latex/tables/generated/ à partir des CSV et JSON vérifiés du dépôt PROJ-IASD01.

Usage:
    python docs/latex/scripts/build_tables.py
"""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
TABLES_DIR = ROOT / "reports" / "tables"
MODELS_DIR = ROOT / "models"
OUT_LATEX = ROOT / "docs" / "latex"
OUT_TABLES = OUT_LATEX / "tables" / "generated"
OUT_TABLES.mkdir(parents=True, exist_ok=True)


def tex_escape(val: object) -> str:
    s = str(val)
    repl = [
        ("\\", "\\textbackslash{}"),
        ("&", "\\&"),
        ("%", "\\%"),
        ("$", "\\$"),
        ("#", "\\#"),
        ("_", "\\_"),
        ("{", "\\{"),
        ("}", "\\}"),
        ("~", "\\textasciitilde{}"),
        ("^", "\\textasciicircum{}"),
        (">=", "$\\ge$"),
        ("<=", "$\\le$"),
        ("≥", "$\\ge$"),
        ("≤", "$\\le$"),
        ("×", "$\\times$"),
        ("±", "$\\pm$"),
    ]
    for old, new in repl:
        s = s.replace(old, new)
    return s


def fmt_int(n: int | float) -> str:
    return f"{int(round(float(n))):,}".replace(",", "\\,")


def fmt_float(x: float, decimals: int = 4) -> str:
    return f"{float(x):.{decimals}f}".replace(".", ",")


def fmt_p(p: float) -> str:
    p = float(p)
    if p == 0.0 or p < 1e-300:
        return "$< 10^{-300}$"
    if p < 1e-4:
        exp = f"{p:.2e}"
        mant, pw = exp.split("e")
        mant = mant.replace(".", ",")
        return f"${mant} \\times 10^{{{int(pw)}}}$"
    return fmt_float(p, 4)


def write_tex(filename: str, content: str) -> None:
    if "\\begin{tabular}" in content and "\\adjustbox" not in content:
        content = "\\setlength{\\tabcolsep}{4pt}\\adjustbox{max width=\\textwidth}{%\n" + content.strip() + "\n}\n"
    if "\\begin{longtable}" in content:
        content = "\\begingroup\\scriptsize\\setlength{\\tabcolsep}{3pt}\n" + content.strip() + "\n\\endgroup\n"
    (OUT_TABLES / filename).write_text(content, encoding="utf-8")


def generate_metrics_macros() -> None:
    insp = pd.read_csv(TABLES_DIR / "phase4_inspection_summary.csv")
    dups = dict(zip(
        pd.read_csv(TABLES_DIR / "phase4_duplicates_summary.csv")["metric"],
        pd.read_csv(TABLES_DIR / "phase4_duplicates_summary.csv")["value"],
    ))
    cls = pd.read_csv(TABLES_DIR / "phase4_class_distribution.csv")
    host = dict(zip(
        pd.read_csv(TABLES_DIR / "phase4_host_summary.csv")["Métrique"],
        pd.read_csv(TABLES_DIR / "phase4_host_summary.csv")["Valeur"],
    ))
    bench = pd.read_csv(TABLES_DIR / "ml_benchmark_extended_C_D.csv")
    cal = pd.read_csv(TABLES_DIR / "calibration_summary_C_D.csv")
    thr = pd.read_csv(TABLES_DIR / "threshold_oof_analysis_C_D.csv")
    g2 = pd.read_csv(TABLES_DIR / "subgroup_g2_detailed.csv")
    sens = pd.read_csv(TABLES_DIR / "url_sensitivity_results.csv")
    shap_c = pd.read_csv(TABLES_DIR / "shap_global_importance_C.csv")
    shap_d = pd.read_csv(TABLES_DIR / "shap_global_importance_D.csv")
    meta_c = json.loads((MODELS_DIR / "model_metadata_C.json").read_text(encoding="utf-8"))
    meta_d = json.loads((MODELS_DIR / "model_metadata_D.json").read_text(encoding="utf-8"))

    n_legit = int(cls.loc[cls["Code cible"] == 0, "Nombre d'observations"].iloc[0])
    n_phish = int(cls.loc[cls["Code cible"] == 1, "Nombre d'observations"].iloc[0])
    n_total = n_legit + n_phish
    n_train = int(meta_c["training_size"])
    n_test = n_total - n_train

    rf_c = bench[(bench["experiment"] == "C") & (bench["model"].str.contains("RandomForest"))].iloc[0]
    hgb_c = bench[(bench["experiment"] == "C") & (bench["model"].str.contains("HistGradientBoosting"))].iloc[0]
    rf_d = bench[(bench["experiment"] == "D") & (bench["model"].str.contains("RandomForest"))].iloc[0]
    hgb_d = bench[(bench["experiment"] == "D") & (bench["model"].str.contains("HistGradientBoosting"))].iloc[0]

    hgb_c_iso = cal[(cal["experiment"] == "C") & (cal["model"] == "HistGradientBoosting") & (cal["calibration"] == "Isotonic")].iloc[0]
    rf_c_iso = cal[(cal["experiment"] == "C") & (cal["model"] == "RandomForest") & (cal["calibration"] == "Isotonic")].iloc[0]

    g2_rf = g2[g2["model"].str.contains("RandomForest")].iloc[0]
    g2_hgb = g2[g2["model"].str.contains("HistGradientBoosting")].iloc[0]

    slash_rf = sens[(sens["model"] == "RandomForest_C") & (sens["transformation"] == "toggle_root_slash")].iloc[0]
    slash_hgb = sens[(sens["model"] == "HistGradientBoosting_C") & (sens["transformation"] == "toggle_root_slash")].iloc[0]
    www_rf = sens[(sens["model"] == "RandomForest_C") & (sens["transformation"] == "strip_www_prefix")].iloc[0]

    thr_d_hp = thr[(thr["experiment"] == "D") & (thr["policy"].str.contains("High_Precision"))].iloc[0]

    speedup = float(rf_c["latency_1row_ms"]) / float(hgb_c["latency_1row_ms"])

    macros = [
        ("RawRows", fmt_int(dups["raw_total_rows"])),
        ("DuplicateRows", fmt_int(dups["duplicate_url_rows"])),
        ("DedupRows", fmt_int(dups["deduplicated_rows"])),
        ("LegitRows", fmt_int(n_legit)),
        ("PhishRows", fmt_int(n_phish)),
        ("LegitPct", fmt_float(100.0 * n_legit / n_total, 2)),
        ("PhishPct", fmt_float(100.0 * n_phish / n_total, 2)),
        ("UniqueHosts", fmt_int(host["Total hôtes distincts"])),
        ("SharedHosts", fmt_int(host["Hôtes partagés entre classes (ambigus)"])),
        ("SharedHostURLs", fmt_int(host["URLs associées aux hôtes partagés"])),
        ("TrainRows", fmt_int(n_train)),
        ("TestRows", fmt_int(n_test)),
        ("TestLegitRows", fmt_int(int(rf_c["TN"] + rf_c["FP"]))),
        ("TestPhishRows", fmt_int(int(rf_c["TP"] + rf_c["FN"]))),
        ("HGBCPrAuc", fmt_float(hgb_c["pr_auc"], 6)),
        ("HGBCFOne", fmt_float(hgb_c["f1"], 6)),
        ("HGBCRocAuc", fmt_float(hgb_c["roc_auc"], 6)),
        ("HGBCPrecision", fmt_float(hgb_c["precision"], 6)),
        ("HGBCRecall", fmt_float(hgb_c["recall"], 6)),
        ("HGBCFP", fmt_int(hgb_c["FP"])),
        ("HGBCFN", fmt_int(hgb_c["FN"])),
        ("HGBCLatencyMs", fmt_float(hgb_c["latency_1row_ms"], 3)),
        ("HGBCSizeMB", fmt_float(hgb_c["model_size_mb"], 2)),
        ("HGBCEceIso", fmt_float(hgb_c_iso["test_ece"], 6)),
        ("HGBCEceRaw", fmt_float(hgb_c["ece"], 6)),
        ("RFCPrAuc", fmt_float(rf_c["pr_auc"], 6)),
        ("RFCFOne", fmt_float(rf_c["f1"], 6)),
        ("RFCLatencyMs", fmt_float(rf_c["latency_1row_ms"], 3)),
        ("RFCSizeMB", fmt_float(rf_c["model_size_mb"], 2)),
        ("RFCEceIso", fmt_float(rf_c_iso["test_ece"], 6)),
        ("RFCEceRaw", fmt_float(rf_c["ece"], 6)),
        ("RFCFP", fmt_int(rf_c["FP"])),
        ("RFCFN", fmt_int(rf_c["FN"])),
        ("HGBSpeedup", fmt_float(speedup, 1)),
        ("RFDPrAuc", fmt_float(rf_d["pr_auc"], 6)),
        ("RFDFOne", fmt_float(rf_d["f1"], 6)),
        ("HGBDPrAuc", fmt_float(hgb_d["pr_auc"], 6)),
        ("HGBDFOne", fmt_float(hgb_d["f1"], 6)),
        ("GTwoTotal", fmt_int(g2_rf["n_g2_total"])),
        ("GTwoPhish", fmt_int(g2_rf["n_g2_phishing"])),
        ("GTwoRFPrAuc", fmt_float(g2_rf["pr_auc"], 4)),
        ("GTwoHGBPrAuc", fmt_float(g2_hgb["pr_auc"], 4)),
        ("SlashFlipRF", fmt_float(slash_rf["flip_rate_pct"], 2)),
        ("SlashFlipHGB", fmt_float(slash_hgb["flip_rate_pct"], 2)),
        ("WwwFlipRF", fmt_float(www_rf["flip_rate_pct"], 2)),
        ("ShapCIsHTTPS", fmt_float(shap_c.iloc[0]["mean_abs_shap"], 4)),
        ("ShapDHostSub", fmt_float(shap_d.iloc[0]["mean_abs_shap"], 4)),
        ("SklearnVer", tex_escape(meta_c["sklearn_version"])),
        ("PythonVer", "3.14.2"),
        ("HighPrecThreshD", fmt_float(meta_d["threshold_policy"]["high_precision"], 4)),
        ("HighPrecThreshDOOF", fmt_float(thr_d_hp["threshold"], 4)),
    ]
    lines = ["% Fichier généré automatiquement par docs/latex/scripts/build_tables.py — NE PAS ÉDITER À LA MAIN"]
    for name, val in macros:
        lines.append(f"\\newcommand{{\\Metric{name}}}{{{val}}}")
    (OUT_LATEX / "metrics.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_prefix_and_tld_tables() -> None:
    pref = pd.read_csv(TABLES_DIR / "phase4_prefix_contingency.csv")
    rows = []
    for _, r in pref.iterrows():
        label = tex_escape(r["prefix_type"])
        if label == "All":
            rows.append("\\midrule\n\\textbf{Total} & \\textbf{" + fmt_int(r["Légitime (0)"]) + "} & \\textbf{" + fmt_int(r["Phishing (1)"]) + "} & \\textbf{" + fmt_int(r["Total"]) + "} \\\\")
        else:
            rows.append(f"\\texttt{{{label}}} & {fmt_int(r['Légitime (0)'])} & {fmt_int(r['Phishing (1)'])} & {fmt_int(r['Total'])} \\\\")
    write_tex(
        "tab_prefix_contingency.tex",
        "\\begin{tabular}{lrrr}\n\\toprule\nPréfixe d'URL & Légitime (0) & Phishing (1) & Total \\\\\n\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n",
    )

    tld = pd.read_csv(TABLES_DIR / "phase4_top_tlds.csv")
    trows = []
    for _, r in tld.iterrows():
        trows.append(f"\\texttt{{.{tex_escape(r['TLD'])}}} & {fmt_int(r['Total'])} & {fmt_int(r['Légitime'])} & {fmt_int(r['Phishing'])} & {fmt_float(r['Taux_Phishing_%'], 2)}\\,\\% \\\\")
    write_tex(
        "tab_top_tlds.tex",
        "\\begin{tabular}{lrrrr}\n\\toprule\nTLD & Total & Légitimes & Phishing & Taux de phishing \\\\\n\\midrule\n"
        + "\n".join(trows)
        + "\n\\bottomrule\n\\end{tabular}\n",
    )


def build_statistical_tables() -> None:
    fst = pd.read_csv(TABLES_DIR / "formal_statistical_tests.csv")
    mw = fst[fst["Test_Utilise"].str.contains("Mann-Whitney")].sort_values("Taille_Effet_Valeur", ascending=False).head(12)
    mrows = []
    for _, r in mw.iterrows():
        mrows.append(
            f"\\texttt{{{tex_escape(r['Variable'])}}} & {fmt_float(r['Statistique_Valeur'] / 1e9, 3)} & "
            f"{fmt_p(r['p_raw'])} & {fmt_p(r['p_fdr_bh'])} & {fmt_float(r['Taille_Effet_Valeur'], 4)} & {tex_escape(r['Ampleur_Effet'])} \\\\"
        )
    write_tex(
        "tab_stats_mann_whitney_top.tex",
        "\\begin{tabular}{lrrrrl}\n\\toprule\nVariable & $U$ ($\\times 10^9$) & $p_{\\text{brute}}$ & $p_{\\text{FDR}}$ & $|r|$ & Ampleur \\\\\n\\midrule\n"
        + "\n".join(mrows)
        + "\n\\bottomrule\n\\end{tabular}\n",
    )

    chi2 = fst[fst["Test_Utilise"].str.contains("Chi-Square")].sort_values("Taille_Effet_Valeur", ascending=False).head(10)
    crows = []
    for _, r in chi2.iterrows():
        crows.append(
            f"\\texttt{{{tex_escape(r['Variable'])}}} & {fmt_float(r['Statistique_Valeur'], 2)} & "
            f"{fmt_p(r['p_raw'])} & {fmt_p(r['p_fdr_bh'])} & {fmt_float(r['Taille_Effet_Valeur'], 4)} & {tex_escape(r['Ampleur_Effet'])} \\\\"
        )
    write_tex(
        "tab_stats_chi2_top.tex",
        "\\begin{tabular}{lrrrrl}\n\\toprule\nVariable binaire & $\\chi^2$ & $p_{\\text{brute}}$ & $p_{\\text{FDR}}$ & $V$ de Cramér & Ampleur \\\\\n\\midrule\n"
        + "\n".join(crows)
        + "\n\\bottomrule\n\\end{tabular}\n",
    )

    hs = pd.read_csv(TABLES_DIR / "statistical_host_sensitivity.csv")
    hrows = []
    for _, r in hs.iterrows():
        hrows.append(
            f"\\texttt{{{tex_escape(r['variable'])}}} & {tex_escape(r['test'])} & {fmt_float(r['effect_full'], 4)} & "
            f"{fmt_float(r['effect_host_level'], 4)} & {fmt_float(r['abs_diff_effect'], 4)} & {fmt_p(r['p_host_level'])} \\\\"
        )
    write_tex(
        "tab_stats_host_sensitivity.tex",
        "\\begin{tabular}{llrrrr}\n\\toprule\nVariable & Test & Effet ($235\\,370$) & Effet 1/Host ($219\\,094$) & $|\\Delta|$ & $p_{\\text{host}}$ \\\\\n\\midrule\n"
        + "\n".join(hrows)
        + "\n\\bottomrule\n\\end{tabular}\n",
    )

    # Full 62 tests for Annex C
    arows = []
    for idx, r in fst.iterrows():
        arows.append(
            f"{idx+1} & \\texttt{{{tex_escape(r['Variable'])}}} & {tex_escape(r['Test_Utilise'].split(' (')[0])} & "
            f"{fmt_int(r['Sample_Size_N'])} & {fmt_p(r['p_fdr_bh'])} & {fmt_float(r['Taille_Effet_Valeur'], 4)} \\\\"
        )
    write_tex(
        "tab_stats_all_62.tex",
        "\\begin{longtable}{rllrrr}\n"
        "\\caption{Synthèse complète des 62 tests statistiques formels exécutés sur PhiUSIIL.} \\\\\n"
        "\\toprule\n\\# & Variable & Test & $N$ & $p_{\\text{FDR}}$ & Taille d'effet \\\\\n\\midrule\n\\endfirsthead\n"
        "\\toprule\n\\# & Variable & Test & $N$ & $p_{\\text{FDR}}$ & Taille d'effet \\\\\n\\midrule\n\\endhead\n"
        + "\n".join(arows)
        + "\n\\bottomrule\n\\end{longtable}\n",
    )


def build_benchmark_and_calibration_tables() -> None:
    bench = pd.read_csv(TABLES_DIR / "ml_benchmark_extended_C_D.csv")
    brows = []
    for _, r in bench.iterrows():
        brows.append(
            f"{tex_escape(r['experiment'])} & {tex_escape(r['model'])} & {fmt_float(r['pr_auc'], 5)} & {fmt_float(r['roc_auc'], 5)} & "
            f"{fmt_float(r['f1'], 5)} & {fmt_int(r['FP'])} & {fmt_int(r['FN'])} & {fmt_float(r['latency_1row_ms'], 2)} & {fmt_float(r['model_size_mb'], 2)} \\\\"
        )
    write_tex(
        "tab_ml_benchmark_extended.tex",
        "\\begin{tabular}{llrrrrrrr}\n\\toprule\nExp. & Modèle & AP (PR-AUC) & ROC-AUC & F1 & FP & FN & Lat. (ms) & Taille (Mo) \\\\\n\\midrule\n"
        + "\n".join(brows)
        + "\n\\bottomrule\n\\end{tabular}\n",
    )

    # All models across A, B, B', C, D for Annex D
    all_rows = []
    for exp_label, fname in [("A", "A"), ("B", "B"), ("B'", "B_prime"), ("C", "C"), ("D", "D")]:
        df = pd.read_csv(TABLES_DIR / f"test_metrics_{fname}.csv")
        for _, r in df.iterrows():
            all_rows.append(
                f"{tex_escape(exp_label)} & {tex_escape(r['model'])} & {fmt_float(r['precision'], 5)} & {fmt_float(r['recall'], 5)} & "
                f"{fmt_float(r['f1'], 5)} & {fmt_float(r['roc_auc'], 5)} & {fmt_float(r['pr_auc'], 5)} & {fmt_int(r['FP'])} & {fmt_int(r['FN'])} \\\\"
            )
    write_tex(
        "tab_test_metrics_all_exp.tex",
        "\\begin{longtable}{llrrrrrrr}\n"
        "\\caption{Performances détaillées sur le jeu de test ($N = 46\\,878$) pour les cinq protocoles A, B, B', C et D.} \\\\\n"
        "\\toprule\nExp. & Modèle & Précision & Rappel & F1 & ROC-AUC & AP & FP & FN \\\\\n\\midrule\n\\endfirsthead\n"
        "\\toprule\nExp. & Modèle & Précision & Rappel & F1 & ROC-AUC & AP & FP & FN \\\\\n\\midrule\n\\endhead\n"
        + "\n".join(all_rows)
        + "\n\\bottomrule\n\\end{longtable}\n",
    )

    cal = pd.read_csv(TABLES_DIR / "calibration_summary_C_D.csv")
    crows = []
    for _, r in cal.iterrows():
        crows.append(
            f"{tex_escape(r['experiment'])} & {tex_escape(r['model'])} & {tex_escape(r['calibration'])} & "
            f"{fmt_float(r['oof_brier'], 6)} & {fmt_float(r['oof_ece'], 6)} & {fmt_float(r['test_brier'], 6)} & {fmt_float(r['test_ece'], 6)} & {fmt_float(r['test_pr_auc'], 6)} \\\\"
        )
    write_tex(
        "tab_calibration_summary.tex",
        "\\begin{tabular}{lllrrrrr}\n\\toprule\nExp. & Modèle & Calibration & Brier OOF & ECE OOF & Brier Test & ECE Test & AP Test \\\\\n\\midrule\n"
        + "\n".join(crows)
        + "\n\\bottomrule\n\\end{tabular}\n",
    )

    thr = pd.read_csv(TABLES_DIR / "threshold_oof_analysis_C_D.csv")
    trows = []
    for _, r in thr.iterrows():
        trows.append(
            f"{tex_escape(r['experiment'])} & {tex_escape(r['policy'])} & {fmt_float(r['threshold'], 4)} & "
            f"{fmt_float(r['precision'], 5)} & {fmt_float(r['recall'], 5)} & {fmt_float(r['f1'], 5)} & {fmt_int(r['FP'])} & {fmt_int(r['FN'])} \\\\"
        )
    write_tex(
        "tab_threshold_oof.tex",
        "\\begin{tabular}{llrrrrrr}\n\\toprule\nExp. & Politique & Seuil & Précision & Rappel & F1 & FP & FN \\\\\n\\midrule\n"
        + "\n".join(trows)
        + "\n\\bottomrule\n\\end{tabular}\n",
    )


def build_robustness_and_shap_tables() -> None:
    abl = pd.read_csv(TABLES_DIR / "feature_ablation_results.csv")
    arows = []
    for _, r in abl.iterrows():
        arows.append(
            f"{tex_escape(r['variant'])} & {int(r['n_features'])} & {fmt_float(r['global_pr_auc'], 5)} & {fmt_float(r['global_f1'], 5)} & "
            f"{fmt_float(r['g1_pr_auc'], 4)} & {fmt_float(r['g2_pr_auc'], 4)} & {fmt_int(r['global_fp'])} & {fmt_int(r['global_fn'])} \\\\"
        )
    write_tex(
        "tab_ablation.tex",
        "\\begin{tabular}{lrrrrrrr}\n\\toprule\nVariante & Vars & AP glob. & F1 glob. & AP $G_1$ & AP $G_2$ & FP & FN \\\\\n\\midrule\n"
        + "\n".join(arows)
        + "\n\\bottomrule\n\\end{tabular}\n",
    )

    sens = pd.read_csv(TABLES_DIR / "url_sensitivity_results.csv")
    srows = []
    for _, r in sens.iterrows():
        srows.append(
            f"{tex_escape(r['model'])} & \\texttt{{{tex_escape(r['transformation'])}}} & {fmt_int(r['n_tested'])} & "
            f"{fmt_float(r['mean_abs_delta_score'], 4)} & {fmt_int(r['flip_count'])} & {fmt_float(r['flip_rate_pct'], 2)}\\,\\% \\\\"
        )
    write_tex(
        "tab_url_sensitivity.tex",
        "\\begin{tabular}{llrrrr}\n\\toprule\nModèle & Transformation & $n$ & $|\\Delta \\hat{p}|$ moy. & Bascules & Taux bascule \\\\\n\\midrule\n"
        + "\n".join(srows)
        + "\n\\bottomrule\n\\end{tabular}\n",
    )

    g2 = pd.read_csv(TABLES_DIR / "subgroup_g2_detailed.csv")
    grows = []
    for _, r in g2.iterrows():
        grows.append(
            f"{tex_escape(r['model'])} & {fmt_float(r['precision'], 4)} & {fmt_float(r['recall'], 4)} & "
            f"{fmt_float(r['f1'], 4)} & {fmt_float(r['pr_auc'], 4)} & {fmt_float(r['roc_auc'], 4)} & {fmt_int(r['FP'])} & {fmt_int(r['FN'])} \\\\"
        )
    write_tex(
        "tab_subgroup_g2.tex",
        "\\begin{tabular}{lrrrrrrr}\n\\toprule\nModèle (Exp. C) & Précision & Rappel & F1 & AP ($G_2$) & ROC-AUC & FP & FN \\\\\n\\midrule\n"
        + "\n".join(grows)
        + "\n\\bottomrule\n\\end{tabular}\n",
    )

    psl = pd.read_csv(TABLES_DIR / "domain_generalization_splits.csv")
    agg = psl.groupby(["experiment", "split_strategy"], as_index=False).agg(
        overlap=("reg_domain_overlap", "mean"),
        pr_auc_mean=("pr_auc", "mean"),
        pr_auc_std=("pr_auc", "std"),
        f1_mean=("f1", "mean"),
        f1_std=("f1", "std"),
    )
    prows = []
    for _, r in agg.iterrows():
        prows.append(
            f"{tex_escape(r['experiment'])} & {tex_escape(r['split_strategy'])} & {fmt_int(r['overlap'])} & "
            f"{fmt_float(r['pr_auc_mean'], 5)} $\\pm$ {fmt_float(r['pr_auc_std'], 5)} & {fmt_float(r['f1_mean'], 5)} $\\pm$ {fmt_float(r['f1_std'], 5)} \\\\"
        )
    write_tex(
        "tab_psl_splits.tex",
        "\\begin{tabular}{llrrr}\n\\toprule\nExp. & Stratégie de découpage & Chevauchement eTLD+1 moy. & AP (moy. $\\pm$ é.-t.) & F1 (moy. $\\pm$ é.-t.) \\\\\n\\midrule\n"
        + "\n".join(prows)
        + "\n\\bottomrule\n\\end{tabular}\n",
    )

    shap_c = pd.read_csv(TABLES_DIR / "shap_global_importance_C.csv")
    perm_c = pd.read_csv(TABLES_DIR / "permutation_importance_C.csv")
    merged = shap_c.merge(perm_c, on="feature", how="left")
    shrows = []
    for idx, r in merged.iterrows():
        shrows.append(
            f"{idx+1} & \\texttt{{{tex_escape(r['feature'])}}} & {fmt_float(r['mean_abs_shap'], 5)} & "
            f"{fmt_float(r['mean_signed_shap'], 5)} & {fmt_float(r['importance_mean'], 5)} $\\pm$ {fmt_float(r['importance_std'], 5)} \\\\"
        )
    write_tex(
        "tab_shap_global_C.tex",
        "\\begin{tabular}{rlrrr}\n\\toprule\nRang & Attribut (Exp. C) & $\\overline{|\\phi_i|}$ SHAP & $\\overline{\\phi_i}$ signé & Permutation (AP) \\\\\n\\midrule\n"
        + "\n".join(shrows)
        + "\n\\bottomrule\n\\end{tabular}\n",
    )

    shap_d = pd.read_csv(TABLES_DIR / "shap_global_importance_D.csv")
    sdrows = []
    for idx, r in shap_d.iterrows():
        sdrows.append(
            f"{idx+1} & \\texttt{{{tex_escape(r['feature'])}}} & {fmt_float(r['mean_abs_shap'], 5)} & {fmt_float(r['mean_signed_shap'], 5)} & {fmt_float(r['std_shap'], 5)} \\\\"
        )
    write_tex(
        "tab_shap_global_D.tex",
        "\\begin{tabular}{rlrrr}\n\\toprule\nRang & Attribut (Exp. D) & $\\overline{|\\phi_i|}$ SHAP & $\\overline{\\phi_i}$ signé & Écart-type $\\phi_i$ \\\\\n\\midrule\n"
        + "\n".join(sdrows)
        + "\n\\bottomrule\n\\end{tabular}\n",
    )

    err = pd.read_csv(TABLES_DIR / "error_breakdown_C_D.csv")
    erows = []
    for _, r in err.iterrows():
        erows.append(
            f"{tex_escape(r['experiment'])} & {tex_escape(r['error_type'])} & {fmt_int(r['count'])} & "
            f"{fmt_float(r['https_www_or_www_pct'], 2)}\\,\\% & {fmt_float(r['mean_model_score'], 4)} & {tex_escape(r['top_3_tlds'])} \\\\"
        )
    write_tex(
        "tab_error_breakdown.tex",
        "\\begin{tabular}{llrrrl}\n\\toprule\nExp. & Type d'erreur & Effectif & Part \\texttt{https://www.} & Score moy. & Top 3 TLDs \\\\\n\\midrule\n"
        + "\n".join(erows)
        + "\n\\bottomrule\n\\end{tabular}\n",
    )


def build_annex_tables() -> None:
    tax = pd.read_csv(TABLES_DIR / "phase4_features_taxonomy.csv")
    trows = []
    for idx, r in tax.iterrows():
        trows.append(
            f"{idx+1} & \\texttt{{{tex_escape(r['Variable'])}}} & {tex_escape(r['Famille'].split(' ')[0])} & "
            f"\\texttt{{{tex_escape(r['Dtype'])}}} & {fmt_int(r['N_uniques'])} & {fmt_float(r['Min'], 3)} & {fmt_float(r['Max'], 2)} \\\\"
        )
    write_tex(
        "tab_dataset_dictionary.tex",
        "\\begin{longtable}{rlllrrr}\n"
        "\\caption{Dictionnaire des 50 variables numériques du corpus PhiUSIIL (complété des 6 colonnes textuelles/cible).} \\\\\n"
        "\\toprule\n\\# & Variable & Famille & Type & Uniques & Min & Max \\\\\n\\midrule\n\\endfirsthead\n"
        "\\toprule\n\\# & Variable & Famille & Type & Uniques & Min & Max \\\\\n\\midrule\n\\endhead\n"
        + "\n".join(trows)
        + "\n\\bottomrule\n\\end{longtable}\n",
    )

    hashes = pd.read_csv(TABLES_DIR / "phase5c_artifact_hashes.csv")
    hrows = []
    for _, r in hashes.iterrows():
        short_hash = str(r["sha256"])[:16] + "\\dots"
        hrows.append(
            f"\\texttt{{{tex_escape(r['file_path'])}}} & \\texttt{{{short_hash}}} & {fmt_int(r['size_bytes'])} \\\\"
        )
    write_tex(
        "tab_artifact_hashes.tex",
        "\\begin{longtable}{llr}\n"
        "\\caption{Empreintes SHA-256 (préfixe 16 caractères) et tailles des artefacts gelés.} \\\\\n"
        "\\toprule\nFichier & SHA-256 (préfixe) & Taille (octets) \\\\\n\\midrule\n\\endfirsthead\n"
        "\\toprule\nFichier & SHA-256 (préfixe) & Taille (octets) \\\\\n\\midrule\n\\endhead\n"
        + "\n".join(hrows)
        + "\n\\bottomrule\n\\end{longtable}\n",
    )


def main() -> None:
    generate_metrics_macros()
    build_prefix_and_tld_tables()
    build_statistical_tables()
    build_benchmark_and_calibration_tables()
    build_robustness_and_shap_tables()
    build_annex_tables()
    print(f"Generated metrics.tex and {len(list(OUT_TABLES.glob('*.tex')))} tables in {OUT_TABLES}")


if __name__ == "__main__":
    main()
