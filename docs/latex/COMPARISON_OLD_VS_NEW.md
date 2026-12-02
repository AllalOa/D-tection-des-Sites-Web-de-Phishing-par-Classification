# Bilan Comparatif — Ancien Rapport (59 pages) vs Nouveau Mémoire LaTeX

| Critère | Ancien rapport (`docs/Rapport_Phishing_IASD01.pdf`) | Nouveau mémoire LaTeX (`docs/latex/main.tex`) |
|---|---|---|
| **Chaîne de production** | Markdown (`Rapport_Projet.md`) converti en HTML/PDF via `generate_report.py` | LaTeX modulaire (`LuaLaTeX` + `Biber`), macros `metrics.tex` et tableaux générés par `build_tables.py` |
| **Page de garde** | Couverture technique avec branche Git, volumes et indicateurs de conformité, année `2025–2026` | Page de garde institutionnelle sobre (EMP, MDN, Département Informatique, IASD, logo officiel, codes étudiants, `2026–2027`) |
| **Architecture** | `20` petits chapitres fragmentés | `8` chapitres académiques cohérents + Préliminaires + Introduction + Conclusion + `5` Annexes |
| **Bibliographie** | Numérotation manuelle désynchronisée (ex. CRISP-DM `[2]` au lieu de `[22]`, Sahingoz `[3]` au lieu de `[5]`, Platt/SHAP décalés) | BibLaTeX + Biber (style IEEE), `27` entrées vérifiées avec clés sémantiques |
| **Cohérence statistique** | Valeurs contradictoires p. 23 vs p. 24 (`0,974`/`0,902`/`0,833`/`0,338` vs `0,9922`/`0,9806`/`0,9593`/`0,4634`) | Valeurs unifiées extraites directement de `formal_statistical_tests.csv` et `statistical_host_sensitivity.csv` |
| **Cohérence expérimentale** | `B (49 vars)` et `B' (46 vars)` dans le protocole vs `44`/`38` en SOTA ; SHAP `IsHTTPS = 0,2471` au lieu de `0,2067` | Alignement exact sur `src/config.py` (`A=50`, `B=44`, `B'=38`, `C=18`, `D=10`) et `shap_global_importance_C.csv` (`0,2067`) |
| **Formules mathématiques** | Formule sigmoïde en LaTeX brut non rendu (p. 37) | Environnements `equation` / `align` / `cases` numérotés par chapitre, symboles définis |
| **Profondeur théorique** | Brève | Chapitre~II complet couvrant KDD/CRISP-DM, les `10` algorithmes (équations, pseudo-codes, exemples numériques, complexité), métriques (AP vs PR-AUC trapézoïdale, ECE, Brier) et validation groupée (TikZ) |
| **Neutralité académique** | Chapitre comparatif `PROJ-RSD22` (`17,5/20`), formulations promotionnelles (« preuve irréfutable ») | Chapitre `PROJ-RSD22` supprimé, ton scientifique neutre, limites de validité externe explicites |
| **Visuels** | `37` figures/captures | Diagrammes vectoriels TikZ originaux + figures EDA/résultats + toutes les `26` captures commentées + `5` diagrammes UML/CRISP-DM |
