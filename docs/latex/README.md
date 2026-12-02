# Guide de Compilation LaTeX — PhishGuard (`PROJ-IASD01`)

Ce répertoire contient les sources modulaires du mémoire académique reconstruit en LaTeX.

## Prérequis
- **Distribution TeX :** MiKTeX ($\ge 25.12$) ou TeX Live ($\ge 2023$), incluant `lualatex` (`LuaHBTeX`) et `biber`.
- **Python ($\ge 3.10$) :** avec `pandas` (pour régénérer `metrics.tex` et `tables/generated/*.tex` depuis `reports/tables/`).

## Compilation sous Windows (PowerShell, sans `latexmk` ni Perl)
```powershell
cd docs\latex
python scripts\build_tables.py
lualatex -interaction=nonstopmode -halt-on-error main.tex
biber main
lualatex -interaction=nonstopmode -halt-on-error main.tex
lualatex -interaction=nonstopmode -halt-on-error main.tex
Copy-Item main.pdf ..\Rapport_Phishing_IASD01_LaTeX.pdf -Force
```

## Compilation sous Linux / macOS
```bash
cd docs/latex
python scripts/build_tables.py
lualatex -interaction=nonstopmode -halt-on-error main.tex
biber main
lualatex -interaction=nonstopmode -halt-on-error main.tex
lualatex -interaction=nonstopmode -halt-on-error main.tex
cp main.pdf ../Rapport_Phishing_IASD01_LaTeX.pdf
```
*(Si `latexmk` est disponible, `make all` automatise ces étapes.)*

## Compatibilité Overleaf
1. Importer l'archive autonome `docs/Rapport_Phishing_IASD01_LaTeX_sources.zip` dans Overleaf (*New Project $\to$ Upload Project*).
2. Dans *Menu $\to$ Compiler*, sélectionner **LuaLaTeX** et vérifier que *Main document* pointe vers `main.tex`.
