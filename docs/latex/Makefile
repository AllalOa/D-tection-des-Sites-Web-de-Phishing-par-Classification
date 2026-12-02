# Makefile — Compilation reproductible du mémoire PhishGuard
PYTHON ?= python
LATEXMK ?= latexmk
OUT_PDF = ../Rapport_Phishing_IASD01_LaTeX.pdf

.PHONY: all tables pdf clean

all: tables pdf

tables:
	$(PYTHON) scripts/build_tables.py

pdf:
	$(LATEXMK) -lualatex -interaction=nonstopmode main.tex
	cp main.pdf $(OUT_PDF)

clean:
	$(LATEXMK) -C
	rm -f main.bbl main.run.xml
