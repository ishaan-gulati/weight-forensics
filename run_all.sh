#!/usr/bin/env bash
# Reproduce everything from scratch (~25 min on a 2-core CPU, no GPU needed).
set -euo pipefail
cd "$(dirname "$0")"
python -m pytest tests/test_correctness.py -q          # unit tests of every formula
python scripts/make_zoo.py --n 7200 --out zoo           # ~6 min: 7,200 trained networks
python scripts/run_meta.py --seeds 3 --epochs 60        # ~18 min: all meta-models + evaluation
python tests/verify_results.py                          # independent re-verification
python scripts/make_figures.py
python scripts/make_tables.py
(cd paper && pdflatex -interaction=nonstopmode main.tex >/dev/null && bibtex main >/dev/null \
  && pdflatex -interaction=nonstopmode main.tex >/dev/null && pdflatex -interaction=nonstopmode main.tex >/dev/null)
echo "done: paper/main.pdf"
