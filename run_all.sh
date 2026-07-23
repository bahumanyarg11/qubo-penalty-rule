#!/usr/bin/env bash
# End-to-end reproduction of the QUBO penalty-rule study (classical + QAOA + annealing).
set -euo pipefail
cd "$(dirname "$0")"
echo "==> [1/10] correctness tests";         python3 tests/test_pipeline.py
echo "==> [2/10] penalty sweep (SA + multi-solver, ~10 min)"; python3 src/sweep.py --which both
echo "==> [3/10] QAOA experiments: transfer/depth/noise/scaling (~7 min)"; python3 -W ignore src/qaoa_experiment.py --which all
echo "==> [4/10] annealing spectral gap (~2 min)"; python3 -W ignore src/spectral_gap.py
echo "==> [5/10] fit & validate penalty rule"; python3 src/rule.py
echo "==> [6/10] ML-vs-constant baseline";    python3 -W ignore src/rule_ml.py
echo "==> [6b/10] library-encoder baseline (Ocean, ~1 min)"; python3 -W ignore src/baseline_experiment.py
echo "==> [6c/10] large-n size-invariance (n=40,50, ~3 min)"; python3 -W ignore src/large_n.py
echo "==> [7/10] statistics";                python3 src/stats.py
echo "==> [8/10] paper numbers + tables";    python3 -W ignore src/make_numbers.py
echo "==> [9/10] figures";                   python3 src/plots.py && python3 -W ignore src/plots_qaoa.py
echo "==> [10/10] paper"; (cd paper && pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null && pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null)
echo "Done. See results/figures/ (12 figs) and paper/main.pdf"
