#!/usr/bin/env bash
# End-to-end reproduction: every number, table and figure in manuscript/ is
# regenerated from scratch by this script (about 1.5 h on a 10-core laptop).
# Hardware (step 12) needs a user-configured IBM Quantum account and is
# skipped unless RUN_HARDWARE=1; the committed CSV is used otherwise.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONWARNINGS=ignore
step() { echo; echo "==> $*"; }
step "[1/14] correctness tests";                python3 tests/test_pipeline.py
step "[2/14] main sweep: 5 families, (mu,kappa)"; python3 src/sweep.py --which main
step "[3/14] freeze calibration (train only)";  python3 src/calibrate.py
step "[4/14] multi-solver sweep (held-out)";    python3 src/sweep.py --which robust
step "[5/14] seed uncertainty + refinement";    python3 src/multiseed_analysis.py
step "[6/14] representation invariance";        python3 src/invariance.py
step "[7/14] held-out evaluation";              python3 src/rule.py
step "[8/14] encoding comparison + exact ground states"; python3 src/stats.py
                                                python3 src/ground_state.py
step "[9/14] learned-predictor baseline";       python3 src/rule_ml.py
step "[10/14] Ocean library encoder";           python3 src/baseline_experiment.py
step "[11/14] size extrapolation n=40,50";      python3 src/large_n.py
                                                python3 src/large_n.py --kappa
step "[12/14] QAOA + annealing gap";            python3 src/qaoa_experiment.py --which all
                                                python3 src/spectral_gap.py
                                                python3 src/hardware_ibm.py --fake
if [ "${RUN_HARDWARE:-0}" = "1" ]; then         python3 src/hardware_ibm.py; fi
step "[13/14] numbers, tables, figures";        python3 src/make_numbers.py
                                                python3 src/plots.py
                                                python3 src/plots_qaoa.py
step "[14/14] manuscript";                      (cd manuscript && ./build.sh)
echo "Done: manuscript/main.pdf"
