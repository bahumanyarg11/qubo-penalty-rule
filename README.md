# Representation-invariant penalty calibration for QUBO inequality constraints

Code and data for *Representation-Invariant Penalty Calibration for Inequality
Constraints in QUBO, with Transfer to QAOA and Quantum Annealing*
(R G Bahumanya, M Gopalakrishna, T Gupta). The release that corresponds to the
submitted manuscript is tagged **`v2.0-qst`**.

## What the study does

Inequality constraints enter a QUBO as penalties whose weights must be fixed
before sampling. We

* divide every residual by its row scale `s_k = ||a_k||_inf` and the penalty by
  the objective scale `c_max`, so that the multiplier `mu` and the stabilizer
  `kappa` of the slack-free (unbalanced) penalty are dimensionless and the QUBO
  is exactly covariant under rescaling of the objective and of every row;
* characterize the joint `(mu, kappa)` dependence and show that `kappa = 1`
  (the smallest value for which the penalty never rewards over-satisfying a
  unit-granularity row) is also the value selected from training data;
* fit `(mu, kappa)` on training instances only, freeze them
  (`results/raw/calibration.json`), and evaluate on held-out instances of five
  families (knapsack, multidimensional knapsack, set cover, weighted set cover,
  vertex cover), under leave-one-family-out transfer, across classical solvers,
  inside D-Wave Ocean's own encoder, and against a learned predictor;
* separate solver-seed from instance variance and report near-optimal bands;
* test transfer to QAOA (exact statevector), annealing gaps at a fixed energy
  budget, physical transpiled cost and a device-calibrated noise model
  (`ibm_fez` snapshot), plus an earlier real-device check.

No number in the manuscript is typed by hand: `src/make_numbers.py` writes
`manuscript/numbers.tex` (LaTeX macros) and `manuscript/tab_*.tex` from the CSVs
in `results/raw/`; `results/raw/numbers.json` holds the same values.

## Reproduce

```bash
python3 -m pip install -r requirements.txt
./run_all.sh            # ~1.5 h on a 10-core laptop; builds manuscript/main.pdf
```

`run_all.sh` runs the tests, the main `(mu, kappa)` sweep, the frozen
calibration, every evaluation, the QAOA and annealing studies, the number and
table generator, the figures and the manuscript. Real-device runs need an IBM
Quantum account configured by the user and are skipped unless `RUN_HARDWARE=1`;
the device-calibrated simulation (`python3 src/hardware_ibm.py --fake`) needs no
account.

## Layout

| Path | Content |
|---|---|
| `src/config.py` | grids, families, seeds, train/test split, calibration loader |
| `src/problems.py`, `src/qubo.py` | generators, exact solver, slack and unbalanced builders (row-normalized) |
| `src/sweep.py` | main `(mu, kappa)` sweep and multi-solver sweep |
| `src/calibrate.py` | fits and freezes `(mu_hat, kappa_hat)` on training instances |
| `src/rule.py`, `src/stats.py` | held-out, LOFO, global and cross-solver evaluation; encoding comparison |
| `src/multiseed_analysis.py` | seed vs instance variance, bands, local grid refinement |
| `src/invariance.py` | refits under row rescaling `t in {1,2,5,10}` |
| `src/ground_state.py` | exact ground-state check by enumeration |
| `src/rule_ml.py`, `src/baseline_experiment.py`, `src/large_n.py` | learned predictor, Ocean encoder, n = 40, 50 |
| `src/qaoa.py`, `src/qaoa_experiment.py` | statevector QAOA, plateau, logical resources, depth, noise budget |
| `src/spectral_gap.py` | fixed-budget annealing gap with grid convergence |
| `src/hardware_ibm.py` | device sweep (`--fake`, `--dry-run`, real device) and physical counts |
| `src/make_numbers.py`, `src/plots*.py` | macros, tables, figures |
| `manuscript/` | LaTeX source (`build.sh` makes clean and highlighted PDFs) |
| `results/raw/` | every raw and summary CSV; `results/figures/` all figures |
| `tests/test_pipeline.py` | correctness tests (encodings, invariance, Ocean equivalence, gap) |

`results/raw/hardware_ibm_v1_objective_only.csv` is the earlier real-device run
with the objective-only Hamiltonian; the manuscript explains how it maps to the
normalized parameters.
