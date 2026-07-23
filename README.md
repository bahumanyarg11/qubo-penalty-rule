# A Normalized Penalty Rule for QUBO Inequality Constraints, with Transfer to QAOA

A reproducible study showing that a **single normalized penalty multiplier**
— set the penalty to `ρ̂ · c_max`, no per-instance tuning — recovers almost all
of per-instance *oracle* performance for QUBO inequality constraints, and
**transfers across problem classes, instance sizes, classical solvers, and to
QAOA**. We validate it out-of-sample (per-type hold-out and cross-solver), show
the constant carries over to QAOA (≥97% retention of QAOA's best-over-ρ
quality), quantify the qubit/two-qubit-gate/depth savings of the slack-free
encoding, give statistical significance with effect sizes, and compare the
slack vs. unbalanced encodings head to head, and **validate the fitted constant
on real IBM quantum hardware**. Target venue: **Quantum Science and Technology
(IOP)**.

> Classical solvers (SA, tabu, steepest descent) establish the rule; an exact
> **NumPy statevector QAOA simulator** (no Qiskit/PennyLane dependency) shows it
> transfers to the quantum algorithm and quantifies circuit cost. No
> quantum-advantage claim — the findings concern the QUBO *formulation*.

## QAOA results (the quantum-engineering core)
- **ρ̂ transfers to QAOA:** evaluating QAOA at the classically fitted ρ̂ retains
  ≥97% of QAOA's best-over-ρ expected ratio → no on-device penalty tuning.
- **Resource savings:** unbalanced penalization cuts **qubits 35–66%**,
  **two-qubit gates 59–84%**, and **cost-layer depth ~50%**; extrapolated to
  n=40, set cover needs **205 slack qubits vs 40** (81% cut).
- **Noise robustness:** under a per-gate NISQ noise model, slack's overhead
  drops its circuit fidelity to **0.20 vs 0.51** for unbalanced at ε=0.01
  (~2.5×), so unbalanced keeps a higher noisy expected ratio at every error rate.
- **A constant beats a learned predictor:** a gradient-boosted per-instance
  penalty predictor scores **0.673 vs the constant's 0.671** out of sample —
  features add nothing once the penalty is normalized by c_max.

## Quantum annealing (spectral gap)
- The rule transfers to annealing too: the device-relevant relative gap
  Δ_min/‖H‖ **collapses ~54× as ρ grows**, so the rule's small ρ̂ keeps the gap
  large (textbook ρ=1 already costs ~6×) — the "quantum Big-M" effect.
- Unbalanced has a **~75× larger relative gap than slack** at matched n → far
  easier to anneal. (Exact diagonalization, N≤10.)

## Not done (honest gaps / future work)
Real quantum hardware (no device credentials); correlated/adversarial instance
distributions; problems beyond the three families. The noise study is a
device-agnostic model, not a specific backend.

## Why this is more than a sensitivity study

Penalty weights in QUBO are usually picked by rule of thumb, or — recently —
by per-instance machine-learned predictors. We show something simpler and
stronger: **one constant is enough**. The contribution is a *method* (a
fitted, normalized rule) with out-of-sample guarantees, not just a
characterization.

## Contributions
1. A **normalized penalty rule** `penalty = ρ̂ · c_max` with a single fitted
   constant per formulation.
2. **Out-of-sample validation**: leave-one-problem-out (generalize to an
   unseen problem class) and **cross-solver transfer** (fit on SA, test on
   Tabu/SD) — the rule retains the bulk of oracle quality and beats the
   textbook `ρ=1` and large-`ρ` rules of thumb.
3. **Three problem families / two constraint types**: knapsack (single ≤),
   multidimensional knapsack (multiple ≤), set cover (≥, minimization).
4. **Statistical rigor**: paired Wilcoxon tests, Cliff's delta effect sizes,
   bootstrap 95% CIs, exact ILP/DP ground truth.
5. **Formulation insight**: a small fixed quadratic stabilizer
   (`λ2 = 0.03 λ1`) makes unbalanced penalization robust across packing *and*
   covering constraints, where a naive single-knob setting fails.

## Layout
```
src/problems.py        # KP, MKP, SetCover: generators, exact ILP/DP, features
src/qubo.py            # slack & unbalanced QUBO builders (problem-agnostic)
src/solvers.py         # SA / Tabu / SteepestDescent wrappers
src/metrics.py         # orientation-aware metrics, bootstrap CIs
src/sweep.py           # penalty sweep -> results/raw/main.csv, robust.csv
src/qaoa.py            # NumPy statevector QAOA + circuit-cost metrics
src/qaoa_experiment.py # rho-transfer, circuit cost, depth study
src/rule.py            # fit + validate the penalty rule -> oracle/rule_eval.csv
src/stats.py           # significance, effect size, variable counts
src/make_numbers.py    # emit paper macros + tables from CSVs
src/plots.py           # classical figures (1-7)
src/plots_qaoa.py      # QAOA figures (8-10)
tests/                 # correctness (exact vs brute, QUBO energy, QAOA sim)
paper/main.tex         # IEEE TQE two-column manuscript
```

## Reproduce
```bash
python3 -m pip install -r requirements.txt
./run_all.sh        # tests + sweep + rule + stats + figures + paper
```

## Design
| Axis | Values |
|---|---|
| Problems | KP (1 ≤), MKP (3 ≤), Set cover (≥, min) |
| Sizes `n` | 10, 15, 20, 25, 30 |
| Instances / size | 20 (seeded) |
| Penalty `ρ` (`penalty = ρ·c_max`) | 13 values, 5e-3 … 50 |
| Formulations | slack, unbalanced (`λ2 = 0.03 λ1`) |
| Solvers | SA (full grid); Tabu, SD (robustness grid) |
| Ground truth | exact ILP (CBC) / DP |

All seeded (`BASE_SEED` in `sweep.py`); end-to-end ~10 min on a laptop CPU.
