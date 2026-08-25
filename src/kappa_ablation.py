"""Sensitivity and ablation of the quadratic stabilizer kappa in unbalanced penalization.

Addresses Reviewer 1 Major Concern 3:
1. Evaluates unbalanced penalization across a 2D grid of (rho, kappa):
   kappa in {0.005, 0.01, 0.03, 0.1, 0.3}
   rho in {0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0}
2. Measures:
   - optimal fitted rho_hat(kappa) as a function of kappa
   - feasibility rate and expected approximation ratio
   - retention of the per-instance oracle
3. Outputs results/raw/kappa_ablation.csv and summary statistics.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

import problems as P
import qubo as Q
import solvers as S
from metrics import evaluate

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw"

KAPPAS = [0.005, 0.01, 0.03, 0.1, 0.3]
RHOS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
PROBLEMS = ["KP", "MKP", "SC"]
SIZES = [10, 20]
N_INSTANCES = 10
NUM_READS = 50
BASE_SEED = 8_200_000


def hash_str(s: str) -> int:
    return sum((i + 1) * ord(ch) for i, ch in enumerate(s))


def run():
    rows = []
    t0 = time.time()
    total = len(PROBLEMS) * len(SIZES) * N_INSTANCES * len(KAPPAS) * len(RHOS)
    done = 0

    print(f"[kappa_ablation] Starting 2D (rho, kappa) ablation: {total} total runs ...")
    for problem in PROBLEMS:
        for n in SIZES:
            for k in range(N_INSTANCES):
                inst_seed = (BASE_SEED + 1009 * hash_str(problem) + 1000 * n + k) % (2**31)
                prob = P.GENERATORS[problem](n, inst_seed)
                opt, _ = P.exact_solve(prob)
                if opt == 0:
                    continue

                for kappa in KAPPAS:
                    for rho in RHOS:
                        bqm, labels, _ = Q.build_unbalanced(prob, rho, kappa=kappa)
                        ss = S.sample(bqm, "SA", num_reads=NUM_READS, seed=42 + k)
                        m = evaluate(prob, ss, labels, opt)
                        rows.append({
                            "problem": problem, "n": n, "instance": k,
                            "kappa": kappa, "rho": rho,
                            "expected_ratio": m["expected_ratio"],
                            "feasibility_rate": m["feasibility_rate"],
                            "found_feasible": m["found_feasible"],
                        })
                        done += 1

            print(f"[kappa_ablation] Completed {problem} n={n} ({done}/{total}) in {time.time()-t0:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    RAW.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW / "kappa_ablation.csv", index=False)
    print(f"[kappa_ablation] Wrote results/raw/kappa_ablation.csv in {time.time()-t0:.0f}s")

    # Summary table
    summary_rows = []
    for kappa in KAPPAS:
        k_df = df[df.kappa == kappa]
        # For packing (KP + MKP)
        pack_df = k_df[k_df.problem.isin(["KP", "MKP"])]
        # Fit rho_hat for this kappa
        rho_perf = pack_df.groupby("rho")["expected_ratio"].mean()
        rho_hat = float(rho_perf.idxmax())
        rule_er = float(rho_perf.max())
        feas = float(pack_df[pack_df.rho == rho_hat]["feasibility_rate"].mean())

        # Oracle ratio per instance for this kappa
        orc = pack_df.groupby(["problem", "n", "instance"])["expected_ratio"].max().mean()
        ret = rule_er / orc if orc > 0 else 0.0

        summary_rows.append({
            "kappa": kappa, "rho_hat": rho_hat,
            "rule_ratio": rule_er, "oracle_ratio": orc,
            "retention": ret, "feasibility": feas,
        })
    s_df = pd.DataFrame(summary_rows)
    s_df.to_csv(RAW / "kappa_summary.csv", index=False)
    print("\n=== Sensitivity of Unbalanced Rule to Stabilizer kappa (Packing) ===")
    print(s_df.to_string(index=False))


if __name__ == "__main__":
    run()
