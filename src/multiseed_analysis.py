"""Multi-seed hierarchical uncertainty and near-optimal penalty band analysis.

Addresses Reviewer 1 Major Concern 2 & Minor Concern 4:
1. Evaluates instances across multiple independent solver seeds to separate
   solver-sampling stochasticity from true instance-to-instance variation.
2. Characterizes the near-optimal operating bands:
   B_95 = {rho : mean_expected_ratio(rho) >= 0.95 * max_rho mean_expected_ratio(rho)}
   B_99 = {rho : mean_expected_ratio(rho) >= 0.99 * max_rho mean_expected_ratio(rho)}
3. Computes hierarchical variance decomposition:
   Var(rho*) = E_I[Var_seed(rho* | I)] + Var_I(E_seed[rho* | I])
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
PAPER = ROOT / "paper"

RHOS = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]
PROBLEMS = ["KP", "MKP", "SC"]
FORMS = ["slack", "unbalanced"]
SIZES = [10, 20]
N_INSTANCES = 8
N_SEEDS = 5
NUM_READS = 50
BASE_SEED = 7_000_000


def hash_str(s: str) -> int:
    return sum((i + 1) * ord(ch) for i, ch in enumerate(s))


def run_multiseed():
    rows = []
    t0 = time.time()
    total = len(PROBLEMS) * len(SIZES) * N_INSTANCES * len(FORMS) * len(RHOS) * N_SEEDS
    done = 0

    print(f"[multiseed] Starting multi-seed evaluation: {total} total runs ...")
    for problem in PROBLEMS:
        for n in SIZES:
            for k in range(N_INSTANCES):
                inst_seed = (BASE_SEED + 1009 * hash_str(problem) + 1000 * n + k) % (2**31)
                prob = P.GENERATORS[problem](n, inst_seed)
                opt, _ = P.exact_solve(prob)
                if opt == 0:
                    continue

                for form in FORMS:
                    for rho in RHOS:
                        bqm, labels, nvars = Q.BUILDERS[form](prob, rho)
                        for s_idx in range(N_SEEDS):
                            solver_seed = 10000 + k * 100 + s_idx
                            ss = S.sample(bqm, "SA", num_reads=NUM_READS, seed=solver_seed)
                            m = evaluate(prob, ss, labels, opt)
                            rows.append({
                                "problem": problem, "n": n, "instance": k,
                                "formulation": form, "rho": rho,
                                "solver_seed": s_idx, "opt": opt,
                                "expected_ratio": m["expected_ratio"],
                                "feasibility_rate": m["feasibility_rate"],
                            })
                            done += 1

            print(f"[multiseed] Completed {problem} n={n} ({done}/{total}) in {time.time()-t0:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    RAW.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW / "multiseed.csv", index=False)
    print(f"[multiseed] Wrote results/raw/multiseed.csv in {time.time()-t0:.0f}s")
    return df


def analyze(df: pd.DataFrame | None = None):
    if df is None:
        csv_path = RAW / "multiseed.csv"
        if not csv_path.exists():
            df = run_multiseed()
        else:
            df = pd.read_csv(csv_path)

    # 1. Near-optimal penalty band analysis (B_95 and B_99)
    band_rows = []
    for (prob, form), g in df.groupby(["problem", "formulation"]):
        rho_perf = g.groupby("rho")["expected_ratio"].mean()
        max_er = rho_perf.max()
        b95 = rho_perf[rho_perf >= 0.95 * max_er].index
        b99 = rho_perf[rho_perf >= 0.99 * max_er].index
        band_rows.append({
            "problem": prob, "formulation": form,
            "best_rho": float(rho_perf.idxmax()),
            "max_expected_ratio": float(max_er),
            "b95_min": float(b95.min()), "b95_max": float(b95.max()),
            "b99_min": float(b99.min()), "b99_max": float(b99.max()),
            "b95_width_log": float(np.log10(b95.max() / b95.min())) if b95.min() > 0 else 0.0,
        })
    bands_df = pd.DataFrame(band_rows)
    bands_df.to_csv(RAW / "multiseed_bands.csv", index=False)
    print("\n=== Near-Optimal Penalty Bands (>=95% and >=99% of peak mean ER) ===")
    print(bands_df.to_string(index=False))

    # 2. Hierarchical variance decomposition of per-seed argmax rho*
    oracle_per_seed = []
    for (prob, n, inst, form, s_idx), g in df.groupby(["problem", "n", "instance", "formulation", "solver_seed"]):
        best = g.loc[g["expected_ratio"].idxmax()]
        oracle_per_seed.append({
            "problem": prob, "n": n, "instance": inst,
            "formulation": form, "solver_seed": s_idx,
            "oracle_rho": best["rho"],
            "log_oracle_rho": np.log10(best["rho"]),
        })
    ops_df = pd.DataFrame(oracle_per_seed)

    var_decomp = []
    for (prob, form), g in ops_df.groupby(["problem", "formulation"]):
        total_var = float(g["log_oracle_rho"].var())
        # Seed variance within each instance: E_I[Var_seed(log rho* | I)]
        seed_vars = g.groupby(["n", "instance"])["log_oracle_rho"].var().fillna(0)
        mean_seed_var = float(seed_vars.mean())
        # Instance variance: Var_I(E_seed[log rho* | I])
        inst_means = g.groupby(["n", "instance"])["log_oracle_rho"].mean()
        inst_var = float(inst_means.var()) if len(inst_means) > 1 else 0.0

        seed_frac = mean_seed_var / total_var if total_var > 1e-12 else 0.0
        inst_frac = inst_var / total_var if total_var > 1e-12 else 0.0

        var_decomp.append({
            "problem": prob, "formulation": form,
            "total_var_log_rho": total_var,
            "solver_seed_variance": mean_seed_var,
            "instance_variance": inst_var,
            "seed_variance_share_pct": 100 * seed_frac,
            "instance_variance_share_pct": 100 * inst_frac,
        })
    var_df = pd.DataFrame(var_decomp)
    var_df.to_csv(RAW / "multiseed_variance.csv", index=False)
    print("\n=== Hierarchical Variance Decomposition of log10(rho*) ===")
    print(var_df.to_string(index=False))

    return bands_df, var_df


if __name__ == "__main__":
    df = run_multiseed()
    analyze(df)
