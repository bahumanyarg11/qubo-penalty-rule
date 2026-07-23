"""Baseline comparison: does the normalized rule improve the *library* encoder?

Answers the predictable reviewer question -- "why not just use the D-Wave
toolkit default?" -- head on. Using Ocean's sanctioned inequality builder
(``baseline_ocean.py``) rather than our own, we sweep the Lagrange multiplier as
``lambda = rho * c_max`` and compare three settings a practitioner might pick:

  * our normalized rule    rho = rho_hat   (per constraint type / method)
  * the textbook default   rho = 1         (lambda = c_max)
  * the "make it large"    rho = 10        folk rule

on the same seeded instances as the rest of the study. The headline is that the
normalized multiplier improves even the library's own encoder, and beats both
naive Lagrange heuristics -- so the contribution is about the *multiplier
choice* and is encoder-agnostic.

Writes results/raw/baseline_ocean.csv and prints results/raw/baseline_summary.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

import problems as P
import solvers as S
from baseline_ocean import build_ocean
from metrics import evaluate

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw"

SIZES = {"KP": [10, 15, 20], "MKP": [10, 15], "SC": [10, 15, 20]}
RHOS = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]
METHODS = ["slack", "unbalanced"]
N_INST = 8
NUM_READS = 200
BASE = 9_100_000                      # same instances as the QAOA/annealing study
PACKING = {"KP", "MKP"}

# per-(constraint-type, method) normalized multiplier from the paper's rule
RHO_HAT = {("packing", "slack"): 0.05, ("packing", "unbalanced"): 0.1,
           ("covering", "slack"): 1.0, ("covering", "unbalanced"): 0.2}


def ctype(problem: str) -> str:
    return "packing" if problem in PACKING else "covering"


def run():
    rows = []
    t0 = time.time()
    for problem, ns in SIZES.items():
        for n in ns:
            for k in range(N_INST):
                inst = P.GENERATORS[problem](n, BASE + 1000 * n + k)
                opt, _ = P.exact_solve(inst)
                if opt == 0:
                    continue
                for method in METHODS:
                    for rho in RHOS:
                        bqm, labels, nv = build_ocean(inst, rho, method)
                        ss = S.sample(bqm, "SA", num_reads=NUM_READS, seed=1 + k)
                        m = evaluate(inst, ss, labels, opt)
                        rows.append({
                            "problem": problem, "ctype": ctype(problem),
                            "n": n, "instance": k, "method": method, "rho": rho,
                            "nvars": nv,
                            "feasibility_rate": m["feasibility_rate"],
                            "expected_ratio": m["expected_ratio"]})
            print(f"[baseline] {problem} n={n} ({time.time()-t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    RAW.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW / "baseline_ocean.csv", index=False)
    print(f"[baseline] wrote {len(df)} rows in {time.time()-t0:.0f}s")
    return df


def closest(grid, target):
    grid = np.sort(np.asarray(grid))
    return float(grid[np.argmin(np.abs(grid - target))])


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Per (method, constraint type): mean expected ratio at rho_hat vs the
    textbook (rho=1) and large (rho=10) heuristics, plus the per-instance
    oracle (best grid rho per instance) as the achievable ceiling."""
    out = []
    for method in METHODS:
        for ct in ["packing", "covering"]:
            sub = df[(df.method == method) & (df.ctype == ct)]
            if sub.empty:
                continue
            keys = ["problem", "n", "instance"]
            # per-instance oracle over the grid
            oracle = sub.loc[sub.groupby(keys)["expected_ratio"].idxmax()]
            orc_mean = oracle["expected_ratio"].mean()

            def mean_at(target):
                r = closest(sub.rho.unique(), target)
                s = sub[sub.rho == r]
                return (s["expected_ratio"].mean(), s["feasibility_rate"].mean(), r)

            rh = RHO_HAT[(ct, method)]
            e_rule, f_rule, _ = mean_at(rh)
            e_1, f_1, _ = mean_at(1.0)
            e_10, f_10, _ = mean_at(10.0)
            out.append({
                "method": method, "ctype": ct, "rho_hat": rh,
                "rule_ratio": e_rule, "rule_feas": f_rule,
                "textbook1_ratio": e_1, "textbook1_feas": f_1,
                "large10_ratio": e_10, "large10_feas": f_10,
                "oracle_ratio": orc_mean,
                "rule_retention": e_rule / orc_mean if orc_mean > 0 else np.nan})
    res = pd.DataFrame(out)
    res.to_csv(RAW / "baseline_summary.csv", index=False)
    return res


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    df = pd.read_csv(RAW / "baseline_ocean.csv") if args.summary_only else run()
    res = summarize(df)
    pd.set_option("display.width", 200)
    print("\n=== Library-encoder baseline (Ocean add_linear_inequality_constraint) ===")
    print(res.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
