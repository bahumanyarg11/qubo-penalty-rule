"""Size-invariance check beyond the main grid: n = 40 and 50.

The main sweep runs n<=30 (kept there so the slack encoding stays QAOA-simulable
and the exact optima are cheap). To answer the natural "does the constant survive
at larger sizes?" question, this script re-confirms, on fresh larger instances,
that the recommended per-type rho_hat still retains almost all of the per-instance
oracle expected ratio -- with exact optima (CBC solves these in <0.1 s) as ground
truth. Writes results/raw/large_n.csv and a one-line retention summary/macro.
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

SIZES = [40, 50]
RHOS = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]
N_INST = 8
NUM_READS = 100
BASE = 9_200_000
# recommended encoding + normalized multiplier per problem (from the paper's rule)
RECO = {"KP": ("unbalanced", 0.1), "MKP": ("unbalanced", 0.1),
        "SC": ("slack", 1.0)}


def run():
    rows = []
    t0 = time.time()
    for prob_name, (form, rho_hat) in RECO.items():
        for n in SIZES:
            for k in range(N_INST):
                inst = P.GENERATORS[prob_name](n, BASE + 1000 * n + k)
                opt, _ = P.exact_solve(inst)
                if opt == 0:
                    continue
                for rho in RHOS:
                    bqm, labels, _ = Q.BUILDERS[form](inst, rho)
                    ss = S.sample(bqm, "SA", num_reads=NUM_READS, seed=1 + k)
                    m = evaluate(inst, ss, labels, opt)
                    rows.append({"problem": prob_name, "formulation": form,
                                 "n": n, "instance": k, "rho": rho,
                                 "is_rho_hat": abs(rho - rho_hat) < 1e-9,
                                 "expected_ratio": m["expected_ratio"]})
            print(f"[large_n] {prob_name} n={n} ({time.time()-t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RAW / "large_n.csv", index=False)
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["problem", "n", "instance"]
    out = []
    for (prob, n), g in df.groupby(["problem", "n"]):
        oracle = g.loc[g.groupby(keys)["expected_ratio"].idxmax()]["expected_ratio"].mean()
        rule = g[g.is_rho_hat]["expected_ratio"].mean()
        out.append({"problem": prob, "n": n, "rule_ratio": rule,
                    "oracle_ratio": oracle,
                    "retention": rule / oracle if oracle > 0 else np.nan})
    return pd.DataFrame(out)


if __name__ == "__main__":
    df = run()
    res = summarize(df)
    pd.set_option("display.width", 160)
    print("\n=== Size-invariance at n=40,50 (recommended encoding at rho_hat) ===")
    print(res.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nMin retention across problems/sizes: {100*res['retention'].min():.0f}%")
