"""Library-encoder check: the calibration inside D-Wave Ocean's own builder.

Using Ocean's ``BinaryQuadraticModel.add_linear_inequality_constraint``
(``baseline_ocean.py``) instead of our builders, on held-out instances of all
five families, we compare:
  * calibrated    -- frozen (mu_hat, kappa_hat), row-normalized multipliers;
  * oracle        -- per-instance best mu on the grid (same normalization);
  * raw lambda=c_max and raw lambda=10 c_max -- the rules of thumb a
    practitioner applies to the library's raw residual (unbalanced uses the
    earlier formulation's ratio lambda2/lambda1 = 0.03).

Outputs: results/raw/baseline_ocean.csv, results/raw/baseline_summary.csv
"""
from __future__ import annotations

import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import config as C
import problems as P
import solvers as S
from baseline_ocean import build_ocean
from metrics import evaluate

SIZES = [10, 15, 20]
INSTANCES = range(C.N_TRAIN, C.N_TRAIN + 8)
NUM_READS = 100


def _rows(args):
    problem, n, k, cal = args
    inst, _ = C.make_instance(problem, n, k)
    opt, _ = P.exact_solve(inst)
    if opt == 0:
        return []
    kap = cal["kappa"]
    rows = []
    for method in C.FORMS:
        settings = [("grid", mu, False) for mu in C.MUS]
        settings += [("raw1", 1.0, True), ("raw10", 10.0, True)]
        for tag, mu, raw in settings:
            bqm, labels, nv = build_ocean(inst, mu, method, kappa=kap, raw=raw)
            ss = S.sample(bqm, "SA", num_reads=NUM_READS, seed=1 + k)
            m = evaluate(inst, ss, labels, opt)
            rows.append({"problem": problem, "ctype": C.CTYPE[problem], "n": n,
                         "instance": k, "method": method, "setting": tag,
                         "mu": mu, "nvars": nv,
                         "feasibility_rate": m["feasibility_rate"],
                         "expected_ratio": m["expected_ratio"]})
    return rows


def run():
    cal = C.load_calibration()
    jobs = [(p, n, k, cal) for p in C.FAMILIES for n in SIZES for k in INSTANCES]
    t0, rows = time.time(), []
    with Pool() as pool:
        for i, r in enumerate(pool.imap_unordered(_rows, jobs), 1):
            rows.extend(r)
            if i % 20 == 0:
                print(f"[ocean] {i}/{len(jobs)} ({time.time()-t0:.0f}s)",
                      flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(C.RAW / "baseline_ocean.csv", index=False)
    return df


def summarize(df):
    cal = C.load_calibration()
    keys = ["problem", "n", "instance"]
    out = []
    for method in C.FORMS:
        for ct in ["packing", "covering"]:
            sub = df[(df.method == method) & (df.ctype == ct)]
            grid = sub[sub.setting == "grid"]
            orc = grid.groupby(keys)["expected_ratio"].max().mean()
            mu = cal["mu"][f"{method}|{ct}"]
            rule = grid[np.isclose(grid.mu, mu)]
            r1 = sub[sub.setting == "raw1"]
            r10 = sub[sub.setting == "raw10"]
            out.append({"method": method, "ctype": ct, "mu_hat": mu,
                        "rule_ratio": rule.expected_ratio.mean(),
                        "rule_feas": rule.feasibility_rate.mean(),
                        "raw1_ratio": r1.expected_ratio.mean(),
                        "raw1_feas": r1.feasibility_rate.mean(),
                        "raw10_ratio": r10.expected_ratio.mean(),
                        "raw10_feas": r10.feasibility_rate.mean(),
                        "oracle_ratio": orc,
                        "rule_retention": rule.expected_ratio.mean() / orc})
    res = pd.DataFrame(out)
    res.to_csv(C.RAW / "baseline_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(res.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return res


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    summarize(pd.read_csv(C.RAW / "baseline_ocean.csv") if a.summary_only
              else run())
