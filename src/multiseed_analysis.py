"""Solver-seed vs instance uncertainty of the oracle multiplier, and local
refinement of the penalty grid around the fitted value.

1. Multi-seed sweep: every (family, size, instance) is solved with N_SEEDS
   independent SA seeds over the full mu grid (frozen kappa for unbalanced).
2. Variance decomposition of log10 mu*(instance, seed) by the law of total
   variance (population moments, so the two shares sum to 100%):
       Var = E_I[Var_seed(log mu* | I)] + Var_I(E_seed[log mu* | I]).
   Also reported: the share of instances whose argmax is identical for every
   seed, and the median per-instance spread across seeds in grid steps.
3. Near-optimal bands B95/B99 of the seed-averaged curve, and the stability
   of the fitted mu_hat under bootstrap resampling of seeds.
4. Local refinement: mu_hat * 2^{-1..1} in quarter-octave steps on held-out
   instances, to test whether the preferred value is a grid artifact.

Outputs: multiseed.csv, multiseed_variance.csv, multiseed_bands.csv,
         refine.csv (results/raw/)
"""
from __future__ import annotations

import argparse
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import analysis as A
import config as C
import problems as P
import qubo as Q
import solvers as S
from metrics import evaluate

SIZES = [10, 20]
INSTANCES = range(C.N_TRAIN, C.N_TRAIN + 8)
N_SEEDS = 8
NUM_READS = 100


def _seed_rows(args):
    problem, n, k, kappa = args
    prob, _ = C.make_instance(problem, n, k)
    opt, _ = P.exact_solve(prob)
    if opt == 0:
        return []
    rows = []
    for form in C.FORMS:
        for mu in C.MUS:
            bqm, labels, _ = Q.BUILDERS[form](prob, mu, kappa=kappa)
            for s in range(N_SEEDS):
                ss = S.sample(bqm, "SA", num_reads=NUM_READS,
                              seed=50_000 + 101 * k + s)
                m = evaluate(prob, ss, labels, opt)
                rows.append({"problem": problem, "ctype": C.CTYPE[problem],
                             "n": n, "instance": k, "formulation": form,
                             "mu": mu, "solver_seed": s,
                             "expected_ratio": m["expected_ratio"],
                             "feasibility_rate": m["feasibility_rate"]})
    return rows


def run_multiseed():
    kappa = C.load_calibration()["kappa"]
    jobs = [(p, n, k, kappa) for p in C.FAMILIES for n in SIZES
            for k in INSTANCES]
    t0, rows = time.time(), []
    with Pool() as pool:
        for i, r in enumerate(pool.imap_unordered(_seed_rows, jobs), 1):
            rows.extend(r)
            if i % 20 == 0:
                print(f"[multiseed] {i}/{len(jobs)} ({time.time()-t0:.0f}s)",
                      flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(C.RAW / "multiseed.csv", index=False)
    return df


def analyze(df):
    grid = np.array(C.MUS)
    step = np.log10(grid[1:] / grid[:-1]).mean()
    keys = ["problem", "n", "instance", "formulation", "solver_seed"]
    idx = df.groupby(keys)["expected_ratio"].idxmax()
    ops = df.loc[idx, keys + ["mu"]].copy()
    ops["log_mu"] = np.log10(ops["mu"])

    var_rows = []
    for (prob, form), g in ops.groupby(["problem", "formulation"]):
        x = g["log_mu"].to_numpy()
        total = float(np.var(x))
        per = g.groupby(["n", "instance"])["log_mu"]
        within = float(per.var(ddof=0).mean())
        between = float(per.mean().pipe(np.var))
        stable = float((per.nunique() == 1).mean())
        spread = float(per.apply(lambda v: (v.max() - v.min()) / step).median())
        var_rows.append({
            "problem": prob, "formulation": form, "total_var_log_mu": total,
            "seed_variance": within, "instance_variance": between,
            "seed_share_pct": 100 * within / total if total > 0 else 0.0,
            "instance_share_pct": 100 * between / total if total > 0 else 0.0,
            "frac_instances_seed_stable": stable,
            "median_seed_spread_steps": spread})
    var_df = pd.DataFrame(var_rows)
    var_df.to_csv(C.RAW / "multiseed_variance.csv", index=False)

    rng = np.random.default_rng(0)
    band_rows = []
    for (prob, form), g in df.groupby(["problem", "formulation"]):
        cv = g.groupby("mu")["expected_ratio"].mean()
        lo95, hi95, k95 = A.band(cv, 0.95)
        lo99, hi99, k99 = A.band(cv, 0.99)
        # bootstrap over seeds: how often does the argmax move?
        piv = g.pivot_table(index="solver_seed", columns="mu",
                            values="expected_ratio", aggfunc="mean")
        picks = [piv.iloc[rng.integers(0, len(piv), len(piv))].mean().idxmax()
                 for _ in range(1000)]
        modal = pd.Series(picks).mode().iloc[0]
        band_rows.append({
            "problem": prob, "formulation": form, "best_mu": float(cv.idxmax()),
            "peak": float(cv.max()), "b95_lo": lo95, "b95_hi": hi95,
            "b95_n": k95, "b99_lo": lo99, "b99_hi": hi99, "b99_n": k99,
            "boot_modal_mu": float(modal),
            "boot_modal_freq": float(np.mean(np.isclose(picks, modal)))})
    bands = pd.DataFrame(band_rows)
    bands.to_csv(C.RAW / "multiseed_bands.csv", index=False)
    pd.set_option("display.width", 220)
    print(var_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(bands.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    return var_df, bands


def _refine_rows(args):
    problem, n, k, mus, kappa = args
    prob, _ = C.make_instance(problem, n, k)
    opt, _ = P.exact_solve(prob)
    if opt == 0:
        return []
    rows = []
    for form, mu_list in mus.items():
        for mu, fac in mu_list:
            bqm, labels, _ = Q.BUILDERS[form](prob, mu, kappa=kappa)
            m = evaluate(prob, S.sample(bqm, "SA", num_reads=C.NUM_READS,
                                        seed=1234 + k), labels, opt)
            rows.append({"problem": problem, "ctype": C.CTYPE[problem], "n": n,
                         "instance": k, "formulation": form, "mu": mu,
                         "rel": fac,
                         "expected_ratio": m["expected_ratio"]})
    return rows


def run_refine():
    CAL = C.load_calibration()
    factors = 2.0 ** np.arange(-1, 1.01, 0.25)
    jobs = []
    for p in C.FAMILIES:
        mus = {f: [(C.mu_hat(CAL, f, p) * x, x) for x in factors]
               for f in C.FORMS}
        jobs += [(p, n, k, mus, CAL["kappa"]) for n in C.SIZES
                 for k in range(C.N_TRAIN, C.N_INSTANCES)]
    rows = []
    with Pool() as pool:
        for r in pool.imap_unordered(_refine_rows, jobs):
            rows.extend(r)
    df = pd.DataFrame(rows)
    df.to_csv(C.RAW / "refine.csv", index=False)
    summ = (df.assign(rel=np.round(np.log2(df.rel), 2))
              .groupby(["formulation", "ctype", "rel"])["expected_ratio"]
              .mean().unstack("rel"))
    print(summ.round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--which", choices=["seeds", "refine", "both"],
                    default="both")
    a = ap.parse_args()
    if a.which in ("seeds", "both"):
        analyze(A.load("multiseed") if a.analyze_only else run_multiseed())
    if a.which in ("refine", "both"):
        run_refine()
