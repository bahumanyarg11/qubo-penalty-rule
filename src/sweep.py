"""Penalty sweeps across families, sizes, encodings, (mu, kappa) and solvers.

  results/raw/main.csv   -- SA, full grid: 5 families x 5 sizes x 20 instances,
                            slack over mu, unbalanced over (mu, kappa).
  results/raw/robust.csv -- {SA, Tabu, SD} on a reduced grid at the frozen
                            calibrated kappa (needs calibration.json).

Instances 0..9 of every (family, size) are the training split and 10..19 are
held out; nothing downstream fits on held-out instances.
"""
from __future__ import annotations

import argparse
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import config as C
import problems as P
import qubo as Q
import solvers as S
from metrics import evaluate


def _instance_rows(args):
    problem, n, k, mus, kappas, solver_list, num_reads, base = args
    prob, seed = C.make_instance(problem, n, k, base)
    opt, _ = P.exact_solve(prob)
    if opt == 0:
        return []
    feat = prob.features()
    rows = []
    jobs = [("slack", mu, np.nan) for mu in mus]
    jobs += [("unbalanced", mu, kap) for kap in kappas for mu in mus]
    for form, mu, kap in jobs:
        bqm, labels, nvars = Q.BUILDERS[form](
            prob, mu, kappa=None if np.isnan(kap) else kap)
        for solver in solver_list:
            ss = S.sample(bqm, solver, num_reads=num_reads, seed=1234 + k)
            m = evaluate(prob, ss, labels, opt)
            rows.append({
                "problem": problem, "ctype": C.CTYPE[problem], "n": n,
                "instance": k, "seed": seed, "formulation": form,
                "solver": solver, "mu": mu, "kappa": kap, "opt": opt,
                "c_max": prob.c_max, "num_vars": nvars,
                "feasibility_rate": m["feasibility_rate"],
                "expected_ratio": m["expected_ratio"],
                "best_ratio": m["best_ratio"],
                "found_feasible": m["found_feasible"],
                **{f"feat_{kk}": vv for kk, vv in feat.items()},
            })
    return rows


def run_grid(problems, sizes, instances, mus, kappas, solver_list,
             num_reads, tag, base=C.BASE_SEED, procs=None):
    t0 = time.time()
    jobs = [(p, n, k, mus, kappas, solver_list, num_reads, base)
            for p in problems for n in sizes for k in instances]
    rows = []
    with Pool(procs) as pool:
        for i, r in enumerate(pool.imap_unordered(_instance_rows, jobs), 1):
            rows.extend(r)
            if i % 25 == 0 or i == len(jobs):
                print(f"[{tag}] {i}/{len(jobs)} instances "
                      f"({time.time()-t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows).sort_values(
        ["problem", "n", "instance", "formulation", "kappa", "mu", "solver"])
    C.RAW.mkdir(parents=True, exist_ok=True)
    out = C.RAW / f"{tag}.csv"
    df.to_csv(out, index=False)
    print(f"[{tag}] wrote {len(df)} rows -> {out} in {time.time()-t0:.0f}s")
    return out


def run_main(quick=False):
    if quick:
        return run_grid(["KP", "SC"], [10], range(3), [0.5, 2.0], [0.5], ["SA"], 30,
                        "main_quick")
    return run_grid(C.FAMILIES, C.SIZES, range(C.N_INSTANCES), C.MUS, C.KAPPAS,
                    ["SA"], C.NUM_READS, "main")


# reduced grid for the multi-solver robustness sweep (frozen kappa), on
# held-out instances only
ROBUST_SIZES = [10, 20]
ROBUST_INSTANCES = 8
ROBUST_READS = 50


def run_robust(quick=False):
    kappa = C.load_calibration()["kappa"]
    if quick:
        return run_grid(["KP"], [10], range(2), [0.5, 2.0], [kappa],
                        ["SA", "Tabu", "SD"], 30, "robust_quick")
    return run_grid(C.FAMILIES, ROBUST_SIZES,
                    range(C.N_TRAIN, C.N_TRAIN + ROBUST_INSTANCES), C.MUS, [kappa],
                    ["SA", "Tabu", "SD"], ROBUST_READS, "robust")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--which", choices=["main", "robust"], default="main")
    args = ap.parse_args()
    if args.which == "main":
        run_main(args.quick)
    else:
        run_robust(args.quick)
