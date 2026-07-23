"""Penalty-weight sweep across problems, sizes, formulations, and solvers.

Writes two CSVs:
  results/raw/main.csv   -- SA, full grid (5 sizes x 20 instances); used for
                            the penalty rule and the headline figures.
  results/raw/robust.csv -- {SA, Tabu, SD} on a reduced grid; used for the
                            solver-robustness claim.
"""
from __future__ import annotations

import argparse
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

RHOS = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]
SIZES = [10, 15, 20, 25, 30]
PROBLEMS = ["KP", "MKP", "SC"]
FORMS = ["slack", "unbalanced"]
BASE_SEED = 7_000_000
NUM_READS = 100


def make_instance(problem: str, n: int, k: int):
    seed = BASE_SEED + 1009 * hash_str(problem) + 1000 * n + k
    return P.GENERATORS[problem](n, seed % (2**31)), seed % (2**31)


def hash_str(s: str) -> int:
    return sum((i + 1) * ord(ch) for i, ch in enumerate(s))


def run_grid(problems, sizes, n_instances, rhos, forms, solver_list,
             num_reads, tag: str) -> Path:
    rows = []
    t0 = time.time()
    total = (len(problems) * len(sizes) * n_instances * len(rhos)
             * len(forms) * len(solver_list))
    done = 0
    for problem in problems:
        for n in sizes:
            for k in range(n_instances):
                prob, seed = make_instance(problem, n, k)
                opt, _ = P.exact_solve(prob)
                if opt == 0:           # degenerate (e.g. empty cover) -> skip
                    continue
                feat = prob.features()
                nv = Q.num_variables(prob)
                for form in forms:
                    for rho in rhos:
                        bqm, labels, nvars = Q.BUILDERS[form](prob, rho)
                        for solver in solver_list:
                            ss = S.sample(bqm, solver, num_reads=num_reads,
                                          seed=1234 + k)
                            m = evaluate(prob, ss, labels, opt)
                            rows.append({
                                "problem": problem, "n": n, "instance": k,
                                "seed": seed, "formulation": form,
                                "solver": solver, "rho": rho,
                                "opt": opt, "c_max": prob.c_max,
                                "num_vars": nvars,
                                "feasibility_rate": m["feasibility_rate"],
                                "expected_ratio": m["expected_ratio"],
                                "best_ratio": m["best_ratio"],
                                "found_feasible": m["found_feasible"],
                                **{f"feat_{kk}": vv for kk, vv in feat.items()},
                            })
                            done += 1
                if done and (done % 500 < len(forms) * len(rhos)):
                    el = time.time() - t0
                    eta = (total - done) / max(done / max(el, 1e-9), 1e-9)
                    print(f"[{tag}] {done}/{total} {problem} n={n} "
                          f"el={el:.0f}s eta={eta:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    RAW.mkdir(parents=True, exist_ok=True)
    out = RAW / f"{tag}.csv"
    df.to_csv(out, index=False)
    print(f"[{tag}] wrote {len(df)} rows -> {out} in {time.time()-t0:.0f}s")
    return out


def run_main(quick=False):
    if quick:
        return run_grid(["KP", "SC"], [10, 15], 3, [0.05, 0.2, 1.0],
                        FORMS, ["SA"], 30, "main")
    return run_grid(PROBLEMS, SIZES, 20, RHOS, FORMS, ["SA"], NUM_READS, "main")


# Focused penalty grid (the relevant range) and lighter budget keep the
# multi-solver robustness sweep fast; it only needs enough instances to
# estimate cross-solver oracle retention, not the full headline grid.
RHOS_ROBUST = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]


def run_robust(quick=False):
    if quick:
        return run_grid(["KP"], [10], 2, [0.05, 0.2], FORMS,
                        ["SA", "Tabu", "SD"], 30, "robust")
    return run_grid(PROBLEMS, [10, 20], 8, RHOS_ROBUST, FORMS,
                    ["SA", "Tabu", "SD"], 50, "robust")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--which", choices=["main", "robust", "both"],
                    default="both")
    args = ap.parse_args()
    if args.which in ("main", "both"):
        run_main(args.quick)
    if args.which in ("robust", "both"):
        run_robust(args.quick)
