"""Representation-invariance test: rescale every constraint row and refit.

The rows (a_k, b_k) -> (t a_k, t b_k), t in {1, 2, 5, 10}, define exactly the
same feasible set. For each t we refit mu_hat (training instances) under
  * objective-only normalization (raw residual, kappa = 0.03 as in the earlier
    formulation), and
  * row normalization (residual / ||a_k||_inf, frozen kappa_hat),
for both encodings. With row normalization the unbalanced QUBO is identical
for every t, so its mu_hat must not move; slack keeps a t-dependent slack
discretization and is only approximately invariant.

Output: results/raw/invariance.csv (per-instance rows) and
        results/raw/invariance_summary.csv (fitted mu_hat per t).
"""
from __future__ import annotations

import time
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import pandas as pd

import config as C
import problems as P
import qubo as Q
import solvers as S
from metrics import evaluate

TS = [1, 2, 5, 10]
SIZES = [10, 20]
INSTANCES = range(8)
KAPPA_RAW = 0.03


def rescale(prob: P.Problem, t: float) -> P.Problem:
    cons = [P.Constraint(t * c.a, t * c.b, c.sense) for c in prob.constraints]
    return replace(prob, constraints=cons)


def _rows(args):
    problem, n, k, kappa_hat = args
    base, _ = C.make_instance(problem, n, k)
    opt, _ = P.exact_solve(base)
    if opt == 0:
        return []
    rows = []
    for t in TS:
        prob = rescale(base, t)
        for norm in (False, True):
            kap = kappa_hat if norm else KAPPA_RAW
            for form in C.FORMS:
                for mu in C.MUS:
                    bqm, labels, nv = Q.BUILDERS[form](
                        prob, mu, kappa=kap, normalize_residual=norm)
                    ss = S.sample(bqm, "SA", num_reads=C.NUM_READS,
                                  seed=1234 + k)
                    m = evaluate(prob, ss, labels, opt)
                    rows.append({"problem": problem, "ctype": C.CTYPE[problem],
                                 "n": n, "instance": k, "t": t,
                                 "normalization": "row" if norm else "objective",
                                 "formulation": form, "mu": mu, "kappa": kap,
                                 "num_vars": nv,
                                 "expected_ratio": m["expected_ratio"]})
    return rows


def main():
    kappa_hat = C.load_calibration()["kappa"]
    jobs = [(p, n, k, kappa_hat) for p in C.FAMILIES for n in SIZES
            for k in INSTANCES]
    t0, rows = time.time(), []
    with Pool() as pool:
        for i, r in enumerate(pool.imap_unordered(_rows, jobs), 1):
            rows.extend(r)
            if i % 20 == 0:
                print(f"[invariance] {i}/{len(jobs)} ({time.time()-t0:.0f}s)",
                      flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(C.RAW / "invariance.csv", index=False)

    out = []
    for (ctype, norm, form, t), g in df.groupby(
            ["ctype", "normalization", "formulation", "t"]):
        cv = g.groupby("mu")["expected_ratio"].mean()
        out.append({"ctype": ctype, "normalization": norm, "formulation": form,
                    "t": t, "mu_hat": float(cv.idxmax()), "peak": float(cv.max())})
    for (prob, norm, form, t), g in df.groupby(
            ["problem", "normalization", "formulation", "t"]):
        cv = g.groupby("mu")["expected_ratio"].mean()
        out.append({"ctype": prob, "normalization": norm, "formulation": form,
                    "t": t, "mu_hat": float(cv.idxmax()), "peak": float(cv.max())})
    summ = pd.DataFrame(out)
    summ.to_csv(C.RAW / "invariance_summary.csv", index=False)
    piv = summ.pivot_table(index=["formulation", "normalization", "ctype"],
                           columns="t", values="mu_hat")
    print(piv.to_string())


if __name__ == "__main__":
    main()
