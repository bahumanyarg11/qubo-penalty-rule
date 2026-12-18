"""Does the unbalanced QUBO keep the constrained optimum as its ground state?

The over-satisfaction reward of the unbalanced penalty (negative for
0 < h~ < 1/kappa) can in principle reorder feasible solutions. For every
held-out instance with n in {10, 15} (exhaustive enumeration of 2^n states)
we find the exact QUBO ground state at the frozen (mu_hat, kappa_hat) and at
kappa = 0.03, and record whether it is feasible, whether it is a constrained
optimum, and its approximation ratio.

Output: results/raw/ground_state.csv
"""
from __future__ import annotations

from multiprocessing import Pool

import numpy as np
import pandas as pd

import config as C
import problems as P
import qubo as Q

SIZES = [10, 15]


def _rows(args):
    fam, n, k, cal = args
    inst, _ = C.make_instance(fam, n, k)
    opt, _ = P.exact_solve(inst)
    if opt == 0:
        return []
    X = ((np.arange(2 ** n)[:, None] >> np.arange(n)[None, :]) & 1).astype(float)
    feas = np.ones(len(X), bool)
    for con in inst.constraints:
        lhs = X @ con.a
        feas &= (lhs <= con.b + 1e-9) if con.sense == "<=" else (lhs >= con.b - 1e-9)
    val = X @ inst.c
    rows = []
    for tag, kap, mu in (("calibrated", cal["kappa"], C.mu_hat(cal, "unbalanced", fam)),
                         ("kappa0.03", 0.03, None)):
        if mu is None:
            mu = cal.get("mu_k003", {}).get(C.CTYPE[fam], C.mu_hat(cal, "unbalanced", fam))
        bqm, labels, _ = Q.build_unbalanced(inst, mu, kappa=kap)
        E = np.full(len(X), bqm.offset)
        idx = {v: i for i, v in enumerate(labels)}
        for v, b in bqm.linear.items():
            E += b * X[:, idx[v]]
        for (u, v), b in bqm.quadratic.items():
            E += b * X[:, idx[u]] * X[:, idx[v]]
        g = int(np.argmin(E))
        r = (val[g] / opt if inst.sense == "max" else
             (opt / val[g] if val[g] > 0 else 0.0)) if feas[g] else 0.0
        rows.append({"problem": fam, "n": n, "instance": k, "setting": tag,
                     "mu": mu, "kappa": kap, "gs_feasible": bool(feas[g]),
                     "gs_optimal": bool(feas[g] and abs(val[g] - opt) < 1e-9),
                     "gs_ratio": float(r)})
    return rows


def main():
    import json
    cal = C.load_calibration()
    # mu refitted at kappa = 0.03 on training data (as in stats.py)
    import analysis as A
    tr, _ = A.train_test(A.load("main"))
    cal["mu_k003"] = {ct: A.fit_mu(tr[tr.ctype == ct], "unbalanced", 0.03)
                      for ct in ("packing", "covering")}
    jobs = [(f, n, k, cal) for f in C.FAMILIES for n in SIZES
            for k in range(C.N_TRAIN, C.N_INSTANCES)]
    rows = []
    with Pool() as pool:
        for r in pool.imap_unordered(_rows, jobs):
            rows += r
    df = pd.DataFrame(rows)
    df.to_csv(C.RAW / "ground_state.csv", index=False)
    s = df.groupby(["setting", "problem"])[["gs_feasible", "gs_optimal", "gs_ratio"]].mean()
    print(s.round(3).to_string())
    print(json.dumps(cal["mu_k003"]))


if __name__ == "__main__":
    main()
