"""Size extrapolation beyond the calibration range: n = 40 and 50.

The calibration is fitted on n <= 30. Here fresh instances of all five
families at n = 40, 50 are solved over the full mu grid (frozen kappa) with
exact optima as ground truth, and we report the retention of the frozen
mu_hat relative to the per-instance oracle, for both encodings.

Outputs: results/raw/large_n.csv, results/raw/large_n_summary.csv
"""
from __future__ import annotations

from multiprocessing import Pool

import numpy as np
import pandas as pd

import analysis as A
import config as C
import problems as P
import qubo as Q
import solvers as S
from metrics import evaluate

SIZES = [40, 50]
N_INST = 8
BASE = 9_200_000


def _rows(args):
    problem, n, k, kap = args
    inst, _ = C.make_instance(problem, n, k, base=BASE)
    opt, _ = P.exact_solve(inst)
    if opt == 0:
        return []
    rows = []
    for form in C.FORMS:
        for mu in C.MUS:
            bqm, labels, _ = Q.BUILDERS[form](inst, mu, kappa=kap)
            ss = S.sample(bqm, "SA", num_reads=C.NUM_READS, seed=1 + k)
            m = evaluate(inst, ss, labels, opt)
            rows.append({"problem": problem, "ctype": C.CTYPE[problem],
                         "formulation": form, "n": n, "instance": k, "mu": mu,
                         "kappa": kap if form == "unbalanced" else np.nan,
                         "expected_ratio": m["expected_ratio"],
                         "feasibility_rate": m["feasibility_rate"]})
    return rows


KAPPA_SENS = [0.3, 0.5, 1.0]


def _kappa_rows(args):
    problem, n, k = args
    inst, _ = C.make_instance(problem, n, k, base=BASE)
    opt, _ = P.exact_solve(inst)
    if opt == 0:
        return []
    rows = []
    for kap in KAPPA_SENS:
        for mu in C.MUS:
            bqm, labels, _ = Q.build_unbalanced(inst, mu, kappa=kap)
            m = evaluate(inst, S.sample(bqm, "SA", num_reads=C.NUM_READS,
                                        seed=1 + k), labels, opt)
            rows.append({"problem": problem, "n": n, "instance": k,
                         "kappa": kap, "mu": mu,
                         "expected_ratio": m["expected_ratio"]})
    return rows


def kappa_sensitivity():
    """Post-hoc: unbalanced over (mu, kappa) at n = 40, 50 (all families).
    Not used for calibration; reported to expose size dependence of kappa."""
    jobs = [(p, n, k) for p in C.FAMILIES for n in SIZES for k in range(N_INST)]
    rows = []
    with Pool() as pool:
        for r in pool.imap_unordered(_kappa_rows, jobs):
            rows.extend(r)
    df = pd.DataFrame(rows)
    df.to_csv(C.RAW / "large_n_kappa.csv", index=False)
    best = (df.groupby(["problem", "n", "kappa", "mu"])["expected_ratio"].mean()
              .groupby(["problem", "n", "kappa"]).max().unstack())
    print(best.round(3).to_string())


def main():
    cal = C.load_calibration()
    jobs = [(p, n, k, cal["kappa"]) for p in C.FAMILIES for n in SIZES
            for k in range(N_INST)]
    rows = []
    with Pool() as pool:
        for r in pool.imap_unordered(_rows, jobs):
            rows.extend(r)
    df = pd.DataFrame(rows)
    df.to_csv(C.RAW / "large_n.csv", index=False)
    out = []
    for (prob, n, form), g in df.groupby(["problem", "n", "formulation"]):
        mu = C.mu_hat(cal, form, prob)
        rec = A.retention(g[np.isclose(g.mu, mu)].set_index(A.KEYS)["expected_ratio"],
                          g.groupby(A.KEYS)["expected_ratio"].max())
        out.append({"problem": prob, "n": n, "formulation": form, "mu_hat": mu,
                    **rec})
    res = pd.DataFrame(out)
    res.to_csv(C.RAW / "large_n_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(res.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    import sys
    if "--kappa" in sys.argv:
        kappa_sensitivity()
    else:
        main()
