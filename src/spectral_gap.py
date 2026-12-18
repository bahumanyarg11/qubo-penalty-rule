"""Minimum spectral gap of the annealing Hamiltonian at a FIXED energy budget.

A physical annealer programs the problem Hamiltonian within a bounded control
range. We therefore rescale the diagonal cost Hamiltonian to unit spectral
range BEFORE forming the anneal path,
    H(s) = (1 - s) H_drive + s H~_C,   H~_C = (H_C - E_min) / (E_max - E_min),
    H_drive = -sum_j X_j,
and compute Delta_min = min_s [E_1(s) - E_0(s)] by exact diagonalization
(N <= 10). Because the rescaling is applied to the Hamiltonian, not to the
gap afterwards, changes of the penalty move the avoided crossing consistently.

Convergence: the gap curve is evaluated on a 201-point grid in s in
[0.02, 0.98]; minima on its 21/51/101-point sub-grids are recorded, and the
201-point minimum is refined by bounded Brent minimization on the bracketing
interval. All five values are stored for every row.

Output: results/raw/spectral_gap.csv
"""
from __future__ import annotations

import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

import config as C
import qaoa as QA
import qubo as Q

MUS = [m for m in C.MUS if 0.05 <= m <= 50]
S_FINE = np.linspace(0.02, 0.98, 201)
SUBGRIDS = {21: 10, 51: 4, 101: 2, 201: 1}
BASE = 9_300_000
NMAX = 10
N_INST = 5


def driver_dense(N):
    dim = 2 ** N
    H = np.zeros((dim, dim))
    for q in range(N):
        idx = np.arange(dim)
        H[idx, idx ^ (1 << q)] = -1.0
    return H


def gap_at(s, Cn, Hd):
    H = (1 - s) * Hd
    H[np.diag_indices_from(H)] += s * Cn
    ev = np.linalg.eigvalsh(H)
    return float(ev[1] - ev[0])


def gap_profile(Cn, Hd):
    g = np.array([gap_at(s, Cn, Hd) for s in S_FINE])
    out = {f"gap_grid{k}": float(g[::step].min()) for k, step in SUBGRIDS.items()}
    i = int(np.argmin(g))
    lo, hi = S_FINE[max(i - 1, 0)], S_FINE[min(i + 1, len(S_FINE) - 1)]
    r = minimize_scalar(lambda s: gap_at(s, Cn, Hd), bounds=(lo, hi),
                        method="bounded", options={"xatol": 1e-6})
    out["gap_refined"] = float(min(r.fun, g[i]))
    out["s_star"] = float(r.x if r.fun < g[i] else S_FINE[i])
    return out


def _rows(args):
    prob_name, n, k, forms, kap = args
    inst, _ = C.make_instance(prob_name, n, k, base=BASE)
    rows = []
    for form in forms:
        for mu in MUS:
            bqm, labels, _ = Q.BUILDERS[form](inst, mu, kappa=kap)
            Cv, _, order = QA.cost_vector(bqm, labels)
            N = len(order)
            if N > NMAX:
                continue
            spread = float(Cv.max() - Cv.min())
            Cn = (Cv - Cv.min()) / spread
            rows.append({"problem": prob_name, "n": n, "instance": k,
                         "formulation": form, "mu": mu, "qubits": N,
                         "energy_range_over_cmax": spread / inst.c_max,
                         **gap_profile(Cn, driver_dense(N))})
    return rows


def main():
    kap = C.load_calibration()["kappa"]
    configs = [("KP", [6, 8, 10], ["unbalanced"]),
               ("MKP", [6, 8], ["unbalanced"]),
               ("SC", [6, 8, 10], ["unbalanced"]),
               ("WSC", [6, 8, 10], ["unbalanced"]),
               ("VC", [6, 8, 10], ["unbalanced"]),
               ("KP", [5], ["slack", "unbalanced"])]
    jobs = [(p, n, k, forms, kap) for p, ns, forms in configs for n in ns
            for k in range(N_INST)]
    rows, t0 = [], time.time()
    with Pool() as pool:
        for i, r in enumerate(pool.imap_unordered(_rows, jobs), 1):
            rows += r
            if i % 10 == 0:
                print(f"[gap] {i}/{len(jobs)} ({time.time()-t0:.0f}s)",
                      flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(C.RAW / "spectral_gap.csv", index=False)
    conv = df[[f"gap_grid{k}" for k in SUBGRIDS]].div(df["gap_refined"], axis=0)
    print("max relative overestimate of Delta_min vs refined, per grid:")
    print((conv - 1).max().to_string())


if __name__ == "__main__":
    main()
