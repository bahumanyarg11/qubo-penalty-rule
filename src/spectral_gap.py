"""Minimum spectral gap of the annealing Hamiltonian vs penalty weight.

For quantum annealing the relevant figure of merit is the minimum spectral gap
along the anneal path
    H(s) = (1-s) H_drive + s H_C,   H_drive = -sum_j X_j,
where H_C is the (diagonal) QUBO cost Hamiltonian. The adiabatic runtime scales
as 1/Delta_min^2, so a larger minimum gap means faster, more reliable annealing.

We compute Delta_min(rho) for small instances to test two claims:
  (i)  the gap is largest in the same normalized-penalty band as the rule's
       rho_hat (the rule transfers to the annealing mechanism, not just to SA);
  (ii) the unbalanced encoding has a larger gap than slack at matched settings
       (it is easier to anneal), consistent with the qubit/gate savings.

Pure NumPy/SciPy; only the lowest two eigenvalues are extracted (sparse).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

import problems as P
import qaoa as QA
import qubo as Q

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw"

RHOS = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]
S_GRID = np.linspace(0.05, 0.95, 19)
BASE = 9_300_000
NMAX = 10            # dense eigensolve cap (dim 2^10 = 1024)


def driver(N):
    """Sparse -sum_j X_j on N qubits (off-diagonal -1 at single-bit flips)."""
    dim = 2 ** N
    rows = np.repeat(np.arange(dim), N)
    qs = np.tile(np.arange(N), dim)
    cols = rows ^ (1 << qs)
    data = -np.ones(rows.size)
    return sp.csr_matrix((data, (rows, cols)), shape=(dim, dim))


def min_gap(C, Hx, s_grid, N):
    """Minimum gap along the anneal path via dense Hermitian eigensolve.
    Restricted to N<=10 (dim<=1024) so this stays fast and exact."""
    Hxd = Hx.toarray()
    g = np.inf
    for s in s_grid:
        H = (1 - s) * Hxd
        H[np.diag_indices_from(H)] += s * C
        ev = np.linalg.eigvalsh(H)
        g = min(g, float(ev[1] - ev[0]))
    return g


def run():
    # gap-vs-rho (Big-M effect): unbalanced, all three problems.
    # formulation comparison at matched tiny n where slack still fits N<=NMAX.
    configs = [("KP", [6, 8, 10], ["unbalanced"]),
               ("MKP", [6, 8], ["unbalanced"]),
               ("SC", [6, 8, 10], ["unbalanced"]),
               ("KP", [5], ["slack", "unbalanced"])]
    rows = []
    t0 = time.time()
    for prob_name, sizes, forms in configs:
        for n in sizes:
            for k in range(5):
                inst = P.GENERATORS[prob_name](n, BASE + 1000 * n + k)
                for form in forms:
                    for rho in RHOS:
                        bqm, labels, _ = Q.BUILDERS[form](inst, rho)
                        C, _, order = QA.cost_vector(bqm, labels)
                        N = len(order)
                        if N > NMAX:
                            continue
                        # normalize by the OBJECTIVE scale (c_max) only, so the
                        # penalty energy scale still grows with rho -- this is the
                        # Big-M effect on the gap we want to expose.
                        Cn = (C - C.min()) / inst.c_max
                        Hx = driver(N)
                        g = min_gap(Cn, Hx, S_GRID, N)
                        rows.append({"problem": prob_name, "n": n, "instance": k,
                                     "formulation": form, "rho": rho,
                                     "qubits": N, "min_gap": g})
            print(f"[gap] {prob_name} n={n} ({time.time()-t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(RAW / "spectral_gap.csv", index=False)
    print(f"[gap] wrote spectral_gap.csv ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    run()
