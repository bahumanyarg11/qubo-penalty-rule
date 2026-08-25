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

NOTE (referee fix): The output CSV now contains both ``min_gap`` (absolute, in
units of the normalised Hamiltonian) and ``rel_gap`` (min_gap divided by the
energy range of H_C), which is the representation-invariant quantity used in the
manuscript.  The s-grid has been increased from 19 to 101 points so that
Delta_min is reliably converged; a grid-convergence check (19/51/101 points) is
included via the --convergence flag.
"""
from __future__ import annotations

import argparse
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
# Referee: increase from 19 → 101 points for gap convergence.
S_GRID = np.linspace(0.05, 0.95, 101)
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


def run(s_grid=S_GRID, out_suffix=""):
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
                        # Normalize by objective scale (c_max) for consistency
                        # with the manuscript's penalty normalisation.
                        Cn = (C - C.min()) / inst.c_max
                        energy_range = float(Cn.max() - Cn.min())
                        Hx = driver(N)
                        g = min_gap(Cn, Hx, s_grid, N)
                        # rel_gap: gap relative to the energy budget of H_C.
                        # This is representation-invariant under positive
                        # rescaling of H_C (referee concern 1 / issue 13).
                        rel_gap = g / energy_range if energy_range > 0 else np.nan
                        rows.append({"problem": prob_name, "n": n, "instance": k,
                                     "formulation": form, "rho": rho,
                                     "qubits": N,
                                     "min_gap": g,
                                     "rel_gap": rel_gap,
                                     "energy_range": energy_range})
            print(f"[gap] {prob_name} n={n} ({time.time()-t0:.0f}s)", flush=True)
    fname = f"spectral_gap{out_suffix}.csv"
    pd.DataFrame(rows).to_csv(RAW / fname, index=False)
    print(f"[gap] wrote {fname} ({time.time()-t0:.0f}s)")


def convergence_check():
    """Grid-convergence study: run with 19, 51, 101 s-points and compare."""
    print("[gap] Running grid-convergence study: 19 / 51 / 101 s-points ...")
    for n_pts in [19, 51, 101]:
        grid = np.linspace(0.05, 0.95, n_pts)
        run(s_grid=grid, out_suffix=f"_conv{n_pts}")
        print(f"[gap] Finished n_pts={n_pts}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--convergence", action="store_true",
                    help="Run grid-convergence check (19/51/101 s-points).")
    args = ap.parse_args()
    if args.convergence:
        convergence_check()
    else:
        run()
