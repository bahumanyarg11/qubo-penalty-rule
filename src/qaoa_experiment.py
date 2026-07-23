"""QAOA experiments for the quantum-engineering section.

Three outputs:
  qaoa_transfer.csv : on the SAME small instances, the penalty multiplier that
      maximizes the expected ratio under classical SA vs under QAOA -- evidence
      that the classically-fitted rho_hat transfers to QAOA (no quantum
      penalty re-tuning needed).
  qaoa_circuit.csv  : static circuit-cost metrics (qubits, two-qubit ZZ gates,
      cost-layer depth) for slack vs unbalanced across problems and sizes.
  qaoa_depth.csv    : QAOA quality and probability-of-optimal vs circuit depth p
      for slack vs unbalanced (KP, where both encodings are simulable).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

import problems as P
import qaoa as QA
import qubo as Q
import solvers as S
from metrics import evaluate

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw"

# small sizes so the slack encoding stays statevector-simulable (<= ~18 qubits)
SIZES = {"KP": [8, 10, 12], "MKP": [6, 8, 10], "SC": [6, 8, 10]}
RHOS = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]
N_INST = 8
BASE = 9_100_000


def transfer_and_circuit():
    rows_t, rows_c = [], []
    t0 = time.time()
    for prob_name, sizes in SIZES.items():
        for n in sizes:
            for k in range(N_INST):
                inst = P.GENERATORS[prob_name](n, BASE + 1000 * n + k)
                opt, _ = P.exact_solve(inst)
                if opt == 0:
                    continue
                # ---- static circuit metrics for both formulations ----
                for form in ["slack", "unbalanced"]:
                    bqm, labels, _ = Q.BUILDERS[form](inst, 1.0)
                    cm = QA.circuit_metrics(bqm, labels)
                    rows_c.append({"problem": prob_name, "n": n, "instance": k,
                                   "formulation": form, **cm})
                # ---- rho-transfer: SA vs QAOA on unbalanced (n qubits) ----
                bits = None
                feas = ratio = isopt = None
                for rho in RHOS:
                    bqm, labels, _ = Q.build_unbalanced(inst, rho)
                    # classical SA expected ratio
                    ss = S.sample(bqm, "SA", num_reads=200, seed=1 + k)
                    m_sa = evaluate(inst, ss, labels, opt)
                    # QAOA (p=1) expected ratio -- exact statevector
                    C, b, order = QA.cost_vector(bqm, labels)
                    if feas is None:
                        feas, ratio, isopt = QA.precompute_props(inst, b, opt, inst.n)
                    pv, _, _ = QA.optimize_qaoa(C, p=2, N=len(order),
                                                restarts=5, seed=1 + k)
                    m_q = QA.qaoa_metrics(pv, feas, ratio, isopt)
                    rows_t.append({
                        "problem": prob_name, "n": n, "instance": k, "rho": rho,
                        "qaoa_p": 2,
                        "sa_expected_ratio": m_sa["expected_ratio"],
                        "qaoa_expected_ratio": m_q["qaoa_expected_ratio"],
                        "qaoa_p_optimal": m_q["qaoa_p_optimal"],
                        "qaoa_feasibility": m_q["qaoa_feasibility"],
                    })
            print(f"[transfer] {prob_name} n={n} ({time.time()-t0:.0f}s)", flush=True)
    pd.DataFrame(rows_t).to_csv(RAW / "qaoa_transfer.csv", index=False)
    pd.DataFrame(rows_c).to_csv(RAW / "qaoa_circuit.csv", index=False)


def depth_study():
    """KP only: quality and P(optimal) vs depth p, slack vs unbalanced, each at
    its own fitted rho_hat (packing: unbalanced 0.1, slack 0.05)."""
    rho_hat = {"unbalanced": 0.1, "slack": 0.05}
    rows = []
    t0 = time.time()
    for n in [10, 12]:
        for k in range(N_INST):
            inst = P.make_knapsack(n, BASE + 1000 * n + k)
            opt, _ = P.exact_solve(inst)
            for form in ["slack", "unbalanced"]:
                bqm, labels, _ = Q.BUILDERS[form](inst, rho_hat[form])
                C, b, order = QA.cost_vector(bqm, labels)
                feas, ratio, isopt = QA.precompute_props(inst, b, opt, inst.n)
                for p in [1, 2, 3]:
                    pv, _, _ = QA.optimize_qaoa(C, p=p, N=len(order),
                                                restarts=4, seed=1 + k)
                    m = QA.qaoa_metrics(pv, feas, ratio, isopt)
                    rows.append({"problem": "KP", "n": n, "instance": k,
                                 "formulation": form, "p": p,
                                 "qubits": len(order), **m})
        print(f"[depth] n={n} ({time.time()-t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(RAW / "qaoa_depth.csv", index=False)


def circuit_scaling():
    """Static circuit-cost metrics (no simulation) to large n, to expose the
    widening qubit/gate/depth gap between encodings."""
    rows = []
    for prob_name in ["KP", "MKP", "SC"]:
        for n in [10, 15, 20, 25, 30, 40]:
            for k in range(5):
                inst = P.GENERATORS[prob_name](n, BASE + 1000 * n + k)
                for form in ["slack", "unbalanced"]:
                    bqm, labels, _ = Q.BUILDERS[form](inst, 1.0)
                    cm = QA.circuit_metrics(bqm, labels)
                    rows.append({"problem": prob_name, "n": n, "instance": k,
                                 "formulation": form, **cm})
    pd.DataFrame(rows).to_csv(RAW / "qaoa_scaling.csv", index=False)
    print("[scaling] wrote qaoa_scaling.csv", flush=True)


def noise_study():
    """KP: noisy QAOA expected ratio vs two-qubit gate error rate, slack vs
    unbalanced. Params are optimized noiselessly (p=1) at each formulation's
    rho_hat; the device noise model is then applied. Because slack has more
    gates and greater depth, it degrades faster as the error rate grows."""
    rho_hat = {"unbalanced": 0.1, "slack": 0.05}
    eps_grid = [0.0, 0.002, 0.005, 0.01, 0.02, 0.05]
    rows = []
    t0 = time.time()
    for n in [10, 12]:
        for k in range(N_INST):
            inst = P.make_knapsack(n, BASE + 1000 * n + k)
            opt, _ = P.exact_solve(inst)
            for form in ["slack", "unbalanced"]:
                bqm, labels, _ = Q.BUILDERS[form](inst, rho_hat[form])
                C, b, order = QA.cost_vector(bqm, labels)
                N = len(order)
                feas, ratio, isopt = QA.precompute_props(inst, b, opt, inst.n)
                cm = QA.circuit_metrics(bqm, labels)
                pv, _, _ = QA.optimize_qaoa(C, p=1, N=N, restarts=4, seed=1 + k)
                for eps in eps_grid:
                    nd = QA.noisy_distribution(pv, N, cm["zz_gates"], p=1,
                                               eps2=eps, eps1=eps / 10,
                                               p_ro=2 * eps)
                    m = QA.qaoa_metrics(nd, feas, ratio, isopt)
                    rows.append({"problem": "KP", "n": n, "instance": k,
                                 "formulation": form, "eps": eps,
                                 "qubits": N, "zz_gates": cm["zz_gates"],
                                 "noisy_expected_ratio": m["qaoa_expected_ratio"],
                                 "noisy_p_optimal": m["qaoa_p_optimal"]})
        print(f"[noise] n={n} ({time.time()-t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(RAW / "qaoa_noise.csv", index=False)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=["transfer", "depth", "noise", "scaling", "all"],
                    default="all")
    args = ap.parse_args()
    if args.which in ("transfer", "all"):
        transfer_and_circuit()
    if args.which in ("depth", "all"):
        depth_study()
    if args.which in ("noise", "all"):
        noise_study()
    if args.which in ("scaling", "all"):
        circuit_scaling()
    print("QAOA experiments done.")
