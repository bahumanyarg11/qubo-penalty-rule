"""QAOA experiments (exact statevector, NumPy).

  qaoa_transfer.csv : on the same small held-out-style instances of all five
      families, the expected ratio of SA and of p=2 QAOA over a local mu sweep
      (unbalanced, frozen kappa). Used to test whether the classically fitted
      mu_hat lies inside QAOA's near-optimal plateau.
  qaoa_circuit.csv  : LOGICAL circuit metrics (qubits, ZZ interactions per cost
      layer, edge-colouring depth) for both encodings; not transpiled counts.
  qaoa_depth.csv    : KP quality vs depth p for both encodings at their mu_hat.
  qaoa_noise.csv    : KP under the phenomenological per-gate noise model.
  qaoa_scaling.csv  : logical metrics up to n = 40 (no simulation).

Before optimization every cost vector is shifted and scaled to unit spectral
range. This is an exact reparameterization (the scale is absorbed into gamma,
the shift is a global phase) that gives the optimizer the same gamma landscape
scale at every penalty value.
"""
from __future__ import annotations

import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import config as C
import problems as P
import qaoa as QA
import qubo as Q
import solvers as S
from metrics import evaluate

SIZES = {"KP": [8, 10, 12], "MKP": [6, 8, 10], "SC": [6, 8, 10],
         "WSC": [6, 8, 10], "VC": [6, 8, 10]}
MUS = [m for m in C.MUS if 0.05 <= m <= 50]
N_INST = 5
BASE = 9_100_000


def unit_range(Cv):
    lo, hi = float(Cv.min()), float(Cv.max())
    rng = hi - lo if hi > lo else 1.0
    return (Cv - lo) / rng, rng


def _transfer(args):
    prob_name, n, k, kap = args
    inst, _ = C.make_instance(prob_name, n, k, base=BASE)
    opt, _ = P.exact_solve(inst)
    if opt == 0:
        return [], []
    rows_c = []
    for form in C.FORMS:
        bqm, labels, _ = Q.BUILDERS[form](inst, 1.0, kappa=kap)
        rows_c.append({"problem": prob_name, "n": n, "instance": k,
                       "formulation": form, **QA.circuit_metrics(bqm, labels)})
    rows_t, props = [], None
    for mu in MUS:
        bqm, labels, _ = Q.build_unbalanced(inst, mu, kappa=kap)
        m_sa = evaluate(inst, S.sample(bqm, "SA", num_reads=200, seed=1 + k),
                        labels, opt)
        Cv, bits, order = QA.cost_vector(bqm, labels)
        if props is None:
            props = QA.precompute_props(inst, bits, opt, inst.n)
        Cn, _ = unit_range(Cv)
        pv, _, _ = QA.optimize_qaoa(Cn, p=2, N=len(order), restarts=5,
                                    seed=1 + k)
        m_q = QA.qaoa_metrics(pv, *props)
        rows_t.append({"problem": prob_name, "ctype": C.CTYPE[prob_name],
                       "n": n, "instance": k, "mu": mu, "kappa": kap,
                       "qaoa_p": 2,
                       "sa_expected_ratio": m_sa["expected_ratio"],
                       "sa_feasibility": m_sa["feasibility_rate"],
                       "qaoa_expected_ratio": m_q["qaoa_expected_ratio"],
                       "qaoa_p_optimal": m_q["qaoa_p_optimal"],
                       "qaoa_feasibility": m_q["qaoa_feasibility"]})
    return rows_t, rows_c


def transfer_and_circuit(kap):
    jobs = [(p, n, k, kap) for p, ns in SIZES.items() for n in ns
            for k in range(N_INST)]
    rt, rc, t0 = [], [], time.time()
    with Pool() as pool:
        for i, (a, b) in enumerate(pool.imap_unordered(_transfer, jobs), 1):
            rt += a; rc += b
            if i % 10 == 0:
                print(f"[transfer] {i}/{len(jobs)} ({time.time()-t0:.0f}s)",
                      flush=True)
    pd.DataFrame(rt).to_csv(C.RAW / "qaoa_transfer.csv", index=False)
    pd.DataFrame(rc).to_csv(C.RAW / "qaoa_circuit.csv", index=False)


def _kp_job(args):
    kind, n, k, cal = args
    inst, _ = C.make_instance("KP", n, k, base=BASE)
    opt, _ = P.exact_solve(inst)
    rows = []
    for form in C.FORMS:
        mu = C.mu_hat(cal, form, "KP")
        bqm, labels, _ = Q.BUILDERS[form](inst, mu, kappa=cal["kappa"])
        Cv, bits, order = QA.cost_vector(bqm, labels)
        Cn, _ = unit_range(Cv)
        N = len(order)
        props = QA.precompute_props(inst, bits, opt, inst.n)
        cm = QA.circuit_metrics(bqm, labels)
        if kind == "depth":
            for p in [1, 2, 3]:
                pv, _, _ = QA.optimize_qaoa(Cn, p=p, N=N, restarts=4, seed=1 + k)
                rows.append({"problem": "KP", "n": n, "instance": k,
                             "formulation": form, "mu": mu, "p": p,
                             "qubits": N, **QA.qaoa_metrics(pv, *props)})
        else:
            pv, _, _ = QA.optimize_qaoa(Cn, p=1, N=N, restarts=4, seed=1 + k)
            for eps in [0.0, 0.002, 0.005, 0.01, 0.02, 0.05]:
                nd = QA.noisy_distribution(pv, N, cm["zz_gates"], p=1,
                                           eps2=eps, eps1=eps / 10,
                                           p_ro=2 * eps)
                m = QA.qaoa_metrics(nd, *props)
                rows.append({"problem": "KP", "n": n, "instance": k,
                             "formulation": form, "mu": mu, "eps": eps,
                             "qubits": N, "zz_gates": cm["zz_gates"],
                             "noisy_expected_ratio": m["qaoa_expected_ratio"],
                             "noisy_p_optimal": m["qaoa_p_optimal"]})
    return rows


def kp_study(kind, cal):
    jobs = [(kind, n, k, cal) for n in [10, 12] for k in range(N_INST)]
    rows = []
    with Pool() as pool:
        for r in pool.imap_unordered(_kp_job, jobs):
            rows += r
    name = "qaoa_depth.csv" if kind == "depth" else "qaoa_noise.csv"
    pd.DataFrame(rows).to_csv(C.RAW / name, index=False)
    print(f"[{kind}] wrote {name}", flush=True)


def circuit_scaling(kap):
    rows = []
    for prob_name in C.FAMILIES:
        for n in [10, 15, 20, 25, 30, 40]:
            for k in range(5):
                inst, _ = C.make_instance(prob_name, n, k, base=BASE)
                for form in C.FORMS:
                    bqm, labels, _ = Q.BUILDERS[form](inst, 1.0, kappa=kap)
                    rows.append({"problem": prob_name, "n": n, "instance": k,
                                 "formulation": form,
                                 **QA.circuit_metrics(bqm, labels)})
    pd.DataFrame(rows).to_csv(C.RAW / "qaoa_scaling.csv", index=False)
    print("[scaling] wrote qaoa_scaling.csv", flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="all",
                    choices=["transfer", "depth", "noise", "scaling", "all"])
    a = ap.parse_args()
    cal = C.load_calibration()
    if a.which in ("transfer", "all"):
        transfer_and_circuit(cal["kappa"])
    if a.which in ("depth", "all"):
        kp_study("depth", cal)
    if a.which in ("noise", "all"):
        kp_study("noise", cal)
    if a.which in ("scaling", "all"):
        circuit_scaling(cal["kappa"])
    print("QAOA experiments done.")
