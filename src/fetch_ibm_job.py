"""Retrieve and score a COMPLETED IBM Quantum job by id.

Used when the submitting process was interrupted after the job finished on the
QPU: the results live on IBM's servers and can be fetched by job id. Rebuilds
the same per-circuit metadata deterministically (same seeds, same classical
parameter training as hardware_ibm.py) so result[i] maps to instance i, then
scores each histogram and writes results/raw/hardware_ibm.csv.

Usage:  python3 src/fetch_ibm_job.py <JOB_ID>
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

import problems as P
import qaoa as QA
import qubo as Q
from hardware_ibm import (INSTANCES, RHO_HAT, QAOA_P, BASE, metrics_from_counts)

RAW = Path(__file__).resolve().parent.parent / "results" / "raw"


def main(job_id: str):
    from qiskit_ibm_runtime import QiskitRuntimeService
    svc = QiskitRuntimeService()
    job = svc.job(job_id)
    print(f"job {job_id} status: {job.status()}")
    backend_label = job.backend().name if callable(getattr(job, "backend", None)) else "ibm"
    result = job.result()

    rows = []
    for i, (prob_name, n) in enumerate(INSTANCES):
        inst = P.GENERATORS[prob_name](n, BASE + 1000 * n)
        opt, _ = P.exact_solve(inst)
        rho = RHO_HAT[prob_name]
        bqm, labels, _ = Q.build_unbalanced(inst, rho)
        C, bits, order = QA.cost_vector(bqm, labels)
        N = len(order)
        feas, ratio, isopt = QA.precompute_props(inst, bits, opt, inst.n)
        pv, _, _ = QA.optimize_qaoa(C, p=QAOA_P, N=N, restarts=6, seed=0)
        m_ideal = QA.qaoa_metrics(pv, feas, ratio, isopt)

        counts = result[i].data.meas.get_counts()
        shots = sum(counts.values())
        m_hw = metrics_from_counts(counts, inst, order, opt)
        rows.append({
            "problem": prob_name, "n": n, "qubits": N, "rho_hat": rho,
            "backend": backend_label, "shots": shots, "p": QAOA_P,
            "ideal_feasibility": m_ideal["qaoa_feasibility"],
            "ideal_expected_ratio": m_ideal["qaoa_expected_ratio"],
            "ideal_p_optimal": m_ideal["qaoa_p_optimal"],
            "hw_feasibility": m_hw["feasibility"],
            "hw_expected_ratio": m_hw["expected_ratio"],
            "hw_p_optimal": m_hw["p_optimal"],
        })
        print(f"  {prob_name} n={n} ({N}q)  ideal_er={m_ideal['qaoa_expected_ratio']:.3f} "
              f"hw_er={m_hw['expected_ratio']:.3f}  ideal_feas={m_ideal['qaoa_feasibility']:.3f} "
              f"hw_feas={m_hw['feasibility']:.3f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(RAW / "hardware_ibm.csv", index=False)
    print(f"\nWrote {len(df)} rows -> {RAW / 'hardware_ibm.csv'} (backend {backend_label})")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "d9bpl9u6hjac73fg1qh0")
