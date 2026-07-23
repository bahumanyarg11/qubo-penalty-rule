"""Real gate-model validation of the penalty rule on IBM Quantum hardware.

Validates on a physical superconducting QPU the paper's QAOA claim: the
classically-fitted normalized multiplier ``rho_hat`` (no quantum re-tuning) drives
a QAOA circuit whose sampled feasibility/quality tracks the noiseless prediction,
even under real device noise -- and the slack-free (unbalanced) encoding, being
shallower, degrades gracefully.

Pipeline (fully classical parameter training, single hardware sampling call):
  1. build the unbalanced QUBO at rho_hat for a small instance (n <= ~10 qubits);
  2. optimize (gamma, beta) once, classically, on the exact statevector (qaoa.py);
  3. compile the fixed-parameter QAOA circuit and SAMPLE it on the backend;
  4. from the shot counts compute feasibility, expected ratio, P(optimal), and
     compare against the noiseless statevector and our NISQ noise model.

Usage:
  python3 src/hardware_ibm.py --dry-run          # local Aer sim, NO token needed
  python3 src/hardware_ibm.py                     # least-busy real IBM QPU
  python3 src/hardware_ibm.py --backend ibm_brisbane --shots 4096

Account setup is done by the USER, once, in their own terminal (token never
touches this code):
  python3 -c "from qiskit_ibm_runtime import QiskitRuntimeService as S; \\
    S.save_account(channel='ibm_cloud', token='YOUR_TOKEN', overwrite=True)"
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import problems as P
import qaoa as QA
import qubo as Q

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw"

# small, easily-embeddable instances (unbalanced -> n qubits, no slack); chosen
# where shallow (p=2) QAOA already has meaningful feasibility, so the device
# signal is not swamped by the shot/noise floor.
INSTANCES = [("KP", 6), ("KP", 8), ("KP", 10), ("MKP", 8)]
RHO_HAT = {"KP": 0.1, "MKP": 0.1, "SC": 0.2}     # unbalanced, per constraint type
QAOA_P = 2
BASE = 9_100_000                                  # same seeds as the rest of the study


def build_qaoa_circuit(bqm, order, gammas, betas):
    """Depth-p QAOA circuit in the QUBO/Ising convention of qaoa.py.

    Cost layer exp(-i gamma H_C) with H_C = offset + sum h_i Z_i + sum J_ij Z_iZ_j
    (Ising, +/-1 spins) is realized by RZ and RZZ; the mixer exp(-i beta sum X_i)
    by RX(2 beta). dimod's spin convention is s=2x-1 whereas qiskit's Z|0>=+1, so
    the single-qubit spin is s = -Z: the linear term carries a sign flip,
    RZ(-2 gamma h_i), while the quadratic (Z_iZ_j = s_is_j) is unchanged. Verified
    to reproduce qaoa.py's statevector distribution to numerical zero, so the
    classically-trained (gamma,beta) transfer verbatim to the device.
    """
    from qiskit import QuantumCircuit

    h, J, _ = bqm.to_ising()
    idx = {v: q for q, v in enumerate(order)}
    N = len(order)
    qc = QuantumCircuit(N)
    qc.h(range(N))
    for gamma, beta in zip(gammas, betas):
        for v, hv in h.items():
            if abs(hv) > 1e-12:
                qc.rz(-2.0 * gamma * float(hv), idx[v])
        for (u, v), Jij in J.items():
            if abs(Jij) > 1e-12:
                qc.rzz(2.0 * gamma * float(Jij), idx[u], idx[v])
        qc.rx(2.0 * beta, range(N))
    qc.measure_all()
    return qc


def metrics_from_counts(counts, inst, order, opt):
    """Feasibility, expected ratio, P(optimal) from a shot histogram.

    Qiskit bitstrings are big-endian (leftmost char = highest qubit index), so
    qubit q corresponds to character ``bitstr[N-1-q]``; qubit q is variable
    ``order[q]``.
    """
    N = len(order)
    total = sum(counts.values())
    feas_p = ratio_e = opt_p = 0.0
    for bitstr, cnt in counts.items():
        bits = bitstr.replace(" ", "")
        x = np.array([int(bits[N - 1 - q]) for q in range(N)])  # over `order`
        # order is decision vars only (unbalanced), aligned with inst variables
        w = cnt / total
        if inst.is_feasible(x):
            feas_p += w
            val = inst.objective(x)
            r = (val / opt) if inst.sense == "max" else (opt / val if val > 0 else 0.0)
            r = float(np.clip(r, 0.0, 1.0))
            ratio_e += w * r
            if abs(val - opt) < 1e-9:
                opt_p += w
    return {"feasibility": feas_p, "expected_ratio": ratio_e, "p_optimal": opt_p}


def get_sampler(dry_run: bool, backend_name: str | None):
    """Return (sampler, backend_label). Aer for dry runs; IBM Runtime otherwise."""
    if dry_run:
        from qiskit_aer.primitives import SamplerV2 as AerSampler
        return AerSampler(), "aer_simulator"
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
    service = QiskitRuntimeService()          # reads the user's saved account
    backend = (service.backend(backend_name) if backend_name
               else service.least_busy(operational=True, simulator=False))
    print(f"Using IBM backend: {backend.name}")
    return SamplerV2(mode=backend), backend.name


def run(dry_run=False, backend_name=None, shots=4096):
    from qiskit import transpile
    sampler, backend_label = get_sampler(dry_run, backend_name)
    backend = None
    if not dry_run:
        from qiskit_ibm_runtime import QiskitRuntimeService
        backend = QiskitRuntimeService().backend(backend_label)

    # ---- 1) build + classically train every circuit (fast, local) ----
    prepared, circuits = [], []
    t0 = time.time()
    for prob_name, n in INSTANCES:
        inst = P.GENERATORS[prob_name](n, BASE + 1000 * n)
        opt, _ = P.exact_solve(inst)
        rho = RHO_HAT[prob_name]
        bqm, labels, _ = Q.build_unbalanced(inst, rho)
        C, bits, order = QA.cost_vector(bqm, labels)
        N = len(order)
        feas, ratio, isopt = QA.precompute_props(inst, bits, opt, inst.n)
        pv, _, x = QA.optimize_qaoa(C, p=QAOA_P, N=N, restarts=6, seed=0)
        gammas, betas = x[:QAOA_P], x[QAOA_P:]
        m_ideal = QA.qaoa_metrics(pv, feas, ratio, isopt)
        qc = build_qaoa_circuit(bqm, order, gammas, betas)
        qc = transpile(qc, backend=backend, optimization_level=3)
        circuits.append(qc)
        prepared.append((prob_name, n, N, rho, inst, order, opt, m_ideal))
    print(f"Prepared+trained {len(circuits)} circuits ({time.time()-t0:.0f}s); "
          f"submitting ONE batched job to {backend_label} ...", flush=True)

    # ---- 2) submit all circuits as a single job (one queue wait) ----
    job = sampler.run(circuits, shots=shots)
    if not dry_run:
        print(f"Job id: {job.job_id()} -- waiting for the QPU queue ...", flush=True)
    result = job.result()

    # ---- 3) score each circuit's shot histogram ----
    rows = []
    for i, (prob_name, n, N, rho, inst, order, opt, m_ideal) in enumerate(prepared):
        counts = result[i].data.meas.get_counts()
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
    out = RAW / ("hardware_ibm_dryrun.csv" if dry_run else "hardware_ibm.csv")
    df.to_csv(out, index=False)
    print(f"\nWrote {len(df)} rows -> {out}")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true",
                    help="run on local Aer simulator (no IBM account needed)")
    ap.add_argument("--backend", default=None, help="specific IBM backend name")
    ap.add_argument("--shots", type=int, default=4096)
    args = ap.parse_args()
    run(dry_run=args.dry_run, backend_name=args.backend, shots=args.shots)
