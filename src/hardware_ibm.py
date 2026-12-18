"""IBM Quantum hardware check with a frozen-parameter local penalty sweep.

For each instance, the unbalanced QUBO is built at mu = f * mu_hat for
f in FACTORS (mu_hat, kappa_hat from the frozen classical calibration). QAOA
angles (p=2) are trained once per circuit on the exact statevector and run
verbatim on the device; nothing is tuned on hardware. All circuits share one
transpilation setting and shot budget. For every circuit we also record the
PHYSICAL transpiled cost (native two-qubit gate count, depth, two-qubit depth,
selected layout) and the backend calibration data of the qubits used.

A second mode, ``--fake``, transpiles the same circuits to the ibm_fez
calibration snapshot shipped with qiskit-ibm-runtime (FakeFez) and samples
them with Aer under that backend's noise model (gate errors, thermal
relaxation, readout). It also compares slack and unbalanced KP circuits at
their calibrated multipliers under the same device noise model.

Usage:
  python3 src/hardware_ibm.py --dry-run     # local Aer, noiseless, no account
  python3 src/hardware_ibm.py --fake        # ibm_fez noise model, no account
  python3 src/hardware_ibm.py [--backend ibm_fez] [--shots 4096]
  python3 src/hardware_ibm.py --fetch JOB_ID   # rescore a finished job

The IBM account is configured by the user once, outside this code.
Outputs: results/raw/hardware_ibm.csv, results/raw/hardware_ibm_meta.json
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

import config as C
import problems as P
import qaoa as QA
import qubo as Q

INSTANCES = [("KP", 6), ("KP", 8), ("KP", 10), ("MKP", 8), ("SC", 8),
             ("VC", 8)]
ENCODING_INSTANCES = [("KP", 5, k) for k in range(4)]
FACTORS = [0.25, 0.5, 1.0, 2.0, 4.0]
QAOA_P = 2
BASE = 9_100_000
SEED_TRANSPILER = 7


def build_qaoa_circuit(bqm, order, gammas, betas):
    """Depth-p QAOA circuit for the QUBO energy of `bqm`.

    exp(-i gamma H_C) with H_C = sum h_i s_i + sum J_ij s_i s_j (dimod spins
    s = 2x-1) is realized by RZ/RZZ; qiskit's Z|0> = +1 means s = -Z, so the
    linear term flips sign while ZZ terms do not. The mixer is RX(2 beta).
    Verified against qaoa.py's statevector to numerical zero (Aer dry run).
    """
    from qiskit import QuantumCircuit
    h, J, _ = bqm.to_ising()
    idx = {v: q for q, v in enumerate(order)}
    qc = QuantumCircuit(len(order))
    qc.h(range(len(order)))
    for gamma, beta in zip(gammas, betas):
        for v, hv in h.items():
            if abs(hv) > 1e-12:
                qc.rz(-2.0 * gamma * float(hv), idx[v])
        for (u, v), Jij in J.items():
            if abs(Jij) > 1e-12:
                qc.rzz(2.0 * gamma * float(Jij), idx[u], idx[v])
        qc.rx(2.0 * beta, range(len(order)))
    qc.measure_all()
    return qc


def metrics_from_counts(counts, inst, order, opt):
    N = len(order)
    total = sum(counts.values())
    feas_p = ratio_e = opt_p = 0.0
    for bitstr, cnt in counts.items():
        bits = bitstr.replace(" ", "")
        # decision variables are the first inst.n qubits of `order`
        x = np.array([int(bits[N - 1 - q]) for q in range(inst.n)])
        w = cnt / total
        if inst.is_feasible(x):
            feas_p += w
            val = inst.objective(x)
            r = (val / opt) if inst.sense == "max" else (opt / val if val > 0 else 0.0)
            ratio_e += w * float(np.clip(r, 0.0, 1.0))
            if abs(val - opt) < 1e-9:
                opt_p += w
    return {"feasibility": feas_p, "expected_ratio": ratio_e, "p_optimal": opt_p}


def _train(inst, opt, bqm, labels):
    Cv, bits, order = QA.cost_vector(bqm, labels)
    lo, rng = float(Cv.min()), float(Cv.max() - Cv.min())
    props = QA.precompute_props(inst, bits, opt, inst.n)
    pv, _, x = QA.optimize_qaoa((Cv - lo) / rng, p=QAOA_P, N=len(order),
                                restarts=6, seed=0)
    return (order, QA.qaoa_metrics(pv, *props),
            build_qaoa_circuit(bqm, order, x[:QAOA_P] / rng, x[QAOA_P:]))


def prepare_encoding():
    """Slack vs unbalanced KP circuits at their calibrated multipliers."""
    cal = C.load_calibration()
    out = []
    for prob_name, n, k in ENCODING_INSTANCES:
        inst, _ = C.make_instance(prob_name, n, k, base=BASE)
        opt, _ = P.exact_solve(inst)
        for form in C.FORMS:
            mu = C.mu_hat(cal, form, prob_name)
            bqm, labels, _ = Q.BUILDERS[form](inst, mu, kappa=cal["kappa"])
            order, ideal, qc = _train(inst, opt, bqm, labels)
            out.append(dict(problem=prob_name, n=n, instance=k,
                            formulation=form, qubits=len(order), factor=1.0,
                            mu=mu, kappa=cal["kappa"], inst=inst, order=order,
                            opt=opt, ideal=ideal, qc=qc))
    return out


def prepare():
    """Build and classically train every circuit (deterministic)."""
    cal = C.load_calibration()
    kap = cal["kappa"]
    out = []
    for prob_name, n in INSTANCES:
        inst, _ = C.make_instance(prob_name, n, 0, base=BASE)
        opt, _ = P.exact_solve(inst)
        mu_hat = C.mu_hat(cal, "unbalanced", prob_name)
        for f in FACTORS:
            mu = f * mu_hat
            bqm, labels, _ = Q.build_unbalanced(inst, mu, kappa=kap)
            # angles are trained on the unit-range cost; gamma is rescaled
            order, ideal, qc = _train(inst, opt, bqm, labels)
            out.append(dict(problem=prob_name, n=n, instance=0,
                            formulation="unbalanced", qubits=len(order),
                            factor=f, mu=mu, kappa=kap, inst=inst, order=order,
                            opt=opt, ideal=ideal, qc=qc))
    return out


def physical_metrics(tqc):
    ops = tqc.count_ops()
    two_q = sum(v for k, v in ops.items() if k in ("cz", "ecr", "cx", "rzz"))
    layout = tqc.layout.final_index_layout() if tqc.layout else []
    return {"phys_2q_gates": int(two_q), "phys_depth": int(tqc.depth()),
            "phys_2q_depth": int(tqc.depth(lambda i: i.operation.num_qubits == 2)),
            "layout": list(map(int, layout))}


def calibration_info(backend, qubits):
    t = backend.target
    two_q = next((g for g in ("cz", "ecr", "cx") if g in t.operation_names), None)
    errs = []
    if two_q:
        for qargs, props in t[two_q].items():
            if props is not None and props.error is not None and set(qargs) <= set(qubits):
                errs.append(props.error)
    ro = [t["measure"][(q,)].error for q in qubits
          if t["measure"].get((q,)) is not None and t["measure"][(q,)].error is not None]
    qp = [t.qubit_properties[q] for q in qubits] if t.qubit_properties else []
    return {"native_2q": two_q,
            "median_2q_error": float(np.median(errs)) if errs else None,
            "median_readout_error": float(np.median(ro)) if ro else None,
            "median_T1_us": float(np.median([p.t1 for p in qp if p.t1]) * 1e6) if qp else None,
            "median_T2_us": float(np.median([p.t2 for p in qp if p.t2]) * 1e6) if qp else None}


def score(prepared, counts_list, backend_label, shots, tqcs, backend=None,
          job_id=None, name=None, mode="device"):
    rows = []
    for i, c in enumerate(prepared):
        counts = counts_list[i]
        hw = metrics_from_counts(counts, c["inst"], c["order"], c["opt"])
        pm = physical_metrics(tqcs[i])
        row = {"mode": mode, "problem": c["problem"], "n": c["n"],
               "instance": c["instance"], "formulation": c["formulation"],
               "qubits": c["qubits"],
               "factor": c["factor"], "mu": c["mu"], "kappa": c["kappa"],
               "backend": backend_label, "shots": shots, "p": QAOA_P,
               "ideal_feasibility": c["ideal"]["qaoa_feasibility"],
               "ideal_expected_ratio": c["ideal"]["qaoa_expected_ratio"],
               "ideal_p_optimal": c["ideal"]["qaoa_p_optimal"],
               "hw_feasibility": hw["feasibility"],
               "hw_expected_ratio": hw["expected_ratio"],
               "hw_p_optimal": hw["p_optimal"],
               "logical_zz": int(c["qc"].count_ops().get("rzz", 0)),
               "logical_depth": int(c["qc"].depth()),
               "phys_2q_gates": pm["phys_2q_gates"],
               "phys_depth": pm["phys_depth"],
               "phys_2q_depth": pm["phys_2q_depth"],
               "layout": " ".join(map(str, pm["layout"]))}
        if backend is not None:
            row.update(calibration_info(backend, pm["layout"]))
        rows.append(row)
    df = pd.DataFrame(rows)
    if name is None:
        name = "hardware_ibm.csv" if backend is not None else "hardware_ibm_dryrun.csv"
    df.to_csv(C.RAW / name, index=False)
    if backend is not None and mode == "device":
        meta = {"backend": backend_label, "job_id": job_id, "shots": shots,
                "transpiler": {"optimization_level": 3,
                               "seed_transpiler": SEED_TRANSPILER},
                "factors": FACTORS, "instances": INSTANCES,
                "calibration_fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                         time.gmtime())}
        with open(C.RAW / "hardware_ibm_meta.json", "w") as f:
            json.dump(meta, f, indent=2)
    pd.set_option("display.width", 220)
    print(df.drop(columns=["layout"]).to_string(
        index=False, float_format=lambda x: f"{x:.3f}"))
    return df


def _transpile(prepared, backend):
    from qiskit import transpile
    return [transpile(c["qc"], backend=backend, optimization_level=3,
                      seed_transpiler=SEED_TRANSPILER) for c in prepared]


def run_fake(shots=4096):
    """ibm_fez calibration snapshot: transpile + Aer noise-model sampling."""
    from qiskit_aer import AerSimulator
    from qiskit_ibm_runtime.fake_provider import FakeFez
    backend = FakeFez()
    sim = AerSimulator.from_backend(backend, seed_simulator=11)
    out = []
    for prep, tag in ((prepare(), "sweep"), (prepare_encoding(), "encoding")):
        tqcs = _transpile(prep, backend)
        res = sim.run(tqcs, shots=shots).result()
        counts = [res.get_counts(i) for i in range(len(tqcs))]
        df = score(prep, counts, "fake_fez", shots, tqcs, backend,
                   name=f"hardware_fakefez_{tag}.csv", mode=f"fake_{tag}")
        out.append(df)
    meta = {"backend": backend.name, "snapshot": str(backend.properties().last_update_date),
            "backend_version": backend.backend_version, "shots": shots,
            "transpiler": {"optimization_level": 3, "seed_transpiler": SEED_TRANSPILER}}
    with open(C.RAW / "hardware_fakefez_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    return out


def run(dry_run=False, backend_name=None, shots=4096, fetch=None):
    prepared = prepare()
    if dry_run:
        from qiskit_aer import AerSimulator
        sim = AerSimulator(seed_simulator=1)
        tqcs = _transpile(prepared, sim)
        res = sim.run(tqcs, shots=shots).result()
        return score(prepared, [res.get_counts(i) for i in range(len(tqcs))],
                     "aer_simulator", shots, tqcs, mode="noiseless")
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
    svc = QiskitRuntimeService()
    if fetch:
        job = svc.job(fetch)
        backend = job.backend()
    else:
        backend = (svc.backend(backend_name) if backend_name
                   else svc.least_busy(operational=True, simulator=False))
    print(f"backend: {backend.name}", flush=True)
    tqcs = _transpile(prepared, backend)
    if not fetch:
        job = SamplerV2(mode=backend).run(tqcs, shots=shots)
        print(f"job id: {job.job_id()} -- waiting for the queue ...", flush=True)
    res = job.result()
    counts = [res[i].data.meas.get_counts() for i in range(len(tqcs))]
    return score(prepared, counts, backend.name, shots, tqcs, backend,
                 job.job_id())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--backend", default=None)
    ap.add_argument("--shots", type=int, default=4096)
    ap.add_argument("--fetch", default=None, help="score a finished job id")
    ap.add_argument("--fake", action="store_true",
                    help="ibm_fez calibration snapshot + Aer noise model")
    a = ap.parse_args()
    if a.fake:
        run_fake(a.shots)
    else:
        run(a.dry_run, a.backend, a.shots, a.fetch)
