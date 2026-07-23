"""Real quantum-annealing validation on a D-Wave Advantage QPU (free Leap tier).

Validates, on hardware, the two central claims of the paper:
  1. the normalized penalty rule (rho_hat) gives near-best feasibility/quality
     on a real annealer, beating the textbook rho=1;
  2. the unbalanced encoding matches or beats slack on quality AND uses a
     smaller hardware footprint (fewer physical qubits, shorter chains) after
     minor-embedding into the QPU's working graph.

Requires a configured Leap token (`dwave config create`; `dwave ping` to test).
QPU usage is tiny: a few dozen submissions of ~1000 reads each (well under the
~1 minute/month free-tier budget). Writes results/raw/hardware_dwave.csv.

Run:  python3 src/hardware_dwave.py            # full small grid
      python3 src/hardware_dwave.py --probe    # 2 calls, smoke test
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import problems as P
import qubo as Q
from metrics import evaluate

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw"

# instances chosen small enough to embed easily on the free-tier QPU
SIZES = {"KP": [10, 15], "MKP": [10], "SC": [10, 15]}
RHO_HAT = {("packing", "unbalanced"): 0.1, ("packing", "slack"): 0.05,
           ("covering", "unbalanced"): 0.2, ("covering", "slack"): 1.0}
PACKING = {"KP", "MKP"}
N_INST = 3
NUM_READS = 1000
ANNEAL_TIME = 20.0   # microseconds (default)
BASE = 9_100_000     # same seed base as the QAOA study -> same instances


def rho_for(problem, form):
    ctype = "packing" if problem in PACKING else "covering"
    return RHO_HAT[(ctype, form)]


def embedding_stats(sampleset):
    """Physical qubits used and max chain length, from the embedding context."""
    try:
        emb = sampleset.info["embedding_context"]["embedding"]
        chains = [len(v) for v in emb.values()]
        return {"phys_qubits": int(sum(chains)),
                "max_chain": int(max(chains)) if chains else 0}
    except Exception:
        return {"phys_qubits": np.nan, "max_chain": np.nan}


def run(probe: bool = False):
    # imported here so the module imports even without the SDK installed
    from dwave.system import DWaveSampler, EmbeddingComposite

    qpu = DWaveSampler()                 # picks the default Advantage QPU
    sampler = EmbeddingComposite(qpu)
    print(f"Using QPU: {qpu.solver.id}")

    rows = []
    t0 = time.time()
    sizes = {"KP": [10]} if probe else SIZES
    forms = ["unbalanced"] if probe else ["slack", "unbalanced"]
    rhos_extra = [] if probe else [1.0]   # textbook baseline for the rule test
    n_inst = 1 if probe else N_INST

    for problem, ns in sizes.items():
        for n in ns:
            for k in range(n_inst):
                inst = P.GENERATORS[problem](n, BASE + 1000 * n + k)
                opt, _ = P.exact_solve(inst)
                for form in forms:
                    rho_set = sorted({rho_for(problem, form), *rhos_extra})
                    for rho in rho_set:
                        bqm, labels, nvars = Q.BUILDERS[form](inst, rho)
                        ss = sampler.sample(bqm, num_reads=NUM_READS,
                                            annealing_time=ANNEAL_TIME,
                                            label=f"{problem}-{form}-n{n}-{k}-r{rho}")
                        m = evaluate(inst, ss, labels, opt)
                        emb = embedding_stats(ss)
                        qpu_us = ss.info.get("timing", {}).get(
                            "qpu_access_time", np.nan)
                        rows.append({
                            "problem": problem, "n": n, "instance": k,
                            "formulation": form, "rho": rho,
                            "is_rho_hat": (rho == rho_for(problem, form)),
                            "logical_vars": nvars,
                            "feasibility_rate": m["feasibility_rate"],
                            "expected_ratio": m["expected_ratio"],
                            "best_ratio": m["best_ratio"],
                            "qpu_access_us": qpu_us, **emb,
                        })
                        print(f"  {problem} n={n} {form:11s} rho={rho:<4g} "
                              f"feas={m['feasibility_rate']:.2f} "
                              f"best={m['best_ratio']:.3f} "
                              f"phys={emb['phys_qubits']} chain={emb['max_chain']}",
                              flush=True)
    df = pd.DataFrame(rows)
    out = RAW / ("hardware_probe.csv" if probe else "hardware_dwave.csv")
    df.to_csv(out, index=False)
    total_qpu = np.nansum(df["qpu_access_us"]) / 1e6
    print(f"\nWrote {len(df)} rows -> {out}")
    print(f"Total QPU access time used: {total_qpu:.3f} s "
          f"(free tier budget ~60 s/month)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true",
                    help="2-call smoke test (minimal QPU usage)")
    args = ap.parse_args()
    run(probe=args.probe)
