"""SELF-CONTAINED D-Wave Leap IDE script (no local repo / no PuLP needed).

Paste this whole file into a new file in the D-Wave Leap IDE and run it
(`python leap_ide_run.py`). The IDE has Ocean (numpy, dimod, dwave.system)
preinstalled and the QPU token preconfigured, so it runs on the real Advantage
QPU using your free trial time. It then writes `hardware_dwave.csv`, which you
download and send back.

Only needs: numpy, dimod, dwave.system  (all present in the Leap IDE).
Exact optima are computed by brute force (instances are small, n<=15).
QPU usage is tiny: a few dozen submissions of 1000 reads (<1 s total).
"""
from __future__ import annotations
import itertools
import numpy as np
import pandas as pd
import dimod
from dimod import Binary, quicksum

# ---------------------------------------------------------------------------
# Instances (same generators/seeds as the simulation study)
# ---------------------------------------------------------------------------
BASE = 9_100_000
KAPPA = 0.03

def gen(problem, n, seed):
    rng = np.random.default_rng(seed)
    if problem == "KP":
        v = rng.integers(1, 21, n).astype(float)
        w = rng.integers(1, 21, n).astype(float)
        W = max(float(np.floor(0.5 * w.sum())), float(w.min()))
        return dict(name="KP", n=n, sense="max", c=v,
                    cons=[(w, W, "<=")])
    if problem == "MKP":
        v = rng.integers(1, 21, n).astype(float)
        cons = []
        for _ in range(3):
            w = rng.integers(1, 21, n).astype(float)
            W = max(float(np.floor(0.5 * w.sum())), float(w.min()))
            cons.append((w, W, "<="))
        return dict(name="MKP", n=n, sense="max", c=v, cons=cons)
    if problem == "SC":
        U = max(2, n)
        M = (rng.random((U, n)) < 0.35).astype(float)
        for e in range(U):
            if M[e].sum() == 0:
                M[e, rng.integers(0, n)] = 1.0
        return dict(name="SC", n=n, sense="min", c=np.ones(n),
                    cons=[(M[e].copy(), 1.0, ">=") for e in range(U)])

def c_max(inst):
    return float(np.max(np.abs(inst["c"])))

def feasible(inst, x):
    for a, b, s in inst["cons"]:
        lhs = float(a @ x)
        if s == "<=" and lhs > b + 1e-9:
            return False
        if s == ">=" and lhs < b - 1e-9:
            return False
    return True

def objective(inst, x):
    return float(inst["c"] @ x)

def brute_opt(inst):
    n = inst["n"]
    best = None
    for bits in itertools.product([0, 1], repeat=n):
        x = np.array(bits)
        if feasible(inst, x):
            val = objective(inst, x)
            if best is None or (val > best if inst["sense"] == "max" else val < best):
                best = val
    return best

def approx_ratio(inst, value, opt):
    if inst["sense"] == "max":
        return value / opt if opt > 0 else np.nan
    return opt / value if value > 0 else np.nan

# ---------------------------------------------------------------------------
# QUBO builders (slack + unbalanced), matching the paper
# ---------------------------------------------------------------------------
def slack_coeffs(S):
    S = int(S)
    if S <= 0:
        return []
    k = int(np.floor(np.log2(S)))
    co = [1 << j for j in range(k)]
    rem = S - ((1 << k) - 1)
    if rem > 0:
        co.append(rem)
    return co

def to_bqm(H):
    if isinstance(H, dimod.BinaryQuadraticModel):
        return H
    bqm = dimod.BinaryQuadraticModel("BINARY")
    for v, bias in H.iter_linear():
        bqm.add_linear(v, float(bias))
    for u, v, bias in H.iter_quadratic():
        bqm.add_quadratic(u, v, float(bias))
    bqm.offset += float(H.offset)
    return bqm

def build(inst, form, rho):
    n = inst["n"]
    sign = -1.0 if inst["sense"] == "max" else 1.0
    xs = [Binary(f"x_{i}") for i in range(n)]
    H = sign * quicksum(float(inst["c"][i]) * xs[i] for i in range(n))
    if form == "unbalanced":
        lam1 = rho * c_max(inst)
        lam2 = KAPPA * lam1
        for a, b, s in inst["cons"]:
            ax = quicksum(float(a[i]) * xs[i] for i in range(n))
            h = (b - ax) if s == "<=" else (ax - b)
            H = H - lam1 * h + lam2 * (h ** 2)
        nvars = n
    else:  # slack
        B = rho * c_max(inst)
        sidx = 0
        nvars = n
        for a, b, s in inst["cons"]:
            ax = quicksum(float(a[i]) * xs[i] for i in range(n))
            if s == "<=":
                co = slack_coeffs(int(round(b)))
                S = quicksum(c * Binary(f"s_{sidx+j}") for j, c in enumerate(co))
                res = ax + S - b
            else:
                co = slack_coeffs(int(round(a.sum() - b)))
                S = quicksum(c * Binary(f"s_{sidx+j}") for j, c in enumerate(co))
                res = ax - S - b
            sidx += len(co)
            nvars += len(co)
            H = H + B * (res ** 2)
    return to_bqm(H), [f"x_{i}" for i in range(n)], nvars

def evaluate(inst, ss, labels, opt):
    var_index = {v: k for k, v in enumerate(ss.variables)}
    feas_flags, exp_scores, best = [], [], 0.0
    found = False
    for sample, occ in zip(ss.record.sample, ss.record.num_occurrences):
        x = np.array([sample[var_index[l]] for l in labels])
        ok = feasible(inst, x)
        r = max(0.0, approx_ratio(inst, objective(inst, x), opt)) if ok else 0.0
        for _ in range(int(occ)):
            feas_flags.append(ok)
            exp_scores.append(r)
        if ok:
            found = True
            best = max(best, r)
    return dict(feasibility_rate=float(np.mean(feas_flags)),
                expected_ratio=float(np.mean(exp_scores)),
                best_ratio=best if found else np.nan)

# ---------------------------------------------------------------------------
# Hardware run
# ---------------------------------------------------------------------------
SIZES = {"KP": [10, 15], "MKP": [10], "SC": [10, 15]}
RHO_HAT = {("packing", "unbalanced"): 0.1, ("packing", "slack"): 0.05,
           ("covering", "unbalanced"): 0.2, ("covering", "slack"): 1.0}
PACKING = {"KP", "MKP"}
N_INST = 3

def rho_for(problem, form):
    ct = "packing" if problem in PACKING else "covering"
    return RHO_HAT[(ct, form)]

def emb_stats(ss):
    try:
        emb = ss.info["embedding_context"]["embedding"]
        chains = [len(v) for v in emb.values()]
        return dict(phys_qubits=int(sum(chains)), max_chain=int(max(chains)))
    except Exception:
        return dict(phys_qubits=np.nan, max_chain=np.nan)

def main():
    from dwave.system import DWaveSampler, EmbeddingComposite
    qpu = DWaveSampler()
    sampler = EmbeddingComposite(qpu)
    print("QPU:", qpu.solver.id)
    rows = []
    for problem, ns in SIZES.items():
        for n in ns:
            for k in range(N_INST):
                inst = gen(problem, n, BASE + 1000 * n + k)
                opt = brute_opt(inst)
                for form in ["slack", "unbalanced"]:
                    for rho in sorted({rho_for(problem, form), 1.0}):
                        bqm, labels, nvars = build(inst, form, rho)
                        ss = sampler.sample(bqm, num_reads=1000,
                                            annealing_time=20.0,
                                            label=f"{problem}-{form}-n{n}-{k}-r{rho}")
                        m = evaluate(inst, ss, labels, opt)
                        e = emb_stats(ss)
                        t = ss.info.get("timing", {}).get("qpu_access_time", np.nan)
                        rows.append(dict(problem=problem, n=n, instance=k,
                                         formulation=form, rho=rho,
                                         is_rho_hat=(rho == rho_for(problem, form)),
                                         logical_vars=nvars, opt=opt,
                                         qpu_access_us=t, **m, **e))
                        print(f"  {problem} n={n} {form:11s} rho={rho:<4g} "
                              f"feas={m['feasibility_rate']:.2f} "
                              f"best={m['best_ratio']:.3f} "
                              f"phys={e['phys_qubits']} chain={e['max_chain']}")
    df = pd.DataFrame(rows)
    df.to_csv("hardware_dwave.csv", index=False)
    used = np.nansum(df["qpu_access_us"]) / 1e6
    print(f"\nWrote hardware_dwave.csv ({len(df)} rows). QPU used: {used:.3f}s")

if __name__ == "__main__":
    main()
