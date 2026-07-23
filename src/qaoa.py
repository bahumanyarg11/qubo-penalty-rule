r"""Dependency-free statevector QAOA (NumPy only).

We need no quantum SDK: for the qubit counts studied here ($\le$ ~18) an exact
statevector simulation in NumPy is fast and fully reproducible. The cost
Hamiltonian is diagonal in the computational basis (it is the QUBO energy), so
the cost layer is an elementwise phase and the mixer is a product of
single-qubit $X$ rotations applied by reshaping.

Given a QUBO/BQM we
  * build the diagonal cost vector $C\in\mathbb{R}^{2^N}$,
  * run depth-$p$ QAOA, optimizing $(\vec\gamma,\vec\beta)$ to minimize
    $\langle C\rangle$ with COBYLA and a few random restarts,
  * return the optimized state, from which we read *exact* metrics (no shot
    noise): feasibility probability, expected approximation ratio, and
    probability of the optimal solution.

We also expose static circuit-cost metrics (qubits, two-qubit ZZ gates per
cost layer, and an edge-colouring estimate of the cost-layer depth) that do
not require simulation.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


# ---------------------------------------------------------------------------
# QUBO -> diagonal cost vector over all 2^N basis states
# ---------------------------------------------------------------------------
def full_order(bqm, decision_labels):
    """All qubit labels with the decision variables first (so the leading
    n_decision bits of a basis index are the decision variables)."""
    rest = [v for v in bqm.variables if v not in set(decision_labels)]
    return list(decision_labels) + rest


def cost_vector(bqm, decision_labels):
    """Diagonal energies C[i] over all 2^N basis states.

    Returns (C, bits, order). qubit q (= order[q]) is the q-th
    least-significant bit of basis index i; decision variables come first.
    """
    order = full_order(bqm, decision_labels)
    N = len(order)
    idx = {v: q for q, v in enumerate(order)}
    bits = ((np.arange(2 ** N)[:, None] >> np.arange(N)[None, :]) & 1).astype(np.float64)
    C = np.full(2 ** N, float(bqm.offset))
    for v, b in bqm.linear.items():
        C += b * bits[:, idx[v]]
    for (u, v), b in bqm.quadratic.items():
        C += b * bits[:, idx[u]] * bits[:, idx[v]]
    return C, bits, order


def _apply_mixer(state, beta, N):
    """Apply e^{-i beta X} on every qubit. state is length 2^N (complex)."""
    c, s = np.cos(beta), -1j * np.sin(beta)
    M = np.array([[c, s], [s, c]])
    st = state.reshape((2,) * N)
    for q in range(N):
        st = np.tensordot(M, st, axes=([1], [q]))
        st = np.moveaxis(st, 0, q)
    return st.reshape(-1)


def qaoa_state(C, gammas, betas, N):
    psi = np.full(2 ** N, 1.0 / np.sqrt(2 ** N), dtype=complex)
    for gamma, beta in zip(gammas, betas):
        psi = np.exp(-1j * gamma * C) * psi      # cost layer (diagonal)
        psi = _apply_mixer(psi, beta, N)          # mixer layer
    return psi


def optimize_qaoa(C, p, N, restarts=4, seed=0, maxiter=200):
    """Minimize <C> over (gamma,beta) with COBYLA + random restarts."""
    rng = np.random.default_rng(seed)

    def expval(params):
        g, b = params[:p], params[p:]
        psi = qaoa_state(C, g, b, N)
        return float(np.real(np.vdot(psi, C * psi)))

    best = None
    for _ in range(restarts):
        x0 = rng.uniform(0, np.pi, size=2 * p)
        x0[:p] *= 2  # gammas in [0, 2pi)
        res = minimize(expval, x0, method="COBYLA",
                       options={"maxiter": maxiter})
        if best is None or res.fun < best.fun:
            best = res
    g, b = best.x[:p], best.x[p:]
    psi = qaoa_state(C, g, b, N)
    prob = np.abs(psi) ** 2
    return prob, float(best.fun), best.x


# ---------------------------------------------------------------------------
# Static circuit-cost metrics (no simulation)
# ---------------------------------------------------------------------------
def circuit_metrics(bqm, decision_labels):
    """Qubits, #two-qubit (ZZ) gates per cost layer, and greedy edge-colouring
    estimate of cost-layer two-qubit depth."""
    order = full_order(bqm, decision_labels)
    N = len(order)
    idx = {v: q for q, v in enumerate(order)}
    edges = [(idx[u], idx[v]) for (u, v), b in bqm.quadratic.items()
             if abs(b) > 1e-12]
    n_zz = len(edges)
    # greedy edge colouring -> #colours approximates parallel ZZ-layer depth
    colour = {}
    adj_colours = {q: set() for q in range(N)}
    for (u, v) in sorted(edges):
        c = 0
        while c in adj_colours[u] or c in adj_colours[v]:
            c += 1
        colour[(u, v)] = c
        adj_colours[u].add(c)
        adj_colours[v].add(c)
    depth_cost = (max(colour.values()) + 1) if colour else 0
    return {"qubits": N, "zz_gates": n_zz, "cost_depth": depth_cost}


# ---------------------------------------------------------------------------
# Read exact QAOA metrics from the output distribution
# ---------------------------------------------------------------------------
def precompute_props(prob_problem, bits, opt, n_decision):
    """Vectorized per-basis-state feasibility, approximation ratio, optimality.

    Computed once per (instance, formulation); each QAOA run then only needs
    dot products with the basis-probability vector.
    """
    X = bits[:, :n_decision]                       # (2^N, n_decision)
    feas = np.ones(X.shape[0], dtype=bool)
    for con in prob_problem.constraints:
        lhs = X @ con.a
        if con.sense == "<=":
            feas &= (lhs <= con.b + 1e-9)
        else:
            feas &= (lhs >= con.b - 1e-9)
    val = X @ prob_problem.c
    if prob_problem.sense == "max":
        ratio = np.where(feas & (opt > 0), val / opt, 0.0)
    else:
        ratio = np.where(feas & (val > 0), opt / np.where(val == 0, 1, val), 0.0)
    ratio = np.clip(ratio, 0.0, 1.0)
    is_opt = (feas & (np.abs(val - opt) < 1e-9)).astype(float)
    return feas.astype(float), ratio, is_opt


def qaoa_metrics(prob, feas, ratio, is_opt):
    return {
        "qaoa_feasibility": float(prob @ feas),
        "qaoa_expected_ratio": float(prob @ ratio),
        "qaoa_p_optimal": float(prob @ is_opt),
    }


# ---------------------------------------------------------------------------
# A simple, device-agnostic NISQ noise model on the output distribution
# ---------------------------------------------------------------------------
def _apply_readout(probv, N, p_ro):
    """Apply an independent bit-flip readout channel (flip prob p_ro) to a
    probability vector, via per-qubit 2x2 stochastic matrices."""
    R = np.array([[1 - p_ro, p_ro], [p_ro, 1 - p_ro]])
    pr = probv.reshape((2,) * N)
    for q in range(N):
        pr = np.tensordot(R, pr, axes=([1], [q]))
        pr = np.moveaxis(pr, 0, q)
    return pr.reshape(-1)


def noisy_distribution(prob_noiseless, N, n_2q_gates, p,
                       eps2=0.01, eps1=0.001, p_ro=0.02):
    """Output distribution of a depth-p QAOA circuit under a back-of-envelope
    NISQ noise model: per-gate depolarizing accumulated over the circuit
    (driving the state toward the maximally mixed distribution) followed by
    independent readout error.

    The accumulated depolarizing fraction is
    ``lambda = 1 - (1-eps2)^{p*n_2q_gates} (1-eps1)^{p*N}``, so circuits with
    more two-qubit gates and greater depth -- i.e. the slack encoding -- are
    driven closer to uniform. eps2 is the two-qubit-gate error rate, eps1 the
    single-qubit (mixer) error rate, p_ro the readout error.
    """
    n2 = p * n_2q_gates
    n1 = p * N
    lam = 1.0 - (1 - eps2) ** n2 * (1 - eps1) ** n1
    noisy = (1 - lam) * prob_noiseless + lam / (2 ** N)
    if p_ro > 0:
        noisy = _apply_readout(noisy, N, p_ro)
    return noisy
