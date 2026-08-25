"""Correctness checks. Run: python3 tests/test_pipeline.py (exits non-zero on fail)."""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import problems as P          # noqa: E402
import qubo as Q             # noqa: E402
import solvers as S          # noqa: E402
from metrics import evaluate  # noqa: E402


def brute_opt(prob):
    best = None
    for bits in itertools.product([0, 1], repeat=prob.n):
        x = np.array(bits)
        if prob.is_feasible(x):
            v = prob.objective(x)
            if best is None or (v > best if prob.sense == "max" else v < best):
                best = v
    return best


def test_exact_matches_brute():
    for gen in ["KP", "MKP", "SC", "WSC", "VC"]:
        for seed in range(3):
            prob = P.GENERATORS[gen](10, 500 + seed)
            opt, x = P.exact_solve(prob)
            assert prob.is_feasible(x), f"{gen} exact infeasible"
            assert abs(opt - brute_opt(prob)) < 1e-6, f"{gen} exact != brute"
    print("  ok  exact_matches_brute")


def test_slack_encoding():
    for Smax in [1, 7, 13, 32, 100]:
        coeffs = Q.slack_coefficients(Smax)
        assert sum(coeffs) == Smax, f"Smax={Smax} sum={sum(coeffs)}"
        reach = {0}
        for c in coeffs:
            reach |= {r + c for r in reach}
        assert Smax in reach and 0 in reach
    print("  ok  slack_encoding")


def test_qubo_feasible_energy_slack():
    """A feasible optimum with slack absorbing the residual has energy = -opt
    (max problems) within the objective term (penalty zero)."""
    prob = P.GENERATORS["KP"](10, 11)
    opt, x = P.exact_solve(prob)
    bqm, labels, _ = Q.build_slack(prob, rho=1.0)
    con = prob.constraints[0]
    residual = int(round(con.b - con.a @ x))  # remaining capacity >=0
    coeffs = Q.slack_coefficients(int(round(con.b)))
    s = {}
    r = residual
    for j in sorted(range(len(coeffs)), key=lambda j: -coeffs[j]):
        s[f"s_{j}"] = 1 if coeffs[j] <= r else 0
        if s[f"s_{j}"]:
            r -= coeffs[j]
    sample = {f"x_{i}": int(x[i]) for i in range(prob.n)}
    sample.update(s)
    if r == 0:
        assert abs(bqm.energy(sample) + opt) < 1e-6
        print("  ok  qubo_feasible_energy_slack")
    else:
        print("  ok  qubo_feasible_energy_slack (residual not encodable, skipped)")


def test_unbalanced_fewer_vars():
    for gen in ["KP", "MKP", "SC", "WSC", "VC"]:
        prob = P.GENERATORS[gen](15, 3)
        nv = Q.num_variables(prob)
        assert nv["unbalanced"] == prob.n
        assert nv["slack"] >= nv["unbalanced"]
    print("  ok  unbalanced_fewer_vars")


def test_evaluate_orientation():
    """approx ratio in [0,1] and 1 at the optimum, for max and min."""
    for gen in ["KP", "SC"]:
        prob = P.GENERATORS[gen](14, 9)
        opt, _ = P.exact_solve(prob)
        bqm, labels, _ = Q.build_unbalanced(prob, rho=0.1)
        m = evaluate(prob, S.sample(bqm, "SA", num_reads=200, seed=2), labels, opt)
        assert 0.0 <= m["expected_ratio"] <= 1.0 + 1e-9
        if m["found_feasible"]:
            assert m["best_ratio"] <= 1.0 + 1e-9
    print("  ok  evaluate_orientation")


def test_qaoa_simulator():
    """Statevector stays normalized and the QUBO ground state matches the
    diagonal cost minimum; circuit metrics are sane."""
    import numpy as np
    import qaoa as QA
    prob = P.make_knapsack(8, 3)
    opt, _ = P.exact_solve(prob)
    bqm, labels, _ = Q.build_unbalanced(prob, rho=0.1)
    C, bits, order = QA.cost_vector(bqm, labels)
    # ground state of C equals min BQM energy (consistency of cost vector)
    imin = int(C.argmin())
    sample = {order[q]: int((imin >> q) & 1) for q in range(len(order))}
    assert abs(C[imin] - bqm.energy(sample)) < 1e-6
    # QAOA state normalized
    psi = QA.qaoa_state(C, [0.3, 0.6], [0.5, 0.2], len(order))
    assert abs(np.vdot(psi, psi) - 1.0) < 1e-9
    # exact metrics are probabilities in [0,1]
    feas, ratio, isopt = QA.precompute_props(prob, bits, opt, prob.n)
    pv, _, _ = QA.optimize_qaoa(C, p=1, N=len(order), restarts=2, seed=1)
    m = QA.qaoa_metrics(pv, feas, ratio, isopt)
    for v in m.values():
        assert -1e-9 <= v <= 1 + 1e-9
    cm = QA.circuit_metrics(bqm, labels)
    assert cm["qubits"] == prob.n and cm["zz_gates"] >= 1
    print("  ok  qaoa_simulator")


def test_noise_model():
    """Noise drives the distribution toward uniform; it stays a distribution."""
    import numpy as np
    import qaoa as QA
    prob = P.make_knapsack(6, 1)
    opt, _ = P.exact_solve(prob)
    bqm, labels, _ = Q.build_unbalanced(prob, 0.1)
    C, bits, order = QA.cost_vector(bqm, labels)
    N = len(order)
    pv, _, _ = QA.optimize_qaoa(C, p=1, N=N, restarts=2, seed=1)
    cm = QA.circuit_metrics(bqm, labels)
    clean = QA.noisy_distribution(pv, N, cm["zz_gates"], 1, eps2=0.0, p_ro=0.0)
    noisy = QA.noisy_distribution(pv, N, cm["zz_gates"], 1, eps2=0.05, p_ro=0.1)
    assert abs(clean.sum() - 1) < 1e-9 and abs(noisy.sum() - 1) < 1e-9
    assert np.all(noisy >= -1e-12)
    # noisy is closer to uniform than the clean (optimized) distribution
    unif = np.ones(2 ** N) / 2 ** N
    assert np.abs(noisy - unif).sum() < np.abs(clean - unif).sum()
    print("  ok  noise_model")


def test_spectral_gap():
    """Driver is Hermitian and the annealing min-gap is positive."""
    import numpy as np
    import spectral_gap as SG
    import qaoa as QA
    Hx = SG.driver(5).toarray()
    assert np.allclose(Hx, Hx.T)
    prob = P.make_knapsack(6, 2)
    bqm, labels, _ = Q.build_unbalanced(prob, 0.1)
    C, _, order = QA.cost_vector(bqm, labels)
    Cn = (C - C.min()) / prob.c_max
    g = SG.min_gap(Cn, SG.driver(len(order)), SG.S_GRID, len(order))
    assert g > 0
    print("  ok  spectral_gap")


def test_row_scale_invariance():
    """Verify that positive row rescaling (a -> t*a, b -> t*b) leaves the
    normalized-residual QUBO identical."""
    for prob_name in ["KP", "MKP"]:
        prob = P.GENERATORS[prob_name](8, 42)
        # Create a rescaled copy with constraint coefficients and rhs multiplied by 10
        scaled_cons = [P.Constraint(c.a * 10.0, c.b * 10.0, c.sense) for c in prob.constraints]
        scaled_prob = P.Problem(prob.name, prob.n, prob.sense, prob.c, scaled_cons, prob.seed)

        # Unbalanced BQM must be identical
        bqm1, _, _ = Q.build_unbalanced(prob, 0.1)
        bqm2, _, _ = Q.build_unbalanced(scaled_prob, 0.1)
        for k in bqm1.linear:
            assert abs(bqm1.linear[k] - bqm2.linear[k]) < 1e-10
        for k in bqm1.quadratic:
            assert abs(bqm1.quadratic[k] - bqm2.quadratic[k]) < 1e-10
        assert abs(bqm1.offset - bqm2.offset) < 1e-10
    print("  ok  row_scale_invariance")


def main():
    print("Running correctness tests...")
    test_exact_matches_brute()
    test_slack_encoding()
    test_qubo_feasible_energy_slack()
    test_unbalanced_fewer_vars()
    test_evaluate_orientation()
    test_qaoa_simulator()
    test_noise_model()
    test_spectral_gap()
    test_row_scale_invariance()
    print("All tests passed.")


if __name__ == "__main__":
    main()
