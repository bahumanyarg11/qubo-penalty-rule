"""Problem-agnostic QUBO builders for inequality-constrained 0/1 problems.

Two encodings of every linear inequality are supported:

* Formulation A -- *slack variables*: each inequality is turned into an
  equality with a truncated-binary slack and a squared-equality penalty
  (the standard Lucas/D-Wave default).
* Formulation B -- *unbalanced penalization* (Montanez-Barrera et al., 2024):
  each inequality is penalized directly by an asymmetric
  linear-plus-quadratic function of the residual, using no slack variables.

Penalties are normalized twice, so both parameters are dimensionless:
  * objective scale:  B = lambda1 = mu * c_max  (c_max = max_i |c_i|);
  * row scale:        every residual is divided by s_k = ||a_k||_inf.
Under c -> alpha c and (a_k, b_k) -> (t_k a_k, t_k b_k) with alpha, t_k > 0 the
unbalanced QUBO is multiplied by alpha (same minimizers), so the fitted (mu,
kappa) are representation-invariant. ``normalize_residual=False`` reproduces
the earlier objective-only formulation (used only by invariance.py).
"""
from __future__ import annotations

import dimod
import numpy as np
from dimod import Binary, quicksum

from problems import Problem


def slack_coefficients(S_max: int) -> list[int]:
    """Truncated-binary encoding covering integers [0, S_max] exactly."""
    S_max = int(S_max)
    if S_max <= 0:
        return []
    k = int(np.floor(np.log2(S_max)))
    coeffs = [1 << j for j in range(k)]
    remainder = S_max - ((1 << k) - 1)
    if remainder > 0:
        coeffs.append(remainder)
    return coeffs


def _as_bqm(H) -> dimod.BinaryQuadraticModel:
    """Coerce a symbolic expression to a BINARY BQM.

    dimod's operator overloading occasionally returns a ``QuadraticModel``
    (all-binary) rather than a ``BinaryQuadraticModel`` when many terms are
    accumulated; the samplers expect a BQM, so convert explicitly.
    """
    if isinstance(H, dimod.BinaryQuadraticModel):
        return H
    bqm = dimod.BinaryQuadraticModel("BINARY")
    for v, bias in H.iter_linear():
        bqm.add_linear(v, float(bias))
    for u, v, bias in H.iter_quadratic():
        bqm.add_quadratic(u, v, float(bias))
    bqm.offset += float(H.offset)
    return bqm


def _objective_expr(prob: Problem, xs, A: float):
    """Minimization objective term (negated for 'max' problems)."""
    sign = -1.0 if prob.sense == "max" else 1.0
    return sign * A * quicksum(float(prob.c[i]) * xs[i] for i in range(prob.n))


def build_slack(prob: Problem, mu: float, A: float = 1.0,
                normalize_residual: bool = True, kappa=None):
    """Slack encoding; ``kappa`` is accepted and ignored (uniform interface)."""
    B = mu * prob.c_max
    xs = [Binary(f"x_{i}") for i in range(prob.n)]
    H = _objective_expr(prob, xs, A)
    sidx = 0
    n_slack = 0
    for con in prob.constraints:
        s = con.scale if normalize_residual else 1.0
        ax = quicksum(float(con.a[i]) * xs[i] for i in range(prob.n))
        if con.sense == "<=":
            S_max = int(round(con.b))                 # a.x in [0, b]
            coeffs = slack_coefficients(S_max)
            S = quicksum(c * Binary(f"s_{sidx+j}") for j, c in enumerate(coeffs))
            residual = (ax + S - con.b) / s
        else:  # '>='
            S_max = int(round(con.a.sum() - con.b))   # a.x - b in [0, sum a - b]
            coeffs = slack_coefficients(S_max)
            S = quicksum(c * Binary(f"s_{sidx+j}") for j, c in enumerate(coeffs))
            residual = (ax - S - con.b) / s
        sidx += len(coeffs)
        n_slack += len(coeffs)
        H = H + B * (residual ** 2)
    bqm = _as_bqm(H)
    labels = [f"x_{i}" for i in range(prob.n)]
    return bqm, labels, prob.n + n_slack


# Default quadratic stabilizer, in row-normalized units. The penalty
# phi(h) = lambda1 (kappa h^2 - h) vanishes at h = 0 and h = 1/kappa and is
# minimal at h* = 1/(2 kappa); kappa = 1/2 puts that minimum one row-scale unit
# inside the feasible boundary. Experiments use the frozen value fitted on
# training instances (results/raw/calibration.json via config.load_calibration).
from config import KAPPA_DEFAULT as KAPPA  # noqa: E402


def build_unbalanced(prob: Problem, mu: float, A: float = 1.0,
                     kappa: float = KAPPA, normalize_residual: bool = True):
    if kappa is None:
        kappa = KAPPA
    lambda1 = mu * prob.c_max
    lambda2 = kappa * lambda1
    xs = [Binary(f"x_{i}") for i in range(prob.n)]
    H = _objective_expr(prob, xs, A)
    for con in prob.constraints:
        s = con.scale if normalize_residual else 1.0
        ax = quicksum(float(con.a[i]) * xs[i] for i in range(prob.n))
        h = ((con.b - ax) if con.sense == "<=" else (ax - con.b)) / s  # >=0 feasible
        H = H - lambda1 * h + lambda2 * (h ** 2)
    bqm = _as_bqm(H)
    labels = [f"x_{i}" for i in range(prob.n)]
    return bqm, labels, prob.n


BUILDERS = {"slack": build_slack, "unbalanced": build_unbalanced}


def num_variables(prob: Problem) -> dict:
    _, _, na = build_slack(prob, 1.0)
    return {"slack": na, "unbalanced": prob.n}
