"""Problem-agnostic QUBO builders for inequality-constrained 0/1 problems.

Two encodings of every linear inequality are supported:

* Formulation A -- *slack variables*: each inequality is turned into an
  equality with a truncated-binary slack and a squared-equality penalty
  (the standard Lucas/D-Wave default).
* Formulation B -- *unbalanced penalization* (Montanez-Barrera et al., 2024):
  each inequality is penalized directly by an asymmetric
  linear-plus-quadratic function of the residual, using no slack variables.

Penalties are normalized as ``B = rho * c_max`` (and ``lambda2 = rho * c_max``)
so that the multiplier ``rho`` is comparable across problems and sizes.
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


def build_slack(prob: Problem, rho: float, A: float = 1.0, normalize_residual: bool = True):
    B = rho * prob.c_max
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


# Fixed quadratic stabilizer: lambda2 = KAPPA * lambda1. The linear term
# lambda1 = rho * c_max is the single feasibility knob that the penalty rule
# targets; the small quadratic term curbs large violations without
# over-penalizing slack (which would collapse feasibility on multi-constraint
# packing problems). KAPPA = 0.03 follows the small-quadratic regime of
# Montanez-Barrera et al. (2024) and is robust across all problem families.
KAPPA = 0.03


def build_unbalanced(prob: Problem, rho: float, A: float = 1.0,
                     kappa: float = KAPPA, normalize_residual: bool = True):
    lambda1 = rho * prob.c_max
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
