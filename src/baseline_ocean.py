"""Baseline encoder: D-Wave Ocean's *sanctioned* inequality builder.

Reviewers of a penalty-selection paper will ask the obvious question: "why not
just use the toolkit default?" This module answers it directly. Instead of our
own QUBO builders (``qubo.py``), it encodes every inequality with Ocean's
library function ``BinaryQuadraticModel.add_linear_inequality_constraint`` --
the standard, documented way D-Wave users turn an inequality into a penalty --
supporting both its ``slack`` and ``unbalanced`` penalization methods.

The Lagrange multiplier that this library function *requires the user to supply*
is exactly the quantity the paper is about. The library penalizes the *raw*
residual, so we pass it the row-normalized multipliers of qubo.py:
  slack:       lambda  = mu c_max / s_k^2
  unbalanced: [lambda1, lambda2] = [mu c_max / s_k, kappa mu c_max / s_k^2]
which makes the library's QUBO equal to ours (up to its own slack encoding).
This lets us check that the calibrated (mu, kappa) drop into code practitioners
already run, and compare against the heuristics they reach for.

Interface mirrors ``qubo.BUILDERS`` so metrics/solvers are reused unchanged:
returns ``(bqm, decision_labels, n_total_vars)``.
"""
from __future__ import annotations

import dimod
import numpy as np

from problems import Problem


def build_ocean(prob: Problem, mu: float, method: str = "slack",
                A: float = 1.0, kappa: float = 0.5, raw: bool = False,
                raw_ratio: float = 0.03):
    """Encode `prob` with Ocean's library inequality builder.

    Default: row-normalized multipliers (see module docstring). With
    ``raw=True`` the library gets the practitioner-style raw-residual
    multipliers lambda = mu c_max (slack) or [mu c_max, raw_ratio mu c_max]
    (unbalanced), i.e. no row normalization."""
    lam = mu * prob.c_max
    bqm = dimod.BinaryQuadraticModel("BINARY")
    labels = [f"x_{i}" for i in range(prob.n)]
    for l in labels:
        bqm.add_variable(l)

    # objective (minimization convention: negate for 'max')
    sign = -1.0 if prob.sense == "max" else 1.0
    for i in range(prob.n):
        bqm.add_linear(labels[i], sign * A * float(prob.c[i]))

    # constraints via the library helper (adds slack vars + penalty in place).
    # '>=' is handed to the library in its preferred upper-bounded form by
    # negation (a.x >= b  <=>  -a.x <= -b); this is required for the library's
    # one-sided unbalanced method to enforce the covering direction at all.
    for k, con in enumerate(prob.constraints):
        s = 1.0 if raw else con.scale
        kap = raw_ratio if raw else kappa
        lag = ([lam / s, kap * lam / s ** 2] if method == "unbalanced"
               else lam / s ** 2)
        a = np.rint(con.a).astype(int)
        total = int(a.sum())
        if con.sense == "<=":
            terms = [(labels[i], int(a[i])) for i in range(prob.n) if a[i] != 0]
            lb, ub = 0, int(round(con.b))           # 0 <= a.x <= b
        else:                                        # '>=' -> negate to '<='
            terms = [(labels[i], int(-a[i])) for i in range(prob.n) if a[i] != 0]
            lb, ub = -total, -int(round(con.b))      # -sum a <= -a.x <= -b
        bqm.add_linear_inequality_constraint(
            terms, lagrange_multiplier=lag, label=f"c{k}",
            lb=lb, ub=ub, penalization_method=method)

    return bqm, labels, bqm.num_variables


BUILDERS = {
    "ocean_slack": lambda p, r, A=1.0: build_ocean(p, r, "slack", A),
    "ocean_unbalanced": lambda p, r, A=1.0: build_ocean(p, r, "unbalanced", A),
}
