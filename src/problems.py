"""Constrained 0/1 optimization problems with a uniform interface.

Every problem exposes the same structure so that the QUBO builders, solvers,
metrics, and the penalty-selection rule are problem-agnostic:

* ``n``           : number of binary decision variables
* ``sense``       : 'max' or 'min' of the objective
* ``c``           : objective coefficients (length n)
* ``constraints`` : list of linear inequalities, each a ``Constraint`` with
                    coefficient vector ``a``, right-hand side ``b`` and a
                    ``sense`` in {'<=','>='}
* ``c_max``       : objective-coefficient scale used to normalize penalties
* exact optimum via integer programming (PuLP/CBC), giving ground truth.

Three problem families are provided, spanning the two canonical inequality
types and single- vs multi-constraint structure:

* Knapsack (KP)               : one packing (<=) constraint
* Multidimensional knapsack   : m packing (<=) constraints  (MKP)
* Set cover (SC)              : covering (>=) constraints, minimization
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pulp


@dataclass(frozen=True)
class Constraint:
    a: np.ndarray      # coefficients (length n)
    b: float           # right-hand side
    sense: str         # '<=' or '>='

    @property
    def scale(self) -> float:
        """Row scale s(a, b) for representation-invariant residual normalization.
        Uses ||a||_inf = max_i |a_i| (or 1.0 if empty/zero)."""
        s = float(np.max(np.abs(self.a))) if len(self.a) > 0 else 1.0
        return s if s > 1e-9 else 1.0


@dataclass(frozen=True)
class Problem:
    name: str
    n: int
    sense: str                       # 'max' or 'min'
    c: np.ndarray                    # objective coefficients
    constraints: list                # list[Constraint]
    seed: int
    meta: dict = field(default_factory=dict)

    @property
    def c_max(self) -> float:
        """Penalty normalizer: largest objective-coefficient magnitude."""
        return float(np.max(np.abs(self.c))) if self.n else 1.0

    # ---- feasibility / objective ----
    def is_feasible(self, x) -> bool:
        x = np.asarray(x)
        for con in self.constraints:
            lhs = float(con.a @ x)
            if con.sense == "<=" and lhs > con.b + 1e-9:
                return False
            if con.sense == ">=" and lhs < con.b - 1e-9:
                return False
        return True

    def objective(self, x) -> float:
        return float(self.c @ np.asarray(x))

    def constraint_violation(self, x) -> float:
        """Total magnitude of constraint violation (0 if feasible)."""
        x = np.asarray(x)
        v = 0.0
        for con in self.constraints:
            lhs = float(con.a @ x)
            if con.sense == "<=":
                v += max(0.0, lhs - con.b)
            else:
                v += max(0.0, con.b - lhs)
        return v

    # ---- instance-level features used by the penalty rule ----
    def features(self) -> dict:
        a_stack = np.vstack([con.a for con in self.constraints])
        b_vec = np.array([con.b for con in self.constraints])
        # tightness: rhs relative to total constraint mass (per row), averaged
        row_sums = a_stack.sum(axis=1)
        tightness = float(np.mean(b_vec / np.where(row_sums == 0, 1, row_sums)))
        c = self.c
        coeff_cv = float(np.std(c) / (np.mean(np.abs(c)) + 1e-9))
        return {
            "n": self.n,
            "m_constraints": len(self.constraints),
            "tightness": tightness,
            "coeff_cv": coeff_cv,
            "sense_min": 1.0 if self.sense == "min" else 0.0,
        }


# ---------------------------------------------------------------------------
# Exact solver (integer programming, CBC) -- ground truth
# ---------------------------------------------------------------------------
def exact_solve(prob: Problem) -> tuple[float, np.ndarray]:
    lp = pulp.LpProblem("prob",
                        pulp.LpMaximize if prob.sense == "max" else pulp.LpMinimize)
    xs = [pulp.LpVariable(f"x{i}", cat="Binary") for i in range(prob.n)]
    lp += pulp.lpSum(float(prob.c[i]) * xs[i] for i in range(prob.n))
    for k, con in enumerate(prob.constraints):
        expr = pulp.lpSum(float(con.a[i]) * xs[i] for i in range(prob.n))
        if con.sense == "<=":
            lp += expr <= con.b, f"c{k}"
        else:
            lp += expr >= con.b, f"c{k}"
    lp.solve(pulp.PULP_CBC_CMD(msg=False))
    x = np.array([int(round(xs[i].value())) for i in range(prob.n)])
    return prob.objective(x), x


# ---------------------------------------------------------------------------
# Generators (all seeded)
# ---------------------------------------------------------------------------
def make_knapsack(n: int, seed: int, capacity_ratio: float = 0.5) -> Problem:
    rng = np.random.default_rng(seed)
    v = rng.integers(1, 21, size=n).astype(float)
    w = rng.integers(1, 21, size=n).astype(float)
    W = float(np.floor(capacity_ratio * w.sum()))
    W = max(W, float(w.min()))
    return Problem("KP", n, "max", v,
                   [Constraint(w, W, "<=")], seed,
                   meta={"capacity_ratio": capacity_ratio})


def make_mkp(n: int, seed: int, m: int = 3,
             capacity_ratio: float = 0.5) -> Problem:
    rng = np.random.default_rng(seed)
    v = rng.integers(1, 21, size=n).astype(float)
    cons = []
    for _ in range(m):
        w = rng.integers(1, 21, size=n).astype(float)
        W = float(np.floor(capacity_ratio * w.sum()))
        W = max(W, float(w.min()))
        cons.append(Constraint(w, W, "<="))
    return Problem("MKP", n, "max", v, cons, seed,
                   meta={"m": m, "capacity_ratio": capacity_ratio})


def make_set_cover(n: int, seed: int, universe_ratio: float = 1.0,
                   p_cover: float = 0.35) -> Problem:
    """n candidate sets over a universe of U=round(universe_ratio*n) elements.

    Minimize the number of selected sets s.t. every element is covered.
    Objective coefficients are unit costs (minimize cardinality).
    """
    rng = np.random.default_rng(seed)
    U = max(2, int(round(universe_ratio * n)))
    # membership matrix M[e, s] = 1 if set s covers element e
    M = (rng.random((U, n)) < p_cover).astype(float)
    # guarantee every element is coverable: assign each empty row a random set
    for e in range(U):
        if M[e].sum() == 0:
            M[e, rng.integers(0, n)] = 1.0
    # guarantee feasibility (union of all sets covers universe) is now ensured
    c = np.ones(n)  # unit cost per set
    cons = [Constraint(M[e].copy(), 1.0, ">=") for e in range(U)]
    return Problem("SC", n, "min", c, cons, seed,
                   meta={"U": U, "p_cover": p_cover})


def make_weighted_set_cover(n: int, seed: int, universe_ratio: float = 1.0,
                            p_cover: float = 0.35) -> Problem:
    """Weighted Set Cover (WSC): random set costs c_j in [1, 20] and covering constraints >= 1.
    Tests penalty normalization under heterogeneous covering costs."""
    rng = np.random.default_rng(seed)
    U = max(2, int(round(universe_ratio * n)))
    M = (rng.random((U, n)) < p_cover).astype(float)
    for e in range(U):
        if M[e].sum() == 0:
            M[e, rng.integers(0, n)] = 1.0
    c = rng.integers(1, 21, size=n).astype(float)
    cons = [Constraint(M[e].copy(), 1.0, ">=") for e in range(U)]
    return Problem("WSC", n, "min", c, cons, seed,
                   meta={"U": U, "p_cover": p_cover, "weighted": True})


def make_vertex_cover(n: int, seed: int, p_edge: float = 0.35) -> Problem:
    """Minimum Vertex Cover (VC): min sum c_u x_u s.t. x_u + x_v >= 1 for each edge (u, v)."""
    rng = np.random.default_rng(seed)
    c = rng.integers(1, 21, size=n).astype(float)
    cons = []
    for u in range(n):
        for v in range(u + 1, n):
            if rng.random() < p_edge:
                a = np.zeros(n, dtype=float)
                a[u] = 1.0
                a[v] = 1.0
                cons.append(Constraint(a, 1.0, ">="))
    if len(cons) == 0:
        a = np.zeros(n, dtype=float)
        a[0] = 1.0
        a[1] = 1.0
        cons.append(Constraint(a, 1.0, ">="))
    return Problem("VC", n, "min", c, cons, seed, meta={"p_edge": p_edge})


GENERATORS = {
    "KP": make_knapsack,
    "MKP": make_mkp,
    "SC": make_set_cover,
    "WSC": make_weighted_set_cover,
    "VC": make_vertex_cover,
}
