"""Single source of truth for the experimental design.

Every experiment script imports its grids, families, seeds and the frozen
calibration from here, so no penalty value is ever hard-coded downstream.

Penalty parameterization (row-normalized, see qubo.py):
    normalized residual   h~_k(x) = (b_k - a_k.x) / s_k     (packing, <=)
                          h~_k(x) = (a_k.x - b_k) / s_k     (covering, >=)
    row scale             s_k = ||a_k||_inf
    unbalanced penalty    lambda1 * (kappa * h~^2 - h~),  lambda1 = mu * c_max
    slack penalty         B * ((a.x +/- S - b) / s_k)^2,   B = mu * c_max
Both mu and kappa are dimensionless and invariant under positive rescaling of
the objective and of every constraint row.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw"
FIG = ROOT / "results" / "figures"
MANUSCRIPT = ROOT / "manuscript"
CALIBRATION = RAW / "calibration.json"

# ---- problem families ------------------------------------------------------
PACKING = ["KP", "MKP"]
COVERING = ["SC", "WSC", "VC"]
FAMILIES = PACKING + COVERING
CTYPE = {**{p: "packing" for p in PACKING}, **{p: "covering" for p in COVERING}}
FAMILY_TITLE = {"KP": "Knapsack", "MKP": "Multidim. knapsack",
                "SC": "Set cover", "WSC": "Weighted set cover",
                "VC": "Vertex cover"}
FORMS = ["slack", "unbalanced"]

# ---- main grid -------------------------------------------------------------
SIZES = [10, 15, 20, 25, 30]
N_INSTANCES = 20
N_TRAIN = 10                 # instances 0..9 train, 10..19 held out
NUM_READS = 100
# dimensionless penalty multiplier mu (log-spaced, 1-2-5)
MUS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0,
       100.0, 200.0]
# dimensionless stabilizer kappa (row-normalized units). 0.03 is the value
# used, in raw units, by the earlier objective-only formulation.
KAPPAS = [0.03, 0.1, 0.3, 0.5, 1.0, 2.0]
# a-priori default: the penalty minimum h~* = 1/(2 kappa) sits one row-scale
# unit inside the feasible boundary (overridden by the frozen calibration).
KAPPA_DEFAULT = 0.5
BASE_SEED = 7_000_000


def hash_str(s: str) -> int:
    return sum((i + 1) * ord(ch) for i, ch in enumerate(s))


def instance_seed(problem: str, n: int, k: int, base: int = BASE_SEED) -> int:
    return (base + 1009 * hash_str(problem) + 1000 * n + k) % (2 ** 31)


def make_instance(problem: str, n: int, k: int, base: int = BASE_SEED):
    import problems as P
    seed = instance_seed(problem, n, k, base)
    return P.GENERATORS[problem](n, seed), seed


# ---- frozen calibration ----------------------------------------------------
def load_calibration() -> dict:
    """Return the calibration fitted on training instances by calibrate.py.

    Keys: kappa (global), mu[(form, ctype)] -> mu_hat.
    """
    if not CALIBRATION.exists():
        raise FileNotFoundError(
            "results/raw/calibration.json missing: run src/calibrate.py first")
    with open(CALIBRATION) as f:
        return json.load(f)


def mu_hat(cal: dict, form: str, problem: str) -> float:
    return float(cal["mu"][f"{form}|{CTYPE[problem]}"])
