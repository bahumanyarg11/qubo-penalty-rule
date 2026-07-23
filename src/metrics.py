"""Evaluation metrics, orientation-aware for max and min problems."""
from __future__ import annotations

import numpy as np

from problems import Problem


def approx_ratio(prob: Problem, value: float, opt: float) -> float:
    """In [0,1]; 1 = optimal. Orientation-aware (max vs min)."""
    if prob.sense == "max":
        return value / opt if opt > 0 else np.nan
    # minimization: smaller is better, opt <= value
    return opt / value if value > 0 else np.nan


def evaluate(prob: Problem, sampleset, labels, opt: float) -> dict:
    """Reduce a sampleset to feasibility/quality metrics for this instance."""
    var_index = {v: k for k, v in enumerate(sampleset.variables)}
    feas_flags, feas_ratios, exp_scores = [], [], []
    best_ratio = 0.0
    found = False
    for sample, occ in zip(sampleset.record.sample,
                           sampleset.record.num_occurrences):
        x = np.array([sample[var_index[l]] for l in labels])
        feasible = prob.is_feasible(x)
        r = approx_ratio(prob, prob.objective(x), opt) if feasible else 0.0
        for _ in range(int(occ)):
            feas_flags.append(feasible)
            exp_scores.append(r if feasible else 0.0)
            if feasible:
                feas_ratios.append(r)
        if feasible:
            found = True
            best_ratio = max(best_ratio, r)
    return {
        "feasibility_rate": float(np.mean(feas_flags)) if feas_flags else 0.0,
        "expected_ratio": float(np.mean(exp_scores)) if exp_scores else 0.0,
        "best_ratio": best_ratio if found else np.nan,
        "found_feasible": found,
    }


def bootstrap_ci(values, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    """Percentile bootstrap CI for the mean."""
    values = np.asarray([v for v in values if np.isfinite(v)])
    if values.size == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, values.size, size=(n_boot, values.size))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(values.mean()), float(lo), float(hi)
