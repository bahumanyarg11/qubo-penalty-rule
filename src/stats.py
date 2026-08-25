"""Statistical comparison of formulations with significance and effect sizes.

For each problem, compares the unbalanced vs slack formulation at each one's
fitted multiplier rho_hat, paired by instance:
  * Wilcoxon signed-rank test (paired, non-parametric)
  * Cliff's delta effect size
  * bootstrap 95% CIs of the mean expected_ratio
Also reports the QUBO variable-count reduction of unbalanced vs slack.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from rule import fit_constant, load, ratio_at

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw"
PROBLEMS = ["KP", "MKP", "SC"]


def cliffs_delta(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    gt = sum((x > b).sum() for x in a)
    lt = sum((x < b).sum() for x in a)
    return (gt - lt) / (len(a) * len(b))


def delta_label(d: float) -> str:
    ad = abs(d)
    return ("negligible" if ad < 0.147 else "small" if ad < 0.33
            else "medium" if ad < 0.474 else "large")


def boot_ci(x, n=5000, seed=0):
    x = np.asarray([v for v in x if np.isfinite(v)])
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return x.mean(), np.quantile(m, 0.025), np.quantile(m, 0.975)


def main():
    df = load("main")
    # Strict out-of-sample protocol (Reviewer 1 Major Concern 6):
    # Fit coefficients ONLY on training instances (index < 10), freeze them,
    # and evaluate on the held-out test instances (index >= 10).
    train_df = df[df.instance < 10]
    test_df = df[df.instance >= 10]

    rho_slack = fit_constant(train_df, "slack")
    rho_unb = fit_constant(train_df, "unbalanced")

    rows, var_rows = [], []
    for prob in PROBLEMS:
        d = test_df[test_df.problem == prob]
        s = ratio_at(d, "slack", rho_slack)
        u = ratio_at(d, "unbalanced", rho_unb)
        idx = s.index.intersection(u.index)
        s, u = s.loc[idx].to_numpy(), u.loc[idx].to_numpy()
        try:
            w_stat, p = stats.wilcoxon(u, s)
        except ValueError:
            w_stat, p = np.nan, np.nan
        d_eff = cliffs_delta(u, s)
        sm, slo, shi = boot_ci(s)
        um, ulo, uhi = boot_ci(u)
        rows.append({
            "problem": prob, "n_pairs": len(idx),
            "slack_mean": sm, "slack_ci": f"[{slo:.3f},{shi:.3f}]",
            "unb_mean": um, "unb_ci": f"[{ulo:.3f},{uhi:.3f}]",
            "improve_pts": um - sm,
            "wilcoxon_p": p, "cliffs_delta": d_eff,
            "effect": delta_label(d_eff),
        })
        # variable counts
        vc = d.groupby("formulation")["num_vars"].mean()
        var_rows.append({"problem": prob,
                         "slack_vars": vc["slack"], "unb_vars": vc["unbalanced"],
                         "reduction_pct": 100 * (vc["slack"] - vc["unbalanced"]) / vc["slack"]})

    res = pd.DataFrame(rows)
    varc = pd.DataFrame(var_rows)
    res.to_csv(RAW / "stats_formulation.csv", index=False)
    varc.to_csv(RAW / "stats_varcount.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"rho_hat(slack)={rho_slack:g}  rho_hat(unbalanced)={rho_unb:g}\n")
    print("Formulation comparison (unbalanced vs slack, paired by instance):")
    print(res.to_string(index=False))
    print("\nQUBO variable-count reduction (unbalanced vs slack):")
    print(varc.to_string(index=False))


if __name__ == "__main__":
    main()
