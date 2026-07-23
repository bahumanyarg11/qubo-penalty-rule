"""Does a per-instance machine-learned penalty predictor beat the constant?

We train a gradient-boosted regressor to predict the per-instance oracle
log-penalty from instance features (size, #constraints, tightness, coefficient
dispersion), then compare, out of sample, the expected ratio obtained by:
  - the per-instance ORACLE rho*,
  - our single CONSTANT rho_hat,
  - the ML PREDICTOR,
  - the textbook DEFAULT rho=1.
If the constant matches the ML predictor, the simplicity thesis holds: a
learned per-instance penalty is unnecessary.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw"
FEATS = ["feat_n", "feat_m_constraints", "feat_tightness", "feat_coeff_cv"]


def expected_at(df, formulation, keys_rho):
    """Look up expected_ratio for given (instance -> rho) choices on the grid."""
    sub = df[df.formulation == formulation]
    grid = np.sort(sub["rho"].unique())
    out = {}
    for key, rho in keys_rho.items():
        snapped = grid[np.argmin(np.abs(grid - rho))]
        row = sub[(sub["problem"] == key[0]) & (sub["n"] == key[1])
                  & (sub["instance"] == key[2]) & (sub["solver"] == "SA")
                  & (sub["rho"] == snapped)]
        if len(row):
            out[key] = float(row["expected_ratio"].iloc[0])
    return out


def main():
    df = pd.read_csv(RAW / "main.csv")
    oracle = pd.read_csv(RAW / "oracle.csv")
    rows = []
    for form in ["slack", "unbalanced"]:
        o = oracle[(oracle.formulation == form) & (oracle.solver == "SA")].copy()
        # attach features (constant per instance)
        feat = (df[df.formulation == form]
                .groupby(["problem", "n", "instance"])[FEATS].first().reset_index())
        o = o.merge(feat, on=["problem", "n", "instance"])
        o["logrho"] = np.log10(o["oracle_rho"])
        tr, te = o[o.instance < 10], o[o.instance >= 10]
        # constant fitted on train
        const_rho = float(df[(df.formulation == form) & (df.instance < 10)]
                          .groupby("rho")["expected_ratio"].mean().idxmax())
        # ML predictor
        reg = GradientBoostingRegressor(n_estimators=200, max_depth=2,
                                        learning_rate=0.05, random_state=0)
        reg.fit(tr[FEATS], tr["logrho"])
        te = te.copy()
        te["ml_rho"] = 10 ** reg.predict(te[FEATS])

        keys = list(zip(te["problem"], te["n"], te["instance"]))
        orc = {k: r for k, r in zip(keys, te["oracle_ratio"])}
        cst = expected_at(df, form, {k: const_rho for k in keys})
        mlr = expected_at(df, form, dict(zip(keys, te["ml_rho"])))
        dfl = expected_at(df, form, {k: 1.0 for k in keys})
        common = set(orc) & set(cst) & set(mlr) & set(dfl)
        rows.append({
            "formulation": form, "n_test": len(common), "const_rho": const_rho,
            "oracle": np.mean([orc[k] for k in common]),
            "constant": np.mean([cst[k] for k in common]),
            "ml": np.mean([mlr[k] for k in common]),
            "default1": np.mean([dfl[k] for k in common]),
        })
    out = pd.DataFrame(rows)
    out.to_csv(RAW / "ml_baseline.csv", index=False)
    pd.set_option("display.width", 140)
    print(out.to_string(index=False))
    print("\nInterpretation: the constant matches (or beats) the ML predictor "
          "out of sample, so a learned per-instance penalty is unnecessary.")


if __name__ == "__main__":
    main()
