"""Per-type constant vs a learned per-instance multiplier predictor.

A gradient-boosted regressor is trained on TRAINING instances to predict the
per-instance oracle log10 mu* (at the frozen kappa) from instance features
(size, number of constraints, tightness, objective-coefficient dispersion,
constraint sense). On HELD-OUT instances we compare the expected ratio at
  oracle mu*, the calibrated constant mu_hat (per type), the ML prediction
  (snapped to the nearest grid value), and an uncalibrated mu = 1.
This baseline is a supervised feature-to-penalty regressor; it is not the
instance-wise cross-entropy search of Roch et al. (2020).

Output: results/raw/ml_baseline.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor

import analysis as A
import config as C

FEATS = ["feat_n", "feat_m_constraints", "feat_tightness", "feat_coeff_cv",
         "feat_sense_min"]


def main():
    df = A.load("main")
    cal = C.load_calibration()
    kap = cal["kappa"]
    grid = np.array(C.MUS)
    rows = []
    for form in C.FORMS:
        d = A.select(df, form, kap)
        feats = d.groupby(A.KEYS)[FEATS].first()
        orc = A.oracle(df, form, kap).join(feats)
        orc["log_mu"] = np.log10(orc["oracle_mu"])
        tr = orc[orc.index.get_level_values("instance") < C.N_TRAIN]
        te = orc[orc.index.get_level_values("instance") >= C.N_TRAIN]
        reg = GradientBoostingRegressor(n_estimators=300, max_depth=2,
                                        learning_rate=0.05, random_state=0)
        reg.fit(tr[FEATS], tr["log_mu"])
        pred = 10 ** reg.predict(te[FEATS])
        snapped = grid[np.argmin(np.abs(np.log10(grid)[None, :]
                                        - np.log10(pred)[:, None]), axis=1)]
        val = d.set_index(A.KEYS + ["mu"])["expected_ratio"]
        ml = np.array([val.loc[(*k, m)] for k, m in zip(te.index, snapped)])
        const = np.array([val.loc[(*k, C.mu_hat(cal, form, k[0]))]
                          for k in te.index])
        one = np.array([val.loc[(*k, 1.0)] for k in te.index])
        try:
            p = float(stats.wilcoxon(const, ml).pvalue)
        except ValueError:
            p = np.nan
        cm, clo, chi = A.boot_mean(const)
        mm, mlo, mhi = A.boot_mean(ml)
        rows.append({"formulation": form, "n_test": len(te),
                     "oracle": float(te["oracle_ratio"].mean()),
                     "constant": cm, "constant_lo": clo, "constant_hi": chi,
                     "ml": mm, "ml_lo": mlo, "ml_hi": mhi,
                     "default1": float(one.mean()), "wilcoxon_p": p,
                     "ml_exact_hits": float(np.mean(np.isclose(
                         snapped, te["oracle_mu"].to_numpy())))})
    out = pd.DataFrame(rows)
    out.to_csv(C.RAW / "ml_baseline.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
