"""Held-out comparison of the two encodings, per family, with frozen parameters.

For every family the slack encoding at its calibrated mu_hat is compared with
the unbalanced encoding at its calibrated (mu_hat, kappa_hat), paired by
held-out instance: paired Wilcoxon signed-rank test, Cliff's delta, bootstrap
95% CIs. The same comparison is repeated with the unbalanced stabilizer at
kappa = 0.03 (refitting mu on training data at that kappa), which reproduces
the regime of the earlier objective-only formulation.

Outputs: results/raw/stats_formulation.csv, results/raw/stats_varcount.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

import analysis as A
import config as C


def compare(test, fam, mu_s, mu_u, kappa):
    d = test[test.problem == fam]
    s = A.values_at(d, "slack", mu_s)
    u = A.values_at(d, "unbalanced", mu_u, kappa)
    idx = s.index.intersection(u.index)
    s, u = s.loc[idx].to_numpy(), u.loc[idx].to_numpy()
    try:
        p = float(stats.wilcoxon(u, s).pvalue)
    except ValueError:
        p = np.nan
    dl = A.cliffs_delta(u, s)
    sm, slo, shi = A.boot_mean(s)
    um, ulo, uhi = A.boot_mean(u)
    fs = A.select(d, "slack")
    fu = A.select(d, "unbalanced", kappa)
    return dict(problem=fam, ctype=C.CTYPE[fam], kappa=kappa, n_pairs=len(idx),
                slack_mu=mu_s, unb_mu=mu_u,
                slack_mean=sm, slack_lo=slo, slack_hi=shi,
                unb_mean=um, unb_lo=ulo, unb_hi=uhi, improve_pts=um - sm,
                slack_feas=float(fs[np.isclose(fs.mu, mu_s)].feasibility_rate.mean()),
                unb_feas=float(fu[np.isclose(fu.mu, mu_u)].feasibility_rate.mean()),
                wilcoxon_p=p, cliffs_delta=dl, effect=A.delta_label(dl))


def main():
    df = A.load("main")
    cal = C.load_calibration()
    train, test = A.train_test(df)
    rows = []
    for fam in C.FAMILIES:
        rows.append(dict(regime="calibrated", **compare(
            test, fam, C.mu_hat(cal, "slack", fam),
            C.mu_hat(cal, "unbalanced", fam), cal["kappa"])))
    # earlier regime: kappa = 0.03, mu refitted per type on train at that kappa
    for fam in C.FAMILIES:
        tr = train[train.ctype == C.CTYPE[fam]]
        mu_old = A.fit_mu(tr, "unbalanced", 0.03)
        rows.append(dict(regime="kappa0.03", **compare(
            test, fam, C.mu_hat(cal, "slack", fam), mu_old, 0.03)))
    # pooled over all families (calibrated)
    s_all, u_all = [], []
    for fam in C.FAMILIES:
        d = test[test.problem == fam]
        s = A.values_at(d, "slack", C.mu_hat(cal, "slack", fam))
        u = A.values_at(d, "unbalanced", C.mu_hat(cal, "unbalanced", fam),
                        cal["kappa"])
        idx = s.index.intersection(u.index)
        s_all += list(s.loc[idx]); u_all += list(u.loc[idx])
    p = float(stats.wilcoxon(u_all, s_all).pvalue)
    dl = A.cliffs_delta(u_all, s_all)
    rows.append(dict(regime="calibrated", problem="All", ctype="all",
                     kappa=cal["kappa"], n_pairs=len(s_all),
                     slack_mean=float(np.mean(s_all)),
                     unb_mean=float(np.mean(u_all)),
                     improve_pts=float(np.mean(u_all) - np.mean(s_all)),
                     wilcoxon_p=p, cliffs_delta=dl, effect=A.delta_label(dl)))
    res = pd.DataFrame(rows)
    res.to_csv(C.RAW / "stats_formulation.csv", index=False)

    var_rows = []
    for fam in C.FAMILIES:
        d = df[df.problem == fam]
        vc = d.groupby("formulation")["num_vars"].mean()
        var_rows.append({"problem": fam, "slack_vars": vc["slack"],
                         "unb_vars": vc["unbalanced"],
                         "reduction_pct": 100 * (vc["slack"] - vc["unbalanced"])
                         / vc["slack"]})
    pd.DataFrame(var_rows).to_csv(C.RAW / "stats_varcount.csv", index=False)
    pd.set_option("display.width", 240)
    print(res.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    print(pd.DataFrame(var_rows).to_string(index=False))


if __name__ == "__main__":
    main()
