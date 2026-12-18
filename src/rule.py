"""Out-of-sample evaluation of the frozen penalty calibration.

All scenarios evaluate on HELD-OUT instances (index >= N_TRAIN) with
parameters fitted on training instances only. Three distinct notions of
transfer are kept separate, as they test different things:

  heldout_family : unseen instances, same generator (within-distribution)
  lofo           : leave-one-family-out within a constraint type; the
                   calibration is refitted without ANY data of the test family
                   (genuine cross-generator transfer)
  cross_solver   : parameters fitted with SA, applied to tabu search and
                   steepest descent
plus a 'global' scenario (one mu per encoding for both constraint types).

Outputs (results/raw/):
  rule_eval.csv          every scenario, with bootstrap 95% CIs on retention
  oracle.csv             per-instance oracle mu at the frozen kappa
  bands.csv              near-optimal mu bands (95% / 99% of the peak)
  kappa_sensitivity.csv  held-out performance of the refitted rule per kappa
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import analysis as A
import config as C


def _eval(test, form, mu, kappa, scenario, label, extra=None):
    orc = A.oracle(test, form, kappa)["oracle_ratio"]
    rec = A.retention(A.values_at(test, form, mu, kappa), orc)
    row = dict(scenario=scenario, formulation=form, test=label, mu_hat=mu,
               kappa=kappa if form == "unbalanced" else np.nan, **rec)
    for d in (1.0, 10.0):
        v = A.values_at(test, form, d, kappa)
        row[f"default{int(d)}_ratio"] = float(v.mean()) if len(v) else np.nan
    if form == "unbalanced":
        jo = A.joint_oracle(test)
        row["joint_oracle_ratio"] = float(jo.mean())
        row["joint_retention"] = rec["rule_ratio"] / float(jo.mean())
    if extra:
        row.update(extra)
    return row


def main():
    df = A.load("main")
    cal = C.load_calibration()
    kap = cal["kappa"]
    train, test = A.train_test(df)
    rows = []

    # ---- held-out instances, per family and per constraint type ------------
    for form in C.FORMS:
        for fam in C.FAMILIES:
            t = test[test.problem == fam]
            rows.append(_eval(t, form, C.mu_hat(cal, form, fam), kap,
                              "heldout_family", fam))
        for ctype, fams in (("packing", C.PACKING), ("covering", C.COVERING)):
            t = test[test.problem.isin(fams)]
            mu = cal["mu"][f"{form}|{ctype}"]
            rows.append(_eval(t, form, mu, kap, "heldout_type", ctype))

    # ---- leave-one-family-out: refit WITHOUT the test family ---------------
    for fam in C.FAMILIES:
        cal_l = A.fit_calibration(train[train.problem != fam])
        t = test[test.problem == fam]
        for form in C.FORMS:
            mu = cal_l["mu"][f"{form}|{C.CTYPE[fam]}"]
            rows.append(_eval(t, form, mu, cal_l["kappa"], "lofo", fam,
                              {"train_families": "+".join(
                                  f for f in C.FAMILIES if f != fam)}))

    # ---- one global mu per encoding (both constraint types) ----------------
    for form in C.FORMS:
        mu = A.fit_mu(train, form, kap)
        for ctype, fams in (("packing", C.PACKING), ("covering", C.COVERING)):
            t = test[test.problem.isin(fams)]
            rows.append(_eval(t, form, mu, kap, "global", ctype))

    # ---- cross-solver: SA-fitted parameters on tabu / steepest descent -----
    try:
        rob = A.load("robust")
    except FileNotFoundError:
        rob = None
    if rob is not None:
        for form in C.FORMS:
            for solver in ["SA", "Tabu", "SD"]:
                for ctype, fams in (("packing", C.PACKING),
                                    ("covering", C.COVERING)):
                    t = rob[(rob.solver == solver) & rob.problem.isin(fams)]
                    mu = cal["mu"][f"{form}|{ctype}"]
                    rows.append(_eval(t, form, mu, kap, "cross_solver",
                                      f"{solver}|{ctype}"))

    out = pd.DataFrame(rows)
    out.to_csv(C.RAW / "rule_eval.csv", index=False)

    # ---- per-instance oracle (all instances) at the frozen kappa -----------
    orc = []
    for form in C.FORMS:
        o = A.oracle(df, form, kap).reset_index()
        o["formulation"] = form
        orc.append(o)
    pd.concat(orc).to_csv(C.RAW / "oracle.csv", index=False)

    # ---- near-optimal bands on held-out instances ---------------------------
    brows = []
    for form in C.FORMS:
        for fam in C.FAMILIES + ["packing", "covering"]:
            sub = (test[test.ctype == fam] if fam in ("packing", "covering")
                   else test[test.problem == fam])
            cv = A.curve(sub, form, kap)
            lo95, hi95, k95 = A.band(cv, 0.95)
            lo99, hi99, k99 = A.band(cv, 0.99)
            brows.append(dict(formulation=form, group=fam,
                              best_mu=float(cv.idxmax()), peak=float(cv.max()),
                              b95_lo=lo95, b95_hi=hi95, b95_n=k95,
                              b99_lo=lo99, b99_hi=hi99, b99_n=k99))
    pd.DataFrame(brows).to_csv(C.RAW / "bands.csv", index=False)

    # ---- kappa sensitivity: refit mu(kappa) on train, score on held-out ----
    krows = []
    for k in sorted(df.kappa.dropna().unique()):
        for ctype, fams in (("packing", C.PACKING), ("covering", C.COVERING)):
            tr = train[train.problem.isin(fams)]
            te = test[test.problem.isin(fams)]
            mu = A.fit_mu(tr, "unbalanced", k)
            rec = A.retention(A.values_at(te, "unbalanced", mu, k),
                              A.joint_oracle(te))
            sel = A.select(te, "unbalanced", k)
            feas = sel[np.isclose(sel.mu, mu)]["feasibility_rate"].mean()
            krows.append(dict(kappa=float(k), h_star=1 / (2 * k), ctype=ctype,
                              mu_hat=mu, rule_ratio=rec["rule_ratio"],
                              joint_oracle_ratio=rec["oracle_ratio"],
                              retention=rec["retention"],
                              ret_lo=rec["ret_lo"], ret_hi=rec["ret_hi"],
                              feasibility=float(feas)))
    pd.DataFrame(krows).to_csv(C.RAW / "kappa_sensitivity.csv", index=False)

    pd.set_option("display.width", 220)
    cols = ["scenario", "formulation", "test", "mu_hat", "kappa", "rule_ratio",
            "oracle_ratio", "retention", "ret_lo", "ret_hi"]
    print(out[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(pd.DataFrame(krows).to_string(index=False,
                                        float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
