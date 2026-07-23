"""The normalized penalty-selection rule, fitted and validated out-of-sample.

Contribution: instead of per-instance tuning or machine-learned penalty
predictors, we show that a *single* normalized multiplier rho_hat (per
formulation) -- i.e. set the penalty to rho_hat * c_max -- recovers almost all
of the per-instance oracle performance, and transfers to:
  * unseen problem classes        (leave-one-problem-out, LOPO)
  * unseen solvers                (fit on SA, test on Tabu and SD)
across all instance sizes, beating the textbook rho=1 and large-penalty
rules of thumb.

Outputs:
  results/raw/oracle.csv   -- per-instance oracle rho* and oracle ratio
  results/raw/rule_eval.csv-- retention/gap for every validation scenario
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw"
PROBLEMS = ["KP", "MKP", "SC"]
FORMS = ["slack", "unbalanced"]


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(RAW / f"{name}.csv")


def per_instance_oracle(df: pd.DataFrame) -> pd.DataFrame:
    """For each (problem,n,instance,formulation,solver): rho maximizing
    expected_ratio (the per-instance oracle), and that ratio."""
    keys = ["problem", "n", "instance", "formulation", "solver"]
    rows = []
    for key, g in df.groupby(keys):
        best = g.loc[g["expected_ratio"].idxmax()]
        rows.append(dict(zip(keys, key),
                         oracle_rho=best["rho"],
                         oracle_ratio=best["expected_ratio"]))
    return pd.DataFrame(rows)


def fit_constant(train: pd.DataFrame, formulation: str) -> float:
    """Single rho_hat = grid value maximizing mean expected_ratio on train."""
    sub = train[train.formulation == formulation]
    g = sub.groupby("rho")["expected_ratio"].mean()
    return float(g.idxmax())


def ratio_at(df: pd.DataFrame, formulation: str, rho: float) -> pd.Series:
    """Per-instance expected_ratio at the grid rho closest to `rho`."""
    sub = df[df.formulation == formulation].copy()
    grid = np.sort(sub["rho"].unique())
    chosen = grid[np.argmin(np.abs(grid - rho))]
    return sub[sub.rho == chosen].set_index(
        ["problem", "n", "instance", "solver"])["expected_ratio"]


def retention(rule_vals: pd.Series, oracle_vals: pd.Series) -> dict:
    idx = rule_vals.index.intersection(oracle_vals.index)
    r, o = rule_vals.loc[idx].to_numpy(), oracle_vals.loc[idx].to_numpy()
    return {
        "rule_ratio": float(np.mean(r)),
        "oracle_ratio": float(np.mean(o)),
        "retention": float(np.mean(r) / np.mean(o)) if np.mean(o) > 0 else np.nan,
        "gap": float(np.mean(o) - np.mean(r)),
        "n_instances": int(len(idx)),
    }


def main():
    main_df = load("main")          # SA, full grid
    robust_df = load("robust")      # SA/Tabu/SD, reduced grid
    oracle = per_instance_oracle(main_df)
    oracle.to_csv(RAW / "oracle.csv", index=False)

    results = []

    # ---- Scenario 1: leave-one-problem-out (generalization to new problem) --
    for form in FORMS:
        for test_prob in PROBLEMS:
            train = main_df[main_df.problem != test_prob]
            test = main_df[main_df.problem == test_prob]
            rho_hat = fit_constant(train, form)
            orc = per_instance_oracle(test)
            orc = orc[orc.formulation == form].set_index(
                ["problem", "n", "instance", "solver"])["oracle_ratio"]
            rule_vals = ratio_at(test, form, rho_hat)
            rec = retention(rule_vals, orc)
            # baselines: textbook rho=1 and large rho=10
            base1 = retention(ratio_at(test, form, 1.0), orc)
            base10 = retention(ratio_at(test, form, 10.0), orc)
            results.append(dict(scenario="LOPO", formulation=form,
                                test=test_prob, rho_hat=rho_hat, **rec,
                                default1_ratio=base1["rule_ratio"],
                                default10_ratio=base10["rule_ratio"]))

    # ---- Scenario 1b: within-constraint-type transfer -----------------------
    # Packing (KP<->MKP) leave-one-out, and covering (SC) self-holdout. This is
    # the per-constraint-type rule: one constant for packing, one for covering.
    PACKING = ["KP", "MKP"]
    for form in FORMS:
        for test_prob in PACKING:
            train = main_df[main_df.problem.isin(
                [p for p in PACKING if p != test_prob])]
            test = main_df[main_df.problem == test_prob]
            rho_hat = fit_constant(train, form)
            orc = per_instance_oracle(test)
            orc = orc[orc.formulation == form].set_index(
                ["problem", "n", "instance", "solver"])["oracle_ratio"]
            rec = retention(ratio_at(test, form, rho_hat), orc)
            results.append(dict(scenario="packing_lopo", formulation=form,
                                test=test_prob, rho_hat=rho_hat, **rec))
        # covering self-holdout (train on half the SC instances)
        sc = main_df[main_df.problem == "SC"]
        rho_hat = fit_constant(sc[sc.instance < 10], form)
        test = sc[sc.instance >= 10]
        orc = per_instance_oracle(test)
        orc = orc[orc.formulation == form].set_index(
            ["problem", "n", "instance", "solver"])["oracle_ratio"]
        rec = retention(ratio_at(test, form, rho_hat), orc)
        results.append(dict(scenario="covering_holdout", formulation=form,
                            test="SC", rho_hat=rho_hat, **rec))

    # ---- Scenario 1c: per-constraint-type holdout (the recommended rule) ----
    # One constant per type, fit on half the instances (pooled within type),
    # tested on the other half across all sizes and problems of that type.
    TYPES = {"packing": ["KP", "MKP"], "covering": ["SC"]}
    for form in FORMS:
        for tname, probs in TYPES.items():
            d = main_df[main_df.problem.isin(probs)]
            rho_hat = fit_constant(d[d.instance < 10], form)
            test = d[d.instance >= 10]
            orc = per_instance_oracle(test)
            orc = orc[orc.formulation == form].set_index(
                ["problem", "n", "instance", "solver"])["oracle_ratio"]
            rec = retention(ratio_at(test, form, rho_hat), orc)
            base1 = retention(ratio_at(test, form, 1.0), orc)
            base10 = retention(ratio_at(test, form, 10.0), orc)
            results.append(dict(scenario="type_holdout", formulation=form,
                                test=tname, rho_hat=rho_hat, **rec,
                                default1_ratio=base1["rule_ratio"],
                                default10_ratio=base10["rule_ratio"]))

    # ---- Scenario 2: cross-solver transfer (fit on SA, test on Tabu/SD) -----
    sa = robust_df[robust_df.solver == "SA"]
    for form in FORMS:
        rho_hat = fit_constant(sa, form)
        for solver in ["SA", "Tabu", "SD"]:
            test = robust_df[robust_df.solver == solver]
            orc = per_instance_oracle(test)
            orc = orc[orc.formulation == form].set_index(
                ["problem", "n", "instance", "solver"])["oracle_ratio"]
            rule_vals = ratio_at(test, form, rho_hat)
            rec = retention(rule_vals, orc)
            results.append(dict(scenario="cross_solver", formulation=form,
                                test=solver, rho_hat=rho_hat, **rec))

    # ---- Scenario 3: global single constant (all data, train/test split) ----
    for form in FORMS:
        train = main_df[main_df.instance < 10]
        test = main_df[main_df.instance >= 10]
        rho_hat = fit_constant(train, form)
        orc = per_instance_oracle(test)
        orc = orc[orc.formulation == form].set_index(
            ["problem", "n", "instance", "solver"])["oracle_ratio"]
        rec = retention(ratio_at(test, form, rho_hat), orc)
        base1 = retention(ratio_at(test, form, 1.0), orc)
        results.append(dict(scenario="holdout", formulation=form, test="all",
                            rho_hat=rho_hat, **rec,
                            default1_ratio=base1["rule_ratio"]))

    out = pd.DataFrame(results)
    out.to_csv(RAW / "rule_eval.csv", index=False)
    pd.set_option("display.width", 160)
    print("\n=== Penalty-rule validation ===")
    print(out.to_string(index=False))

    print("\nFitted universal multipliers (train on all main data):")
    for form in FORMS:
        print(f"  {form:11s} rho_hat = {fit_constant(main_df, form):g}")
    print("\nOracle rho* stability (median per problem x formulation):")
    piv = oracle.pivot_table(index="problem", columns="formulation",
                             values="oracle_rho", aggfunc="median")
    print(piv.to_string())


if __name__ == "__main__":
    main()
