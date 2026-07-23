"""Publication-quality figures for the penalty-rule study.

Reads the CSVs in results/raw/ and writes PDF+PNG to results/figures/.
Run after sweep.py, rule.py and stats.py.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw"
FIG = ROOT / "results" / "figures"

mpl.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.family": "serif", "font.serif": ["DejaVu Serif", "Times"],
    "mathtext.fontset": "dejavuserif", "font.size": 11,
    "axes.titlesize": 12, "axes.labelsize": 11.5, "legend.fontsize": 9,
    "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
    "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2.0, "lines.markersize": 5.5,
})

PROBLEMS = ["KP", "MKP", "SC"]
PROB_TITLE = {"KP": "Knapsack", "MKP": "Multidim. knapsack", "SC": "Set cover"}
SIZE_COLORS = {10: "#0072B2", 15: "#009E73", 20: "#E69F00",
               25: "#D55E00", 30: "#CC79A7"}
FORM_COLORS = {"slack": "#0072B2", "unbalanced": "#D55E00"}
FORM_LABEL = {"slack": "Slack", "unbalanced": "Unbalanced"}
MARK = {10: "o", 15: "s", 20: "^", 25: "D", 30: "v"}


def _save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)
    print(f"  wrote {name}")


def load(name):
    return pd.read_csv(RAW / f"{name}.csv")


# Fig 1 -- feasibility transition per problem (unbalanced), curves per size ---
def fig_feasibility(df):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, prob in zip(axes, PROBLEMS):
        d = df[(df.problem == prob) & (df.formulation == "unbalanced")
               & (df.solver == "SA")]
        for n in sorted(d.n.unique()):
            g = d[d.n == n].groupby("rho")["feasibility_rate"].agg(["mean", "std"])
            ax.errorbar(g.index, g["mean"], yerr=g["std"], capsize=2,
                        marker=MARK[n], color=SIZE_COLORS[n], label=f"n={n}")
        ax.set_xscale("log"); ax.set_ylim(-0.02, 1.05)
        ax.set_title(PROB_TITLE[prob]); ax.set_xlabel(r"$\rho$")
        ax.axhline(0.5, ls=":", color="grey", lw=1)
    axes[0].set_ylabel("Feasibility rate")
    axes[2].legend(ncol=2, fontsize=8, title="Size")
    fig.suptitle("Feasibility transition (unbalanced formulation)", y=1.02, fontsize=13)
    _save(fig, "fig1_feasibility_transition")


# Fig 2 -- expected-ratio inverted-U per problem, slack vs unbalanced --------
def fig_expected(df):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=False)
    for ax, prob in zip(axes, PROBLEMS):
        for form in ["slack", "unbalanced"]:
            d = df[(df.problem == prob) & (df.formulation == form)
                   & (df.solver == "SA")]
            g = d.groupby("rho")["expected_ratio"].agg(["mean", "std", "count"])
            se = g["std"] / np.sqrt(g["count"])
            ax.plot(g.index, g["mean"], marker="o", color=FORM_COLORS[form],
                    label=FORM_LABEL[form])
            ax.fill_between(g.index, g["mean"] - se, g["mean"] + se,
                            color=FORM_COLORS[form], alpha=0.18)
        ax.set_xscale("log"); ax.set_title(PROB_TITLE[prob])
        ax.set_xlabel(r"Penalty multiplier $\rho$")
    axes[0].set_ylabel("Expected approx. ratio")
    axes[0].legend(loc="lower center")
    fig.suptitle("Feasibility--optimality trade-off across problems", y=1.02, fontsize=13)
    _save(fig, "fig2_expected_ratio")


# Fig 3 -- oracle rho* stability (strip + fitted constant) -------------------
def fig_stability(oracle, rule_eval):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
    for ax, form in zip(axes, ["slack", "unbalanced"]):
        d = oracle[oracle.formulation == form]
        rng = np.random.default_rng(0)
        for i, prob in enumerate(PROBLEMS):
            vals = d[d.problem == prob]["oracle_rho"].to_numpy()
            jit = i + (rng.random(len(vals)) - 0.5) * 0.35
            ax.scatter(jit, vals, s=18, alpha=0.5, color=FORM_COLORS[form])
            ax.scatter([i], [np.median(vals)], s=120, marker="_",
                       color="black", zorder=5, linewidths=2)
        # fitted universal constant
        rh = rule_eval[(rule_eval.scenario == "holdout")
                       & (rule_eval.formulation == form)]["rho_hat"]
        if len(rh):
            ax.axhline(float(rh.iloc[0]), ls="--", color="#444",
                       label=fr"$\hat\rho={float(rh.iloc[0]):g}$")
        ax.set_yscale("log"); ax.set_xticks(range(len(PROBLEMS)))
        ax.set_xticklabels([PROB_TITLE[p] for p in PROBLEMS], rotation=12)
        ax.set_title(f"{FORM_LABEL[form]} formulation")
        ax.set_ylabel(r"Per-instance oracle $\rho^\star$")
        ax.legend()
    fig.suptitle("Oracle penalty is concentrated near a single constant", y=1.02, fontsize=13)
    _save(fig, "fig3_oracle_stability")


# Fig 4 -- per-type holdout rule validation: oracle vs rule vs defaults -------
def fig_rule_validation(rule_eval):
    th = rule_eval[rule_eval.scenario == "type_holdout"]
    types = ["packing", "covering"]
    tlabel = {"packing": "Packing\n(KP, MKP)", "covering": "Covering\n(SC)"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), sharey=True)
    for ax, form in zip(axes, ["slack", "unbalanced"]):
        d = th[th.formulation == form].set_index("test").loc[types]
        x = np.arange(len(types)); w = 0.2
        ax.bar(x - 1.5*w, d["oracle_ratio"], w, label=r"Oracle $\rho^\star$",
               color="#444")
        ax.bar(x - 0.5*w, d["rule_ratio"], w, label=r"Rule $\hat\rho$ (held-out)",
               color="#009E73")
        ax.bar(x + 0.5*w, d["default1_ratio"], w, label=r"Default $\rho=1$",
               color="#E69F00")
        ax.bar(x + 1.5*w, d["default10_ratio"], w, label=r"Large $\rho=10$",
               color="#D55E00")
        for i, t in enumerate(types):
            ax.text(i, d.loc[t, "oracle_ratio"] + 0.015,
                    fr"$\hat\rho={d.loc[t,'rho_hat']:g}$", ha="center", fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels([tlabel[t] for t in types])
        ax.set_title(f"{FORM_LABEL[form]} formulation")
        ax.grid(axis="x", alpha=0)
    axes[0].set_ylabel("Expected approx. ratio")
    axes[0].legend(fontsize=8, loc="upper right")
    fig.suptitle("Per-constraint-type holdout: one constant per type matches the "
                 "oracle and beats rules of thumb", y=1.03, fontsize=12)
    _save(fig, "fig4_rule_validation")


# Fig 5 -- cross-solver retention --------------------------------------------
def fig_cross_solver(rule_eval):
    cs = rule_eval[rule_eval.scenario == "cross_solver"]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    solvers = ["SA", "Tabu", "SD"]
    x = np.arange(len(solvers)); w = 0.36
    for j, form in enumerate(["slack", "unbalanced"]):
        d = cs[cs.formulation == form].set_index("test").loc[solvers]
        ax.bar(x + (j - 0.5) * w, 100 * d["retention"], w,
               color=FORM_COLORS[form], label=FORM_LABEL[form])
    ax.axhline(100, ls=":", color="grey")
    ax.set_xticks(x); ax.set_xticklabels(solvers)
    ax.set_ylim(0, 110)
    ax.set_xlabel("Solver (rule fitted on SA only)")
    ax.set_ylabel("Oracle retention (%)")
    ax.set_title("Penalty rule transfers across solvers")
    ax.legend(); ax.grid(axis="x", alpha=0)
    _save(fig, "fig5_cross_solver")


# Fig 6 -- slack vs unbalanced: quality + QUBO size --------------------------
def fig_formulation(stats_form, varc):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    x = np.arange(len(PROBLEMS)); w = 0.36
    sf = stats_form.set_index("problem").loc[PROBLEMS]
    axes[0].bar(x - w/2, sf["slack_mean"], w, color=FORM_COLORS["slack"],
                label="Slack")
    axes[0].bar(x + w/2, sf["unb_mean"], w, color=FORM_COLORS["unbalanced"],
                label="Unbalanced")
    for i, prob in enumerate(PROBLEMS):
        p = sf.loc[prob, "wilcoxon_p"]
        star = "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 5e-2 else "ns"
        axes[0].text(i, max(sf.loc[prob, "slack_mean"], sf.loc[prob, "unb_mean"]) + 0.02,
                     star, ha="center", fontsize=10)
    axes[0].set_xticks(x); axes[0].set_xticklabels([PROB_TITLE[p] for p in PROBLEMS], rotation=12)
    axes[0].set_ylabel("Expected approx. ratio (at $\\hat\\rho$)")
    axes[0].set_title("Solution quality"); axes[0].legend(); axes[0].grid(axis="x", alpha=0)

    vc = varc.set_index("problem").loc[PROBLEMS]
    axes[1].bar(x - w/2, vc["slack_vars"], w, color=FORM_COLORS["slack"], label="Slack")
    axes[1].bar(x + w/2, vc["unb_vars"], w, color=FORM_COLORS["unbalanced"], label="Unbalanced")
    for i, prob in enumerate(PROBLEMS):
        axes[1].text(i, vc.loc[prob, "slack_vars"] + 0.5,
                     f"$-{vc.loc[prob,'reduction_pct']:.0f}\\%$", ha="center", fontsize=8.5)
    axes[1].set_xticks(x); axes[1].set_xticklabels([PROB_TITLE[p] for p in PROBLEMS], rotation=12)
    axes[1].set_ylabel("QUBO variables (mean)")
    axes[1].set_title("Problem size"); axes[1].legend(); axes[1].grid(axis="x", alpha=0)
    fig.suptitle("Unbalanced penalization: fewer variables, and higher quality "
                 "on packing (slack wins on covering)", y=1.02, fontsize=11.5)
    _save(fig, "fig6_formulation_comparison")


# Fig 7 -- expected-ratio heatmap over (problem,size) x rho (unbalanced) ------
def fig_heatmap(df):
    d = df[(df.formulation == "unbalanced") & (df.solver == "SA")]
    g = d.groupby(["problem", "n", "rho"])["expected_ratio"].mean().reset_index()
    rows = []
    labels = []
    for prob in PROBLEMS:
        for n in sorted(d.n.unique()):
            sub = g[(g.problem == prob) & (g.n == n)].sort_values("rho")
            rows.append(sub.set_index("rho")["expected_ratio"])
            labels.append(f"{prob} n={n}")
    M = pd.concat(rows, axis=1).T
    fig, ax = plt.subplots(figsize=(10, 6.2))
    im = ax.imshow(M.values, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(M.columns)))
    ax.set_xticklabels([f"{c:g}" for c in M.columns], rotation=45)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel(r"Penalty multiplier $\rho$"); ax.set_ylabel("Problem / size")
    cbar = fig.colorbar(im); cbar.set_label("Expected approx. ratio")
    ax.set_title("Expected-ratio landscape (unbalanced, SA)")
    _save(fig, "fig7_landscape_heatmap")


def main():
    df = load("main")
    oracle = load("oracle")
    rule_eval = load("rule_eval")
    stats_form = load("stats_formulation")
    varc = load("stats_varcount")
    print("Generating figures...")
    fig_feasibility(df)
    fig_expected(df)
    fig_stability(oracle, rule_eval)
    fig_rule_validation(rule_eval)
    fig_cross_solver(rule_eval)
    fig_formulation(stats_form, varc)
    fig_heatmap(df)
    print("Done.")


if __name__ == "__main__":
    main()
