"""Classical-study figures (PDF + PNG in results/figures/).

All penalty values shown come from results/raw/calibration.json; nothing is
hard-coded. Run after calibrate.py, rule.py, stats.py, invariance.py and
multiseed_analysis.py.
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import analysis as A
import config as C

mpl.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.family": "serif", "font.serif": ["DejaVu Serif", "Times"],
    "mathtext.fontset": "dejavuserif", "font.size": 10.5,
    "axes.titlesize": 11, "axes.labelsize": 10.5, "legend.fontsize": 8.5,
    "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.8, "lines.markersize": 4.5,
})
FORM_COLORS = {"slack": "#0072B2", "unbalanced": "#D55E00"}
FORM_LABEL = {"slack": "Slack", "unbalanced": "Unbalanced"}
OLD_COLOR = "#7f7f7f"
SIZE_COLORS = {10: "#0072B2", 15: "#009E73", 20: "#E69F00", 25: "#D55E00",
               30: "#CC79A7"}
SHORT = {"KP": "KP", "MKP": "MKP", "SC": "SC", "WSC": "WSC", "VC": "VC"}


def _save(fig, name):
    C.FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(C.FIG / f"{name}.{ext}")
    plt.close(fig)
    print(f"  wrote {name}")


def _row_axes(n=5, h=2.9, sharey=False):
    fig, axes = plt.subplots(1, n, figsize=(2.75 * n, h), sharey=sharey)
    return fig, np.atleast_1d(axes)


# Fig 1 -- joint (mu, kappa) landscape of the unbalanced encoding ------------
def fig_landscape(df, cal):
    u = df[df.formulation == "unbalanced"]
    fig, axes = _row_axes(5, 3.0, sharey=True)
    for ax, fam in zip(axes, C.FAMILIES):
        M = (u[u.problem == fam].pivot_table(index="kappa", columns="mu",
                                             values="expected_ratio",
                                             aggfunc="mean"))
        im = ax.imshow(M.values, origin="lower", aspect="auto", cmap="viridis",
                       vmin=0, vmax=1)
        ax.set_xticks(range(len(M.columns)))
        ax.set_xticklabels([f"{c:g}" for c in M.columns], rotation=90,
                           fontsize=7)
        ax.set_yticks(range(len(M.index)))
        ax.set_yticklabels([f"{k:g}" for k in M.index], fontsize=8)
        ki = list(np.round(M.index, 6)).index(round(cal["kappa"], 6))
        mi = list(np.round(M.columns, 6)).index(
            round(C.mu_hat(cal, "unbalanced", fam), 6))
        ax.scatter([mi], [ki], marker="*", s=140, color="white",
                   edgecolor="black", zorder=5)
        ax.set_title(C.FAMILY_TITLE[fam]); ax.set_xlabel(r"$\mu$")
        ax.grid(False)
    axes[0].set_ylabel(r"$\kappa$ (row-normalized)")
    cb = fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01)
    cb.set_label("Expected approx. ratio")
    _save(fig, "fig1_mu_kappa_landscape")


# Fig 2 -- expected ratio vs mu: slack, unbalanced (kappa_hat), kappa=0.03 ---
def fig_expected(df, cal):
    fig, axes = _row_axes(5, 3.0)
    for ax, fam in zip(axes, C.FAMILIES):
        d = df[df.problem == fam]
        for form, kap, col, ls, lab in [
                ("slack", None, FORM_COLORS["slack"], "-", "Slack"),
                ("unbalanced", cal["kappa"], FORM_COLORS["unbalanced"], "-",
                 rf"Unbalanced, $\kappa={cal['kappa']:g}$"),
                ("unbalanced", 0.03, OLD_COLOR, "--",
                 r"Unbalanced, $\kappa=0.03$")]:
            s = A.select(d, form, kap)
            g = s.groupby("mu")["expected_ratio"].agg(["mean", "std", "count"])
            se = g["std"] / np.sqrt(g["count"])
            ax.plot(g.index, g["mean"], ls=ls, marker="o", color=col, label=lab)
            ax.fill_between(g.index, g["mean"] - se, g["mean"] + se, color=col,
                            alpha=0.15)
        for form in C.FORMS:
            ax.axvline(C.mu_hat(cal, form, fam), color=FORM_COLORS[form],
                       ls=":", lw=1.2)
        ax.set_xscale("log"); ax.set_ylim(0, 1.02)
        ax.set_title(C.FAMILY_TITLE[fam]); ax.set_xlabel(r"$\mu$")
    axes[0].set_ylabel("Expected approx. ratio")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1),
               frameon=False)
    _save(fig, "fig2_expected_ratio")


# Fig 3 -- per-instance oracle mu* (frozen kappa) ---------------------------
def fig_oracle(oracle, cal):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    rng = np.random.default_rng(0)
    for ax, form in zip(axes, C.FORMS):
        d = oracle[oracle.formulation == form]
        for i, fam in enumerate(C.FAMILIES):
            v = d[d.problem == fam]["oracle_mu"].to_numpy()
            jit = i + (rng.random(len(v)) - 0.5) * 0.4
            ax.scatter(jit, v * np.exp((rng.random(len(v)) - 0.5) * 0.25),
                       s=9, alpha=0.35, color=FORM_COLORS[form])
            ax.hlines(C.mu_hat(cal, form, fam), i - 0.3, i + 0.3, color="k",
                      lw=2)
        ax.set_yscale("log"); ax.set_xticks(range(5))
        ax.set_xticklabels([SHORT[f] for f in C.FAMILIES])
        ax.set_title(f"{FORM_LABEL[form]}")
        ax.axvline(1.5, color="grey", lw=0.8, ls="--")
    axes[0].set_ylabel(r"Per-instance oracle $\mu^\star$")
    _save(fig, "fig3_oracle_mu")


# Fig 4 -- held-out retention per family ------------------------------------
def fig_heldout(rule_eval):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    x = np.arange(5); w = 0.2
    for ax, form in zip(axes, C.FORMS):
        h = (rule_eval[(rule_eval.scenario == "heldout_family")
                       & (rule_eval.formulation == form)]
             .set_index("test").loc[C.FAMILIES])
        lo = (rule_eval[(rule_eval.scenario == "lofo")
                        & (rule_eval.formulation == form)]
              .set_index("test").loc[C.FAMILIES])
        ax.bar(x - 1.5 * w, h.oracle_ratio, w, color="#444",
               label=r"Oracle $\mu^\star$")
        ax.bar(x - 0.5 * w, h.rule_ratio, w, color="#009E73",
               yerr=[h.rule_ratio - h.rule_lo, h.rule_hi - h.rule_ratio],
               capsize=2, label=r"Frozen $\hat\mu$ (held-out)")
        ax.bar(x + 0.5 * w, lo.rule_ratio, w, color="#56B4E9",
               yerr=[lo.rule_ratio - lo.rule_lo, lo.rule_hi - lo.rule_ratio],
               capsize=2, label="Leave-family-out")
        ax.bar(x + 1.5 * w, h.default1_ratio, w, color="#E69F00",
               label=r"Uncalibrated $\mu=1$")
        ax.set_xticks(x); ax.set_xticklabels([SHORT[f] for f in C.FAMILIES])
        ax.set_title(FORM_LABEL[form]); ax.set_ylim(0, 1.05)
        ax.grid(axis="x", alpha=0)
    axes[0].set_ylabel("Expected approx. ratio")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.1),
               frameon=False)
    _save(fig, "fig4_heldout")


# Fig 5 -- cross-solver retention --------------------------------------------
def fig_cross_solver(rule_eval):
    cs = rule_eval[rule_eval.scenario == "cross_solver"].copy()
    cs[["solver", "ctype"]] = cs["test"].str.split("|", expand=True)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True)
    solvers = ["SA", "Tabu", "SD"]
    x = np.arange(3); w = 0.36
    for ax, ct in zip(axes, ["packing", "covering"]):
        for j, form in enumerate(C.FORMS):
            d = cs[(cs.formulation == form) & (cs.ctype == ct)].set_index(
                "solver").loc[solvers]
            ax.bar(x + (j - 0.5) * w, 100 * d.retention, w,
                   yerr=[100 * (d.retention - d.ret_lo),
                         100 * (d.ret_hi - d.retention)], capsize=2,
                   color=FORM_COLORS[form], label=FORM_LABEL[form])
        ax.axhline(100, ls=":", color="grey")
        ax.set_xticks(x); ax.set_xticklabels(solvers); ax.set_ylim(0, 110)
        ax.set_title(ct.capitalize()); ax.grid(axis="x", alpha=0)
    axes[0].set_ylabel("Retention of oracle (%)")
    axes[0].legend(loc="lower left")
    _save(fig, "fig6_cross_solver")


# Fig 6 -- encoding comparison (held-out, frozen) ---------------------------
def fig_formulation(sf, varc):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    x = np.arange(5); w = 0.27
    cal_ = sf[sf.regime == "calibrated"].set_index("problem").loc[C.FAMILIES]
    old = sf[sf.regime == "kappa0.03"].set_index("problem").loc[C.FAMILIES]
    axes[0].bar(x - w, cal_.slack_mean, w, color=FORM_COLORS["slack"],
                yerr=[cal_.slack_mean - cal_.slack_lo,
                      cal_.slack_hi - cal_.slack_mean], capsize=2,
                label="Slack")
    axes[0].bar(x, cal_.unb_mean, w, color=FORM_COLORS["unbalanced"],
                yerr=[cal_.unb_mean - cal_.unb_lo, cal_.unb_hi - cal_.unb_mean],
                capsize=2, label=r"Unbalanced, $\hat\kappa$")
    axes[0].bar(x + w, old.unb_mean, w, color=OLD_COLOR,
                yerr=[old.unb_mean - old.unb_lo, old.unb_hi - old.unb_mean],
                capsize=2, label=r"Unbalanced, $\kappa=0.03$")
    for i, f in enumerate(C.FAMILIES):
        p = cal_.loc[f, "wilcoxon_p"]
        star = ("***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 0.05
                else "ns")
        axes[0].text(i - w / 2, max(cal_.loc[f, "slack_hi"],
                                    cal_.loc[f, "unb_hi"]) + 0.02, star,
                     ha="center", fontsize=9)
    axes[0].set_xticks(x); axes[0].set_xticklabels(C.FAMILIES)
    axes[0].set_ylabel("Held-out expected ratio"); axes[0].set_ylim(0, 1.12)
    axes[0].legend(fontsize=7.5, ncol=3, loc="upper center",
                   bbox_to_anchor=(0.5, -0.1), frameon=False)
    axes[0].grid(axis="x", alpha=0)
    vc = varc.set_index("problem").loc[C.FAMILIES]
    axes[1].bar(x - 0.18, vc.slack_vars, 0.36, color=FORM_COLORS["slack"],
                label="Slack")
    axes[1].bar(x + 0.18, vc.unb_vars, 0.36, color=FORM_COLORS["unbalanced"],
                label="Unbalanced")
    for i, f in enumerate(C.FAMILIES):
        axes[1].text(i, vc.loc[f, "slack_vars"] * 1.03,
                     f"$-{vc.loc[f, 'reduction_pct']:.0f}\\%$", ha="center",
                     fontsize=8)
    axes[1].set_xticks(x); axes[1].set_xticklabels(C.FAMILIES)
    axes[1].set_ylabel("QUBO variables (mean)"); axes[1].legend()
    axes[1].grid(axis="x", alpha=0)
    _save(fig, "fig5_encoding_comparison")


# Fig 7 -- representation invariance ----------------------------------------
def fig_invariance(inv):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, form in zip(axes, C.FORMS):
        for ct, mk in (("packing", "o"), ("covering", "s")):
            for norm, ls, col in (("objective", "--", OLD_COLOR),
                                  ("row", "-", FORM_COLORS[form])):
                d = inv[(inv.formulation == form) & (inv.ctype == ct)
                        & (inv.normalization == norm)].sort_values("t")
                ax.plot(d.t, d.mu_hat, ls=ls, marker=mk, color=col,
                        label=f"{ct}, {'row' if norm == 'row' else 'objective only'}")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xticks([1, 2, 5, 10]); ax.set_xticklabels(["1", "2", "5", "10"])
        ax.set_xlabel(r"Row rescaling $t$ ($a,b\mapsto ta,tb$)")
        ax.set_title(FORM_LABEL[form])
    axes[0].set_ylabel(r"Fitted $\hat\mu$")
    axes[1].legend(fontsize=7.5)
    _save(fig, "figS1_invariance")


def main():
    df = A.load("main")
    cal = C.load_calibration()
    print("Generating classical figures...")
    fig_landscape(df, cal)
    fig_expected(df, cal)
    fig_oracle(A.load("oracle"), cal)
    re = A.load("rule_eval")
    fig_heldout(re)
    if (re.scenario == "cross_solver").any():
        fig_cross_solver(re)
    fig_formulation(A.load("stats_formulation"), A.load("stats_varcount"))
    inv = C.RAW / "invariance_summary.csv"
    if inv.exists():
        s = pd.read_csv(inv)
        fig_invariance(s[s.ctype.isin(["packing", "covering"])])
    print("Done.")


if __name__ == "__main__":
    main()
