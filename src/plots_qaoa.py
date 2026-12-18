"""Quantum-side figures: QAOA transfer, logical resources, depth, noise,
annealing gap at a fixed energy budget, and the IBM hardware sweep."""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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
FC = {"slack": "#0072B2", "unbalanced": "#D55E00"}
FL = {"slack": "Slack", "unbalanced": "Unbalanced"}
FAM_COLOR = {"KP": "#0072B2", "MKP": "#009E73", "SC": "#D55E00",
             "WSC": "#CC79A7", "VC": "#E69F00"}
FAM_MARK = {"KP": "o", "MKP": "s", "SC": "^", "WSC": "v", "VC": "D"}


def _save(fig, name):
    C.FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(C.FIG / f"{name}.{ext}")
    plt.close(fig)
    print(f"  wrote {name}")


def fig_transfer(df, cal):
    fig, axes = plt.subplots(1, 5, figsize=(13.5, 2.9), sharey=True)
    for ax, fam in zip(axes, C.FAMILIES):
        d = df[df.problem == fam].groupby("mu")[
            ["sa_expected_ratio", "qaoa_expected_ratio"]].mean()
        q = d["qaoa_expected_ratio"] / d["qaoa_expected_ratio"].max()
        s = d["sa_expected_ratio"] / d["sa_expected_ratio"].max()
        band = q[q >= 0.95].index
        ax.axvspan(band.min(), band.max(), color=FC["unbalanced"], alpha=0.12,
                   label=r"QAOA $\geq95\%$ band")
        ax.plot(s.index, s, "-o", color="#444", label="SA")
        ax.plot(q.index, q, "-s", color=FC["unbalanced"], label="QAOA $p=2$")
        ax.axvline(C.mu_hat(cal, "unbalanced", fam), ls="--", color="k", lw=1,
                   label=r"frozen $\hat\mu$")
        ax.set_xscale("log"); ax.set_title(C.FAMILY_TITLE[fam])
        ax.set_xlabel(r"$\mu$"); ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("Expected ratio / own peak")
    axes[0].legend(fontsize=7, loc="lower right")
    _save(fig, "fig8_qaoa_transfer")


def fig_circuit(dc):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3))
    for ax, (col, lab) in zip(axes, [("qubits", "Logical qubits"),
                                     ("zz_gates", "Logical ZZ terms / layer"),
                                     ("cost_depth", "Idealized cost-layer depth")]):
        for fam in C.FAMILIES:
            for form, ls in (("slack", "-"), ("unbalanced", "--")):
                g = dc[(dc.problem == fam) & (dc.formulation == form)].groupby(
                    "n")[col].mean()
                ax.plot(g.index, g.values, ls=ls, marker=FAM_MARK[fam],
                        color=FAM_COLOR[fam],
                        label=f"{fam}" if form == "slack" else None)
        ax.set_yscale("log"); ax.set_xlabel("$n$ (decision variables)")
        ax.set_title(lab)
    axes[0].legend(title="solid: slack, dashed: unbalanced", fontsize=7,
                   title_fontsize=7, ncol=2)
    _save(fig, "fig9_logical_resources")


def fig_depth(dd):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, col, lab in zip(axes, ["qaoa_expected_ratio", "qaoa_p_optimal"],
                            ["Expected approx. ratio", "P(optimal)"]):
        for form in C.FORMS:
            g = dd[dd.formulation == form].groupby("p")[col].agg(
                ["mean", "std", "count"])
            q = int(dd[dd.formulation == form].qubits.mean().round())
            ax.errorbar(g.index, g["mean"], yerr=g["std"] / np.sqrt(g["count"]),
                        marker="o", capsize=3, color=FC[form],
                        label=f"{FL[form]} (~{q} qubits)")
        ax.set_xticks([1, 2, 3]); ax.set_xlabel("QAOA depth $p$")
        ax.set_ylabel(lab)
    axes[0].legend()
    _save(fig, "fig10_qaoa_depth")


def fig_noise(dn):
    d = dn[dn.n == dn.n.max()].copy()
    d["F"] = (1 - d.eps) ** d.zz_gates * (1 - d.eps / 10) ** d.qubits
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for form in C.FORMS:
        g = d[d.formulation == form].groupby("eps")[["F", "noisy_expected_ratio"]].mean()
        axes[0].plot(g.index, g["F"], "-o", color=FC[form], label=FL[form])
        axes[1].plot(g.index, g["noisy_expected_ratio"], "-o", color=FC[form],
                     label=FL[form])
    axes[0].set_ylabel("Modeled survival factor $(1-\\lambda)$")
    axes[1].set_ylabel("Modeled noisy expected ratio")
    for ax in axes:
        ax.set_xlabel(r"Two-qubit error rate $\varepsilon$")
    axes[0].legend()
    _save(fig, "fig11_qaoa_noise")


def fig_gap(dg, cal):
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.3))
    u = dg[dg.formulation == "unbalanced"]
    for fam in C.FAMILIES:
        g = u[(u.problem == fam) & ~((u.problem == "KP") & (u.n == 5))]
        g = g.groupby("mu")["gap_refined"].mean()
        axes[0].plot(g.index, g.values, "-", marker=FAM_MARK[fam],
                     color=FAM_COLOR[fam], label=fam)
    axes[0].set_xscale("log"); axes[0].set_yscale("log")
    axes[0].set_xlabel(r"$\mu$")
    axes[0].set_ylabel(r"$\Delta_{\min}$ at unit energy budget")
    axes[0].legend(fontsize=7, ncol=2)
    k5 = dg[(dg.problem == "KP") & (dg.n == 5)]
    for form in C.FORMS:
        g = k5[k5.formulation == form].groupby("mu")["gap_refined"].mean()
        axes[1].plot(g.index, g.values, "-o", color=FC[form],
                     label=f"{FL[form]} ({int(k5[k5.formulation == form].qubits.mean())} q)")
    axes[1].set_xscale("log"); axes[1].set_yscale("log")
    axes[1].set_xlabel(r"$\mu$"); axes[1].set_title("KP, $n=5$")
    axes[1].legend(fontsize=7.5)
    grids = [21, 51, 101, 201]
    err = [100 * ((dg[f"gap_grid{k}"] / dg["gap_refined"]) - 1).max()
           for k in grids]
    med = [100 * ((dg[f"gap_grid{k}"] / dg["gap_refined"]) - 1).median()
           for k in grids]
    axes[2].plot(grids, err, "-o", color="#444", label="max over runs")
    axes[2].plot(grids, med, "--s", color="#999", label="median")
    axes[2].set_yscale("symlog", linthresh=0.01)
    axes[2].set_xlabel("$s$-grid points")
    axes[2].set_ylabel(r"Overestimate of $\Delta_{\min}$ (%)")
    axes[2].set_title("Grid convergence"); axes[2].legend(fontsize=7.5)
    _save(fig, "fig12_spectral_gap")


def fig_hardware(dh):
    insts = list(dict.fromkeys(zip(dh.problem, dh.n)))
    fig, axes = plt.subplots(1, len(insts), figsize=(2.3 * len(insts), 2.9),
                             sharey=True)
    for ax, (fam, n) in zip(np.atleast_1d(axes), insts):
        d = dh[(dh.problem == fam) & (dh.n == n)].sort_values("factor")
        ax.plot(d.factor, d.ideal_expected_ratio, "-o", color="#0072B2",
                label="noiseless")
        ax.plot(d.factor, d.hw_expected_ratio, "-s", color="#D55E00",
                label="ibm_fez noise model")
        ax.axvline(1.0, ls="--", color="k", lw=1)
        ax.set_xscale("log", base=2)
        ax.set_xticks([0.25, 0.5, 1, 2, 4])
        ax.set_xticklabels(["1/4", "1/2", "1", "2", "4"])
        ax.set_title(f"{fam}, $n={n}$"); ax.set_xlabel(r"$\mu/\hat\mu$")
    np.atleast_1d(axes)[0].set_ylabel("Expected approx. ratio")
    np.atleast_1d(axes)[0].legend(fontsize=7)
    _save(fig, "fig13_hardware_ibm")


def main():
    cal = C.load_calibration()
    raw = C.RAW
    if (raw / "qaoa_transfer.csv").exists():
        fig_transfer(pd.read_csv(raw / "qaoa_transfer.csv"), cal)
    if (raw / "qaoa_scaling.csv").exists():
        fig_circuit(pd.read_csv(raw / "qaoa_scaling.csv"))
    if (raw / "qaoa_depth.csv").exists():
        fig_depth(pd.read_csv(raw / "qaoa_depth.csv"))
    if (raw / "qaoa_noise.csv").exists():
        fig_noise(pd.read_csv(raw / "qaoa_noise.csv"))
    if (raw / "spectral_gap.csv").exists():
        fig_gap(pd.read_csv(raw / "spectral_gap.csv"), cal)
    hw_file = (raw / "hardware_ibm.csv" if (raw / "hardware_ibm.csv").exists()
               else raw / "hardware_fakefez_sweep.csv")
    if hw_file.exists():
        hw = pd.read_csv(hw_file)
        if "factor" in hw.columns:
            fig_hardware(hw)
    print("QAOA figures done.")


if __name__ == "__main__":
    main()
