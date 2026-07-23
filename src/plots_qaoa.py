"""QAOA figures for the quantum-engineering section (Figs 8-10)."""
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
PT = {"KP": "Knapsack", "MKP": "Multidim. knapsack", "SC": "Set cover"}
FC = {"slack": "#0072B2", "unbalanced": "#D55E00"}
FL = {"slack": "Slack", "unbalanced": "Unbalanced"}
RHO_HAT = {"KP": 0.1, "MKP": 0.1, "SC": 0.5}   # classical packing/covering rho_hat


def _save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)
    print(f"  wrote {name}")


# Fig 8 -- rho_hat transfers from SA to QAOA ---------------------------------
def fig_transfer(df):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7))
    for ax, prob in zip(axes, PROBLEMS):
        d = df[df.problem == prob].groupby("rho")[
            ["sa_expected_ratio", "qaoa_expected_ratio"]].mean()
        # normalize each curve to its own max to compare PEAK LOCATION
        sa = d["sa_expected_ratio"] / d["sa_expected_ratio"].max()
        qa = d["qaoa_expected_ratio"] / d["qaoa_expected_ratio"].max()
        ax.plot(d.index, sa, marker="o", color="#0072B2", label="Classical SA")
        ax.plot(d.index, qa, marker="s", color="#9400D3", label="QAOA ($p{=}2$)")
        ax.axvline(d["sa_expected_ratio"].idxmax(), ls="--", color="#0072B2", alpha=.6)
        ax.axvline(d["qaoa_expected_ratio"].idxmax(), ls="--", color="#9400D3", alpha=.6)
        ax.set_xscale("log"); ax.set_title(PT[prob])
        ax.set_xlabel(r"Penalty multiplier $\rho$")
    axes[0].set_ylabel("Expected ratio (norm.\\ to peak)")
    axes[0].legend(loc="lower center")
    fig.suptitle(r"The classically-fitted penalty $\hat\rho$ transfers to QAOA: "
                 "both optimize in the same band", y=1.03, fontsize=12.5)
    _save(fig, "fig8_qaoa_transfer")


# Fig 9 -- circuit-cost saving (qubits, two-qubit gates, depth) ---------------
def fig_circuit(dc):
    metrics = [("qubits", "Qubits"), ("zz_gates", "Two-qubit gates / layer"),
               ("cost_depth", "Cost-layer depth")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7))
    g = dc.groupby(["problem", "n", "formulation"]).mean(numeric_only=True).reset_index()
    for ax, (col, lab) in zip(axes, metrics):
        for form in ["slack", "unbalanced"]:
            for prob, mk in zip(PROBLEMS, ["o", "s", "^"]):
                d = g[(g.formulation == form) & (g.problem == prob)]
                ax.plot(d.n, d[col], marker=mk, color=FC[form], alpha=0.9,
                        ls="-" if form == "slack" else "--")
        ax.set_xlabel("Problem size $n$"); ax.set_title(lab)
    axes[0].axhspan(30, axes[0].get_ylim()[1], color="grey", alpha=0.08)
    axes[0].text(axes[0].get_xlim()[0] + 1, 32,
                 "exact statevector sim.\\ infeasible", fontsize=7, color="#555")
    axes[0].set_ylabel("Count")
    # custom legend
    from matplotlib.lines import Line2D
    leg = [Line2D([], [], color=FC["slack"], ls="-", label="Slack"),
           Line2D([], [], color=FC["unbalanced"], ls="--", label="Unbalanced"),
           Line2D([], [], color="grey", marker="o", ls="", label="KP"),
           Line2D([], [], color="grey", marker="s", ls="", label="MKP"),
           Line2D([], [], color="grey", marker="^", ls="", label="SC")]
    axes[2].legend(handles=leg, fontsize=8, ncol=1)
    fig.suptitle("Unbalanced penalization cuts qubits, two-qubit gates, and "
                 "circuit depth", y=1.03, fontsize=12.5)
    _save(fig, "fig9_qaoa_circuit")


# Fig 10 -- QAOA quality and P(optimal) vs depth p (KP) -----------------------
def fig_depth(dd):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for form in ["slack", "unbalanced"]:
        g = dd[dd.formulation == form].groupby("p").agg(
            er=("qaoa_expected_ratio", "mean"), er_s=("qaoa_expected_ratio", "std"),
            po=("qaoa_p_optimal", "mean"), po_s=("qaoa_p_optimal", "std"))
        axes[0].errorbar(g.index, g["er"], yerr=g["er_s"], marker="o",
                         color=FC[form], capsize=3, label=FL[form])
        axes[1].errorbar(g.index, g["po"], yerr=g["po_s"], marker="s",
                         color=FC[form], capsize=3, label=FL[form])
    axes[0].set_xlabel("QAOA depth $p$"); axes[0].set_ylabel("Expected approx. ratio")
    axes[0].set_title("Solution quality vs depth"); axes[0].set_xticks([1, 2, 3])
    axes[1].set_xlabel("QAOA depth $p$"); axes[1].set_ylabel("Probability of optimal")
    axes[1].set_title("Probability of optimal vs depth"); axes[1].set_xticks([1, 2, 3])
    axes[0].legend(); axes[1].legend()
    fig.suptitle("QAOA on knapsack: unbalanced gives a higher expected ratio "
                 "at $\\sim$35\\% fewer qubits", y=1.02, fontsize=12)
    _save(fig, "fig10_qaoa_depth")


# Fig 11 -- noise: circuit fidelity and P(optimal) retention vs error rate ----
def fig_noise(dn):
    dn = dn.copy()
    dn["F"] = (1 - dn.eps) ** dn.zz_gates * (1 - dn.eps / 10) ** dn.qubits
    dn = dn[dn.n == dn.n.max()]                       # largest KP (both simulable)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for form in ["slack", "unbalanced"]:
        s = dn[dn.formulation == form]
        gf = s.groupby("eps")["F"].mean()
        axes[0].plot(gf.index, gf.values, marker="o", color=FC[form], label=FL[form])
        ge = s.groupby("eps")["noisy_expected_ratio"].mean()
        axes[1].plot(ge.index, ge.values, marker="s", color=FC[form], label=FL[form])
    axes[0].set_xlabel(r"Two-qubit gate error rate $\varepsilon$")
    axes[0].set_ylabel("Circuit fidelity $F$")
    axes[0].set_title("Surviving signal vs noise")
    axes[0].set_ylim(-0.02, 1.05)
    axes[1].set_xlabel(r"Two-qubit gate error rate $\varepsilon$")
    axes[1].set_ylabel("Noisy expected approx. ratio")
    axes[1].set_title("Solution quality under noise")
    for a in axes:
        a.legend()
    fig.suptitle("Under gate noise, the slack encoding's overhead collapses the "
                 "circuit; unbalanced survives (KP)", y=1.02, fontsize=11.5)
    _save(fig, "fig11_qaoa_noise")


# Fig 12 -- annealing spectral gap: vs penalty, and slack vs unbalanced -------
def fig_gap(dg):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    u = dg[dg.formulation == "unbalanced"]
    for prob, mk in zip(PROBLEMS, ["o", "s", "^"]):
        g = u[u.problem == prob].groupby("rho")["rel_gap"].mean()
        axes[0].plot(g.index, g.values, marker=mk, label=PT[prob])
    axes[0].axvline(0.1, ls="--", color="#444", alpha=.7, label=r"$\hat\rho$ (packing)")
    axes[0].set_xscale("log"); axes[0].set_yscale("log")
    axes[0].set_xlabel(r"Penalty multiplier $\rho$")
    axes[0].set_ylabel(r"Relative spectral gap $\Delta_{\min}/\|H\|$")
    axes[0].set_title("Gap collapses as penalty grows")
    axes[0].legend(fontsize=8)
    k5 = dg[(dg.problem == "KP") & (dg.n == 5)]
    for form in ["slack", "unbalanced"]:
        g = k5[k5.formulation == form].groupby("rho")["rel_gap"].mean()
        axes[1].plot(g.index, g.values, marker="o", color=FC[form], label=FL[form])
    axes[1].set_xscale("log"); axes[1].set_yscale("log")
    axes[1].set_xlabel(r"Penalty multiplier $\rho$")
    axes[1].set_ylabel(r"Relative spectral gap")
    axes[1].set_title("Unbalanced anneals more easily (KP, $n{=}5$)")
    axes[1].legend()
    fig.suptitle("Quantum annealing: smaller normalized penalty and the "
                 "slack-free encoding both enlarge the spectral gap", y=1.02,
                 fontsize=11.5)
    _save(fig, "fig12_spectral_gap")


# Fig 13 -- real IBM hardware vs noiseless prediction ------------------------
def fig_hardware(dh):
    dh = dh.sort_values(["problem", "n"]).reset_index(drop=True)
    labels = [f"{r.problem}\n$n{{=}}{r.n}$" for r in dh.itertuples()]
    x = np.arange(len(dh)); w = 0.36
    backend = dh["backend"].iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    for ax, (col_i, col_h, title) in zip(axes, [
            ("ideal_expected_ratio", "hw_expected_ratio", "Expected approximation ratio"),
            ("ideal_feasibility", "hw_feasibility", "Feasibility probability")]):
        ax.bar(x - w/2, dh[col_i], w, label="Noiseless (statevector)",
               color="#0072B2")
        ax.bar(x + w/2, dh[col_h], w, label=f"IBM {backend}", color="#D55E00")
        ax.set_xticks(x); ax.set_xticklabels(labels)
        ax.set_ylabel(title); ax.set_ylim(0, 1)
        ax.set_title(title)
        ax.legend(fontsize=8)
    fig.suptitle(f"Classically-fitted $\\hat\\rho$ on real gate hardware "
                 f"(IBM {backend}, $p{{=}}2$ QAOA): device tracks the "
                 f"noiseless prediction", y=1.03, fontsize=11.5)
    _save(fig, "fig13_hardware_ibm")


def main():
    if (RAW / "spectral_gap.csv").exists():
        fig_gap(pd.read_csv(RAW / "spectral_gap.csv"))
    if (RAW / "hardware_ibm.csv").exists():
        fig_hardware(pd.read_csv(RAW / "hardware_ibm.csv"))
    fig_transfer(pd.read_csv(RAW / "qaoa_transfer.csv"))
    circ = (pd.read_csv(RAW / "qaoa_scaling.csv")
            if (RAW / "qaoa_scaling.csv").exists()
            else pd.read_csv(RAW / "qaoa_circuit.csv"))
    fig_circuit(circ)
    fig_depth(pd.read_csv(RAW / "qaoa_depth.csv"))
    if (RAW / "qaoa_noise.csv").exists():
        fig_noise(pd.read_csv(RAW / "qaoa_noise.csv"))
    print("QAOA figures done.")


if __name__ == "__main__":
    main()
