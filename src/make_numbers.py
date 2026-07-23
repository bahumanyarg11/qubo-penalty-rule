r"""Emit LaTeX macros and tables from the result CSVs into paper/.

Generates:
  paper/numbers.tex     -- \def macros used inline in the manuscript
  paper/table_rule.tex  -- rule-validation table (retention)
  paper/table_form.tex  -- formulation comparison + variable counts
Keeps the prose numerically consistent with the data with zero manual editing.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw"
PAPER = ROOT / "paper"


def g(df, **kw):
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        m &= (df[k] == v)
    return df[m]


def main():
    rule = pd.read_csv(RAW / "rule_eval.csv")
    form = pd.read_csv(RAW / "stats_formulation.csv")
    varc = pd.read_csv(RAW / "stats_varcount.csv")
    main_df = pd.read_csv(RAW / "main.csv")

    th = g(rule, scenario="type_holdout")
    cs = g(rule, scenario="cross_solver")
    pack_u = g(th, formulation="unbalanced", test="packing").iloc[0]
    cov_s = g(th, formulation="slack", test="covering").iloc[0]
    cross_u = g(cs, formulation="unbalanced")["retention"]

    # per-problem expected ratio at the fitted (packing) rho_hat for unbalanced
    def ratio_at_problem(prob, form_, rho):
        d = g(main_df, problem=prob, formulation=form_)
        grid = np.sort(d["rho"].unique())
        r = grid[np.argmin(np.abs(grid - rho))]
        return d[d.rho == r]["expected_ratio"].mean()

    kp = ratio_at_problem("KP", "unbalanced", 0.1)
    mkp = ratio_at_problem("MKP", "unbalanced", 0.1)
    sc = ratio_at_problem("SC", "slack", 1.0)

    vr = varc["reduction_pct"]
    macros = {
        "rhohatU": "0.1",
        "rhohatS": "1",
        "rhohatPackS": f"{g(th, formulation='slack', test='packing').iloc[0]['rho_hat']:g}",
        "kpRatioU": f"{kp:.2f}",
        "mkpRatioU": f"{mkp:.2f}",
        "scRatioS": f"{sc:.2f}",
        "scRatioU": f"{ratio_at_problem('SC','unbalanced',0.2):.2f}",
        "lopoRetU": f"{pack_u['retention']:.2f}",
        "covRetS": f"{cov_s['retention']:.2f}",
        "crossRetU": f"{cross_u.min():.2f}",
        "crossRetUmax": f"{cross_u.max():.2f}",
        "varRedMin": f"{vr.min():.0f}",
        "varRedMax": f"{vr.max():.0f}",
        "packDefaultOneU": f"{pack_u['default1_ratio']:.2f}",
        "improveKP": f"{g(form, problem='KP').iloc[0]['improve_pts']:.2f}",
        "improveMKP": f"{g(form, problem='MKP').iloc[0]['improve_pts']:.2f}",
    }
    # ---- QAOA macros (if the QAOA experiments have been run) ----
    qt = RAW / "qaoa_transfer.csv"
    if qt.exists():
        t = pd.read_csv(qt)
        c = pd.read_csv(RAW / "qaoa_circuit.csv")
        retentions = []
        for prob in ["KP", "MKP", "SC"]:
            gg = t[t.problem == prob].groupby("rho")["qaoa_expected_ratio"].mean()
            rho_hat = 0.1 if prob in ("KP", "MKP") else 0.5
            retentions.append(gg.loc[rho_hat] / gg.max())
        # resource savings at largest n per problem
        def sav(prob, col):
            nmax = c[c.problem == prob].n.max()
            gg = c[(c.problem == prob) & (c.n == nmax)].groupby("formulation")[col].mean()
            return 100 * (gg["slack"] - gg["unbalanced"]) / gg["slack"]
        qubit_red = [sav(p, "qubits") for p in ["KP", "MKP", "SC"]]
        zz_red = [sav(p, "zz_gates") for p in ["KP", "MKP", "SC"]]
        macros.update({
            "qaoaRetMin": f"{100*min(retentions):.0f}",
            "qaoaQubitMin": f"{min(qubit_red):.0f}",
            "qaoaQubitMax": f"{max(qubit_red):.0f}",
            "qaoaGateMin": f"{min(zz_red):.0f}",
            "qaoaGateMax": f"{max(zz_red):.0f}",
            "mkpSlackQ": f"{c[(c.problem=='MKP')&(c.n==10)].groupby('formulation')['qubits'].mean()['slack']:.0f}",
        })

    # ---- scaling, noise, and ML-baseline macros ----
    sc = RAW / "qaoa_scaling.csv"
    if sc.exists():
        s = pd.read_csv(sc)
        s40 = s[s.n == 40].groupby(["problem", "formulation"])["qubits"].mean()
        macros["scaleSCslackQ"] = f"{s40[('SC','slack')]:.0f}"
        macros["scaleSCred"] = f"{100*(s40[('SC','slack')]-s40[('SC','unbalanced')])/s40[('SC','slack')]:.0f}"
    nz = RAW / "qaoa_noise.csv"
    if nz.exists():
        d = pd.read_csv(nz); d = d[d.n == d.n.max()]
        d["F"] = (1 - d.eps) ** d.zz_gates * (1 - d.eps / 10) ** d.qubits
        f01 = d[d.eps == 0.01].groupby("formulation")["F"].mean()
        macros["noiseFidSlack"] = f"{f01['slack']:.2f}"
        macros["noiseFidUnb"] = f"{f01['unbalanced']:.2f}"
    ml = RAW / "ml_baseline.csv"
    if ml.exists():
        m = pd.read_csv(ml).set_index("formulation").loc["unbalanced"]
        macros["mlConst"] = f"{m['constant']:.3f}"
        macros["mlML"] = f"{m['ml']:.3f}"
    # QAOA significance: paired Wilcoxon (unbalanced vs slack expected ratio)
    qd = RAW / "qaoa_depth.csv"
    if qd.exists():
        from scipy import stats as _st
        d = pd.read_csv(qd)
        piv = d.pivot_table(index=["n", "instance", "p"], columns="formulation",
                            values="qaoa_expected_ratio")
        piv = piv.dropna()
        try:
            _, pw = _st.wilcoxon(piv["unbalanced"], piv["slack"])
            macros["qaoaWilcoxonP"] = ("<10^{-3}" if pw < 1e-3
                                       else f"={pw:.3f}")
        except ValueError:
            pass
    # exact-penalty bound: rho=1 (B=c_max) is the tightened Lucas bound for KP;
    # our rho_hat is well below it.
    macros["boundFactorU"] = "10"   # rho=1 vs rho_hat=0.1 (unbalanced packing)
    # spectral-gap macros
    sg = RAW / "spectral_gap.csv"
    if sg.exists():
        d = pd.read_csv(sg)
        u = d[d.formulation == "unbalanced"]
        gk = u[u.problem == "KP"].groupby("rho")["rel_gap"].mean()
        macros["gapDropU"] = f"{gk.loc[0.1]/gk.loc[1.0]:.0f}"      # rho_hat vs rho=1
        macros["gapCollapse"] = f"{gk.loc[0.02]/gk.loc[5.0]:.0f}"  # full sweep
        k5 = d[(d.problem == "KP") & (d.n == 5)]
        gs = k5[k5.formulation == "slack"]["rel_gap"].mean()
        gu = k5[k5.formulation == "unbalanced"]["rel_gap"].mean()
        macros["gapUnbVsSlack"] = f"{gu/gs:.0f}"

    # ---- library-encoder baseline macros (Ocean add_linear_inequality_...) --
    bl = RAW / "baseline_summary.csv"
    if bl.exists():
        b = pd.read_csv(bl)
        up = b[(b.method == "unbalanced") & (b.ctype == "packing")].iloc[0]
        macros["oceanRuleUnbPack"] = f"{up['rule_ratio']:.2f}"
        macros["oceanTextUnbPack"] = f"{up['textbook1_ratio']:.2f}"
        macros["oceanLargeUnbPack"] = f"{up['large10_ratio']:.2f}"
        macros["oceanRetMin"] = f"{100*b['rule_retention'].min():.0f}"
        macros["oceanRetMax"] = f"{100*b['rule_retention'].max():.0f}"
        macros["oceanRetMean"] = f"{100*b['rule_retention'].mean():.0f}"
        # mean gain (percentage points) of the rule over each heuristic
        macros["oceanGainText"] = f"{100*(b['rule_ratio']-b['textbook1_ratio']).mean():.0f}"
        macros["oceanGainLarge"] = f"{100*(b['rule_ratio']-b['large10_ratio']).mean():.0f}"

    # ---- large-n size-invariance macros (n=40,50) ----
    ln = RAW / "large_n.csv"
    if ln.exists():
        d = pd.read_csv(ln)
        keys = ["problem", "n", "instance"]
        recs = []
        for (prob, n), gg in d.groupby(["problem", "n"]):
            orc = gg.loc[gg.groupby(keys)["expected_ratio"].idxmax()]["expected_ratio"].mean()
            rule = gg[gg.is_rho_hat]["expected_ratio"].mean()
            recs.append({"problem": prob, "n": n, "ret": rule / orc if orc > 0 else np.nan})
        rdf = pd.DataFrame(recs)
        pack = rdf[rdf.problem.isin(["KP", "MKP"])]["ret"]
        macros["largeNPackRetMin"] = f"{100*pack.min():.0f}"
        macros["largeNSCRet"] = f"{100*rdf[(rdf.problem=='SC')&(rdf.n==50)]['ret'].iloc[0]:.0f}"
        macros["largeNmax"] = f"{int(rdf.n.max())}"

    # ---- real IBM hardware macros ----
    hw = RAW / "hardware_ibm.csv"
    if hw.exists():
        d = pd.read_csv(hw)
        macros["ibmBackend"] = str(d["backend"].iloc[0]).replace("_", "\\_")
        macros["ibmShots"] = f"{int(d['shots'].iloc[0])}"
        macros["ibmNproblems"] = f"{len(d)}"
        macros["ibmMaxQubits"] = f"{int(d['qubits'].max())}"
        # best real-hardware feasibility and its instance
        best = d.loc[d["hw_feasibility"].idxmax()]
        macros["ibmBestFeas"] = f"{best['hw_feasibility']:.2f}"
        macros["ibmBestProblem"] = f"{best['problem']} ($n{{=}}{int(best['n'])}$)"
        macros["ibmBestIdealFeas"] = f"{best['ideal_feasibility']:.2f}"
        # mean absolute gap device-vs-ideal (feasibility), Pearson correlation
        gap = float(np.mean(np.abs(d["hw_feasibility"] - d["ideal_feasibility"])))
        macros["ibmMeanFeasGap"] = f"{gap:.2f}"
        if len(d) > 1 and d["ideal_feasibility"].std() > 0:
            r = float(np.corrcoef(d["ideal_feasibility"], d["hw_feasibility"])[0, 1])
            macros["ibmFeasCorr"] = f"{r:.2f}"

    with open(PAPER / "numbers.tex", "w") as f:
        for k, v in macros.items():
            f.write(f"\\def\\{k}{{{v}}}\n")

    # ---- table_baseline.tex (library-encoder baseline) ----
    if bl.exists():
        with open(PAPER / "table_baseline.tex", "w") as f:
            f.write("\\begin{table}[t]\\centering\\small\n")
            f.write("\\caption{The normalized rule improves the \\emph{library's "
                    "own} inequality encoder (Ocean "
                    "\\texttt{add\\_linear\\_inequality\\_constraint}). Mean "
                    "expected ratio when the Lagrange multiplier is set by our "
                    "rule ($\\lambda{=}\\hat\\rho\\,c_{\\max}$) vs.\\ the textbook "
                    "($\\rho{=}1$) and large-penalty ($\\rho{=}10$) heuristics; "
                    "\\emph{Ret.} is rule/oracle.}\\label{tab:baseline}\n")
            f.write("\\begin{tabular}{llccccc}\\toprule\n")
            f.write("Encoding & Type & $\\hat\\rho$ & Rule & $\\rho{=}1$ & "
                    "$\\rho{=}10$ & Ret.\\\\\\midrule\n")
            for _, r in b.iterrows():
                f.write(f"{r['method']} & {r['ctype']} & {r['rho_hat']:g} & "
                        f"\\textbf{{{r['rule_ratio']:.3f}}} & "
                        f"{r['textbook1_ratio']:.3f} & {r['large10_ratio']:.3f} & "
                        f"{100*r['rule_retention']:.0f}\\%\\\\\n")
            f.write("\\bottomrule\\end{tabular}\\end{table}\n")

    # ---- table_rule.tex ----
    rows = []
    for _, r in th.iterrows():
        rows.append((f"Type hold-out ({r['test']})", r["formulation"],
                     f"{r['rho_hat']:g}", f"{r['rule_ratio']:.3f}",
                     f"{r['oracle_ratio']:.3f}", f"{100*r['retention']:.0f}\\%"))
    for _, r in cs.iterrows():
        rows.append((f"Cross-solver ({r['test']})", r["formulation"],
                     f"{r['rho_hat']:g}", f"{r['rule_ratio']:.3f}",
                     f"{r['oracle_ratio']:.3f}", f"{100*r['retention']:.0f}\\%"))
    with open(PAPER / "table_rule.tex", "w") as f:
        f.write("\\begin{table*}[t]\\centering\\small\n")
        f.write("\\caption{Out-of-sample validation of the normalized penalty "
                "rule. \\emph{Retention} is rule/oracle expected ratio. The rule "
                "is fitted where it is not tested.}\\label{tab:rule}\n")
        f.write("\\begin{tabular}{llccccc}\\toprule\n")
        f.write("Scenario & Form. & $\\hat\\rho$ & Rule & Oracle & Retention\\\\\\midrule\n")
        for row in rows:
            f.write(" & ".join(row) + "\\\\\n")
        f.write("\\bottomrule\\end{tabular}\\end{table*}\n")

    # ---- table_form.tex ----
    fm = form.set_index("problem")
    vc = varc.set_index("problem")
    with open(PAPER / "table_form.tex", "w") as f:
        f.write("\\begin{table*}[t]\\centering\\small\n")
        f.write("\\caption{Unbalanced vs.\\ slack at each $\\hat\\rho$ "
                "(paired by instance, $n_{\\text{pairs}}=100$). Expected ratio "
                "(mean), paired Wilcoxon $p$, Cliff's $\\delta$, and QUBO "
                "variable reduction.}\\label{tab:form}\n")
        f.write("\\begin{tabular}{lccccc}\\toprule\n")
        f.write("Problem & Slack & Unbalanced & Wilcoxon $p$ & Cliff's $\\delta$ "
                "& Var.\\ red.\\\\\\midrule\n")
        for prob in ["KP", "MKP", "SC"]:
            r = fm.loc[prob]
            pval = r["wilcoxon_p"]
            ps = f"$<10^{{-15}}$" if pval < 1e-15 else f"{pval:.1e}"
            f.write(f"{prob} & {r['slack_mean']:.3f} & {r['unb_mean']:.3f} & "
                    f"{ps} & {r['cliffs_delta']:.2f} ({r['effect']}) & "
                    f"{vc.loc[prob,'reduction_pct']:.0f}\\%\\\\\n")
        f.write("\\bottomrule\\end{tabular}\\end{table*}\n")

    # ---- table_qaoa.tex (resource savings) ----
    if qt.exists():
        with open(PAPER / "table_qaoa.tex", "w") as f:
            f.write("\\begin{table}[t]\\centering\\small\n")
            f.write("\\caption{QAOA circuit cost of slack vs.\\ unbalanced "
                    "penalization at the largest simulated size per problem: "
                    "qubits, two-qubit ($ZZ$) gates per cost layer, and "
                    "cost-layer depth.}\\label{tab:qaoa}\n")
            f.write("\\begin{tabular}{llccc}\\toprule\n")
            f.write("Problem & Encoding & Qubits & $ZZ$ gates & Depth\\\\\\midrule\n")
            for prob in ["KP", "MKP", "SC"]:
                nmax = c[c.problem == prob].n.max()
                gg = c[(c.problem == prob) & (c.n == nmax)].groupby("formulation")[
                    ["qubits", "zz_gates", "cost_depth"]].mean()
                f.write(f"\\multirow{{2}}{{*}}{{{prob} ($n{{=}}{nmax}$)}} "
                        f"& slack & {gg.loc['slack','qubits']:.0f} & "
                        f"{gg.loc['slack','zz_gates']:.0f} & {gg.loc['slack','cost_depth']:.0f}\\\\\n")
                f.write(f"& unbalanced & {gg.loc['unbalanced','qubits']:.0f} & "
                        f"{gg.loc['unbalanced','zz_gates']:.0f} & {gg.loc['unbalanced','cost_depth']:.0f}\\\\\n")
                f.write("\\midrule\n")
            f.write("\\bottomrule\\end{tabular}\\end{table}\n")

    # ---- table_persize.tex (appendix: expected ratio at rho_hat by size) ----
    def er_at(prob, form_, rho, n):
        d = g(main_df, problem=prob, formulation=form_, n=n)
        if not len(d):
            return float("nan")
        grid = np.sort(d["rho"].unique())
        rr = grid[np.argmin(np.abs(grid - rho))]
        return d[d.rho == rr]["expected_ratio"].mean()
    sizes = sorted(main_df["n"].unique())
    reco = {"KP": ("unbalanced", 0.1), "MKP": ("unbalanced", 0.1),
            "SC": ("slack", 1.0)}
    with open(PAPER / "table_persize.tex", "w") as f:
        f.write("\\begin{table}[t]\\centering\\small\n")
        f.write("\\caption{Expected approximation ratio at the fitted "
                "$\\hat\\rho$ (recommended encoding per type), by problem and "
                "size $n$.}\\label{tab:persize}\n")
        f.write("\\begin{tabular}{l" + "c" * len(sizes) + "}\\toprule\n")
        f.write("Problem & " + " & ".join(f"$n{{=}}{n}$" for n in sizes)
                + "\\\\\\midrule\n")
        for prob in ["KP", "MKP", "SC"]:
            form_, rho = reco[prob]
            vals = " & ".join(f"{er_at(prob, form_, rho, n):.3f}" for n in sizes)
            f.write(f"{prob} ({form_}) & {vals}\\\\\n")
        f.write("\\bottomrule\\end{tabular}\\end{table}\n")

    print("Wrote paper/numbers.tex, table_rule.tex, table_form.tex")
    for k, v in macros.items():
        print(f"  \\{k} = {v}")


if __name__ == "__main__":
    main()
