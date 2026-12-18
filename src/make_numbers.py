r"""Emit every number and table used by the manuscript from the result CSVs.

Writes manuscript/numbers.tex (\newcommand macros) and manuscript/tab_*.tex.
No value in the manuscript is typed by hand: each macro below is computed
from results/raw/*.csv, and the manuscript only references the macros.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import config as C

OUT = C.MANUSCRIPT
M: dict[str, str] = {}


def put(name, value, fmt="{:.2f}"):
    M[name] = value if isinstance(value, str) else fmt.format(value)


def pct(x):
    return f"{100 * x:.0f}"


def g(df, **kw):
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        m &= (df[k] == v).to_numpy()
    return df[m]


def fmt_mu(x):
    return f"{x:g}"


def p_rel(p):
    """p-value as a math relation for inline use: '=0.21', '<10^{-10}'."""
    if not np.isfinite(p):
        return "=\\text{n/a}"
    if p < 1e-10:
        return "<10^{-10}"
    e = int(np.floor(np.log10(p)))
    return f"={p / 10 ** e:.1f}\\times10^{{{e}}}" if p < 1e-3 else f"={p:.3f}"


def p_str(p):
    """p-value for a table cell (math mode, no leading '=')."""
    r = p_rel(p)
    return "$" + (r[1:] if r.startswith("=") else r) + "$"


def write(name, text):
    (OUT / name).write_text(text)
    print(f"  wrote manuscript/{name}")


# ---------------------------------------------------------------------------
def calibration_block():
    cal = C.load_calibration()
    put("kappaHat", fmt_mu(cal["kappa"]))
    put("hStar", fmt_mu(1 / (2 * cal["kappa"])))
    for form, f in (("slack", "S"), ("unbalanced", "U")):
        for ct, t in (("packing", "Pack"), ("covering", "Cov")):
            put(f"mu{f}{t}", fmt_mu(cal["mu"][f"{form}|{ct}"]))
    for ct, t in (("packing", "Pack"), ("covering", "Cov")):
        put(f"jointKappa{t}", fmt_mu(cal["joint"][ct]["kappa"]))
        put(f"jointMu{t}", fmt_mu(cal["joint"][ct]["mu"]))
    put("nMu", str(len(C.MUS))); put("nKappa", str(len(C.KAPPAS)))
    put("muMin", fmt_mu(min(C.MUS))); put("muMax", fmt_mu(max(C.MUS)))
    put("kappaList", ", ".join(fmt_mu(k) for k in C.KAPPAS))
    put("muList", ", ".join(fmt_mu(m) for m in C.MUS))
    put("nTrain", str(C.N_TRAIN)); put("nTest", str(C.N_INSTANCES - C.N_TRAIN))
    main = pd.read_csv(C.RAW / "main.csv")
    put("nSolves", f"{len(main):,}".replace(",", "{,}"))
    return cal


def rule_block(cal):
    re = pd.read_csv(C.RAW / "rule_eval.csv")
    hf = g(re, scenario="heldout_family")
    ht = g(re, scenario="heldout_type")
    lo = g(re, scenario="lofo")
    gl = g(re, scenario="global")
    for form, f in (("slack", "S"), ("unbalanced", "U")):
        for ct, t in (("packing", "Pack"), ("covering", "Cov")):
            r = g(ht, formulation=form, test=ct).iloc[0]
            put(f"ret{f}{t}", pct(r.retention))
            put(f"ret{f}{t}Lo", pct(r.ret_lo)); put(f"ret{f}{t}Hi", pct(r.ret_hi))
            put(f"er{f}{t}", r.rule_ratio)
            r = g(gl, formulation=form, test=ct).iloc[0]
            put(f"glob{f}{t}", pct(r.retention))
        h = g(hf, formulation=form)
        put(f"ret{f}FamMin", pct(h.retention.min()))
        put(f"ret{f}FamMax", pct(h.retention.max()))
        l = g(lo, formulation=form)
        put(f"lofo{f}Min", pct(l.retention.min()))
        put(f"lofo{f}Max", pct(l.retention.max()))
        put(f"globMu{f}", fmt_mu(g(gl, formulation=form).iloc[0].mu_hat))
    u = g(hf, formulation="unbalanced")
    put("jointRetUMin", pct(u.joint_retention.min()))
    put("jointRetUMax", pct(u.joint_retention.max()))
    cs = g(re, scenario="cross_solver")
    if len(cs):
        for form, f in (("slack", "S"), ("unbalanced", "U")):
            c = cs[(cs.formulation == form) & ~cs.test.str.startswith("SA")]
            put(f"cross{f}Min", pct(c.retention.min()))
            put(f"cross{f}Max", pct(c.retention.max()))

    # table: held-out + LOFO per family, both encodings
    rows = []
    for fam in C.FAMILIES:
        cells = [fam, C.CTYPE[fam]]
        for form in C.FORMS:
            h = g(hf, formulation=form, test=fam).iloc[0]
            l = g(lo, formulation=form, test=fam).iloc[0]
            cells += [fmt_mu(h.mu_hat), f"{h.rule_ratio:.3f}",
                      f"{h.oracle_ratio:.3f}",
                      f"{pct(h.retention)} [{pct(h.ret_lo)},{pct(h.ret_hi)}]",
                      f"{pct(l.retention)}"]
        rows.append(" & ".join(cells) + r"\\")
    tex = (r"\begin{table*}[t]\centering\small" "\n"
           r"\caption{Held-out evaluation with the frozen calibration "
           r"($\hat\kappa=" + M["kappaHat"] + r"$). For each family and encoding: "
           r"the per-type $\hat\mu$, the mean held-out expected ratio of the "
           r"frozen rule and of the per-instance oracle (best grid $\mu$), "
           r"retention with a 95\% bootstrap interval, and retention when the "
           r"calibration is refitted without any data from the test family "
           r"(LOFO). " + M["nTest"] + r" held-out instances per size, five sizes.}"
           "\n" r"\label{tab:heldout}" "\n"
           r"\begin{tabular}{ll ccccc ccccc}\toprule" "\n"
           r"& & \multicolumn{5}{c}{Slack} & \multicolumn{5}{c}{Unbalanced}\\"
           r"\cmidrule(lr){3-7}\cmidrule(lr){8-12}" "\n"
           r"Family & Type & $\hat\mu$ & Rule & Oracle & Ret.\ (\%) & LOFO "
           r"& $\hat\mu$ & Rule & Oracle & Ret.\ (\%) & LOFO\\\midrule" "\n"
           + "\n".join(rows) + "\n" r"\bottomrule\end{tabular}\end{table*}" "\n")
    write("tab_heldout.tex", tex)

    if len(cs):
        cs = cs.copy()
        cs[["solver", "ctype"]] = cs.test.str.split("|", expand=True)
        rows = []
        for solver in ["SA", "Tabu", "SD"]:
            cells = [solver]
            for ct in ["packing", "covering"]:
                for form in C.FORMS:
                    r = cs[(cs.solver == solver) & (cs.ctype == ct)
                           & (cs.formulation == form)].iloc[0]
                    cells.append(f"{pct(r.retention)} [{pct(r.ret_lo)},{pct(r.ret_hi)}]")
            rows.append(" & ".join(cells) + r"\\")
        tex = (r"\begin{table}[t]\centering\small" "\n"
               r"\caption{Cross-solver transfer: retention (\%, 95\% bootstrap "
               r"interval) of the SA-calibrated $\hat\mu$ on held-out instances "
               r"solved by each solver, relative to that solver's own "
               r"per-instance oracle.}\label{tab:cross}" "\n"
               r"\begin{tabular}{lcccc}\toprule" "\n"
               r"& \multicolumn{2}{c}{Packing} & \multicolumn{2}{c}{Covering}\\"
               r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}" "\n"
               r"Solver & Slack & Unbal. & Slack & Unbal.\\\midrule" "\n"
               + "\n".join(rows) + "\n" r"\bottomrule\end{tabular}\end{table}" "\n")
        write("tab_cross.tex", tex)


def bands_block():
    b = pd.read_csv(C.RAW / "bands.csv")
    for form, f in (("slack", "S"), ("unbalanced", "U")):
        for ct, t in (("packing", "Pack"), ("covering", "Cov")):
            r = g(b, formulation=form, group=ct).iloc[0]
            put(f"band{f}{t}Lo", fmt_mu(r.b95_lo)); put(f"band{f}{t}Hi", fmt_mu(r.b95_hi))
            put(f"band{f}{t}N", str(int(r.b95_n)))
    v = pd.read_csv(C.RAW / "multiseed_variance.csv")
    for form, f in (("slack", "S"), ("unbalanced", "U")):
        d = g(v, formulation=form)
        put(f"seedShare{f}Min", f"{d.seed_share_pct.min():.0f}")
        put(f"seedShare{f}Max", f"{d.seed_share_pct.max():.0f}")
        put(f"seedStable{f}Min", pct(d.frac_instances_seed_stable.min()))
        put(f"seedStable{f}Max", pct(d.frac_instances_seed_stable.max()))
    rows = []
    mb = pd.read_csv(C.RAW / "multiseed_bands.csv")
    for fam in C.FAMILIES:
        cells = [fam]
        for form in C.FORMS:
            r = g(v, problem=fam, formulation=form).iloc[0]
            bb = g(mb, problem=fam, formulation=form).iloc[0]
            cells += [f"{r.seed_share_pct:.0f}", f"{r.instance_share_pct:.0f}",
                      pct(r.frac_instances_seed_stable),
                      f"[{fmt_mu(bb.b95_lo)}, {fmt_mu(bb.b95_hi)}]",
                      f"{fmt_mu(bb.boot_modal_mu)} ({pct(bb.boot_modal_freq)}\\%)"]
        rows.append(" & ".join(cells) + r"\\")
    tex = (r"\begin{table*}[t]\centering\small" "\n"
           r"\caption{Solver-seed versus instance uncertainty of the oracle "
           r"multiplier (8 SA seeds per instance, $n\in\{10,20\}$, 8 held-out "
           r"instances per size). Seed/Inst.: shares (\%) of "
           r"$\mathrm{Var}(\log_{10}\mu^\star)$ from the law of total "
           r"variance; Stable: share of instances whose argmax is identical for "
           r"all seeds; $\mathcal B_{95}$: multipliers within 95\% of the "
           r"seed-averaged peak; Boot.: modal fitted $\hat\mu$ (and its "
           r"frequency) under 1000 bootstrap resamples of the seeds.}" "\n"
           r"\label{tab:seeds}" "\n"
           r"\begin{tabular}{l ccccc ccccc}\toprule" "\n"
           r"& \multicolumn{5}{c}{Slack} & \multicolumn{5}{c}{Unbalanced}\\"
           r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}" "\n"
           r"Family & Seed & Inst. & Stable & $\mathcal B_{95}$ & Boot. "
           r"& Seed & Inst. & Stable & $\mathcal B_{95}$ & Boot.\\\midrule" "\n"
           + "\n".join(rows) + "\n" r"\bottomrule\end{tabular}\end{table*}" "\n")
    write("tab_seeds.tex", tex)
    rf = C.RAW / "refine.csv"
    if rf.exists():
        d = pd.read_csv(rf)
        d["l2"] = np.round(np.log2(d.rel), 2)
        best = []
        for (form, ct), gg in d.groupby(["formulation", "ctype"]):
            cv = gg.groupby("l2")["expected_ratio"].mean()
            best.append((form, ct, float(cv.idxmax()), cv.max() / cv.loc[0.0]))
        gain = max(b[3] for b in best)
        for form, ct, f_, t_ in (("unbalanced", "packing", "U", "Pack"),
                                 ("unbalanced", "covering", "U", "Cov")):
            gg = d[(d.formulation == form) & (d.ctype == ct)]
            cv = gg.groupby("l2")["expected_ratio"].mean()
            ok = cv[cv >= 0.95 * cv.max()].index
            put(f"refBand{f_}{t_}Lo", f"{2 ** min(ok):.2g}")
            put(f"refBand{f_}{t_}Hi", f"{2 ** max(ok):.2g}")
        put("refineGainMax", f"{100 * (gain - 1):.1f}")
        put("refineShiftMax", f"{max(abs(b[2]) for b in best):g}")


def kappa_block():
    k = pd.read_csv(C.RAW / "kappa_sensitivity.csv")
    rows = []
    for kap in sorted(k.kappa.unique()):
        cells = [fmt_mu(kap), f"{1 / (2 * kap):.3g}"]
        for ct in ["packing", "covering"]:
            r = k[(np.isclose(k.kappa, kap)) & (k.ctype == ct)].iloc[0]
            cells += [fmt_mu(r.mu_hat), f"{r.rule_ratio:.3f}", pct(r.retention),
                      f"{r.feasibility:.2f}"]
        row = " & ".join(cells) + r"\\"
        if np.isclose(kap, C.load_calibration()["kappa"]):
            row = r"\rowstyle " + row
        rows.append(row)
    tex = (r"\begin{table}[t]\centering\small" "\n"
           r"\caption{Joint $(\mu,\kappa)$ dependence of the unbalanced encoding. "
           r"For each stabilizer $\kappa$ (row-normalized units; penalty minimum "
           r"at $\tilde h^\star=1/2\kappa$), $\hat\mu(\kappa)$ is refitted on "
           r"training instances and scored on held-out ones: expected ratio, "
           r"retention of the joint $(\mu,\kappa)$ oracle, and feasibility. The "
           r"frozen $\hat\kappa$ is the bold row.}\label{tab:kappa}" "\n"
           r"\begin{tabular}{cc cccc cccc}\toprule" "\n"
           r"& & \multicolumn{4}{c}{Packing (KP, MKP)} & "
           r"\multicolumn{4}{c}{Covering (SC, WSC, VC)}\\"
           r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}" "\n"
           r"$\kappa$ & $\tilde h^\star$ & $\hat\mu$ & Ratio & Ret.\% & Feas. "
           r"& $\hat\mu$ & Ratio & Ret.\% & Feas.\\\midrule" "\n"
           + "\n".join(rows).replace(r"\rowstyle ", "") + "\n"
           r"\bottomrule\end{tabular}\end{table}" "\n")
    # bold the calibrated row
    kh = fmt_mu(C.load_calibration()["kappa"])
    lines = tex.split("\n")
    for i, ln in enumerate(lines):
        if ln.startswith(f"{kh} & "):
            lines[i] = " & ".join(r"\textbf{" + c.strip() + "}" for c in
                                  ln[:-2].split("&")) + r"\\"
    write("tab_kappa.tex", "\n".join(lines))
    for ct, t in (("packing", "Pack"), ("covering", "Cov")):
        r = k[(np.isclose(k.kappa, 0.03)) & (k.ctype == ct)].iloc[0]
        put(f"oldKappaRet{t}", pct(r.retention))
        put(f"oldKappaER{t}", r.rule_ratio)
        rr = k[(np.isclose(k.kappa, C.load_calibration()["kappa"])) & (k.ctype == ct)].iloc[0]
        put(f"kapRet{t}", pct(rr.retention))


def invariance_block():
    s = pd.read_csv(C.RAW / "invariance_summary.csv")
    rows = []
    drift = {}
    for form in C.FORMS:
        for norm in ["objective", "row"]:
            for ct in ["packing", "covering"]:
                d = g(s, formulation=form, normalization=norm, ctype=ct).sort_values("t")
                vals = d.mu_hat.to_numpy()
                drift[(form, norm, ct)] = vals.max() / vals.min()
                lab = "objective only" if norm == "objective" else r"\textbf{row-normalized}"
                cells = [form if (norm == "objective" and ct == "packing") else "",
                         lab, ct] + [fmt_mu(v) for v in vals]
                rows.append(" & ".join(cells) + r"\\")
            if norm == "objective":
                pass
        rows.append(r"\midrule")
    rows = rows[:-1]
    tex = (r"\begin{table}[t]\centering\small" "\n"
           r"\caption{Fitted $\hat\mu$ when every constraint row is rescaled "
           r"$a_k,b_k\mapsto t a_k,t b_k$ (feasible set unchanged), refitted on "
           r"training instances for each $t$. Objective-only normalization uses "
           r"the raw residual ($\kappa=0.03$ as in the earlier formulation); "
           r"row normalization uses $\tilde h$ and $\hat\kappa$.}"
           r"\label{tab:invariance}" "\n"
           r"\begin{tabular}{lllcccc}\toprule" "\n"
           r"Encoding & Normalization & Type & $t{=}1$ & $t{=}2$ & $t{=}5$ & "
           r"$t{=}10$\\\midrule" "\n" + "\n".join(rows) + "\n"
           r"\bottomrule\end{tabular}\end{table}" "\n")
    write("tab_invariance.tex", tex)
    put("invDriftObj", f"{max(drift[(f, 'objective', c)] for f in C.FORMS for c in ['packing', 'covering']):.0f}")
    fam_drift = []
    for (form, norm, grp), gg in s.groupby(["formulation", "normalization", "ctype"]):
        if norm == "objective" and grp in C.FAMILIES:
            fam_drift.append(gg.mu_hat.max() / gg.mu_hat.min())
    put("invDriftObjFam", f"{max(fam_drift):.0f}")
    put("invDriftRowU", f"{max(drift[('unbalanced', 'row', c)] for c in ['packing', 'covering']):g}")
    put("invDriftRowS", f"{max(drift[('slack', 'row', c)] for c in ['packing', 'covering']):g}")
    fam_s = [gg.mu_hat.max() / gg.mu_hat.min() for (form, norm, grp), gg in
             s.groupby(["formulation", "normalization", "ctype"])
             if form == "slack" and norm == "row" and grp in C.FAMILIES]
    put("invDriftRowSFam", f"{max(fam_s):g}")


def encoding_block():
    sf = pd.read_csv(C.RAW / "stats_formulation.csv")
    vc = pd.read_csv(C.RAW / "stats_varcount.csv").set_index("problem")
    cal_ = g(sf, regime="calibrated")
    old = g(sf, regime="kappa0.03")
    rows = []
    for fam in C.FAMILIES:
        a = g(cal_, problem=fam).iloc[0]
        o = g(old, problem=fam).iloc[0]
        rows.append(" & ".join([
            fam, f"{a.slack_mean:.3f}", f"{a.unb_mean:.3f}",
            f"{a.cliffs_delta:+.2f}", p_str(a.wilcoxon_p),
            f"{o.unb_mean:.3f}", f"{o.cliffs_delta:+.2f}",
            f"{vc.loc[fam, 'reduction_pct']:.0f}"]) + r"\\")
    al = g(cal_, problem="All").iloc[0]
    rows.append(r"\midrule" "\n" + " & ".join([
        "All", f"{al.slack_mean:.3f}", f"{al.unb_mean:.3f}",
        f"{al.cliffs_delta:+.2f}", p_str(al.wilcoxon_p), "", "", ""]) + r"\\")
    tex = (r"\begin{table*}[t]\centering\small" "\n"
           r"\caption{Held-out encoding comparison with all parameters frozen "
           r"before evaluation. Mean expected ratio of slack (at its $\hat\mu$) "
           r"and unbalanced (at $\hat\mu,\hat\kappa$), Cliff's $\delta$ "
           r"(unbalanced vs.\ slack, $\delta>0$ favours unbalanced) and paired "
           r"Wilcoxon $p$ over the " + str(int(al.n_pairs // 5)) +
           r" held-out instances per family. The last three columns repeat the "
           r"comparison with the stabilizer of the earlier formulation, "
           r"$\kappa=0.03$ ($\mu$ refitted on training data), and give the "
           r"variable reduction of the unbalanced encoding.}\label{tab:encoding}" "\n"
           r"\begin{tabular}{l cccc cc c}\toprule" "\n"
           r"& \multicolumn{4}{c}{Calibrated ($\hat\kappa=" + M["kappaHat"] +
           r"$)} & \multicolumn{2}{c}{$\kappa=0.03$} & \\"
           r"\cmidrule(lr){2-5}\cmidrule(lr){6-7}" "\n"
           r"Family & Slack & Unbal. & $\delta$ & $p$ & Unbal. & $\delta$ & "
           r"Var.\ red.\ (\%)\\\midrule" "\n" + "\n".join(rows) + "\n"
           r"\bottomrule\end{tabular}\end{table*}" "\n")
    write("tab_encoding.tex", tex)
    put("varRedMin", f"{vc.reduction_pct.min():.0f}")
    put("varRedMax", f"{vc.reduction_pct.max():.0f}")
    put("encAllSlack", al.slack_mean, "{:.3f}")
    put("encAllUnb", al.unb_mean, "{:.3f}")
    put("encAllDelta", f"{al.cliffs_delta:+.2f}")
    put("encDeltaMin", f"{cal_[cal_.problem != 'All'].cliffs_delta.min():+.2f}")
    put("encDeltaMax", f"{cal_[cal_.problem != 'All'].cliffs_delta.max():+.2f}")
    for fam in C.FAMILIES:
        a = g(cal_, problem=fam).iloc[0]; o = g(old, problem=fam).iloc[0]
        put(f"enc{fam}Slack", a.slack_mean, "{:.2f}")
        put(f"enc{fam}Unb", a.unb_mean, "{:.2f}")
        put(f"enc{fam}Delta", f"{a.cliffs_delta:+.2f}")
        put(f"encOld{fam}Unb", o.unb_mean, "{:.2f}")
        put(f"encOld{fam}Delta", f"{o.cliffs_delta:+.2f}")
        put(f"enc{fam}SlackFeas", a.slack_feas, "{:.2f}")
        put(f"enc{fam}UnbFeas", a.unb_feas, "{:.2f}")


def ml_block():
    m = pd.read_csv(C.RAW / "ml_baseline.csv").set_index("formulation")
    for form, f in (("slack", "S"), ("unbalanced", "U")):
        r = m.loc[form]
        put(f"mlConst{f}", r.constant, "{:.3f}")
        put(f"mlML{f}", r.ml, "{:.3f}")
        put(f"mlOracle{f}", r.oracle, "{:.3f}")
        put(f"mlP{f}", p_rel(r.wilcoxon_p))


def ocean_block():
    b = pd.read_csv(C.RAW / "baseline_summary.csv")
    rows = []
    for _, r in b.iterrows():
        rows.append(" & ".join([r.method, r.ctype, fmt_mu(r.mu_hat),
                                f"\\textbf{{{r.rule_ratio:.3f}}}",
                                f"{r.raw1_ratio:.3f}", f"{r.raw10_ratio:.3f}",
                                f"{r.oracle_ratio:.3f}", pct(r.rule_retention)])
                    + r"\\")
    tex = (r"\begin{table}[t]\centering\small" "\n"
           r"\caption{The frozen calibration inside D-Wave Ocean's own "
           r"inequality encoder (\texttt{add\_linear\_inequality\_constraint}) "
           r"on held-out instances of all five families ($n\le20$). Rule: "
           r"row-normalized multipliers from $(\hat\mu,\hat\kappa)$. Raw "
           r"$c_{\max}$ / $10c_{\max}$: the Lagrange multiplier set to "
           r"$c_{\max}$ or $10c_{\max}$ on the library's raw residual (unbalanced: "
           r"$\lambda_2/\lambda_1=0.03$). Ret.: rule/oracle (\%).}"
           r"\label{tab:ocean}" "\n"
           r"\begin{tabular}{llcccccc}\toprule" "\n"
           r"Enc. & Type & $\hat\mu$ & Rule & Raw $c_{\max}$ & Raw $10c_{\max}$ "
           r"& Oracle & Ret.\\\midrule" "\n" + "\n".join(rows) + "\n"
           r"\bottomrule\end{tabular}\end{table}" "\n")
    write("tab_ocean.tex", tex)
    put("oceanRetMin", pct(b.rule_retention.min()))
    put("oceanRetMax", pct(b.rule_retention.max()))
    put("oceanGainRawOne", f"{100 * (b.rule_ratio - b.raw1_ratio).mean():.0f}")
    put("oceanGainRawTen", f"{100 * (b.rule_ratio - b.raw10_ratio).mean():.0f}")


def large_n_block():
    d = pd.read_csv(C.RAW / "large_n_summary.csv")
    for form, f in (("slack", "S"), ("unbalanced", "U")):
        x = g(d, formulation=form)
        put(f"largeRet{f}Min", pct(x.retention.min()))
        put(f"largeRet{f}Max", pct(x.retention.max()))
        put(f"largeER{f}Min", x.rule_ratio.min())
    put("largeNmax", str(int(d.n.max())))
    for fam in C.FAMILIES:
        x = g(d, problem=fam, formulation="unbalanced")
        put(f"largeRet{fam}Min", pct(x.retention.min()))
        put(f"largeER{fam}Min", x.rule_ratio.min()); put(f"largeER{fam}Max", x.rule_ratio.max())
        y = g(d, problem=fam, formulation="slack")
        put(f"largeERS{fam}Min", y.rule_ratio.min()); put(f"largeERS{fam}Max", y.rule_ratio.max())
    k = C.RAW / "large_n_kappa.csv"
    if k.exists():
        kd = pd.read_csv(k)
        best = (kd.groupby(["problem", "n", "kappa", "mu"])["expected_ratio"].mean()
                  .groupby(["problem", "n", "kappa"]).max())
        for fam in ["SC", "WSC"]:
            for kap, t in ((0.3, "Low"), (1.0, "One")):
                v = [best[(fam, n, kap)] for n in (40, 50)]
                put(f"lk{fam}{t}Min", min(v)); put(f"lk{fam}{t}Max", max(v))


def qaoa_block(cal):
    t = pd.read_csv(C.RAW / "qaoa_transfer.csv")
    rets, inband, widths = [], [], []
    for fam in C.FAMILIES:
        q = t[t.problem == fam].groupby("mu")["qaoa_expected_ratio"].mean()
        mu = C.mu_hat(cal, "unbalanced", fam)
        rets.append(q.loc[mu] / q.max())
        band = q[q >= 0.95 * q.max()].index
        inband.append(band.min() <= mu <= band.max())
        widths.append(len(band))
        put(f"qaoaRet{fam}", pct(q.loc[mu] / q.max()))
        put(f"qaoaArg{fam}", fmt_mu(float(q.idxmax())))
    put("qaoaRetMin", pct(min(rets))); put("qaoaRetMax", pct(max(rets)))
    put("qaoaInBand", str(int(sum(inband))))
    put("qaoaBandMin", str(min(widths))); put("qaoaBandMax", str(max(widths)))
    sc = pd.read_csv(C.RAW / "qaoa_scaling.csv")
    c = sc[sc.n == 10]

    def red(col):
        out = []
        for fam in C.FAMILIES:
            gg = c[c.problem == fam].groupby("formulation")[col].mean()
            out.append(100 * (gg["slack"] - gg["unbalanced"]) / gg["slack"])
        return out
    for col, nm in (("qubits", "Qubit"), ("zz_gates", "Gate"), ("cost_depth", "Depth")):
        r = red(col)
        put(f"qaoa{nm}RedMin", f"{min(r):.0f}"); put(f"qaoa{nm}RedMax", f"{max(r):.0f}")
    s40 = sc[sc.n == 40].groupby(["problem", "formulation"])["qubits"].mean()
    put("scaleVCslackQ", f"{s40[('VC', 'slack')]:.0f}")
    put("scaleSCslackQ", f"{s40[('SC', 'slack')]:.0f}")
    rows = []
    for fam in C.FAMILIES:
        gg = c[c.problem == fam].groupby("formulation")[["qubits", "zz_gates", "cost_depth"]].mean()
        rows.append(" & ".join([fam] + [f"{gg.loc[f, col]:.0f}" for col in
                                       ["qubits", "zz_gates", "cost_depth"]
                                       for f in C.FORMS]) + r"\\")
    tex = (r"\begin{table}[t]\centering\small" "\n"
           r"\caption{Logical QAOA resources at $n=10$ (mean over five "
           r"instances): logical qubits, logical two-qubit ($ZZ$) interactions "
           r"per cost layer, and idealized cost-layer depth (edge colouring of "
           r"the interaction graph). These are not transpiled hardware counts; "
           r"see Table~\ref{tab:hw} for those.}\label{tab:logical}" "\n"
           r"\begin{tabular}{lcccccc}\toprule" "\n"
           r"& \multicolumn{2}{c}{Qubits} & \multicolumn{2}{c}{$ZZ$ terms} & "
           r"\multicolumn{2}{c}{Depth}\\"
           r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}" "\n"
           r"Family & Slack & Unbal. & Slack & Unbal. & Slack & Unbal.\\\midrule" "\n"
           + "\n".join(rows) + "\n" r"\bottomrule\end{tabular}\end{table}" "\n")
    write("tab_logical.tex", tex)
    dd = pd.read_csv(C.RAW / "qaoa_depth.csv")
    from scipy import stats as st
    piv = dd.pivot_table(index=["n", "instance", "p"], columns="formulation",
                         values="qaoa_expected_ratio").dropna()
    put("qaoaDepthP", p_rel(st.wilcoxon(piv["unbalanced"], piv["slack"]).pvalue))
    m = dd.groupby("formulation")["qaoa_expected_ratio"].mean()
    put("qaoaDepthUnb", m["unbalanced"], "{:.3f}"); put("qaoaDepthSlack", m["slack"], "{:.3f}")
    q = dd.groupby("formulation")["qubits"].mean()
    put("qaoaDepthQU", f"{q['unbalanced']:.0f}"); put("qaoaDepthQS", f"{q['slack']:.0f}")
    nz = pd.read_csv(C.RAW / "qaoa_noise.csv")
    nz = nz[nz.n == nz.n.max()].copy()
    nz["F"] = (1 - nz.eps) ** nz.zz_gates * (1 - nz.eps / 10) ** nz.qubits
    f01 = nz[nz.eps == 0.01].groupby("formulation")["F"].mean()
    put("noiseFidSlack", f01["slack"]); put("noiseFidUnb", f01["unbalanced"])
    put("noiseRatio", f01["unbalanced"] / f01["slack"], "{:.1f}")


def gap_block(cal):
    d = pd.read_csv(C.RAW / "spectral_gap.csv")
    u = d[(d.formulation == "unbalanced") & ~((d.problem == "KP") & (d.n == 5))]
    spread, mono = [], []
    for fam in C.FAMILIES:
        gg = u[u.problem == fam].groupby("mu")["gap_refined"].mean()
        spread.append(gg.max() / gg.min())
        if fam != "VC":
            mono.append(gg.iloc[0] / gg.iloc[-1])
    put("gapSpreadMin", f"{min(spread):.1f}"); put("gapSpreadMax", f"{max(spread):.1f}")
    put("gapDropMin", f"{min(mono):.1f}"); put("gapDropMax", f"{max(mono):.1f}")
    vc = u[u.problem == "VC"].groupby("mu")["gap_refined"].mean()
    put("gapVCargmin", fmt_mu(float(vc.idxmin())))
    k5 = d[(d.problem == "KP") & (d.n == 5)]
    gs = k5[k5.formulation == "slack"].groupby("mu")["gap_refined"].mean()
    gu = k5[k5.formulation == "unbalanced"].groupby("mu")["gap_refined"].mean()
    r = gu / gs
    put("gapUnbVsSlackMin", f"{r.min():.1f}"); put("gapUnbVsSlackMax", f"{r.max():.1f}")
    cross = r[r < 1].index
    put("gapCross", fmt_mu(float(cross.min())) if len(cross) else "--")
    put("gapCalRatio", f"{gu.loc[C.mu_hat(cal, 'unbalanced', 'KP')] / gs.loc[C.mu_hat(cal, 'slack', 'KP')]:.1f}")
    conv = {k: ((d[f"gap_grid{k}"] / d.gap_refined) - 1) for k in [21, 101, 201]}
    put("gapConvA", f"{100 * conv[21].max():.0f}")
    put("gapConvB", f"{100 * conv[101].max():.1f}")
    put("gapConvC", f"{100 * conv[201].max():.1f}")


def hardware_block():
    """ibm_fez calibration-snapshot sweep (+ encoding comparison) and the
    earlier real-device run (objective-only Hamiltonian)."""
    import json as _json
    sw = C.RAW / "hardware_fakefez_sweep.csv"
    if sw.exists():
        d = pd.read_csv(sw)
        meta = _json.loads((C.RAW / "hardware_fakefez_meta.json").read_text())
        put("fakeSnapshot", meta["snapshot"][:10])
        put("fakeShots", str(int(d.shots.iloc[0])))
        put("fakeNinst", str(d.groupby(["problem", "n"]).ngroups))
        put("fakeNcirc", str(len(d)))
        put("fakeFactors", ", ".join(f"{f:g}" for f in sorted(d.factor.unique())))
        ret, ret_i = [], []
        for _, gg in d.groupby(["problem", "n"]):
            ret.append(gg[gg.factor == 1.0].hw_expected_ratio.iloc[0] / gg.hw_expected_ratio.max())
            ret_i.append(gg[gg.factor == 1.0].ideal_expected_ratio.iloc[0] / gg.ideal_expected_ratio.max())
        put("fakeRetMin", pct(min(ret))); put("fakeRetIdealMin", pct(min(ret_i)))
        one = d[d.factor == 1.0]
        put("fakeDegMin", pct((one.hw_expected_ratio / one.ideal_expected_ratio).min()))
        put("fakeDegMax", pct((one.hw_expected_ratio / one.ideal_expected_ratio).max()))
        put("physOverLogMin", f"{(one.phys_2q_gates / one.logical_zz).min():.1f}")
        put("physOverLogMax", f"{(one.phys_2q_gates / one.logical_zz).max():.1f}")
        put("fakeTwoqErr", f"{d.median_2q_error.median():.4f}")
        put("fakeRoErr", f"{d.median_readout_error.median():.4f}")
        rows = []
        for _, r_ in one.iterrows():
            rows.append(" & ".join([f"{r_.problem} ($n{{=}}{r_.n}$)", str(int(r_.qubits)),
                                    str(int(r_.logical_zz)), str(int(r_.phys_2q_gates)),
                                    str(int(r_.phys_depth)), str(int(r_.phys_2q_depth)),
                                    f"{r_.ideal_expected_ratio:.3f}",
                                    f"{r_.hw_expected_ratio:.3f}"]) + r"\\")
        enc = pd.read_csv(C.RAW / "hardware_fakefez_encoding.csv")
        rows.append(r"\midrule")
        for _, r_ in enc.sort_values(["instance", "formulation"]).iterrows():
            rows.append(" & ".join([f"KP ($n{{=}}5$, \\#{int(r_.instance)}) {r_.formulation[:5]}.",
                                    str(int(r_.qubits)), str(int(r_.logical_zz)),
                                    str(int(r_.phys_2q_gates)), str(int(r_.phys_depth)),
                                    str(int(r_.phys_2q_depth)),
                                    f"{r_.ideal_expected_ratio:.3f}",
                                    f"{r_.hw_expected_ratio:.3f}"]) + r"\\")
        es = enc[enc.formulation == "slack"]; eu = enc[enc.formulation == "unbalanced"]
        put("encPhysSlackMin", str(int(es.phys_2q_gates.min())))
        put("encPhysSlackMax", str(int(es.phys_2q_gates.max())))
        put("encPhysUnb", str(int(eu.phys_2q_gates.median())))
        put("encNoisySlack", es.hw_expected_ratio.mean(), "{:.3f}")
        put("encNoisyUnb", eu.hw_expected_ratio.mean(), "{:.3f}")
        put("encKeepSlack", pct((es.hw_expected_ratio / es.ideal_expected_ratio).mean()))
        put("encKeepUnb", pct((eu.hw_expected_ratio / eu.ideal_expected_ratio).mean()))
        tex = (r"\begin{table}[t]\centering\small" "\n"
               r"\caption{Physical cost and device-model performance on the "
               r"\texttt{ibm\_fez} calibration snapshot (" + M["fakeSnapshot"] +
               r"). Circuits ($p=2$) are transpiled to the heavy-hex CZ-native "
               r"device (optimization level 3, fixed seed) and sampled "
               r"(" + M["fakeShots"] + r" shots) with the backend's noise model. "
               r"Top: unbalanced circuits at the frozen $\hat\mu$. Bottom: slack "
               r"versus unbalanced at their own calibrated $\hat\mu$. Log.\ $ZZ$: "
               r"logical interactions; Phys.\ 2q: native two-qubit gates after "
               r"routing.}\label{tab:hw}" "\n"
               r"\begin{tabular}{lccccccc}\toprule" "\n"
               r"Circuit & Qubits & Log.\ $ZZ$ & Phys.\ 2q & Depth & 2q depth & "
               r"Ideal & Noisy\\\midrule" "\n" + "\n".join(rows) + "\n"
               r"\bottomrule\end{tabular}\end{table}" "\n")
        write("tab_hw.tex", tex)
    v1 = C.RAW / "hardware_ibm_v1_objective_only.csv"
    if v1.exists():
        import problems as P_
        d = pd.read_csv(v1)
        put("ibmBackend", str(d.backend.iloc[0]).replace("_", r"\_"))
        put("ibmShots", str(int(d.shots.iloc[0])))
        put("ibmNinst", str(len(d)))
        put("ibmMaxQubits", str(int(d.qubits.max())))
        put("ibmCorr", float(np.corrcoef(d.ideal_feasibility, d.hw_feasibility)[0, 1]))
        put("ibmFeasGap", float(np.mean(np.abs(d.ideal_feasibility - d.hw_feasibility))))
        put("ibmERGap", float(np.mean(d.ideal_expected_ratio - d.hw_expected_ratio)))
        mus, kaps = [], []
        for _, r_ in d.iterrows():
            inst = P_.GENERATORS[r_.problem](int(r_.n), 9_100_000 + 1000 * int(r_.n))
            for con in inst.constraints:
                mus.append(r_.rho_hat * con.scale); kaps.append(0.03 * con.scale)
        put("ibmEqMuMin", fmt_mu(min(mus))); put("ibmEqMuMax", fmt_mu(max(mus)))
        put("ibmEqKapMin", f"{min(kaps):.2f}"); put("ibmEqKapMax", f"{max(kaps):.2f}")


def ground_state_block():
    p = C.RAW / "ground_state.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    c = d[d.setting == "calibrated"].groupby("problem")[["gs_feasible", "gs_optimal", "gs_ratio"]].mean()
    o = d[d.setting == "kappa0.03"].groupby("problem")[["gs_feasible", "gs_optimal", "gs_ratio"]].mean()
    put("gsFeasMin", pct(c.gs_feasible.min()))
    put("gsOptMin", pct(c.gs_optimal.min())); put("gsOptMax", pct(c.gs_optimal.max()))
    for fam in C.FAMILIES:
        put(f"gsOpt{fam}", pct(c.loc[fam, "gs_optimal"]))
        put(f"gsRatio{fam}", c.loc[fam, "gs_ratio"])
    put("gsRatioMin", c.gs_ratio.min()); put("gsRatioMax", c.gs_ratio.max())
    put("gsOldOptMax", pct(o.gs_optimal.max()))
    put("gsOldRatioMin", o.gs_ratio.min()); put("gsOldRatioMax", o.gs_ratio.max())


def persize_block(cal):
    df = pd.read_csv(C.RAW / "main.csv")
    te = df[df.instance >= C.N_TRAIN]
    rows = []
    for form in C.FORMS:
        for fam in C.FAMILIES:
            d = te[(te.problem == fam) & (te.formulation == form)]
            if form == "unbalanced":
                d = d[np.isclose(d.kappa, cal["kappa"])]
            d = d[np.isclose(d.mu, C.mu_hat(cal, form, fam))]
            vals = d.groupby("n")["expected_ratio"].mean()
            rows.append(" & ".join([fam, form] + [f"{v:.3f}" for v in vals]) + r"\\")
        rows.append(r"\midrule")
    rows = rows[:-1]
    sizes = " & ".join(f"$n{{=}}{n}$" for n in C.SIZES)
    tex = (r"\begin{table}[t]\centering\small" "\n"
           r"\caption{Held-out expected ratio at the frozen calibration, by "
           r"family, encoding and size.}\label{tab:persize}" "\n"
           r"\begin{tabular}{ll" + "c" * len(C.SIZES) + r"}\toprule" "\n"
           r"Family & Encoding & " + sizes + r"\\\midrule" "\n"
           + "\n".join(rows) + "\n" r"\bottomrule\end{tabular}\end{table}" "\n")
    write("tab_persize.tex", tex)


def main():
    OUT.mkdir(exist_ok=True)
    cal = calibration_block()
    rule_block(cal)
    persize_block(cal)
    ground_state_block()
    bands_block()
    kappa_block()
    invariance_block()
    encoding_block()
    ml_block()
    ocean_block()
    large_n_block()
    qaoa_block(cal)
    gap_block(cal)
    hardware_block()
    lines = ["% generated by src/make_numbers.py -- do not edit by hand"]
    for k, v in M.items():
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    (OUT / "numbers.tex").write_text("\n".join(lines) + "\n")
    print(f"  wrote manuscript/numbers.tex ({len(M)} macros)")
    with open(C.RAW / "numbers.json", "w") as f:
        json.dump(M, f, indent=1)


if __name__ == "__main__":
    main()
