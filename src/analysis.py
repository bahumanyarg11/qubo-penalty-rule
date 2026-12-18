"""Shared analysis helpers: selection at a calibration, oracles, fitting,
retention with bootstrap confidence intervals, effect sizes."""
from __future__ import annotations

import numpy as np
import pandas as pd

import config as C

KEYS = ["problem", "n", "instance"]


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(C.RAW / f"{name}.csv")


def train_test(df: pd.DataFrame):
    return df[df.instance < C.N_TRAIN], df[df.instance >= C.N_TRAIN]


def select(df, form, kappa=None):
    """Rows of one encoding; for unbalanced restricted to one kappa."""
    d = df[df.formulation == form]
    if form == "unbalanced" and kappa is not None:
        d = d[np.isclose(d.kappa, kappa)]
    return d


def curve(df, form, kappa=None, by=None):
    """Mean expected ratio vs mu (optionally grouped)."""
    d = select(df, form, kappa)
    g = ["mu"] if by is None else by + ["mu"]
    return d.groupby(g)["expected_ratio"].mean()


def fit_mu(train, form, kappa=None) -> float:
    """mu_hat = grid value maximizing mean expected ratio on `train`."""
    return float(curve(train, form, kappa).idxmax())


def fit_calibration(train: pd.DataFrame) -> dict:
    """Frozen calibration from training rows only.

    kappa_hat: the single (global) kappa maximizing the mean, over constraint
    types present, of the best-mu training expected ratio. mu_hat: one value
    per (encoding, constraint type) at kappa_hat.
    """
    types = sorted(train.ctype.unique())
    u = train[train.formulation == "unbalanced"]
    score = {}
    for kap in sorted(u.kappa.unique()):
        uk = u[np.isclose(u.kappa, kap)]
        score[float(kap)] = float(np.mean(
            [uk[uk.ctype == t].groupby("mu")["expected_ratio"].mean().max()
             for t in types]))
    kappa = max(score, key=score.get)
    mu = {}
    for t in types:
        tt = train[train.ctype == t]
        mu[f"slack|{t}"] = fit_mu(tt, "slack")
        mu[f"unbalanced|{t}"] = fit_mu(tt, "unbalanced", kappa)
    joint = {}
    for t in types:
        tu = u[u.ctype == t]
        best = tu.groupby(["kappa", "mu"])["expected_ratio"].mean().idxmax()
        joint[t] = {"kappa": float(best[0]), "mu": float(best[1])}
    return {"kappa": kappa, "mu": mu, "kappa_score": score, "joint": joint}


def values_at(df, form, mu, kappa=None) -> pd.Series:
    """Per-instance expected ratio at grid value mu (exact match)."""
    d = select(df, form, kappa)
    d = d[np.isclose(d.mu, mu)]
    return d.set_index(KEYS)["expected_ratio"]


def oracle(df, form, kappa=None) -> pd.DataFrame:
    """Per-instance best grid mu (and its ratio) for one encoding/kappa."""
    d = select(df, form, kappa)
    idx = d.groupby(KEYS)["expected_ratio"].idxmax()
    o = d.loc[idx, KEYS + ["mu", "expected_ratio"]]
    return o.rename(columns={"mu": "oracle_mu",
                             "expected_ratio": "oracle_ratio"}).set_index(KEYS)


def joint_oracle(df) -> pd.Series:
    """Per-instance best over (mu, kappa) for unbalanced."""
    d = df[df.formulation == "unbalanced"]
    return d.groupby(KEYS)["expected_ratio"].max()


def retention(rule: pd.Series, orc: pd.Series, n_boot=5000, seed=0) -> dict:
    idx = rule.index.intersection(orc.index)
    r, o = rule.loc[idx].to_numpy(), orc.loc[idx].to_numpy()
    rng = np.random.default_rng(seed)
    b = rng.integers(0, len(r), (n_boot, len(r)))
    rb = r[b].mean(1) / np.maximum(o[b].mean(1), 1e-12)
    rr = r.mean() / o.mean() if o.mean() > 0 else np.nan
    mb = r[b].mean(1)
    return {"rule_ratio": float(r.mean()),
            "rule_lo": float(np.quantile(mb, .025)),
            "rule_hi": float(np.quantile(mb, .975)),
            "oracle_ratio": float(o.mean()), "retention": float(rr),
            "ret_lo": float(np.quantile(rb, .025)),
            "ret_hi": float(np.quantile(rb, .975)), "n_instances": int(len(idx))}


def boot_mean(x, n_boot=5000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
    return float(x.mean()), float(np.quantile(m, .025)), float(np.quantile(m, .975))


def cliffs_delta(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    return float((np.sign(a[:, None] - b[None, :])).mean())


def delta_label(d: float) -> str:
    ad = abs(d)
    return ("negligible" if ad < 0.147 else "small" if ad < 0.33
            else "medium" if ad < 0.474 else "large")


def band(curve_: pd.Series, frac: float):
    """Set of grid values reaching >= frac of the curve maximum."""
    m = curve_.max()
    sel = curve_[curve_ >= frac * m].index
    return float(min(sel)), float(max(sel)), len(sel)
