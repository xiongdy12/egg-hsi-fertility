#!/usr/bin/env python3
"""
Statistics of the paper (code version 2.0.0, first revision).

The performance tables, confidence intervals and p-values of the paper are computed here from the per-egg
scores written by train_cube.py, spatial_tests.py and baseline.py. Not computed here: egg traits
(confound.py), Grad-CAM (gradcam_spatial.py), matching errors (audit_ids.py) and latency (benchmark_latency.py).
Eggs of one acquisition date are not independent, so all confidence intervals and tests resample whole dates
(cluster bootstrap, 95 % percentile intervals); model comparisons are paired, i.e. both models are evaluated on
the same resampled dates.

Input folder (--data):
  rev1_data/{manifest.csv,spectra_reference.csv}, results_baseline/oof_scores.csv, runs/, runs_nested/,
  runs_temporal/, runs_temporal_inner/, results_spatial_rev1/, runs_rolling/, runs_rolling_inner/, runs_clean5/,
  runs_random/
Output folder (--out): one CSV per table and numbers.json

  python paper_statistics.py --data . --out results_paper        # about 10 min on two CPU cores
"""
import argparse
import itertools
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from scipy.stats import t as student
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, train_test_split

warnings.filterwarnings("ignore")
MON = {"Nov": 11, "Dec": 12, "Jan": 13, "Feb": 14}
COMPS = [2, 5, 10, 15, 20, 27, 30]
KS = (4, 8, 16, 32, 64)
YOLO, CTRL, SETS, PERM = "yolo11s_all16", "specpool_all16", "deepsets_all16", "yolo11s_all16_permtrain"
SETSL, PERM80 = "deepsetsR_all16", "yolo11s_all16_permtrain_e80"        # large Deep Sets; C3 trained twice as long
A_YOLO, A_CTRL = "pls_anchor_yolo11s_all16", "pls_anchor_specpool_all16"


def dkey(s):
    return MON[s[2:]], int(s[:2])


# ------------------------------------------------------------------ metrics from per-date counts
class Dates:
    """Pooled balanced accuracy and AUC as functions of date weights, so that a cluster bootstrap over
    dates is a matrix product. score > thr means fertile (class 1)."""

    def __init__(self, y, date, order, n_boot, seed):
        self.y, self.date, self.order = np.asarray(y), np.asarray(date), list(order)
        self.ix = [np.where(self.date == d)[0] for d in self.order]
        self.nf = np.array([(self.y[i] == 1).sum() for i in self.ix], float)
        self.nn = np.array([(self.y[i] == 0).sum() for i in self.ix], float)
        self.both = (self.nf > 0) & (self.nn > 0)
        k = len(self.order)
        self.W = np.random.default_rng(seed).multinomial(k, [1 / k] * k, size=n_boot).astype(float)
        self.one = np.ones((1, k))

    def parts(self, s, thr=0.5):
        s = np.asarray(s, float)
        if np.isnan(s).any():
            raise ValueError("NaN in scores")
        F = [s[i][self.y[i] == 1] for i in self.ix]
        N = [np.sort(s[i][self.y[i] == 0]) for i in self.ix]
        U = np.array([[(np.searchsorted(n, f, "left") + np.searchsorted(n, f, "right")).sum() / 2 if len(f) and len(n)
                       else 0. for n in N] for f in F])
        tp = np.array([(f > thr).sum() for f in F], float)
        tn = np.array([(n <= thr).sum() for n in N], float)
        with np.errstate(all="ignore"):
            bad = (tp / self.nf + tn / self.nn) / 2
            aucd = np.diag(U) / (self.nf * self.nn)
        return dict(U=U, tp=tp, tn=tn, ba_d=np.where(self.both, bad, np.nan), auc_d=np.where(self.both, aucd, np.nan))

    def stats(self, p, W=None):
        """columns: pooled BA, pooled AUC, date-averaged BA, date-averaged AUC"""
        W = self.one if W is None else W
        nf, nn = W @ self.nf, W @ self.nn
        ba = ((W @ p["tp"]) / nf + (W @ p["tn"]) / nn) / 2
        auc = np.einsum("bi,ij,bj->b", W, p["U"], W) / (nf * nn)
        w = W[:, self.both]
        den = w.sum(1)
        return np.c_[ba, auc, (w @ p["ba_d"][self.both]) / den, (w @ p["auc_d"][self.both]) / den]

    def describe(self, s):
        p = self.parts(s)
        t, b = self.stats(p)[0], self.stats(p, self.W)
        lo, hi = np.percentile(b, [2.5, 97.5], axis=0)
        r = {}
        for j, m in enumerate(("BA", "AUC", "BAd", "AUCd")):
            r[m], r[m + "_lo"], r[m + "_hi"] = t[j], lo[j], hi[j]
        r["BAd_sd"], r["AUCd_sd"] = np.nanstd(p["ba_d"], ddof=1), np.nanstd(p["auc_d"], ddof=1)
        return r

    def compare(self, a, b):
        pa, pb = self.parts(a), self.parts(b)
        t = self.stats(pa)[0] - self.stats(pb)[0]
        d = self.stats(pa, self.W) - self.stats(pb, self.W)
        lo, hi = np.percentile(d, [2.5, 97.5], axis=0)
        r = {}
        for j, m in enumerate(("BA", "AUC", "BAd", "AUCd")):
            p = 2 * min((d[:, j] <= 0).mean(), (d[:, j] >= 0).mean())
            r["d" + m], r[m + "_lo"], r[m + "_hi"], r["p_" + m] = t[j], lo[j], hi[j], min(1., max(p, 1 / len(d)))
        dd = pa["auc_d"] - pb["auc_d"]
        r["dates_better"], r["dates_worse"] = int(np.nansum(dd > 1e-12)), int(np.nansum(dd < -1e-12))
        return r

    # ---- sensitivity of the inference to the resampling scheme (25 dates are few for a percentile interval)
    def two_stage(self, n_boot=5000, seed=1):
        """egg weights of a two-stage bootstrap: dates with replacement, then eggs within every drawn date"""
        r, k = np.random.default_rng(seed), len(self.order)
        W = np.zeros((n_boot, len(self.y)))
        for b in range(n_boot):
            for d in r.integers(0, k, k):
                np.add.at(W[b], r.choice(self.ix[d], len(self.ix[d])), 1)
        return W

    def weighted(self, s, W, thr=0.5):
        """pooled BA and AUC for egg weights W (replicates x eggs)"""
        o = np.argsort(s, kind="mergesort")
        s, y, w = np.asarray(s)[o], self.y[o], W[:, o]
        f, n = w * (y == 1), w * (y == 0)
        F, N, k = f.sum(1), n.sum(1), s > thr
        g0 = np.searchsorted(s, np.unique(s))
        gf, gn = np.add.reduceat(f, g0, 1), np.add.reduceat(n, g0, 1)
        return np.c_[(f[:, k].sum(1) / F + n[:, ~k].sum(1) / N) / 2, (gf * (np.cumsum(gn, 1) - gn / 2)).sum(1) / (F * N)]

    def checks(self, a, b, W2, n_perm=20000, seed=3):
        """BA and AUC differences: two-stage bootstrap, delete-one-date jackknife with t(k-1), and a permutation
        test that exchanges the two models on whole dates"""
        k, a, b = len(self.order), np.asarray(a, float), np.asarray(b, float)
        pa, pb = self.parts(a), self.parts(b)
        t = (self.stats(pa) - self.stats(pb))[0][:2]
        two = self.weighted(a, W2) - self.weighted(b, W2)
        J = np.ones((k, k)) - np.eye(k)
        d = (self.stats(pa, J) - self.stats(pb, J))[:, :2]
        se = np.sqrt((k - 1) / k * ((d - d.mean(0)) ** 2).sum(0))
        q = student.ppf(.975, k - 1)

        def cross(u, v):
            F = [u[i][self.y[i] == 1] for i in self.ix]
            N = [np.sort(v[i][self.y[i] == 0]) for i in self.ix]
            return np.array([[(np.searchsorted(n, f, "left") + np.searchsorted(n, f, "right")).sum() / 2
                              if len(f) and len(n) else 0. for n in N] for f in F])
        U = {(i, j): cross(u, v) for i, u in enumerate((a, b)) for j, v in enumerate((a, b))}
        if 2 ** k <= n_perm:
            Z = np.array(list(itertools.product((0, 1), repeat=k)), float)
        else:
            Z = np.random.default_rng(seed).integers(0, 2, (n_perm, k)).astype(float)
            Z[0] = 0

        def mixed(z):
            w = (1 - z, z)
            auc = sum(np.einsum("bi,ij,bj->b", w[i], U[i, j], w[j]) for i in (0, 1) for j in (0, 1)) / (self.nf.sum() * self.nn.sum())
            ba = ((w[0] @ pa["tp"] + w[1] @ pb["tp"]) / self.nf.sum() + (w[0] @ pa["tn"] + w[1] @ pb["tn"]) / self.nn.sum()) / 2
            return np.c_[ba, auc]
        pd_ = mixed(Z) - mixed(1 - Z)
        r = {}
        for m, c in (("BAd", "ba_d"), ("AUCd", "auc_d")):          # averages over dates: t test and exchange of the models
            e = (pa[c] - pb[c])[self.both]
            sg_ = 1 - 2 * Z[:, :len(e)]
            r[f"{m}_jack_p"] = 2 * student.sf(abs(e.mean()) / (e.std(ddof=1) / np.sqrt(len(e))), len(e) - 1)
            r[f"{m}_perm_p"] = (np.abs((sg_ * e).mean(1)) >= abs(e.mean()) - 1e-12).mean()
        for j, m in enumerate(("BA", "AUC")):
            lo, hi = np.percentile(two[:, j], [2.5, 97.5])
            r.update({f"{m}_two_lo": lo, f"{m}_two_hi": hi, f"{m}_two_p": min(1., 2 * min((two[:, j] <= 0).mean(), (two[:, j] >= 0).mean())),
                      f"{m}_jack_lo": t[j] - q * se[j], f"{m}_jack_hi": t[j] + q * se[j],
                      f"{m}_jack_p": 2 * student.sf(abs(t[j]) / se[j], k - 1),
                      f"{m}_perm_p": (np.abs(pd_[:, j]) >= abs(t[j]) - 1e-12).mean()})
        return r

    def keep(self, k, ok=None):
        """per-date counts [fertile kept, fertile, infertile removed, infertile] of a boolean 'keep' rule"""
        ok = np.ones(len(self.y), bool) if ok is None else ok
        f, n = self.y == 1, self.y == 0
        return np.array([[(k & ok & f)[i].sum(), (ok & f)[i].sum(), (~k & ok & n)[i].sum(), (ok & n)[i].sum()]
                         for i in self.ix], float)


def holm(p):
    p = np.asarray(p, float)
    o, out, m = np.argsort(p), np.empty(len(p)), 0.
    for r, i in enumerate(o):
        m = max(m, (len(p) - r) * p[i])
        out[i] = min(1., m)
    return out


def ba_of(y, s):
    s = np.asarray(s) > 0.5
    return (s[y == 1].mean() + (~s[y == 0]).mean()) / 2


def auc_of(y, s):
    f, n = s[y == 1], np.sort(s[y == 0])
    return (np.searchsorted(n, f, "left") + np.searchsorted(n, f, "right")).sum() / 2 / (len(f) * len(n))


# ------------------------------------------------------------------ PLS-DA exactly as in baseline.py
def pls_all(Xa, ya, Xb, comps=COMPS):
    m, s = Xa.mean(0), Xa.std(0, ddof=1)
    s[s == 0] = 1
    ym, ys = ya.mean(), ya.std(ddof=1)
    P = PLSRegression(n_components=max(comps), scale=False).fit((Xa - m) / s, (ya - ym) / ys)
    T = ((Xb - m) / s) @ P.x_rotations_
    return np.cumsum(T * P.y_loadings_.ravel()[None], 1)[:, [c - 1 for c in comps]] * ys + ym


def pls_output(X, y, g, tr, te):
    """number of components chosen by balanced accuracy in inner five-fold date-grouped CV of the training eggs"""
    sc = np.zeros(len(COMPS))
    for a, b in GroupKFold(min(5, len(np.unique(g[tr])))).split(tr, y[tr], g[tr]):
        q = pls_all(X[tr[a]], y[tr[a]].astype(float), X[tr[b]])
        sc += [ba_of(y[tr[b]], q[:, i]) for i in range(len(COMPS))]
    i = int(np.argmax(sc))
    return pls_all(X[tr], y[tr].astype(float), X[te])[:, i]


def pls_tuned(*args):
    """PLS-DA output clipped to [0, 1], used as a probability in leave-one-date-out validation"""
    return np.clip(pls_output(*args), 0, 1)


def platt(s, y):
    """slope and intercept of a logistic regression of the class on the PLS-DA output"""
    m = LogisticRegression(C=1e6, max_iter=5000).fit(np.asarray(s)[:, None], y)
    return m.coef_[0, 0], m.intercept_[0]


def expit(z):
    return 1 / (1 + np.exp(-z))


# ------------------------------------------------------------------ recalibration
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


GRID = np.linspace(-8, 8, 641)
FINE = np.linspace(-8, 8, 16001)


def fit_delta(z, y, tau=None, w=None, grid=GRID):
    """offset that maximises the (class-weighted) Bernoulli log-likelihood on |delta| <= 8, optionally with a
    N(0, tau^2) prior"""
    zz = z[:, None] + grid[None]
    ll = y[:, None] * -np.logaddexp(0, -zz) + (1 - y[:, None]) * -np.logaddexp(0, zz)
    ll = ll.sum(0) if w is None else (w[:, None] * ll).sum(0)
    if tau is not None:
        ll = ll - grid ** 2 / (2 * tau ** 2)
    return grid[int(np.argmax(ll))]


def draws(D, z, m, mode, reps, seed, tau=None, weighted=False, thr=0.0):
    """scheme B: m labelled eggs per test date, evaluation on the remaining eggs -> counts (reps, dates, 4)"""
    r, y, thr = np.random.default_rng(seed), D.y, np.broadcast_to(thr, z.shape)
    out, single = np.zeros((reps, len(D.order), 4)), 0
    for q in range(reps):
        for i, ix in enumerate(D.ix):
            F, N = ix[y[ix] == 1], ix[y[ix] == 0]
            if mode == "stratified":
                c = np.r_[r.choice(F, m // 2, replace=False), r.choice(N, m // 2, replace=False)]
            elif mode == "random":
                c = r.choice(ix, m, replace=False)
            else:   # batch with 90 % fertile eggs
                nf = r.binomial(m, .9)
                c = np.r_[r.choice(F, nf, replace=False), r.choice(N, m - nf, replace=False)]
            yy = y[c]
            single += len(set(yy)) == 1
            w = np.where(yy == 1, .5 / .9, .5 / .1) if weighted else None
            e = np.setdiff1d(ix, c)
            k, ye = z[e] + fit_delta(z[c], yy, tau, w) > thr[e], y[e]
            out[q, i] = [(k & (ye == 1)).sum(), (ye == 1).sum(), (~k & (ye == 0)).sum(), (ye == 0).sum()]
    return out, single / (reps * len(D.order))


def rates(K, sel=None, n_boot=5000, seed=13):
    """balanced accuracy, fertile retention and infertile removal (means over draws) with date-clustered CIs"""
    K = np.asarray(K, float)
    K = K[None] if K.ndim == 2 else K
    K = K if sel is None else K[:, sel]
    k = K.shape[1]
    W = np.random.default_rng(seed).multinomial(k, [1 / k] * k, size=n_boot).astype(float)

    def f(w):
        with np.errstate(all="ignore"):
            return (K[..., 0] @ w.T) / (K[..., 1] @ w.T), (K[..., 2] @ w.T) / (K[..., 3] @ w.T)
    (r1, t1), (rb, tb) = f(np.ones((1, k))), f(W)
    out = {}
    for nm, a, b in (("BA", (r1 + t1) / 2, (rb + tb) / 2), ("ret", r1, rb), ("rem", t1, tb)):
        lo, hi = np.percentile(np.nanmean(b, 0), [2.5, 97.5])
        out[nm], out[nm + "_lo"], out[nm + "_hi"] = a.mean(), lo, hi
    out["F_rejected"] = (K[..., 1] - K[..., 0]).sum(1).mean()
    out["F"], out["IF_removed"], out["IF"] = K[..., 1].sum(1).mean(), K[..., 2].sum(1).mean(), K[..., 3].sum(1).mean()
    out["BA_draw_lo"], out["BA_draw_hi"] = np.percentile((r1 + t1) / 2, [2.5, 97.5])
    return out


def threshold(fertile_scores, retention):
    f = np.sort(np.asarray(fertile_scores))
    return f[int(np.floor((1 - retention) * len(f)))]


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=".")
    ap.add_argument("--out", default="results_paper")
    ap.add_argument("--boot", type=int, default=20000)
    ap.add_argument("--reps", type=int, default=500)
    ap.add_argument("--noise_reps", type=int, default=20)
    a = ap.parse_args()
    D0, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    NUM = {}

    def save(df, name, index=False):
        df.to_csv(out / f"{name}.csv", index=index)
        print(f"\n=== {name}\n{df.round(3).to_string()}", flush=True)

    # ---- eggs, spectra
    man = pd.read_csv(D0 / "rev1_data/manifest.csv").set_index("Sample ID")
    y, g = man["y"].to_numpy(), man["date"].to_numpy()
    ids = man.index
    dates = sorted(set(g), key=dkey)
    ref = pd.read_csv(D0 / "rev1_data/spectra_reference.csv")
    ref.index = ref["Sample ID"].astype(str).str.strip().str.strip("'\"").str.upper()
    ref = ref.loc[ids.str.upper()]
    wl = [c for c in ref.columns if re.fullmatch(r"\s*\d+(\.\d+)?\s*", str(c))]
    Xr = ref[wl].to_numpy(float)
    X = (Xr - Xr.mean(1, keepdims=True)) / (Xr.std(1, keepdims=True) + 1e-12)     # SNV
    assert ((ref["Fertility status"] == "Fertile").to_numpy() == (y == 1)).all()
    LO = Dates(y, g, dates, a.boot, 20261226)
    NUM["eggs"] = dict(n=len(y), F=int(y.sum()), IF=int((1 - y).sum()),
                       yolk_mass_missing=int(ref["Yolk mass (g)"].isna().sum()),
                       shell_strength_missing=int(ref["Shell strength (N)"].isna().sum()),
                       mm_per_px=float((ref["Minor dia (mm)"] * 1.05 / 128).mean()))

    # ---- scores of the cube models
    def read(folder, pattern="fold_*.json"):
        s = {}
        for f in sorted(folder.glob(pattern)):
            j = json.load(open(f))
            s.update(dict(zip(j["ids"], j["score"])))
        return pd.Series(s)

    def five(folder, tag, idx, pattern="fold_*.json"):
        """mean probability of five seeds for the eggs idx; every egg must have a score"""
        M = np.array([read(D0 / folder / f"{tag}_s{i}", pattern).reindex(ids[idx]).to_numpy() for i in range(5)])
        assert not np.isnan(M).any(), (folder, tag, pattern)
        return M.mean(0)

    cache = {}

    def lodo(tag):
        if tag not in cache:
            cache[tag] = read(D0 / "runs" / tag).reindex(ids).to_numpy()
        return cache[tag]

    def seeds(base, n=5):
        return [base] + [f"{base}_s{i}" for i in range(1, n)]

    def ens(base, n=5):
        return np.mean([lodo(t) for t in seeds(base, n)], 0)

    # ---- PLS-DA: outer LODO predictions and inner (nested) predictions
    pls, plsP, PIN = np.zeros(len(y)), np.zeros(len(y)), {}
    for o in dates:
        tr, te = np.where(g != o)[0], np.where(g == o)[0]
        s, p = pls_output(X, y, g, tr, te), np.zeros(len(tr))
        for i, j in GroupKFold(5).split(tr, y[tr], g[tr]):
            p[j] = pls_output(X, y, g, tr[i], tr[j])
        pls[te], PIN[o] = np.clip(s, 0, 1), pd.Series(np.clip(p, 0, 1), index=ids[tr])
        u, v = platt(p, y[tr])                            # sensitivity analysis: Platt scaling instead of clipping
        plsP[te] = expit(u * s + v)
    S = dict(pls=pls, ctrl=ens(CTRL), sets=ens(SETS), setsL=ens(SETSL), perm=ens(PERM), perm80=ens(PERM80), yolo=ens(YOLO),
             a_ctrl=ens(A_CTRL), a_yolo=ens(A_YOLO))
    for m in ("ctrl", "sets", "setsL", "perm", "yolo"):
        S["fus_" + m] = (S["pls"] + S[m]) / 2
    S["pls_platt"] = plsP
    for m in ("ctrl", "yolo"):
        S[f"fus_{m}_platt"] = (plsP + S[m]) / 2

    # ---- inner predictions of the cube models (seed 0): one file per outer date and inner fold
    def inner(tag, o):
        return read(D0 / "runs_nested" / tag, f"fold_{o}__in*.json").reindex(PIN[o].index)
    IN = {(t, k, o): inner(f"{t}_all{k}", o) for t in ("yolo11s", "specpool") for k in KS for o in dates}
    yin = {o: pd.Series(y, index=ids).loc[PIN[o].index].to_numpy() for o in dates}

    # ---- fusion weight chosen on inner folds
    WS = np.round(np.arange(0, 1.001, .05), 2)

    def pick_w(tag, crit):
        w = {}
        for o in dates:
            p, s, yy = PIN[o].to_numpy(), IN[(tag, 16, o)].to_numpy(), yin[o]
            mix = [(1 - v) * p + v * s for v in WS]
            if crit == "BA":
                sc = [ba_of(yy, q) for q in mix]
            elif crit == "AUC":
                sc = [auc_of(yy, q) for q in mix]
            else:
                sc = [np.where(yy == 1, np.log(np.clip(q, 1e-3, 1)), np.log(np.clip(1 - q, 1e-3, 1))).mean() for q in mix]
            w[o] = WS[int(np.argmax(sc))]
        return w
    rows = []
    for t, base in (("yolo11s", "yolo"), ("specpool", "ctrl")):
        for crit in ("BA", "AUC", "loglik"):
            w = pick_w(t, crit)
            v = np.array([w[d] for d in g])
            S[f"fusw_{base}_{crit}"] = (1 - v) * S["pls"] + v * S[base]
            rows.append(dict(cube=base, criterion=crit, w_median=np.median(list(w.values())), w_min=min(w.values()),
                             w_max=max(w.values()), **LO.describe(S[f"fusw_{base}_{crit}"]),
                             **{"vs_half_" + k: q for k, q in LO.compare(S[f"fusw_{base}_{crit}"], S["fus_" + base]).items()}))
    save(pd.DataFrame(rows), "fusion_weight_inner")
    rows = []
    for v in WS:
        r = dict(w=v)
        for m in ("yolo", "ctrl", "sets", "setsL", "perm"):
            q = (1 - v) * S["pls"] + v * S[m]
            r[f"BA_{m}"], r[f"AUC_{m}"] = ba_of(y, q), auc_of(y, q)
        rows.append(r)
    save(pd.DataFrame(rows), "fusion_weight_curve")

    # ---- Table: pooled and date-averaged LODO performance
    rows = []
    for m, s in S.items():
        rows.append(dict(model=m, **LO.describe(s)))
    save(pd.DataFrame(rows), "lodo_main")
    rows = []
    for nm, b in (("ctrl", CTRL), ("sets", SETS), ("setsL", SETSL), ("perm", PERM), ("perm80", PERM80), ("yolo", YOLO),
                  ("a_ctrl", A_CTRL), ("a_yolo", A_YOLO)):
        q = np.array([(ba_of(y, lodo(t)), auc_of(y, lodo(t)), ba_of(y, (S["pls"] + lodo(t)) / 2),
                       auc_of(y, (S["pls"] + lodo(t)) / 2)) for t in seeds(b)])
        rows.append(dict(model=nm, **{f"{k}_{f}": v for k, c in (("BA", 0), ("AUC", 1), ("fusBA", 2), ("fusAUC", 3))
                                      for f, v in (("mean", q[:, c].mean()), ("sd", q[:, c].std(ddof=1)))}))
    save(pd.DataFrame(rows), "lodo_seeds")

    # ---- Table: paired comparisons
    P = [("yolo", "ctrl"), ("yolo", "sets"), ("yolo", "perm"), ("yolo", "pls"), ("fus_yolo", "pls"),
         ("fus_yolo", "fus_ctrl"), ("fus_yolo", "fus_sets"), ("fus_yolo", "fus_perm"), ("fus_yolo", "a_ctrl"),
         ("a_yolo", "a_ctrl"), ("a_ctrl", "pls"), ("a_yolo", "pls"), ("fusw_yolo_BA", "pls"), ("fusw_yolo_AUC", "pls"),
         ("fusw_yolo_loglik", "pls"), ("fusw_yolo_BA", "fusw_ctrl_BA"), ("fusw_yolo_AUC", "fusw_ctrl_AUC"),
         ("fusw_yolo_loglik", "fusw_ctrl_loglik"), ("fusw_yolo_BA", "a_ctrl"), ("fusw_yolo_AUC", "a_ctrl"),
         ("fusw_yolo_loglik", "a_ctrl"), ("fus_yolo_platt", "pls"), ("fus_yolo_platt", "fus_ctrl_platt"),
         ("fus_yolo_platt", "a_ctrl"), ("fus_ctrl", "pls"), ("fusw_ctrl_BA", "pls"), ("fusw_ctrl_AUC", "pls"),
         ("fusw_ctrl_loglik", "pls"), ("sets", "ctrl"), ("perm", "ctrl"), ("perm", "sets"), ("yolo", "setsL"),
         ("yolo", "perm80"), ("fus_yolo", "fus_setsL"), ("setsL", "ctrl"), ("setsL", "sets"), ("perm", "setsL"),
         ("perm80", "perm"), ("perm80", "ctrl")]
    PR = pd.DataFrame([dict(a=p, b=q, **LO.compare(S[p], S[q])) for p, q in P])
    save(PR, "lodo_pairs")
    T = PR.set_index(["a", "b"]).loc[[("yolo", c) for c in ("ctrl", "sets", "setsL", "perm")]].reset_index()
    T["holm_AUC"], T["holm_BA"] = holm(T.p_AUC), holm(T.p_BA)
    save(T[["a", "b", "dAUC", "AUC_lo", "AUC_hi", "p_AUC", "holm_AUC", "dBA", "BA_lo", "BA_hi", "p_BA", "holm_BA"]], "controls_holm")

    # ---- large Deep Sets control: training loss of every seed, and the check of the learning rate (seed 0)
    rows = []
    for t in seeds(SETSL) + [SETSL + "_lr03"]:
        L = [json.load(open(f))["loss"] for f in sorted((D0 / "runs" / t).glob("fold_*.json"))]
        rows.append(dict(run=t, folds=len(L), epochs=len(L[0]), loss_first=np.mean([v[0] for v in L]), loss_max=max(map(max, L)),
                         loss_last=np.mean([v[-1] for v in L]), BA=ba_of(y, lodo(t)), AUC=auc_of(y, lodo(t))))
    save(pd.DataFrame(rows), "large_control_training")
    save(pd.DataFrame([dict(a=SETSL + "_lr03", b=SETSL, **LO.compare(lodo(SETSL + "_lr03"), lodo(SETSL)))]), "large_control_lr")

    # ---- the main comparisons under other resampling schemes
    W2 = LO.two_stage()
    CH = [("yolo", "ctrl"), ("yolo", "sets"), ("yolo", "setsL"), ("yolo", "perm"), ("yolo", "perm80"), ("yolo", "pls"), ("fus_yolo", "pls"), ("fus_yolo", "fus_ctrl"),
          ("fusw_yolo_BA", "pls"), ("fusw_yolo_BA", "fusw_ctrl_BA"), ("fus_yolo", "a_ctrl")]
    CHK = [dict(a=p, b=q, **LO.compare(S[p], S[q]), **LO.checks(S[p], S[q], W2)) for p, q in CH]

    # ---- projection width: five seeds at every k, and k chosen on inner folds
    rows = []
    for k in KS:
        u, v = ens(f"yolo11s_all{k}"), ens(f"specpool_all{k}")
        per = [auc_of(y, lodo(p)) - auc_of(y, lodo(q)) for p, q in zip(seeds(f"yolo11s_all{k}"), seeds(f"specpool_all{k}"))]
        rows.append(dict(k=k, **{"y_" + m: x for m, x in LO.describe(u).items()},
                         **{"c_" + m: x for m, x in LO.describe(v).items()}, **LO.compare(u, v),
                         seed_dAUC_min=min(per), seed_dAUC_max=max(per)))
    T = pd.DataFrame(rows)
    T["holm_AUC"], T["holm_BA"] = holm(T.p_AUC), holm(T.p_BA)
    save(T, "width")
    rows = []
    for crit, fn in (("AUC", auc_of), ("BA", ba_of)):
        sel = {t: {o: KS[int(np.argmax([fn(yin[o], IN[(t, k, o)].to_numpy()) for k in KS]))] for o in dates}
               for t in ("yolo11s", "specpool")}
        E = {(t, k): ens(f"{t}_all{k}") for t in sel for k in KS}
        pickk = lambda t, by: np.array([E[(t, by[d])][i] for i, d in enumerate(g)])   # noqa: E731
        ny, nc = pickk("yolo11s", sel["yolo11s"]), pickk("specpool", sel["specpool"])
        if crit == "AUC":
            NK = dict(a="yolo, nested k", b="ctrl, nested k", **LO.compare(ny, nc), **LO.checks(ny, nc, W2))
        nc2 = pickk("specpool", sel["yolo11s"])
        cnt = {t: pd.Series(list(sel[t].values())).value_counts().to_dict() for t in sel}
        rows.append(dict(criterion=crit, control="own k", k_yolo=str(cnt["yolo11s"]), k_ctrl=str(cnt["specpool"]),
                         **{"y_" + m: x for m, x in LO.describe(ny).items()},
                         **{"c_" + m: x for m, x in LO.describe(nc).items()}, **LO.compare(ny, nc)))
        rows.append(dict(criterion=crit, control="k of YOLO11s", k_yolo=str(cnt["yolo11s"]), k_ctrl="same",
                         **{"y_" + m: x for m, x in LO.describe(ny).items()},
                         **{"c_" + m: x for m, x in LO.describe(nc2).items()}, **LO.compare(ny, nc2)))
    save(pd.DataFrame(rows), "width_nested")
    CHK.insert(5, NK)
    save(pd.DataFrame(CHK), "inference_checks")

    # ---- spatial tests
    sp = {}
    for f in sorted((D0 / "results_spatial_rev1").glob("s*_*.json")):
        j = json.load(open(f))
        for kind, sc in j["score"].items():
            sp.setdefault(kind, {}).setdefault(int(f.stem[1]), {}).update(dict(zip(j["ids"], sc)))
    sp = {k: np.mean([pd.Series(v[s]).reindex(ids).to_numpy() for s in sorted(v)], 0) for k, v in sp.items()}
    base = next(k for k in ("none", "intact", "") if k in sp)

    def absval(v):
        return {"abs_" + k: x for k, x in LO.describe(v).items()}
    rows = [dict(design="test time", kind=k, **absval(v), **LO.compare(v, sp[base])) for k, v in sp.items()]
    e = {k: ens(f"{YOLO}_{k}") for k in ("flat", "permtrain", "block2", "block4", "block8", "block16", "block32",
                                         "nocentre0707", "norim0707")}
    for k, v in e.items():
        rows.append(dict(design="retrained", kind=k, **absval(v), **LO.compare(v, S["yolo"])))
    rows.append(dict(design="retrained", kind="intact", **absval(S["yolo"]), **LO.compare(S["yolo"], S["yolo"])))
    save(pd.DataFrame(rows), "spatial")
    e["ctrl"] = S["ctrl"]
    save(pd.DataFrame([dict(a=p, b=q, **LO.compare(e[p], e[q])) for p, q in
                       (("norim0707", "nocentre0707"), ("block2", "permtrain"), ("block4", "permtrain"), ("block8", "permtrain"),
                        ("block16", "permtrain"), ("block32", "permtrain"), ("permtrain", "flat"), ("flat", "ctrl"))]), "spatial_pairs")
    NUM["seeds_of_spatial_test"] = sorted({int(f.stem[1]) for f in (D0 / "results_spatial_rev1").glob("s*_*.json")})
    # share of egg pixels that a block permutation can move (circular outline, 5 % margin as in prepare_cubes.py)
    yy, xx = np.mgrid[:128, :128]
    egg = (yy - 63.5) ** 2 + (xx - 63.5) ** 2 <= (128 / 1.05 / 2) ** 2
    mv = {}
    for b in (1, 2, 4, 8, 16, 32):
        ok = egg.reshape(128 // b, b, 128 // b, b).all((1, 3))
        mv[b] = float(ok.sum() * b * b / egg.sum())
    r = np.sqrt((yy - 63.5) ** 2 + (xx - 63.5) ** 2) / (128 / 1.05 / 2)
    NUM["moved_share_by_block"] = mv
    NUM["centre_area_share_r0707"] = float((egg & (r < .707)).sum() / egg.sum())

    # ---- per date
    rows = []
    pt = {m: LO.parts(S[m]) for m in ("pls", "ctrl", "sets", "setsL", "perm", "yolo", "fus_yolo", "a_ctrl")}
    for i, d in enumerate(dates):
        r = dict(date=d, n=int(LO.nf[i] + LO.nn[i]), F=int(LO.nf[i]), IF=int(LO.nn[i]))
        for m, p in pt.items():
            r[f"Se_{m}"] = p["tp"][i] / LO.nf[i]
            r[f"Sp_{m}"] = p["tn"][i] / LO.nn[i] if LO.nn[i] else np.nan
            r[f"BA_{m}"], r[f"AUC_{m}"] = p["ba_d"][i], p["auc_d"][i]
        rows.append(r)
    PD = pd.DataFrame(rows)
    save(PD, "per_date")
    two = PD[PD.IF > 0]
    early = two.date.map(dkey) <= dkey("18Dec")
    save(pd.DataFrame([dict(model=m, BA_mean=two[f"BA_{m}"].mean(), BA_sd=two[f"BA_{m}"].std(), BA_min=two[f"BA_{m}"].min(),
                            BA_ge90=int((two[f"BA_{m}"] >= .9).sum()), BA_lt80=int((two[f"BA_{m}"] < .8).sum()),
                            AUC_mean=two[f"AUC_{m}"].mean(), AUC_sd=two[f"AUC_{m}"].std(),
                            BA_to18Dec=two.loc[early, f"BA_{m}"].mean(), BA_after=two.loc[~early, f"BA_{m}"].mean(),
                            AUC_to18Dec=two.loc[early, f"AUC_{m}"].mean(), AUC_after=two.loc[~early, f"AUC_{m}"].mean())
                       for m in pt]), "per_date_summary")

    # ---- sorting thresholds: score that keeps 95 % or 99 % of fertile eggs in the inner validation predictions
    rows, KEEP = [], {}
    innr = {"pls": lambda o: PIN[o], "yolo": lambda o: IN[("yolo11s", 16, o)], "ctrl": lambda o: IN[("specpool", 16, o)],
            "fus_yolo": lambda o: (PIN[o] + IN[("yolo11s", 16, o)]) / 2}
    for m in innr:
        for ret in (.95, .99):
            k = np.zeros(len(y), bool)
            for o in dates:
                q = g == o
                k[q] = S[m][q] >= threshold(innr[m](o).to_numpy()[yin[o] == 1], ret)
            KEEP[(m, ret)] = LO.keep(k)
            rows.append(dict(split="LODO", model=m, target=ret, threshold="inner validation", **rates(KEEP[(m, ret)])))
            k0 = S[m] >= threshold(S[m][y == 1], ret)
            rows.append(dict(split="LODO", model=m, target=ret, threshold="post hoc on the evaluated eggs", **rates(LO.keep(k0))))
    OPS = rows
    rows = []
    for ret in (.95, .99):
        for p, q in (("fus_yolo", "pls"), ("fus_yolo", "yolo"), ("yolo", "pls"), ("yolo", "ctrl")):
            u, v = KEEP[(p, ret)], KEEP[(q, ret)]
            f = lambda K, W: np.c_[(W @ K[:, 0]) / (W @ K[:, 1]), (W @ K[:, 2]) / (W @ K[:, 3])]   # noqa: E731
            t, d = (f(u, LO.one) - f(v, LO.one))[0], f(u, LO.W) - f(v, LO.W)
            lo, hi = np.percentile(d, [2.5, 97.5], axis=0)
            pv = [min(1, 2 * min((d[:, j] <= 0).mean(), (d[:, j] >= 0).mean())) for j in (0, 1)]
            k = len(u)
            dj = f(u, np.ones((k, k)) - np.eye(k)) - f(v, np.ones((k, k)) - np.eye(k))
            se = np.sqrt((k - 1) / k * ((dj - dj.mean(0)) ** 2).sum(0))
            z = np.random.default_rng(6).integers(0, 2, (20000, k)).astype(float)
            z[0] = 0
            mix = lambda q: ((1 - q) @ u[:, 2] + q @ v[:, 2]) / u[:, 3].sum()   # noqa: E731
            dz = mix(z) - mix(1 - z)
            rows.append(dict(target=ret, a=p, b=q, d_ret=t[0], ret_lo=lo[0], ret_hi=hi[0], p_ret=pv[0], d_rem=t[1],
                             rem_lo=lo[1], rem_hi=hi[1], p_rem=pv[1], rem_jack_p=2 * student.sf(abs(t[1]) / se[1], k - 1),
                             rem_perm_p=(np.abs(dz) >= abs(t[1]) - 1e-12).mean()))
    save(pd.DataFrame(rows), "operating_pairs")

    # ---- forward temporal split
    isT = np.array([dkey(d) > dkey("18Dec") for d in g])
    tr, te = np.where(~isT)[0], np.where(isT)[0]
    td = [d for d in dates if dkey(d) > dkey("18Dec")]
    TE = Dates(y[te], g[te], td, a.boot, 7)

    # PLS-DA outputs often exceed 1 on the later dates. Clipping would fix these eggs on the fertile side, whatever
    # the offset of the recalibration, so the output is turned into a probability by Platt scaling on inner scores.
    sT, sI = pls_output(X, y, g, tr, te), np.zeros(len(tr))
    for i, j in GroupKFold(5).split(tr, y[tr], g[tr]):
        sI[j] = pls_output(X, y, g, tr[i], tr[j])
    u, v = platt(sI, y[tr])
    TT, TI = {"pls": expit(u * sT + v)}, {"pls": expit(u * sI + v)}
    NUM["forward_pls"] = dict(platt_slope=u, platt_intercept=v, output_above_1_test=float((sT >= 1).mean()),
                              output_above_1_test_IF=float((sT[y[te] == 0] >= 1).mean()),
                              output_above_1_inner=float((sI >= 1).mean()), BA_output_0_5=ba_of(y[te], sT))
    for m, t in (("ctrl", CTRL), ("sets", SETS), ("setsL", SETSL), ("perm", PERM), ("yolo", YOLO), ("a_ctrl", A_CTRL), ("a_yolo", A_YOLO)):
        TT[m], TI[m] = five("runs_temporal", t, te), five("runs_temporal_inner", t, tr)
    for Z in (TT, TI):
        for m in ("ctrl", "yolo"):
            Z["fus_" + m] = (Z["pls"] + Z[m]) / 2
    pre = TE.date == "19Dec"
    save(pd.DataFrame([dict(model=m, **TE.describe(s), Se=(s[TE.y == 1] > .5).mean(), Sp=(s[TE.y == 0] <= .5).mean(),
                            BA_19Dec=ba_of(TE.y[pre], s[pre]), BA_after_gap=ba_of(TE.y[~pre], s[~pre]),
                            AUC_19Dec=auc_of(TE.y[pre], s[pre]), AUC_after_gap=auc_of(TE.y[~pre], s[~pre]),
                            BA_inner=ba_of(y[tr], TI[m]), AUC_inner=auc_of(y[tr], TI[m])) for m, s in TT.items()]),
         "temporal")
    save(pd.DataFrame([dict(a=p, b=q, **TE.compare(TT[p], TT[q])) for p, q in
                       (("yolo", "ctrl"), ("yolo", "sets"), ("yolo", "setsL"), ("yolo", "perm"), ("yolo", "pls"), ("fus_yolo", "pls"),
                        ("a_yolo", "a_ctrl"), ("fus_yolo", "a_ctrl"))]), "temporal_pairs")
    save(pd.DataFrame([dict(date=d, n=int(TE.nf[i] + TE.nn[i]), F=int(TE.nf[i]), IF=int(TE.nn[i])) for i, d in
                       enumerate(td)]), "temporal_allocation")

    # ---- recalibration
    cal = TE.date == "22Jan"
    later = np.array([dkey(d) > dkey("22Jan") for d in TE.date])
    iL, iC = [i for i, d in enumerate(td) if dkey(d) > dkey("22Jan")], list(range(1, len(td)))
    early_d = [d for d in dates if dkey(d) <= dkey("18Dec")]
    MODELS = ("pls", "ctrl", "yolo", "fus_yolo", "a_ctrl", "a_yolo")
    rows = []

    def paired(u, v, sel, seed=14):
        """gain in balanced accuracy; u, v: logits, or counts per date as returned by Dates.keep"""
        U, V = (q[sel] if q.ndim == 2 else TE.keep(q > 0)[sel] for q in (np.asarray(u, float), np.asarray(v, float)))
        W = np.random.default_rng(seed).multinomial(len(sel), [1 / len(sel)] * len(sel), size=a.boot).astype(float)
        f = lambda K, w: ((w @ K[:, 0]) / (w @ K[:, 1]) + (w @ K[:, 2]) / (w @ K[:, 3])) / 2   # noqa: E731
        d = f(U, W) - f(V, W)
        t = (f(U, np.ones((1, len(sel)))) - f(V, np.ones((1, len(sel)))))[0]
        # with 8 or 9 dates: delete-one-date jackknife with t(k-1), and an exact permutation test over whole dates
        k = len(sel)
        J = np.ones((k, k)) - np.eye(k)
        dj = f(U, J) - f(V, J)
        se, z = np.sqrt((k - 1) / k * ((dj - dj.mean()) ** 2).sum()), np.array(list(itertools.product((0, 1), repeat=k)), float)
        # contribution of every date to the gain; the two models may be evaluated on different numbers of eggs (scheme B)
        c = (U[:, 0] / U[:, 1].sum() - V[:, 0] / V[:, 1].sum() + U[:, 2] / U[:, 3].sum() - V[:, 2] / V[:, 3].sum()) / 2
        return dict(gain=t, gain_lo=np.percentile(d, 2.5), gain_hi=np.percentile(d, 97.5),
                    p=min(1, max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / a.boot)),
                    jack_lo=t - student.ppf(.975, k - 1) * se, jack_hi=t + student.ppf(.975, k - 1) * se,
                    jack_p=2 * student.sf(abs(t) / se, k - 1), perm_p=(np.abs((1 - 2 * z) @ c) >= abs(t) - 1e-12).mean())
    for m in MODELS:
        z, zi = logit(TT[m]), logit(TI[m])
        off = [fit_delta(zi[g[tr] == d], y[tr][g[tr] == d], grid=FINE) for d in early_d if len(set(y[tr][g[tr] == d])) == 2]
        tau = float(np.std(off, ddof=1))
        thr = {r: threshold(zi[y[tr] == 1], r) for r in (.95, .99)}
        dA = fit_delta(z[cal], TE.y[cal], grid=FINE)
        zA, zC = z + dA, z.copy()
        for i in iC:
            q = TE.date == td[i]
            p = np.isin(TE.date, td[:i])
            zC[q] = z[q] + fit_delta(z[p], TE.y[p], grid=FINE)
        best = max(ba_of(TE.y[later], (z[later] >= t).astype(float)) for t in np.unique(z[later]))
        rows.append(dict(model=m, scheme="none", m=0, eval_eggs=509, **rates(TE.keep(z > 0))))
        rows.append(dict(model=m, scheme="A none", m=0, eval_eggs=int(later.sum()), **rates(TE.keep(z > 0), iL)))
        rows.append(dict(model=m, scheme="A", m=int(cal.sum()), eval_eggs=int(later.sum()), delta=dA, upper_bound=best,
                         AUC_eval=auc_of(TE.y[later], z[later]), **rates(TE.keep(zA > 0), iL), **paired(zA, z, iL)))
        rows.append(dict(model=m, scheme="C none", m=0, eval_eggs=461, **rates(TE.keep(z > 0), iC)))
        rows.append(dict(model=m, scheme="C", m=np.nan, eval_eggs=461, **rates(TE.keep(zC > 0), iC), **paired(zC, z, iC)))
        for mm in (4, 8, 16):
            for nm, mode, t, w in (("B stratified", "stratified", None, False), ("B random", "random", None, False),
                                   ("B random, prior", "random", tau, False), ("B 90% fertile", "90", None, False),
                                   ("B 90% fertile, prior + weights", "90", tau, True)):
                K, one = draws(TE, z, mm, mode, a.reps, 0, t, w)
                rows.append(dict(model=m, scheme=nm, m=mm, eval_eggs=509 - 10 * mm, tau=tau, single_class_share=one, **rates(K),
                                 **paired(K.mean(0), TE.keep(z > 0), list(range(len(td))))))
        for r in (.95, .99):
            t = thr[r]
            OPS.append(dict(split="forward", model=m, target=r, threshold="none, 509", **rates(TE.keep(z >= t))))
            OPS.append(dict(split="forward", model=m, target=r, threshold="none, 412", **rates(TE.keep(z >= t), iL)))
            OPS.append(dict(split="forward", model=m, target=r, threshold="A, 412", **rates(TE.keep(zA >= t), iL)))
            OPS.append(dict(split="forward", model=m, target=r, threshold="C, 461", **rates(TE.keep(zC >= t), iC)))
            for mm in (8, 16):
                K, _ = draws(TE, z, mm, "random", a.reps, 5, thr=t)
                OPS.append(dict(split="forward", model=m, target=r, threshold=f"B random m={mm}", **rates(K)))
    save(pd.DataFrame(rows), "recalibration")

    # ---- scheme D: every model retrained for each date after the gap on all eggs collected before that date
    r9 = np.where(TE.date != "19Dec")[0]                       # the 461 eggs that scheme C also evaluates
    t9 = td[1:]
    T9 = Dates(TE.y[r9], TE.date[r9], t9, a.boot, 8)
    TAG = dict(ctrl=CTRL, yolo=YOLO, a_ctrl=A_CTRL, a_yolo=A_YOLO)
    RD, THR = {m: np.zeros(len(r9)) for m in MODELS}, {(m, r): np.zeros(len(r9)) for m in ("pls", "ctrl", "yolo", "fus_yolo") for r in (.95, .99)}
    sizes = []
    for d in t9:
        t0, t1, q = np.where([dkey(e) < dkey(d) for e in g])[0], np.where(g == d)[0], T9.date == d
        sc, si = pls_output(X, y, g, t0, t1), np.zeros(len(t0))
        for i, j in GroupKFold(5).split(t0, y[t0], g[t0]):
            si[j] = pls_output(X, y, g, t0[i], t0[j])
        u, v = platt(si, y[t0])
        RD["pls"][q], ZI = expit(u * sc + v), {"pls": expit(u * si + v)}
        for m, t in TAG.items():
            RD[m][q] = five("runs_rolling", t, t1, f"fold_{d}.json")
        for m in ("ctrl", "yolo"):
            ZI[m] = five("runs_rolling_inner", TAG[m], t0, f"fold_{d}__in*.json")
        RD["fus_yolo"][q], ZI["fus_yolo"] = (RD["pls"][q] + RD["yolo"][q]) / 2, (ZI["pls"] + ZI["yolo"]) / 2
        for (m, r), th in THR.items():
            th[q] = threshold(ZI[m][y[t0] == 1], r)
        sizes.append(dict(date=d, training_eggs=len(t0), training_dates=len(set(g[t0])), test_eggs=len(t1),
                          **{"BA_inner_" + m: ba_of(y[t0], ZI[m]) for m in ZI}, **{"BA_" + m: ba_of(y[t1], RD[m][q]) for m in RD},
                          **{"AUC_" + m: auc_of(y[t1], RD[m][q]) for m in RD}, **{"AUC_fixed_" + m: auc_of(y[t1], TT[m][r9][q]) for m in RD},
                          **{"BA_fixed_" + m: ba_of(y[t1], TT[m][r9][q]) for m in RD}))
    save(pd.DataFrame(sizes), "rolling_dates")
    W9, rows, prs = T9.two_stage(), [], []
    late8 = [i for i, d in enumerate(t9) if dkey(d) > dkey("22Jan")]
    for m in MODELS:
        fx, z = TT[m][r9], logit(TT[m])
        zC = z.copy()
        for i in iC:
            zC[TE.date == td[i]] += fit_delta(z[np.isin(TE.date, td[:i])], TE.y[np.isin(TE.date, td[:i])], grid=FINE)
        rows.append(dict(model=m, scheme="fixed model", **T9.describe(fx)))
        rows.append(dict(model=m, scheme="C", **T9.describe(expit(zC[r9]))))
        rows.append(dict(model=m, scheme="D", BA_412=rates(T9.keep(RD[m] > .5), late8)["BA"], **T9.describe(RD[m]),
                         Se=(RD[m][T9.y == 1] > .5).mean(), Sp=(RD[m][T9.y == 0] <= .5).mean()))
        for nm, zz in (("fixed model", logit(fx)), ("D", logit(RD[m]))):
            for mm in (8, 16):
                K, _ = draws(T9, zz, mm, "random", a.reps, 21)
                rows.append(dict(model=m, scheme=f"{nm} + {mm} random eggs", **rates(K)))
        prs.append(dict(a=f"D: {m}", b=f"fixed: {m}", **T9.compare(RD[m], fx), **T9.checks(RD[m], fx, W9)))
        prs.append(dict(a=f"D: {m}", b=f"C: {m}", **T9.compare(RD[m], expit(zC[r9])), **T9.checks(RD[m], expit(zC[r9]), W9)))
        for r in (.95, .99):
            if (m, r) in THR:
                OPS.append(dict(split="forward", model=m, target=r, threshold="none, 461", **rates(TE.keep(z >= threshold(logit(TI[m])[y[tr] == 1], r)), iC)))
                OPS.append(dict(split="forward", model=m, target=r, threshold="D, 461", **rates(T9.keep(RD[m] >= THR[(m, r)]))))
                K, _ = draws(T9, logit(RD[m]), 16, "random", a.reps, 22, thr=logit(THR[(m, r)]))
                OPS.append(dict(split="forward", model=m, target=r, threshold="D + B random m=16", **rates(K)))
    for p, q in (("fus_yolo", "pls"), ("yolo", "pls"), ("yolo", "ctrl"), ("fus_yolo", "a_ctrl"), ("a_ctrl", "pls")):
        prs.append(dict(a=f"D: {p}", b=f"D: {q}", **T9.compare(RD[p], RD[q]), **T9.checks(RD[p], RD[q], W9)))
    save(pd.DataFrame(rows), "rolling")
    save(pd.DataFrame(prs), "rolling_pairs")
    save(pd.DataFrame(OPS), "operating_points")

    # ---- all pipelines of the benchmark with date-clustered intervals
    oof = pd.read_csv(D0 / "results_baseline/oof_scores.csv")
    oof.index = oof["Sample ID"].astype(str).str.strip().str.strip("'\"").str.upper()
    oof = oof.loc[ids.str.upper()]
    fam = {c: oof[c].to_numpy(float) for c in oof.columns if "|" in c}
    NUM["pls_lodo_max_abs_difference_to_baseline_csv"] = float(np.abs(np.clip(fam["B|SNV|PLS-DA"], 0, 1) - pls).max())
    cube = ["yolo11s_all16", "yolo11n_all16", "yolo11m_all16", "resnet18_all16", "mobilenet_v3_small_all16",
            "efficientnet_b0_all16", "specpool_all16", "hybridsn_bin75", "ssftt_bin75", "yolo11s_led_k8", "yolo11s_led_k5",
            "yolo11s_led_k3", "specpool_concrete_k8", "specpool_concrete_k5", "specpool_concrete_k3", "yolo11s_concrete_k8",
            "yolo11s_concrete_k5", "yolo11s_concrete_k3", "yolo11s_vip5", "yolo11s_rgb"]
    fam.update({c: ens(c) for c in cube})
    save(pd.DataFrame([dict(pipeline=c, **LO.describe(s)) for c, s in fam.items()]), "benchmark")
    rows = []
    for nm, a0, group in (("backbones and HSI networks vs YOLO11s", "yolo11s_all16", cube[1:6] + cube[7:9]),
                          ("reduced sensors vs YOLO11s", "yolo11s_all16", cube[9:]),
                          ("mean-spectrum pipelines vs SNV + PLS-DA", "B|SNV|PLS-DA",
                           [c for c in fam if c.startswith("B|") and c != "B|SNV|PLS-DA"])):
        R = [dict(family=nm, a=c, b=a0, **LO.compare(fam[c], fam[a0])) for c in group]
        for q, hb, ha in zip(R, holm([r["p_BA"] for r in R]), holm([r["p_AUC"] for r in R])):
            q["holm_BA"], q["holm_AUC"] = hb, ha
        rows += R
    save(pd.DataFrame(rows), "benchmark_pairs")

    # ---- wavelengths chosen by the learned band and LED front ends (six band models and three LED models, five seeds)
    def nm(tags):
        return [json.load(open(f))["selected_nm"] for t in tags for f in sorted((D0 / "runs" / t).glob("fold_*.json"))]
    pick = dict(bands=nm([t for m in ("yolo11s", "specpool") for k in (3, 5, 8) for t in seeds(f"{m}_concrete_k{k}")]),
                leds=nm([t for k in (3, 5, 8) for t in seeds(f"yolo11s_led_k{k}")]))
    NUM["selected_wavelengths"] = {q: dict(networks=len(v), **{f"{lo}-{hi} nm": sum(any(lo <= x <= hi for x in s) for s in v)
                                                               for lo, hi in ((510, 530), (665, 685))}) for q, v in pick.items()}

    # ---- random 70/15/15 split (protocol of the data descriptor), ten repetitions
    sg2 = savgol_filter(Xr, 15, 2, deriv=2, axis=1)
    rows = []
    for nm, Z in (("SG2", sg2), ("SNV", X)):
        for r in range(10):
            a1, tmp = train_test_split(np.arange(len(y)), test_size=.30, stratify=y, random_state=r)
            va, ts = train_test_split(tmp, test_size=.50, stratify=y[tmp], random_state=r)
            c = [5, 10, 15, 20, 27, 30]
            q = [PLSRegression(n_components=k, scale=True).fit(Z[a1], y[a1].astype(float)).predict(Z[va]).ravel() for k in c]
            k = c[int(np.argmax([((v > .5) == y[va]).mean() for v in q]))]
            tv = np.r_[a1, va]
            s = PLSRegression(n_components=k, scale=True).fit(Z[tv], y[tv].astype(float)).predict(Z[ts]).ravel()
            Q = {nm: s}
            if nm == "SNV":                                     # cube models: five seeds, trained on the same 85 % of the eggs
                for m, t in (("YOLO11s", YOLO), ("C1", CTRL)):
                    Q[m] = five("runs_random", t, ts, f"fold_rand{r}.json")
                    Q[f"SNV + {m}"] = (np.clip(s, 0, 1) + Q[m]) / 2
            rows += [dict(preprocessing=k, repetition=r, n_test=len(ts), accuracy=((v > .5) == y[ts]).mean(),
                          BA=ba_of(y[ts], v), AUC=auc_of(y[ts], v)) for k, v in Q.items()]
    RS = pd.DataFrame(rows)
    RS.to_csv(out / "random_split.csv", index=False)
    save(RS.groupby("preprocessing")[["accuracy", "BA", "AUC"]].agg(["mean", "std", "min", "max"]), "random_split_summary", True)

    # ---- file audit: results without the 45 re-linked cubes and without the truncated cube
    up = pd.Series(np.arange(len(y)), index=ids.str.upper())
    rel, trunc = D0 / "rev1_data/relinked_cubes.csv", up["EGG-F-31JAN-0555"]
    if rel.exists():
        i45 = up.loc[pd.read_csv(rel)["matched_record_id"].str.strip().str.upper()].to_numpy()
        rows = []
        for nm, ix in (("all eggs", []), ("without 45 re-linked cubes", i45), ("without the truncated cube", [trunc]),
                       ("without both", np.r_[i45, trunc])):
            k = np.ones(len(y), bool)
            k[np.asarray(ix, int)] = False
            Q = Dates(y[k], g[k], dates, a.boot, 20261226)
            r = dict(set=nm, n=int(k.sum()))
            for m in ("pls", "ctrl", "yolo", "fus_yolo"):
                r[f"BA_{m}"], r[f"AUC_{m}"] = ba_of(y[k], S[m][k]), auc_of(y[k], S[m][k])
            for p, q in (("yolo", "ctrl"), ("yolo", "perm"), ("fus_yolo", "pls")):
                c = Q.compare(S[p][k], S[q][k])
                r.update({f"{p}-{q}_{z}": c[z] for z in ("dBA", "BA_lo", "BA_hi", "dAUC", "AUC_lo", "AUC_hi", "p_AUC")})
            rows.append(r)
        save(pd.DataFrame(rows), "audit_sensitivity")

    # ---- all models retrained and evaluated without the 57 flagged eggs
    fl = pd.read_csv(D0 / "rev1_data/flagged_eggs.csv")
    fl = set(fl[fl.columns[0]].astype(str).str.strip().str.upper())
    k = ~ids.str.upper().isin(fl)
    assert (~k).sum() == len(fl) == 57
    yk, gk, Xk = y[k], g[k], X[k]
    CL = Dates(yk, gk, dates, a.boot, 20261226)
    Q = {m: five("runs_clean5", t, k) for m, t in (("ctrl", CTRL), ("perm", PERM), ("yolo", YOLO))}
    Q["pls"] = np.zeros(len(yk))
    for o in dates:
        t0, t1 = np.where(gk != o)[0], np.where(gk == o)[0]
        Q["pls"][t1] = pls_tuned(Xk, yk, gk, t0, t1)
    for m in ("ctrl", "yolo"):
        Q["fus_" + m] = (Q["pls"] + Q[m]) / 2
    save(pd.DataFrame([dict(model=m, n=len(yk), **CL.describe(s)) for m, s in Q.items()]), "without_flagged")
    W3 = CL.two_stage()
    save(pd.DataFrame([dict(a=p, b=q, **CL.compare(Q[p], Q[q]), **CL.checks(Q[p], Q[q], W3)) for p, q in
                       (("yolo", "ctrl"), ("yolo", "perm"), ("yolo", "pls"), ("fus_yolo", "pls"), ("fus_yolo", "fus_ctrl"))]),
         "without_flagged_pairs")

    # ---- label uncertainty: bound on the share q of infertile eggs among fertile labels, and retraining with noise
    rows = []
    for m in ("pls", "yolo", "fus_yolo"):
        s = S[m]
        t = np.median(s[y == 0])
        low = s < t
        f = np.array([(low & (y == 1))[i].sum() for i in LO.ix], float)
        n = np.array([(low & (y == 0))[i].sum() for i in LO.ix], float)
        qb = ((LO.W @ f) / (LO.W @ LO.nf)) / ((LO.W @ n) / (LO.W @ LO.nn))
        q = (f.sum() / LO.nf.sum()) / (n.sum() / LO.nn.sum())
        rows.append(dict(model=m, F_below_median_IF=int(f.sum()), F=int(LO.nf.sum()), q_max=q, q_upper95=np.percentile(qb, 95)))
    save(pd.DataFrame(rows), "label_bound")
    wrong = {m: (S[m] > .5).astype(int) != y for m in ("pls", "yolo", "ctrl")}
    allw = np.all(list(wrong.values()), 0)
    NUM["misclassified_by_PLS_YOLO_control"] = dict(F=int((allw & (y == 1)).sum()), IF=int((allw & (y == 0)).sum()),
                                                    F_without_25Nov=int((allw & (y == 1) & (g != "25Nov")).sum()))
    b = LO.describe(S["fus_yolo"])
    NUM["fusion_BA_corrected"] = {str(q): (b["BA"] - q / 2) / (1 - q) for q in (.02, .04, .10)}
    rows, IFi = [], np.where(y == 0)[0]
    for q in (.02, .04, .10):
        nfl = int(round(q * 612 / (1 - q)))
        for r in range(a.noise_reps):
            yv = y.copy()
            yv[np.random.default_rng(100 * int(round(q * 100)) + r).choice(IFi, nfl, replace=False)] = 1
            s = np.zeros(len(y))
            for o in dates:
                t0, t1 = np.where(g != o)[0], np.where(g == o)[0]
                s[t1] = pls_tuned(X, yv, g, t0, t1)
            rows.append(dict(q=q, relabelled=nfl, repetition=r, BA=ba_of(y, s), AUC=auc_of(y, s)))
    if rows:
        N = pd.DataFrame(rows)
        N.to_csv(out / "label_noise.csv", index=False)
        save(N.groupby(["q", "relabelled"])[["BA", "AUC"]].agg(["mean", "std"]), "label_noise_summary", True)

    # ---- per-egg scores behind the main tables
    CM = ("pls", "ctrl", "sets", "setsL", "perm", "yolo", "a_ctrl", "a_yolo")
    R = pd.DataFrame({"date": g, "fertile": y, **{m: S[m] for m in CM}}, index=ids)
    R.round(5).to_csv(out / "scores_lodo.csv")
    pd.DataFrame({"date": g[te], "fertile": y[te], **{m: TT[m] for m in CM}},
                 index=ids[te]).round(5).to_csv(out / "scores_forward.csv")
    pd.DataFrame({"date": g[tr], "fertile": y[tr], **{m: TI[m] for m in CM}},
                 index=ids[tr]).round(5).to_csv(out / "scores_forward_inner.csv")
    json.dump(NUM, open(out / "numbers.json", "w"), indent=1, default=str)
    print("\n=== numbers.json\n" + json.dumps(NUM, indent=1, default=str))


if __name__ == "__main__":
    main()
