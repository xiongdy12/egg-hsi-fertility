#!/usr/bin/env python3
"""
Rekalibrasi ambang untuk pergeseran temporal (uji maju: latih s.d. 18 Des, uji 19 Des-03 Feb).

Metode (ditetapkan sebelum melihat hasil): pergeseran intersep pada skala logit,
    logit p' = logit p + delta,
delta dipilih dengan memaksimalkan log-likelihood pada telur kalibrasi berlabel (1 parameter;
ranking/AUC tidak berubah, hanya ambang keputusan).

Skema:
  A. Satu batch kalibrasi setelah jeda: kalibrasi pada 22 Jan, evaluasi pada 23 Jan-03 Feb.
  B. Sedikit label per batch: tiap tanggal uji, m telur berlabel (m/2 per kelas) untuk kalibrasi,
     evaluasi pada sisa telur tanggal itu; m = 4, 8, 16; 500 ulangan.
  C. Bergulir (prekuensial): tanggal uji ke-i dikalibrasi dengan semua telur berlabel dari
     tanggal uji sebelumnya.
Batas atas (tidak dapat dicapai): ambang optimal pada data uji itu sendiri.

Pemakaian:
  python recalib.py --runs_temporal runs_temporal --csv /raid/home/tegar/egg_hsi/raw/spectra_reference.csv --out results_recalib
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import balanced_accuracy_score as bacc
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
import baseline as B  # noqa: E402
from final_analysis import load_oof  # noqa: E402

MON = {"Nov": 11, "Dec": 12, "Jan": 13, "Feb": 14}
key = lambda s: (MON[s[2:]], int(s[:2]))  # noqa: E731
L = []


def say(m=""):
    print(m, flush=True)
    L.append(m)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_delta(p, y):
    z = logit(p)

    def nll(d):
        q = 1 / (1 + np.exp(-(z + d)))
        q = np.clip(q, 1e-9, 1 - 1e-9)
        return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))
    return minimize_scalar(nll, bounds=(-8, 8), method="bounded").x


def shift(p, d):
    return 1 / (1 + np.exp(-(logit(p) + d)))


def oracle(y, p):
    t = np.unique(p)
    return max(bacc(y, p >= u) for u in t)


def boot(y, yhat, n=2000, seed=0):
    r = np.random.default_rng(seed)
    v = [bacc(y[i], yhat[i]) for i in (r.integers(0, len(y), len(y)) for _ in range(n))]
    return np.percentile(v, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_temporal", default="runs_temporal")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--cut", default="18Dec")
    ap.add_argument("--calib_date", default="22Jan")
    ap.add_argument("--reps", type=int, default=500)
    ap.add_argument("--out", default="results_recalib")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    # skor uji temporal
    df, X, _, _ = B.load(a.csv)
    g, yy = df["date"].to_numpy(), df["y"].to_numpy()
    is_tr = np.array([key(d) <= key(a.cut) for d in g])
    tr, te = np.where(is_tr)[0], np.where(~is_tr)[0]
    _, sp, _, _ = B.run_fold(X, yy, g, tr, te, "SNV", "PLS-DA", quick=False)
    ids = df["Sample ID"].iloc[te].str.upper().to_numpy()
    S = {"PLS-DA": pd.Series(np.clip(sp, 0, 1), index=ids)}
    RT = Path(a.runs_temporal)

    def ens(prefix):
        runs = [load_oof(d) for d in sorted(RT.glob(prefix + "_s*"))]
        runs = [pd.Series(r.to_numpy(), index=r.index.str.upper()) for r in runs if r is not None]
        return pd.concat(runs, axis=1).mean(1) if runs else None
    for nm, pre in [("YOLO11s", "yolo11s_all16"), ("Non-spatial control", "specpool_all16"),
                    ("Anchored YOLO11s", "pls_anchor_yolo11s_all16")]:
        e = ens(pre)
        if e is not None:
            S[nm] = e
    common = sorted(set.intersection(*[set(s.index) for s in S.values()]))
    P = pd.DataFrame({k: v.loc[common] for k, v in S.items()})
    P["Fusion PLS+YOLO"] = (P["PLS-DA"] + P["YOLO11s"]) / 2
    meta = pd.DataFrame({"y": pd.Series(yy[te], index=ids).loc[common],
                         "date": pd.Series(g[te], index=ids).loc[common]})
    y, dt = meta.y.to_numpy(), meta.date.to_numpy()
    dates = sorted(set(dt), key=key)
    say(f"# Rekalibrasi ambang pada uji temporal\n\nuji: {len(common)} telur, {len(dates)} tanggal: {', '.join(dates)}\n")

    rows = []
    # ---------------- A
    cal, ev = dt == a.calib_date, np.array([key(d) > key(a.calib_date) for d in dt])
    if len(set(y[cal])) < 2:
        say(f"PERINGATAN: tanggal kalibrasi {a.calib_date} hanya berisi satu kelas")
    say(f"## A. Satu batch kalibrasi ({a.calib_date}, n={cal.sum()}), evaluasi pada {ev.sum()} telur sesudahnya")
    for m in P.columns:
        p = P[m].to_numpy()
        d = fit_delta(p[cal], y[cal])
        b0, b1 = bacc(y[ev], p[ev] > .5), bacc(y[ev], shift(p[ev], d) > .5)
        ci = boot(y[ev], shift(p[ev], d) > .5)
        pm, n01, n10 = B.mcnemar(y[ev], (shift(p[ev], d) > .5).astype(int), (p[ev] > .5).astype(int))
        say(f"{m:22s} tanpa={b0:.3f} -> kalibrasi={b1:.3f} [{ci[0]:.3f},{ci[1]:.3f}] (delta={d:+.2f}; McNemar p={pm:.3g}) "
            f"| AUC={roc_auc_score(y[ev], p[ev]):.3f} | batas atas={oracle(y[ev], p[ev]):.3f}")
        rows.append({"scheme": "A", "model": m, "bal_uncal": b0, "bal_cal": b1, "lo": ci[0], "hi": ci[1],
                     "delta": d, "mcnemar_p": pm, "auc": roc_auc_score(y[ev], p[ev]), "oracle": oracle(y[ev], p[ev])})

    # ---------------- B
    say("\n## B. m telur berlabel per batch (m/2 per kelas), evaluasi pada sisa batch; rata-rata [2.5, 97.5 persentil]")
    r = np.random.default_rng(0)
    for m in P.columns:
        p = P[m].to_numpy()
        txt = f"{m:22s} m=0: {bacc(y, p > .5):.3f}"
        for mm in (4, 8, 16):
            vals = []
            for _ in range(a.reps):
                yt, yp = [], []
                for d in dates:
                    idx = np.where(dt == d)[0]
                    pos, neg = idx[y[idx] == 1], idx[y[idx] == 0]
                    if len(pos) <= mm // 2 or len(neg) <= mm // 2:
                        continue
                    c = np.r_[r.choice(pos, mm // 2, replace=False), r.choice(neg, mm // 2, replace=False)]
                    rest = np.setdiff1d(idx, c)
                    dd = fit_delta(p[c], y[c])
                    yt.append(y[rest]); yp.append(shift(p[rest], dd) > .5)
                vals.append(bacc(np.concatenate(yt), np.concatenate(yp)) if yt else np.nan)
            v = np.array(vals)
            v = v[~np.isnan(v)] if (~np.isnan(v)).any() else np.array([np.nan])
            txt += f" | m={mm}: {v.mean():.3f} [{np.percentile(v, 2.5):.3f},{np.percentile(v, 97.5):.3f}]"
            rows.append({"scheme": f"B_m{mm}", "model": m, "bal_cal": v.mean(), "lo": np.percentile(v, 2.5),
                         "hi": np.percentile(v, 97.5)})
        say(txt)

    # ---------------- C
    say("\n## C. Bergulir: tanggal ke-i dikalibrasi dengan semua tanggal uji sebelumnya (evaluasi tanggal ke-2 dst.)")
    ev2 = dt != dates[0]
    for m in P.columns:
        p = P[m].to_numpy()
        q = p.copy()
        for i, d in enumerate(dates[1:], 1):
            past = np.isin(dt, dates[:i])
            q[dt == d] = shift(p[dt == d], fit_delta(p[past], y[past]))
        b0, b1 = bacc(y[ev2], p[ev2] > .5), bacc(y[ev2], q[ev2] > .5)
        ci = boot(y[ev2], q[ev2] > .5)
        pm, _, _ = B.mcnemar(y[ev2], (q[ev2] > .5).astype(int), (p[ev2] > .5).astype(int))
        say(f"{m:22s} tanpa={b0:.3f} -> bergulir={b1:.3f} [{ci[0]:.3f},{ci[1]:.3f}] (McNemar p={pm:.3g})")
        rows.append({"scheme": "C", "model": m, "bal_uncal": b0, "bal_cal": b1, "lo": ci[0], "hi": ci[1], "mcnemar_p": pm})

    pd.DataFrame(rows).to_csv(out / "recalib.csv", index=False)
    P.assign(y=y, date=dt).to_csv(out / "temporal_scores.csv")
    (out / "summary.md").write_text("\n".join(L))
    say(f"\nTersimpan di {out}/")


if __name__ == "__main__":
    main()
