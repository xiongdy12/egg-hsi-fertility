#!/usr/bin/env python3
"""Comparisons that the five-seed results of the image backbones made necessary (added on 27 December 2026, after these
results had been seen): every backbone against the permutation-invariant controls and PLS-DA, alone and fused with PLS-DA
(w = 0.5), and the mean over the six backbones against the controls.
   python backbone_controls.py --data DATA --stats RESULTS_OF_PAPER_STATISTICS --out OUT"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_statistics import Dates, dkey, holm, ba_of, auc_of
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--stats", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--boot", type=int, default=20000)
a = ap.parse_args()
D0, ST, OUT = Path(a.data), Path(a.stats), Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)
man = pd.read_csv(D0 / "rev1_data/manifest.csv").set_index("Sample ID")
ids, y, g = np.array(man.index), man.y.to_numpy(), man.date.to_numpy()
LO = Dates(y, g, sorted(set(g), key=dkey), a.boot, 20261226)

def one(tag):
    s = {}
    for f in sorted((D0 / "runs" / tag).glob("fold_*.json")):
        j = json.load(open(f)); s.update(zip(j["ids"], j["score"]))
    v = pd.Series(s).reindex(ids).to_numpy(float)
    assert not np.isnan(v).any(), tag
    return v

def seeds(tag): return [one(tag + ("" if i == 0 else f"_s{i}")) for i in range(5)]

BB = dict(yolo11n="yolo11n_all16", yolo11s="yolo11s_all16", yolo11m="yolo11m_all16", resnet18="resnet18_all16",
          mobilenet="mobilenet_v3_small_all16", efficientnet="efficientnet_b0_all16")
CT = dict(ctrl="specpool_all16", sets="deepsets_all16", setsL="deepsetsR_all16", perm="yolo11s_all16_permtrain", perm80="yolo11s_all16_permtrain_e80")
E = {k: seeds(t) for k, t in {**BB, **CT}.items()}
S = {k: np.mean(v, 0) for k, v in E.items()}
sc = pd.read_csv(next(ST.glob("scores*lodo*.csv")) if list(ST.glob("scores*lodo*.csv")) else ST / "scores_lodo.csv", index_col=0)
S["pls"] = sc.pls.reindex(ids).to_numpy()
W2 = LO.two_stage()
rows = []
for k in (*BB, *CT):
    fus = (S["pls"] + S[k]) / 2
    q = np.array([(ba_of(y, s), auc_of(y, s)) for s in E[k]])
    rows.append(dict(model=k, **LO.describe(S[k]), BA_seed_mean=q[:, 0].mean(), BA_seed_sd=q[:, 0].std(ddof=1), AUC_seed_mean=q[:, 1].mean(), AUC_seed_sd=q[:, 1].std(ddof=1),
                     **{"fused_" + n: v for n, v in LO.describe(fus).items()}))
pd.DataFrame(rows).to_csv(OUT / "backbones.csv", index=False)
rows = []
for c in (*CT, "pls"):
    r = [dict(a=k, b=c, **LO.compare(S[k], S[c]), **LO.checks(S[k], S[c], W2)) for k in BB]
    for m in ("AUC", "BA"):
        for v, h in zip(r, holm(pd.Series([q[f"p_{m}"] for q in r]))): v[f"holm_{m}"] = h
    rows += r
rows += [dict(a=k + " + PLS-DA", b=c + ("" if c == "pls" else " + PLS-DA"), **LO.compare((S["pls"] + S[k]) / 2, S["pls"] if c == "pls" else (S["pls"] + S[c]) / 2)) for k in BB for c in ("pls", "yolo11s", "setsL")]
pd.DataFrame(rows).to_csv(OUT / "backbone_pairs.csv", index=False)
# mean of the metric over the six backbones minus a control (dates resampled jointly for all models)
P = {k: LO.parts(S[k]) for k in S}
B = {k: LO.stats(p, LO.W) for k, p in P.items()}; T = {k: LO.stats(p)[0] for k, p in P.items()}
k25 = len(LO.order); J = np.ones((k25, k25)) - np.eye(k25)
from scipy.stats import t as student
rows = []
for c in (*CT, "pls"):
    t = np.mean([T[k] for k in BB], 0) - T[c]; b = np.mean([B[k] for k in BB], 0) - B[c]
    d = np.mean([LO.stats(P[k], J) for k in BB], 0) - LO.stats(P[c], J)
    se = np.sqrt((k25 - 1) / k25 * ((d - d.mean(0)) ** 2).sum(0))
    r = dict(a="mean of six backbones", b=c)
    for j, m in enumerate(("BA", "AUC", "BAd", "AUCd")):
        lo, hi = np.percentile(b[:, j], [2.5, 97.5]); p = 2 * min((b[:, j] <= 0).mean(), (b[:, j] >= 0).mean())
        r.update({"d" + m: t[j], m + "_lo": lo, m + "_hi": hi, "p_" + m: min(1., max(p, 1 / len(b))), m + "_jack_p": 2 * student.sf(abs(t[j]) / se[j], k25 - 1)})
    rows.append(r)
pd.DataFrame(rows).to_csv(OUT / "backbone_mean.csv", index=False)
print("written")
