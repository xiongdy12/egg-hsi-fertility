#!/usr/bin/env python3
"""Part 2 of ANALYSIS_PLAN.md: the architecture is selected in the inner folds, separately among image networks and among
permutation-invariant networks; the two selected models are compared on the outer folds, alone and fused with PLS-DA (w = 0.5).
   python architecture_selection.py --data DATA --stats RESULTS_OF_PAPER_STATISTICS --out OUT"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_statistics import Dates, dkey, holm, ba_of, auc_of, logit
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--stats", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--boot", type=int, default=20000)
a = ap.parse_args()
D0, ST, OUT = Path(a.data), Path(a.stats), Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)
man = pd.read_csv(D0 / "rev1_data/manifest.csv").set_index("Sample ID")
ids, y, g = np.array(man.index), man.y.to_numpy(), man.date.to_numpy()
dates = sorted(set(g), key=dkey)
IMG = {"YOLO11n": "yolo11n_all16", "YOLO11s": "yolo11s_all16", "YOLO11m": "yolo11m_all16", "ResNet-18": "resnet18_all16",
       "MobileNetV3-small": "mobilenet_v3_small_all16", "EfficientNet-B0": "efficientnet_b0_all16"}
INV = {"C1": "specpool_all16", "C2": "deepsets_all16", "C2-L": "deepsetsR_all16", "C2-L, 3e-4": "deepsetsR_all16_lr03",
       "YOLO11s, permuted": "yolo11s_all16_permtrain", "MobileNetV3-small, permuted": "mobilenet_v3_small_all16_permtrain",
       "EfficientNet-B0, permuted": "efficientnet_b0_all16_permtrain"}
ALL = {**IMG, **INV}

def read(folder, pattern, idx):
    s = {}
    for f in sorted(folder.glob(pattern)):
        j = json.load(open(f)); s.update(zip(j["ids"], j["score"]))
    v = pd.Series(s, dtype=float).reindex(ids[idx]).to_numpy(float)
    assert not np.isnan(v).any(), (str(folder), pattern)
    return v
every = np.arange(len(y))
def seeds(tag): return [read(D0 / "runs" / (tag + ("" if i == 0 else f"_s{i}")), "fold_*.json", every) for i in range(5)]
def five(tag): return np.mean(seeds(tag), 0)
S = {m: five(t) for m, t in ALL.items()}
sc = pd.read_csv(ST / "scores_lodo.csv", index_col=0)
S["PLS-DA"] = sc.pls.reindex(ids).to_numpy(float)

# ---- nested selection in leave-one-date-out
sel, rows = {"image": np.zeros(len(y)), "invariant": np.zeros(len(y))}, []
for o in dates:
    tr, te = np.where(g != o)[0], np.where(g == o)[0]
    A = {m: auc_of(y[tr], read(D0 / "runs_nested" / t, f"fold_{o}__in*.json", tr)) for m, t in ALL.items()}
    r = dict(date=o, **{"inner AUC " + m: v for m, v in A.items()})
    for k, G in (("image", IMG), ("invariant", INV)):
        b = max(G, key=lambda m: A[m]); sel[k][te] = S[b][te]; r["selected " + k] = b
    rows.append(r)
R = pd.DataFrame(rows); R.to_csv(OUT / "selection_lodo.csv", index=False)
S["selected image network"], S["selected invariant network"] = sel["image"], sel["invariant"]
for k in ("selected image network", "selected invariant network", *IMG, "C1", "C2-L", "C2-L, 3e-4"):
    S["PLS-DA + " + k] = (S["PLS-DA"] + S[k]) / 2
LO = Dates(y, g, dates, a.boot, 20261226); W2 = LO.two_stage()
pd.DataFrame([dict(model=m, **LO.describe(s)) for m, s in S.items()]).to_csv(OUT / "models_lodo.csv", index=False)
P = [("selected image network", "selected invariant network"), ("PLS-DA + selected image network", "PLS-DA"),
     ("PLS-DA + selected image network", "PLS-DA + selected invariant network"), ("PLS-DA + selected invariant network", "PLS-DA"),
     ("selected image network", "PLS-DA"), ("selected image network", "C2-L"), ("selected image network", "C1"), ("PLS-DA + selected image network", "PLS-DA + YOLO11s"),
     ("YOLO11s", "C2-L"), ("YOLO11s", "C2-L, 3e-4"), ("YOLO11s", "selected invariant network"), ("C2-L, 3e-4", "C2-L"),
     ("YOLO11s", "YOLO11s, permuted"), ("MobileNetV3-small", "MobileNetV3-small, permuted"), ("EfficientNet-B0", "EfficientNet-B0, permuted"),
     ("MobileNetV3-small", "C2-L"), ("EfficientNet-B0", "C2-L"), ("MobileNetV3-small", "C2-L, 3e-4"), ("EfficientNet-B0", "C2-L, 3e-4"),
     ("PLS-DA + MobileNetV3-small", "PLS-DA"), ("PLS-DA + EfficientNet-B0", "PLS-DA"),
     # added on 28 December 2026, after the results had been seen
     ("selected image network", "YOLO11s"), ("selected image network", "C2-L, 3e-4"), ("PLS-DA + YOLO11s", "PLS-DA + C2-L, 3e-4")]
pd.DataFrame([dict(a=p, b=q, **LO.compare(S[p], S[q]), **LO.checks(S[p], S[q], W2)) for p, q in P]).to_csv(OUT / "pairs_lodo.csv", index=False)
Q = [dict(a=m, b="C2-L, 3e-4", **LO.compare(S[m], S["C2-L, 3e-4"])) for m in IMG]
for v, h in zip(Q, holm(pd.Series([q["p_AUC"] for q in Q]))): v["holm_AUC"] = h
pd.DataFrame(Q).to_csv(OUT / "backbones_vs_large_control_3e-4.csv", index=False)
# mean of the metric over the six backbones minus C2-L at either learning rate (exploratory)
B = {m: LO.stats(LO.parts(S[m]), LO.W) for m in (*IMG, "C2-L", "C2-L, 3e-4")}; T0 = {m: LO.stats(LO.parts(S[m]))[0] for m in B}; rows = []
for c in ("C2-L", "C2-L, 3e-4"):
    t, b = np.mean([T0[m] for m in IMG], 0) - T0[c], np.mean([B[m] for m in IMG], 0) - B[c]; r = dict(a="mean of six backbones", b=c)
    for j, m in enumerate(("BA", "AUC", "BAd", "AUCd")):
        r["d" + m] = t[j]; r[m + "_lo"], r[m + "_hi"] = np.percentile(b[:, j], [2.5, 97.5]); r["p_" + m] = 2 * min((b[:, j] <= 0).mean(), (b[:, j] >= 0).mean())
    rows.append(r)
pd.DataFrame(rows).to_csv(OUT / "backbone_mean.csv", index=False)
# single seeds and training loss of the networks of this part
rows = []
for m in ("C2-L", "C2-L, 3e-4", "YOLO11s, permuted", "MobileNetV3-small, permuted", "EfficientNet-B0, permuted"):
    q = np.array([(ba_of(y, s), auc_of(y, s)) for s in seeds(ALL[m])])
    L = np.array([[json.load(open(f))["loss"] for f in sorted((D0 / "runs" / (ALL[m] + ("" if i == 0 else f"_s{i}"))).glob("fold_*.json"))] for i in range(5)]).mean(1)
    rows.append(dict(model=m, BA_mean=q[:, 0].mean(), BA_sd=q[:, 0].std(ddof=1), AUC_mean=q[:, 1].mean(), AUC_sd=q[:, 1].std(ddof=1), AUC_min=q[:, 1].min(), AUC_max=q[:, 1].max(),
                     loss_first_min=L[:, 0].min(), loss_first_max=L[:, 0].max(), loss_last_min=L[:, -1].min(), loss_last_max=L[:, -1].max()))
pd.DataFrame(rows).to_csv(OUT / "seeds.csv", index=False)

# ---- forward split
tr, te = (np.where([(dkey(d) <= dkey("18Dec")) == v for d in g])[0] for v in (True, False))
td = [d for d in dates if dkey(d) > dkey("18Dec")]
f5 = lambda folder, t, pat, idx: np.mean([read(D0 / folder / f"{t}_s{i}", pat, idx) for i in range(5)], 0)
T = {m: f5("runs_temporal", t, "fold_temporal.json", te) for m, t in ALL.items()}
I = {m: f5("runs_temporal_inner", t, "fold_in*.json", tr) for m, t in ALL.items()}
A = {m: auc_of(y[tr], v) for m, v in I.items()}
bi, bv = max(IMG, key=lambda m: A[m]), max(INV, key=lambda m: A[m])
fw = pd.read_csv(ST / "scores_forward.csv", index_col=0); T["PLS-DA"] = fw.pls.reindex(ids[te]).to_numpy(float)
T["selected image network"], T["selected invariant network"] = T[bi], T[bv]
for k in ("selected image network", "selected invariant network", *IMG):
    T["PLS-DA + " + k] = (T["PLS-DA"] + T[k]) / 2
TE = Dates(y[te], g[te], td, a.boot, 7); W3 = TE.two_stage()
late = g[te] != "19Dec"
pd.DataFrame([dict(model=m, inner_AUC=A.get(m, np.nan), selected=m in (bi, bv), **TE.describe(s), AUC_after_gap=auc_of(y[te][late], s[late]), BA_after_gap=ba_of(y[te][late], s[late]), BA_19Dec=ba_of(y[te][~late], s[~late]),
                   sensitivity=(s[y[te] == 1] > .5).mean(), specificity=(s[y[te] == 0] <= .5).mean())
              for m, s in T.items()]).to_csv(OUT / "models_forward.csv", index=False)
P = [("selected image network", "selected invariant network"), ("selected image network", "PLS-DA"), ("PLS-DA + selected image network", "PLS-DA"),
     ("YOLO11s", "C2-L"), ("YOLO11s", "C2-L, 3e-4"), ("MobileNetV3-small", "C2-L"), ("EfficientNet-B0", "C2-L"),
     ("MobileNetV3-small", "MobileNetV3-small, permuted"), ("EfficientNet-B0", "EfficientNet-B0, permuted"), ("MobileNetV3-small", "YOLO11s"), ("EfficientNet-B0", "YOLO11s")]
pd.DataFrame([dict(a=p, b=q, **TE.compare(T[p], T[q]), **TE.checks(T[p], T[q], W3)) for p, q in P]).to_csv(OUT / "pairs_forward.csv", index=False)
print("written; forward selection:", bi, "|", bv); print(R[["date", "selected image", "selected invariant"]].to_string())
