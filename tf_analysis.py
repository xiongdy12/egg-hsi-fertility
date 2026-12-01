#!/usr/bin/env python3
"""Ringkasan pembanding transformer vs YOLO11s (front end sama / HSI penuh), LODO seed 0."""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import baseline as B  # noqa: E402
from final_analysis import load_oof  # noqa: E402

runs = Path(sys.argv[1] if len(sys.argv) > 1 else "runs")
out = Path(sys.argv[2] if len(sys.argv) > 2 else "results_tf")
out.mkdir(exist_ok=True)
ref = load_oof(runs / "yolo11s_all16")
L, rows = [], []
for tag, nm in [("yolo11s_all16", "YOLO11s (all16)"), ("swin_t_all16", "Swin-T (all16, pretrained)"),
                ("ssftt_bin75", "SSFTT-style transformer (75 bins)"), ("hybridsn_bin75", "HybridSN 3D-2D (75 bins)")]:
    s = load_oof(runs / tag)
    if s is None:
        L.append(f"{nm}: belum ada"); continue
    ids = sorted(set(s.index) & set(ref.index))
    y = pd.Series([1 if "-F-" in i.upper() else 0 for i in ids], index=ids).to_numpy()
    v, r = s.loc[ids].to_numpy(), ref.loc[ids].to_numpy()
    m = B.metrics(y, v); lo, hi = B.boot_ci(y, v)
    p, a, b = B.mcnemar(y, (v > .5).astype(int), (r > .5).astype(int))
    L.append(f"{nm:36s} bal_acc={m['bal_acc']:.3f} [{lo:.3f},{hi:.3f}] AUC={m['auc']:.3f} MCC={m['mcc']:.3f} | McNemar vs YOLO11s p={p:.3g} ({a}/{b})")
    rows.append({"model": nm, "bal_acc": m["bal_acc"], "lo": lo, "hi": hi, "auc": m["auc"], "mcc": m["mcc"], "mcnemar_p": p})
pd.DataFrame(rows).to_csv(out / "transformers.csv", index=False)
(out / "summary.md").write_text("# Pembanding transformer (LODO, seed 0)\n\n" + "\n".join(L) + "\n")
print("\n".join(L))
