#!/usr/bin/env python3
"""
Spatial tests at TEST TIME: YOLO11s is trained on intact cubes, then the test eggs are perturbed.
  block<b>     : positions of the b x b blocks inside the egg permuted (b = 1, 2, 4, 8, 16, 32 pixels; mean of 5 permutations)
  flat         : every pixel = mean of the egg
  nocentre<r>  : centre (normalised radius < r) removed;   suffix 'm' = filled with the mean of the egg
  norim<r>     : rim (radius >= r) removed;                suffix 'm' = filled with the mean of the egg
The counterparts with retraining are in configs_rev1/lodo_3spasial.jsonl and configs_rev2/r2_spasial.jsonl.

  CUDA_VISIBLE_DEVICES=5 python spatial_tests.py --data .../cubes --rank 0 --world 2 --out results_spatial_rev1
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import train_cube as T

KINDS = ["", "block1", "block2", "block4", "block8", "block16", "block32", "flat",
         "nocentre0.3", "nocentre0.5", "nocentre0.707", "norim0.707", "norim0.5",
         "nocentre0.3m", "nocentre0.5m", "nocentre0.707m", "norim0.707m", "norim0.5m"]


def train_and_test(cfg, data, masks, y, tr, te, wl, dev):
    """Train YOLO11s on intact cubes, then score the test eggs under every perturbation in KINDS."""
    _, _, _, net = T.run_fold(cfg, data, masks, y, tr, te, wl, dev, return_net=True)
    net.eval()
    res = {}
    bl = [np.asarray(te[i:i + 64]) for i in range(0, len(te), 64)]
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        for k in KINDS:
            torch.manual_seed(1000 + cfg["seed"])
            net.cfg = {**cfg, "perturb": k}
            nrep = 5 if k.startswith("block") else 1
            out = []
            for b, x in zip(bl, T.batches_of(data, bl)):
                x, m = T.scale_in(net, x), masks[torch.as_tensor(b, device=dev)]
                p = 0
                for flip in (False, True) * nrep:
                    xx, mm = (x.flip(-1), m.flip(-1)) if flip else (x, m)
                    p = p + F.softmax(net(xx, mm).float(), 1)[:, 1]
                out.append((p / (2 * nrep)).cpu().numpy())
            res[k or "intact"] = np.concatenate(out).tolist()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results_spatial_rev1")
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--max_folds", type=int, default=0)
    ap.add_argument("--ram", action="store_true", help="keep the cubes in RAM, send batches (saves GPU memory)")
    ap.add_argument("--gpu_cap", type=float, default=0, help="GPU memory limit of this process (GB)")
    a = ap.parse_args()
    d, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(d / "manifest.csv")
    wl = np.array(json.load(open(d / "meta.json"))["wavelengths"])
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    T.cap_gpu(a.gpu_cap, dev)
    data, masks = (T.load_host if a.ram else T.load_data)(d, man, dev, a.res)
    y, dates = man["y"].to_numpy(), man["date"].to_numpy()
    folds = sorted(np.unique(dates))[:a.max_folds or None]
    jobs = [(s, f) for s in range(a.seeds) for f in folds][a.rank::a.world]
    done = 0
    t_start = time.time()
    todo = [(s, f) for s, f in jobs if not (out / f"s{s}_{f}.json").exists()]
    print(f"[rank {a.rank}] spatial tests: {len(jobs)} jobs, {len(jobs) - len(todo)} already done", flush=True)
    for s, fd in todo:
        cfg = {**T.YOLO16, "tag": "spatial", "seed": s}
        if a.epochs:
            cfg["epochs"] = a.epochs
        tr, te = np.where(dates != fd)[0], np.where(dates == fd)[0]
        res = T.with_retry(lambda: train_and_test(cfg, data, masks, y, tr, te, wl, dev), f"spasial s{s} {fd}")
        fp = out / f"s{s}_{fd}.json"
        tmp = fp.with_suffix(f".tmp{a.rank}")
        with open(tmp, "w") as f:
            json.dump({"seed": s, "fold": fd, "ids": man["Sample ID"].iloc[te].tolist(), "y": y[te].tolist(),
                       "score": res}, f)
        os.replace(tmp, fp)
        done += 1
        acc = lambda k: float(((np.array(res[k]) > .5) == y[te]).mean())   # noqa: E731
        print(f"[rank {a.rank}] seed {s} fold {fd}: intact={acc('intact'):.3f} block1={acc('block1'):.3f} "
              f"acak8={acc('block8'):.3f} tanpa-pusat={acc('nocentre0.707'):.3f} tanpa-tepi={acc('norim0.707'):.3f} "
              f"| {done}/{len(todo)}, about {(time.time() - t_start) / done * (len(todo) - done) / 3600:.1f} jam", flush=True)


if __name__ == "__main__":
    main()
