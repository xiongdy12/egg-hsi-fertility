#!/usr/bin/env python3
"""
Fertility classification from HSI cubes: trainable spectral front end + image backbone (YOLO11-cls and others).

Model:  cube (300 bands) -> SELECTOR (k channels) -> normalisation -> BACKBONE -> fertile / infertile
  SELECTOR
    all      : 1x1 convolution 300->k on per-pixel SNV spectra (full spectrum, no sensor constraint)
    concrete : k discrete bands (concrete / Gumbel-softmax with annealed temperature, one-hot at evaluation)
    led      : k Gaussian "LED" channels (fixed FWHM, e.g. 20 nm) with learned centre wavelengths
    fixed    : fixed bands (nm)
    rgb      : simulated RGB camera (CIE 1931 -> sRGB)
    bin      : k bins of adjacent SNV-normalised bands (HSI-specific networks)
  BACKBONE
    yolo11{n,s,m}-cls (Ultralytics, pretrained on ImageNet, first convolution adapted to k channels)
    mobilenet_v3_small | efficientnet_b0 | resnet18 (torchvision)
    hybridsn | ssftt : HSI-specific networks, trained from scratch
    specpool   : control C1 without spatial information (mean over the egg -> MLP)
    deepsets   : control C2 (per-pixel MLP, pooled mean + SD + maximum)
    deepsets_r : control C2-L (the same idea with the capacity and depth of YOLO11s)
  Control C3 is yolo11s-cls with "perturb": "block1" (egg pixels permuted in every forward pass).
Validation: leave-one-date-out (25 dates) with fixed hyperparameters; other splits with --split.
Multi-GPU: every process (rank) loads the data once and works on the jobs whose index % world == rank.

Usage:
  python train_cube.py --make_configs configs.jsonl            # list of the standard configurations
  python train_cube.py --data /raid/.../cubes --configs configs.jsonl --out runs --rank 0 --world 8
"""
import argparse
import gc
import json
import math
import os
import queue
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

# ============================================================================ selector


def cie_rgb_weights(wl):
    def g(x, mu, s1, s2):
        s = np.where(x < mu, s1, s2)
        return np.exp(-0.5 * ((x - mu) / s) ** 2)
    xb = 1.056 * g(wl, 599.8, 37.9, 31.0) + 0.362 * g(wl, 442.0, 16.0, 26.7) - 0.065 * g(wl, 501.1, 20.4, 26.2)
    yb = 0.821 * g(wl, 568.8, 46.9, 40.5) + 0.286 * g(wl, 530.9, 16.3, 31.1)
    zb = 1.217 * g(wl, 437.0, 11.8, 36.0) + 0.681 * g(wl, 459.0, 26.0, 13.8)
    M = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
    W = M @ np.vstack([xb, yb, zb])
    W = np.clip(W, 0, None)  # a physical sensor cannot be negative
    return W / W.sum(1, keepdims=True)


class Selector(nn.Module):
    def __init__(self, mode, wl, k, bands=None, fwhm=20.0):
        super().__init__()
        self.mode, self.k = mode, k
        self.register_buffer("wl", torch.tensor(wl, dtype=torch.float32))
        B = len(wl)
        self.T = 1.0
        self.hard = False  # True: use the final (one-hot) bands during training as well
        if mode == "concrete":
            self.logits = nn.Parameter(0.01 * torch.randn(k, B))
        elif mode == "led":
            init = np.linspace(420, 950, k) if not bands else np.array(bands[:k], float)
            lo, hi = float(wl.min()), float(wl.max())
            p = (init - lo) / (hi - lo)
            self.u = nn.Parameter(torch.tensor(np.log(p / (1 - p)), dtype=torch.float32))
            self.lo, self.hi, self.sigma = lo, hi, fwhm / 2.3548
        elif mode == "fixed":
            idx = [int(np.argmin(np.abs(wl - b))) for b in bands]
            W = np.zeros((len(idx), B), np.float32)
            W[np.arange(len(idx)), idx] = 1
            self.register_buffer("W", torch.tensor(W))
            self.k = len(idx)
        elif mode == "rgb":
            self.register_buffer("W", torch.tensor(cie_rgb_weights(np.asarray(wl)), dtype=torch.float32))
            self.k = 3
        elif mode == "all":
            self.conv = nn.Conv2d(B, k, 1)
        elif mode == "bin":   # mean of k groups of adjacent bands (for 3D models, full HSI)
            edges = np.linspace(0, B, k + 1).round().astype(int)
            W = np.zeros((k, B), np.float32)
            for i in range(k):
                W[i, edges[i]:edges[i + 1]] = 1.0 / (edges[i + 1] - edges[i])
            self.register_buffer("W", torch.tensor(W))
        else:
            raise ValueError(mode)

    def centers(self):
        return self.lo + (self.hi - self.lo) * torch.sigmoid(self.u)

    def weights(self):
        if self.mode == "concrete":
            if self.training and not self.hard:
                u = torch.rand_like(self.logits).clamp(1e-9, 1 - 1e-9)
                g = -torch.log(-torch.log(u))  # Gumbel(0,1) noise
                return F.softmax((self.logits + g) / self.T, dim=1)
            return F.one_hot(self.logits.argmax(1), self.logits.shape[1]).float()
        if self.mode == "led":
            c = self.centers()[:, None]
            w = torch.exp(-0.5 * ((self.wl[None] - c) / self.sigma) ** 2)
            return w / w.sum(1, keepdim=True)
        return self.W

    def selected_nm(self):
        if self.mode == "concrete":
            return self.wl[self.logits.argmax(1)].tolist()
        if self.mode == "led":
            return self.centers().tolist()
        if self.mode == "fixed":
            return self.wl[self.W.argmax(1)].tolist()
        return None

    def forward(self, x):
        if self.mode == "all":
            return self.conv(x)
        return torch.einsum("kb,nbhw->nkhw", self.weights().to(x.dtype), x)

# ============================================================================ backbone


def adapt_first_conv(conv, k):
    new = nn.Conv2d(k, conv.out_channels, conv.kernel_size, conv.stride, conv.padding,
                    conv.dilation, conv.groups, conv.bias is not None)
    with torch.no_grad():
        new.weight.copy_(conv.weight.mean(1, keepdim=True).repeat(1, k, 1, 1) * 3.0 / k)
        if conv.bias is not None:
            new.bias.copy_(conv.bias)
    return new


class YoloCls(nn.Module):
    def __init__(self, name, k):
        super().__init__()
        from ultralytics import YOLO
        net = YOLO(f"{name}.pt").model
        layers = list(net.model)
        layers[0].conv = adapt_first_conv(layers[0].conv, k)
        head = layers[-1]
        head.linear = nn.Linear(head.linear.in_features, 2)
        self.body = nn.Sequential(*layers[:-1])
        self.head = head
        for p in self.parameters():
            p.requires_grad_(True)

    def forward(self, x, mask=None):
        h = self.head
        x = self.body(x)
        return h.linear(h.drop(h.pool(h.conv(x)).flatten(1)))  # logits (stable across ultralytics versions)


class TVModel(nn.Module):
    def __init__(self, name, k):
        super().__init__()
        import torchvision.models as tvm
        weights = {"mobilenet_v3_small": "IMAGENET1K_V1", "efficientnet_b0": "IMAGENET1K_V1",
                   "resnet18": "IMAGENET1K_V1", "swin_t": "IMAGENET1K_V1"}[name]
        try:
            m = getattr(tvm, name)(weights=weights)
        except Exception as e:
            if os.environ.get("WAJIB_PRETRAINED") == "1":      # never use random weights silently
                raise SystemExit(f"pretrained weights {name} are missing: {e}")
            print(f"  (pretrained weights {name} could not be downloaded: {e}; using random initialisation)", flush=True)
            m = getattr(tvm, name)(weights=None)
        if name == "resnet18":
            m.conv1 = adapt_first_conv(m.conv1, k)
            m.fc = nn.Linear(m.fc.in_features, 2)
        elif name == "swin_t":   # pretrained transformer (Liu et al. 2021); patch embedding adapted to k channels
            m.features[0][0] = adapt_first_conv(m.features[0][0], k)
            m.head = nn.Linear(m.head.in_features, 2)
        else:
            m.features[0][0] = adapt_first_conv(m.features[0][0], k)
            last = m.classifier[-1]
            m.classifier[-1] = nn.Linear(last.in_features, 2)
        self.m = m

    def forward(self, x, mask=None):
        return self.m(x)


class SpecPool(nn.Module):
    """Control C1 without spatial information: channel means inside the mask -> MLP."""
    def __init__(self, k):
        super().__init__()
        self.mlp = nn.Sequential(nn.BatchNorm1d(k), nn.Linear(k, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 2))

    def forward(self, x, mask):
        m = mask[:, None].to(x.dtype)
        v = (x * m).sum((2, 3)) / m.sum((2, 3)).clamp_min(1)
        return self.mlp(v)


class DeepSets(nn.Module):
    """Permutation-invariant control C2: nonlinear per-pixel MLP, then mean + standard deviation + maximum over the egg
    pixels. It sees the whole DISTRIBUTION of the pixel spectra but not the POSITION of a pixel. size='s': about 0.15 M
    parameters; size='l': about the size of YOLO11s (5.4 M)."""
    def __init__(self, k, size="s", keep=0.5):
        super().__init__()
        w, hid = ((64, 128, 256), 128) if size == "s" else ((256, 512, 1024), 1536)
        self.keep = keep              # augmentation: every training step uses a random part of the pixels
        L, i = [nn.BatchNorm1d(k)], k
        for o in w:
            L += [nn.Linear(i, o, bias=False), nn.BatchNorm1d(o), nn.GELU()]
            i = o
        self.phi = nn.Sequential(*L)
        self.rho = nn.Sequential(nn.BatchNorm1d(3 * i), nn.Linear(3 * i, hid), nn.GELU(), nn.Dropout(0.2),
                                 nn.Linear(hid, 2))

    def forward(self, x, mask):
        n = x.shape[0]
        sel = mask.bool()
        if self.training and self.keep < 1:
            sub = sel & (torch.rand(sel.shape, device=sel.device) < self.keep)
            sel = torch.where((sub.flatten(1).sum(1) > 16)[:, None, None], sub, sel)
        # without gradients (evaluation, BN statistics): 8 eggs at a time to keep the peak GPU memory small
        step = n if torch.is_grad_enabled() else 8
        return self.rho(torch.cat([self.pool(x[j:j + step], sel[j:j + step]) for j in range(0, n, step)], 0))

    def pool(self, x, sel):
        n = x.shape[0]
        idx = sel.nonzero(as_tuple=True)[0]                     # egg index of every pixel
        h = self.phi(x.permute(0, 2, 3, 1)[sel]).float()       # (P, C)
        with torch.autocast(x.device.type, enabled=False):
            z = torch.zeros(n, h.shape[1], device=x.device)
            cnt = torch.bincount(idx, minlength=n).clamp_min(1).float()[:, None]
            mu = z.index_add(0, idx, h) / cnt
            var = (z.index_add(0, idx, h * h) / cnt - mu * mu).clamp_min(0)
            mx = torch.full_like(z, -1e4).scatter_reduce(
                0, idx[:, None].expand(-1, h.shape[1]), h, "amax", include_self=True)
        return torch.cat([mu, (var + 1e-6).sqrt(), mx], 1)


class SetBlock(nn.Module):
    """Residual block per pixel: LayerNorm -> Linear -> GELU -> Linear. The last layer starts at zero, so a block starts
    as the identity and the deep network stays stable."""
    def __init__(self, w, h):
        super().__init__()
        self.n, self.a, self.b = nn.LayerNorm(w), nn.Linear(w, h), nn.Linear(h, w)
        nn.init.zeros_(self.b.weight)
        nn.init.zeros_(self.b.bias)

    def forward(self, x):
        return x + self.b(F.gelu(self.a(self.n(x))))


class DeepSetsRes(nn.Module):
    """Permutation-invariant control C2-L with the capacity and depth of YOLO11s. Residual MLP per pixel (20 blocks,
    256-512-256 units), then mean + standard deviation + maximum over the egg pixels, then a small MLP: 5.4 million
    parameters in 43 linear layers (YOLO11s: 5.45 million, 40 layers). It replaces 'deepsets_l' (wide, no residual
    connections), whose loss diverged. Every pixel is processed on its own, so the arrangement of the pixels is never
    seen. Uses n_pix random pixels per egg in training and testing."""
    def __init__(self, k, width=256, blocks=20, n_pix=4096):
        super().__init__()
        self.n_pix, self.hemat = n_pix, os.environ.get("HEMAT_MEMORI") == "1"
        self.inp = nn.Linear(k, width)
        self.blocks = nn.ModuleList(SetBlock(width, 2 * width) for _ in range(blocks))
        self.out = nn.LayerNorm(width)
        self.rho = nn.Sequential(nn.BatchNorm1d(3 * width), nn.Linear(3 * width, 128), nn.GELU(), nn.Dropout(0.2),
                                 nn.Linear(128, 2))

    def forward(self, x, mask):
        sel = mask.flatten(1).bool()
        P = min(self.n_pix, int(sel.sum(1).min()))
        idx = torch.rand(sel.shape, device=x.device).masked_fill(~sel, -1.0).topk(P, 1).indices       # P egg pixels
        v = x.flatten(2).gather(2, idx[:, None].expand(-1, x.shape[1], -1)).transpose(1, 2)           # (n, P, k)
        step = len(v) if torch.is_grad_enabled() else 8
        return self.rho(torch.cat([self.pool(v[j:j + step]) for j in range(0, len(v), step)], 0))

    def pool(self, v):
        h = self.inp(v)
        for b in self.blocks:
            if self.hemat and torch.is_grad_enabled():
                h = torch.utils.checkpoint.checkpoint(b, h, use_reentrant=False)
            else:
                h = b(h)
        h = self.out(h).float()
        with torch.autocast(h.device.type, enabled=False):
            mu = h.mean(1)
            sd = ((h - mu[:, None]).square().mean(1) + 1e-6).sqrt()
            return torch.cat([mu, sd, h.amax(1)], 1)


# ---------------------------------------------------------------- spatial perturbations


def shuffle_blocks(x, mask, b):
    """Permute the positions of the b x b blocks that lie entirely inside the egg (b = 1: all egg pixels). The spectra stay
    the same; only their arrangement changes. Blocks that touch the outline of the egg stay in place."""
    n, c, H, W = x.shape
    gh, gw = H // b, W // b
    v = mask[:, :gh * b, :gw * b].float()
    ok = (F.avg_pool2d(v[:, None], b)[:, 0] > 0.999).flatten(1)          # (n, G)
    G = ok.shape[1]
    pos = torch.arange(G, device=x.device, dtype=torch.float32)[None].expand(n, -1) / G
    src = torch.where(ok, torch.rand(n, G, device=x.device), 10 + pos).argsort(1)
    dst = torch.where(ok, pos, 10 + pos).argsort(1)
    core = x[:, :, :gh * b, :gw * b]
    t = core.reshape(n, c, gh, b, gw, b).permute(0, 1, 3, 5, 2, 4).reshape(n, c * b * b, G)
    e = lambda i: i[:, None].expand(-1, c * b * b, -1)   # noqa: E731
    t = torch.empty_like(t).scatter_(2, e(dst), t.gather(2, e(src)))
    t = t.reshape(n, c, b, b, gh, gw).permute(0, 1, 4, 2, 5, 3).reshape(n, c, gh * b, gw * b)
    if gh * b == H and gw * b == W:
        return t
    out = x.clone()
    out[:, :, :gh * b, :gw * b] = t
    return out


def norm_radius(mask):
    """Normalised distance from the centre of the egg (0 = centre, 1 = rim)."""
    n, H, W = mask.shape
    m = mask.float()
    yy, xx = torch.meshgrid(torch.arange(H, device=m.device, dtype=torch.float32),
                            torch.arange(W, device=m.device, dtype=torch.float32), indexing="ij")
    a = m.sum((1, 2)).clamp_min(1)
    cy, cx = (m * yy).sum((1, 2)) / a, (m * xx).sum((1, 2)) / a
    r = torch.sqrt((yy[None] - cy[:, None, None]) ** 2 + (xx[None] - cx[:, None, None]) ** 2)
    return r / (r * m).flatten(1).amax(1).clamp_min(1)[:, None, None]


def perturb(x, mask, kind):
    """kind: 'block<b>' (permute blocks), 'nocentre<r>' (remove the centre r < r0), 'norim<r>' (remove the rim r >= r0),
    'flat' (every pixel = mean of the egg). Suffix 'm' of nocentre/norim: the removed region is filled with the mean of
    the egg (the outline is kept) instead of zero. Returns the new (x, mask)."""
    if not kind:
        return x, mask
    if kind.startswith("block"):
        return shuffle_blocks(x, mask, int(kind[5:])), mask
    if kind == "flat":
        m = mask[:, None].to(x.dtype)
        return (x * m).sum((2, 3), keepdim=True) / m.sum((2, 3), keepdim=True).clamp_min(1) * m, mask
    r, fill = norm_radius(mask), kind.endswith("m")
    kind = kind.rstrip("m")
    if kind.startswith("nocentre"):
        mk = mask.bool() & (r >= float(kind[8:]))
    elif kind.startswith("norim"):
        mk = mask.bool() & (r < float(kind[5:]))
    else:
        raise ValueError(kind)
    if fill:
        m = mask[:, None].to(x.dtype)
        mu = (x * m).sum((2, 3), keepdim=True) / m.sum((2, 3), keepdim=True).clamp_min(1)
        return torch.where(mk[:, None], x, mu * m), mask
    return x * mk[:, None].to(x.dtype), mk


class HybridSN(nn.Module):
    """HSI-specific comparison: 3D->2D CNN (after HybridSN, Roy et al. 2020), image-level classification, from scratch."""
    def __init__(self, k):
        super().__init__()

        def c3(i, o, ks):
            return nn.Sequential(nn.Conv3d(i, o, ks, 2, padding=(ks[0] // 2, 1, 1), bias=False),
                                 nn.BatchNorm3d(o), nn.ReLU(inplace=True))
        self.f3 = nn.Sequential(c3(1, 8, (7, 3, 3)), c3(8, 16, (5, 3, 3)), c3(16, 32, (3, 3, 3)))
        with torch.no_grad():
            d = self.f3(torch.zeros(1, 1, k, 32, 32)).shape[2]
        self.f2 = nn.Sequential(nn.Conv2d(32 * d, 128, 3, 1, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
                                nn.Conv2d(128, 256, 3, 2, 1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, 2))

    def forward(self, x, mask=None):
        z = self.f3(x.unsqueeze(1))
        n, c, d, h, w = z.shape
        return self.head(self.f2(z.reshape(n, c * d, h, w)))


class SSFTT(nn.Module):
    """HSI-specific transformer (after SSFTT, Sun et al. 2022): 3D->2D convolutions, weighted tokeniser (L tokens),
    one transformer encoder layer, class token. Image-level classification, from scratch."""
    def __init__(self, k, L=4, dim=64):
        super().__init__()
        self.c3 = nn.Sequential(nn.Conv3d(1, 8, 3, 2, 1, bias=False), nn.BatchNorm3d(8), nn.ReLU(inplace=True))
        with torch.no_grad():
            d = self.c3(torch.zeros(1, 1, k, 16, 16)).shape[2]
        self.c2 = nn.Sequential(nn.Conv2d(8 * d, dim, 3, 2, 1, bias=False), nn.BatchNorm2d(dim), nn.ReLU(inplace=True),
                                nn.Conv2d(dim, dim, 3, 2, 1, bias=False), nn.BatchNorm2d(dim), nn.ReLU(inplace=True))
        self.wa = nn.Linear(dim, L, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.randn(1, L + 1, dim) * 0.02)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(dim, 4, 2 * dim, 0.1, batch_first=True), 1)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 2))

    def forward(self, x, mask=None):
        z = self.c3(x.unsqueeze(1))
        n, c, d, h, w = z.shape
        f = self.c2(z.reshape(n, c * d, h, w)).flatten(2).transpose(1, 2)   # (n, hw, dim)
        a = torch.softmax(self.wa(f), dim=1)                                  # spatial weights per token
        t = a.transpose(1, 2) @ self.wv(f)                                    # (n, L, dim)
        t = torch.cat([self.cls.expand(n, -1, -1), t], 1) + self.pos
        return self.head(self.enc(t)[:, 0])


def make_backbone(name, k):
    if name == "hybridsn":
        return HybridSN(k)
    if name == "ssftt":
        return SSFTT(k)
    if name.startswith("yolo"):
        return YoloCls(name, k)
    if name == "specpool":
        return SpecPool(k)
    if name == "deepsets_r":
        return DeepSetsRes(k)
    if name in ("deepsets", "deepsets_l"):
        return DeepSets(k, "l" if name.endswith("_l") else "s")
    return TVModel(name, k)


class Net(nn.Module):
    def __init__(self, cfg, wl):
        super().__init__()
        self.cfg = cfg
        self.sel = Selector(cfg["selector"], wl, cfg.get("k", 3), cfg.get("bands"), cfg.get("fwhm", 20.0))
        self.backbone = make_backbone(cfg["backbone"], self.sel.k)

    def normalize(self, x, mask):
        m = mask[:, None].to(x.dtype)
        pn = self.cfg.get("pixnorm", "log")
        if pn == "log":    # log intensity (calibrated camera); no normalisation between channels
            x = torch.log(x.clamp_min(1e-3))
        elif pn == "img":   # divide by the mean intensity of the egg (removes global illumination and thickness)
            mu = (x * m).sum((1, 2, 3), keepdim=True) / (m.sum((1, 2, 3), keepdim=True) * x.shape[1]).clamp_min(1)
            x = torch.log(x.clamp_min(0) / mu.clamp_min(1e-6) + 1e-3)
        elif pn == "snv":  # SNV per pixel across channels
            x = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-6)
        return x * m

    def forward(self, cube, mask, chan_jitter=0.0):
        if self.cfg["selector"] in ("all", "bin"):   # SNV per pixel over the 300 bands, then a linear projection
            m = mask[:, None].float()
            out = []
            for j in range(0, len(cube), 16):
                c = cube[j:j + 16].float()
                c = (c - c.mean(1, keepdim=True)) / (c.std(1, keepdim=True) + 1e-6) * m[j:j + 16]
                out.append(self.sel(c))
            x = torch.cat(out) * m
            x, mask = perturb(x, mask, self.cfg.get("perturb"))
        else:
            x = self.sel(cube)
            if chan_jitter > 0:  # simulated drift of the LED intensity per channel
                x = x * (1 + chan_jitter * (2 * torch.rand(x.shape[0], x.shape[1], 1, 1, device=x.device) - 1))
            x = self.normalize(x, mask)
        return self.backbone(x, mask)

# ============================================================================ training


def scale_in(net, x):
    """raw float16 -> intensity units. For the selectors all/bin the conversion to float is done for 16 eggs at a time in
    forward() (SNV per pixel does not depend on the scale), which keeps the peak memory small."""
    return x if net.cfg["selector"] in ("all", "bin") else x.float() / 4096.0


def augment(x, m):
    if torch.rand(1).item() < 0.5:
        x, m = x.flip(-1), m.flip(-1)
    if torch.rand(1).item() < 0.5:
        x, m = x.flip(-2), m.flip(-2)
    r = int(torch.randint(0, 4, (1,)).item())
    if r:
        x, m = torch.rot90(x, r, (-2, -1)), torch.rot90(m, r, (-2, -1))
    s = 1 + 0.1 * (2 * torch.rand(x.shape[0], 1, 1, 1, device=x.device) - 1)
    if x.dtype == torch.float16:      # selectors all/bin: the intensity factor s is removed again by the SNV per pixel
        return x, m
    return x * s, m


@torch.no_grad()
def init_concrete_fisher(sel, data, masks, y, tr, scale=3.0, gap=5):
    """Start of the concrete logits: k peaks of the Fisher score (mean SNV spectra, TRAINING DATA only), >= gap bands apart."""
    spec = []
    for i in range(0, len(tr), 64):
        b = torch.as_tensor(tr[i:i + 64], device=data.device)
        m = masks[b][:, None].float()
        spec.append(((data[b].float() * m).sum((2, 3)) / m.sum((2, 3)).clamp_min(1)).cpu())
    X = torch.cat(spec).numpy()
    X = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-9)
    yy = np.asarray(y)[tr]
    a, b = X[yy == 1], X[yy == 0]
    f = (a.mean(0) - b.mean(0)) ** 2 / (a.var(0) + b.var(0) + 1e-12)
    chosen = []
    for j in np.argsort(-f):
        if all(abs(j - c) >= gap for c in chosen):
            chosen.append(int(j))
        if len(chosen) == sel.k:
            break
    B = sel.logits.shape[1]
    grid = np.arange(B)
    L = np.stack([scale * np.exp(-((grid - c) / 3.0) ** 2) for c in chosen])
    sel.logits.data.copy_(torch.tensor(L, dtype=torch.float32, device=sel.logits.device))


@torch.no_grad()
def recalibrate_bn(net, data, masks, idx, dev, bs=64):
    """Recompute the BatchNorm statistics on all training eggs (no augmentation) before evaluation."""
    bns = [m for m in net.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    if not bns:
        return
    for m in bns:
        m.reset_running_stats()
        m.momentum = None  # cumulative mean
    net.train()
    net.sel.hard = True
    for mod in net.modules():
        if isinstance(mod, nn.Dropout):
            mod.eval()
    use_amp = dev.type == "cuda"
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_amp):
        bl = [np.asarray(idx[i:i + bs]) for i in range(0, len(idx), bs)]
        bl = [b for b in bl if len(b) >= 2]
        for b, x in zip(bl, batches_of(data, bl)):
            net(scale_in(net, x), masks[torch.as_tensor(b, device=dev)])


def run_fold(cfg, data, masks, y, tr, te, wl, dev, log_every=10, return_net=False):
    torch.manual_seed(cfg.get("seed", 0))
    np.random.seed(cfg.get("seed", 0))
    net = Net(cfg, wl).to(dev)
    if cfg["selector"] == "concrete" and cfg.get("init", "fisher") == "fisher":
        # note: Fisher scores are computed on SNV spectra of the training fold
        init_concrete_fisher(net.sel, data, masks, y, tr, cfg.get("init_scale", 3.0))
    ep, bs = cfg.get("epochs", 40), cfg.get("batch", 32)
    off = None
    if cfg.get("anchor") == "pls":
        o_tr, o_te, _ = pls_anchor_offsets(ANCHOR["X"], np.asarray(y), ANCHOR["g"], np.asarray(tr), np.asarray(te))
        off = torch.zeros(len(y), device=dev)
        off[torch.as_tensor(tr, device=dev)] = torch.tensor(o_tr, dtype=torch.float32, device=dev)
        off[torch.as_tensor(te, device=dev)] = torch.tensor(o_te, dtype=torch.float32, device=dev)

    def add_off(logit, idx):
        if off is None:
            return logit
        o = off[idx]
        return logit.float() + torch.stack([torch.zeros_like(o), o], 1)
    sel_params = [p for n, p in net.named_parameters() if n.startswith("sel.")]
    other = [p for n, p in net.named_parameters() if not n.startswith("sel.")]
    groups = [{"params": other, "lr": cfg.get("lr", 1e-3)}]
    if sel_params:
        groups.append({"params": sel_params, "weight_decay": 0.0,
                       "lr": cfg.get("sel_lr", {"concrete": 5e-2, "led": 1e-2}.get(cfg["selector"], 1e-3))})
    opt = torch.optim.AdamW(groups, weight_decay=cfg.get("wd", 1e-4))
    T0, T1 = cfg.get("T0", 10.0), cfg.get("T1", 0.1)
    use_amp = dev.type == "cuda"
    tr_t = torch.as_tensor(tr, device=dev)
    yt = torch.as_tensor(np.array(y), device=dev)
    spe = math.ceil(len(tr) / bs)
    # concrete: stage 1 = search bands (annealed Gumbel), stage 2 = bands locked + new LR schedule for the backbone
    hard_frac = cfg.get("hard_frac", 0.4) if cfg["selector"] == "concrete" else 0.0
    ep_fix = int(round(ep * hard_frac))
    stages = [("cari", ep - ep_fix), ("kunci", ep_fix)] if ep_fix else [("latih", ep)]
    hist = []
    for name, n_ep in stages:
        if n_ep <= 0:
            continue
        net.sel.hard = name == "kunci"
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups],
                                                    total_steps=n_ep * spe, pct_start=0.1)
        for e in range(n_ep):
            net.train()
            net.sel.T = T0 * (T1 / T0) ** (e / max(n_ep - 1, 1))
            perm = tr_t[torch.randperm(len(tr_t), device=dev)]
            tot = 0.0
            bl = [perm[i:i + bs] for i in range(0, len(perm), bs)]
            sisa1 = len(bl[-1]) < 2                 # a last batch with a single egg is skipped (BatchNorm)
            bl = bl[:-1] if sisa1 else bl
            pc = perm.cpu().numpy()                 # one synchronisation per epoch; the batch indices are then read from the CPU
            for b, x in zip(bl, batches_of(data, [pc[i * bs:(i + 1) * bs] for i in range(len(bl))])):
                x = scale_in(net, x)
                m = masks[b]
                x, m = augment(x, m)
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_amp):
                    logit = add_off(net(x, m, chan_jitter=cfg.get("chan_jitter", 0.03)), b)
                    loss = F.cross_entropy(logit.float(), yt[b], label_smoothing=0.05)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
                sched.step()
                tot = tot + loss.detach() * len(b)
            if sisa1:
                sched.step()
            hist.append(float(tot) / len(tr))
    recalibrate_bn(net, data, masks, tr, dev)
    net.eval()
    scores = []
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_amp):
        bl = [np.asarray(te[i:i + 64]) for i in range(0, len(te), 64)]
        for b, x in zip(bl, batches_of(data, bl)):
            b, x = torch.as_tensor(b, device=dev), scale_in(net, x)
            p, nrep = 0, (4 if str(cfg.get("perturb", "")).startswith("block") or cfg["backbone"] == "deepsets_r" else 1)
            for flip in (False, True) * nrep:  # light test-time augmentation
                xx, mm = (x.flip(-1), masks[b].flip(-1)) if flip else (x, masks[b])
                p = p + F.softmax(add_off(net(xx, mm).float(), b), 1)[:, 1]
            scores.append((p / (2 * nrep)).cpu().numpy())
    sel_nm = net.sel.selected_nm()
    if return_net:
        return np.concatenate(scores), hist, sel_nm, net
    return np.concatenate(scores), hist, sel_nm


ANCHOR = {}   # filled by main(): mean spectra of the CSV (X) and dates (g) in the order of the manifest


def pls_anchor_offsets(X, y, g, tr, te):
    """PLS-DA logit (SNV) as a fixed offset. Training eggs: cross-fitted scores (GroupKFold by date inside the training
    data, no leakage); test eggs: PLS trained on all training dates. Score -> logit by Platt scaling."""
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import GroupKFold
    Xs = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-12)
    ytr, gtr = y[tr], g[tr]
    splits = list(GroupKFold(min(5, len(np.unique(gtr)))).split(tr, ytr, gtr))

    def fp(a_idx, b_idx, nc):
        m = PLSRegression(n_components=min(nc, len(a_idx) - 1), scale=True).fit(Xs[a_idx], y[a_idx].astype(float))
        return m.predict(Xs[b_idx]).ravel()
    best = (-1, None, None)
    for nc in (2, 5, 10, 15, 20, 27, 30):
        cf = np.zeros(len(tr))
        for a_, b_ in splits:
            cf[b_] = fp(tr[a_], tr[b_], nc)
        sc = balanced_accuracy_score(ytr, cf > 0.5)
        if sc > best[0]:
            best = (sc, nc, cf)
    _, nc, cf = best
    lr = LogisticRegression(C=1e6, max_iter=2000).fit(cf[:, None], ytr)
    return lr.decision_function(cf[:, None]), lr.decision_function(fp(tr, te, nc)[:, None]), nc


def make_configs(path):
    vip5 = [499, 510, 520, 659, 672]
    C = []
    for k in (3, 5, 8):
        C.append({"tag": f"yolo11s_concrete_k{k}", "backbone": "yolo11s-cls", "selector": "concrete", "k": k})
        C.append({"tag": f"yolo11s_led_k{k}", "backbone": "yolo11s-cls", "selector": "led", "k": k})
        C.append({"tag": f"specpool_concrete_k{k}", "backbone": "specpool", "selector": "concrete", "k": k,
                  "epochs": 150, "lr": 3e-3})
    C.append({"tag": "yolo11s_rgb", "backbone": "yolo11s-cls", "selector": "rgb"})
    C.append({"tag": "yolo11s_vip5", "backbone": "yolo11s-cls", "selector": "fixed", "bands": vip5})
    C.append({"tag": "yolo11s_all16", "backbone": "yolo11s-cls", "selector": "all", "k": 16})
    C.append({"tag": "specpool_all16", "backbone": "specpool", "selector": "all", "k": 16, "epochs": 150, "lr": 3e-3})
    C.append({"tag": "yolo11s_concrete_k5_imgnorm", "backbone": "yolo11s-cls", "selector": "concrete", "k": 5,
              "pixnorm": "img"})
    C.append({"tag": "yolo11s_concrete_k5_randinit", "backbone": "yolo11s-cls", "selector": "concrete", "k": 5,
              "init": "random"})
    for bb in ("yolo11n-cls", "yolo11m-cls", "mobilenet_v3_small", "efficientnet_b0", "resnet18"):
        C.append({"tag": f"{bb.replace('-cls','')}_concrete_k5", "backbone": bb, "selector": "concrete", "k": 5})
    with open(path, "w") as f:
        for c in C:
            f.write(json.dumps(c) + "\n")
    print(f"{len(C)} configurations written to {path}")


def make_configs_nca(path, path_temporal):
    """Additional experiments of the first version (fixed before their results were seen)."""
    C = []
    for bb in ("resnet18", "mobilenet_v3_small", "efficientnet_b0", "yolo11n-cls", "yolo11m-cls"):
        C.append({"tag": f"{bb.replace('-cls', '')}_all16", "backbone": bb, "selector": "all", "k": 16})
    for k in (4, 8, 32, 64):
        C.append({"tag": f"yolo11s_all{k}", "backbone": "yolo11s-cls", "selector": "all", "k": k})
        C.append({"tag": f"specpool_all{k}", "backbone": "specpool", "selector": "all", "k": k, "epochs": 150, "lr": 3e-3})
    C.append({"tag": "hybridsn_bin75", "backbone": "hybridsn", "selector": "bin", "k": 75, "epochs": 80})
    yolo = {"backbone": "yolo11s-cls", "selector": "all", "k": 16}
    spec = {"backbone": "specpool", "selector": "all", "k": 16, "epochs": 150, "lr": 3e-3}
    for s in range(5):
        C.append({"tag": "pls_anchor_yolo11s_all16" + (f"_s{s}" if s else ""), **yolo, "anchor": "pls", "seed": s})
    for s in range(3):
        C.append({"tag": "pls_anchor_specpool_all16" + (f"_s{s}" if s else ""), **spec, "anchor": "pls", "seed": s})
    with open(path, "w") as f:
        for c in C:
            f.write(json.dumps(c) + "\n")
    T = []
    for s in range(5):
        T.append({"tag": f"yolo11s_all16_s{s}", **yolo, "seed": s})
        T.append({"tag": f"pls_anchor_yolo11s_all16_s{s}", **yolo, "anchor": "pls", "seed": s})
    for s in range(3):
        T.append({"tag": f"specpool_all16_s{s}", **spec, "seed": s})
    with open(path_temporal, "w") as f:
        for c in T:
            f.write(json.dumps(c) + "\n")
    print(f"{len(C)} configurations -> {path}; {len(T)} temporal configurations -> {path_temporal}")


def make_configs_tf(path):
    """Transformer comparison."""
    C = [{"tag": "swin_t_all16", "backbone": "swin_t", "selector": "all", "k": 16, "lr": 3e-4},
         {"tag": "ssftt_bin75", "backbone": "ssftt", "selector": "bin", "k": 75, "epochs": 80}]
    with open(path, "w") as f:
        for c in C:
            f.write(json.dumps(c) + "\n")
    print(f"{len(C)} configurations -> {path}")


YOLO16 = {"backbone": "yolo11s-cls", "selector": "all", "k": 16}
SPEC16 = {"backbone": "specpool", "selector": "all", "k": 16, "epochs": 150, "lr": 3e-3}
SETS16 = {"backbone": "deepsets", "selector": "all", "k": 16, "epochs": 80}
SETL16 = {"backbone": "deepsets_l", "selector": "all", "k": 16, "epochs": 80}


def make_configs_rev1(outdir):
    """Experiments of revision 1, part 1. All fixed BEFORE their results were seen. One file per stage."""
    st = lambda base, s: base + (f"_s{s}" if s else "")   # noqa: E731   seed 0 has no suffix (older convention)
    F_ = {}
    # stage 1: stronger controls (comment 4) + equal numbers of seeds (comment 8)
    a = []
    for s in range(5):
        a.append({"tag": st("deepsets_all16", s), **SETS16, "seed": s})
        a.append({"tag": st("yolo11s_all16_permtrain", s), **YOLO16, "perturb": "block1", "seed": s})
        a.append({"tag": st("deepsetsL_all16", s), **SETL16, "seed": s})
    for s in (3, 4):
        a.append({"tag": st("pls_anchor_specpool_all16", s), **SPEC16, "anchor": "pls", "seed": s})
    a.append({"tag": "deepsets_all16_lr3", **SETS16, "lr": 3e-3})
    F_["lodo_1kontrol"] = a
    # stage 2: forward temporal split, 5 seeds for all models
    a = []
    for s in range(5):
        a += [{"tag": f"yolo11s_all16_s{s}", **YOLO16, "seed": s},
              {"tag": f"specpool_all16_s{s}", **SPEC16, "seed": s},
              {"tag": f"deepsets_all16_s{s}", **SETS16, "seed": s},
              {"tag": f"yolo11s_all16_permtrain_s{s}", **YOLO16, "perturb": "block1", "seed": s},
              {"tag": f"pls_anchor_yolo11s_all16_s{s}", **YOLO16, "anchor": "pls", "seed": s},
              {"tag": f"pls_anchor_specpool_all16_s{s}", **SPEC16, "anchor": "pls", "seed": s}]
    F_["temporal"] = a                                 # also used for the temporal_inner split (thresholds, comment 10)
    # stage 3: spatial tests with RETRAINING (no distribution shift; comment 7)
    a = []
    for s in range(3):
        for kd in ("block4", "block8", "block16", "nocentre0.707", "norim0.707"):
            a.append({"tag": st(f"yolo11s_all16_{kd.replace('.', '')}", s), **YOLO16, "perturb": kd, "seed": s})
    F_["lodo_3spasial"] = a
    # stage 4: all projection widths, seeds 1-4 (seed 0 existed; comment 5)
    a = []
    for s in range(1, 5):
        for k in (4, 8, 32, 64):
            a.append({"tag": f"yolo11s_all{k}_s{s}", **YOLO16, "k": k, "seed": s})
            a.append({"tag": f"specpool_all{k}_s{s}", **SPEC16, "k": k, "seed": s})
    F_["lodo_4lebar"] = a
    # stage 5: inner validation (5 date-grouped folds within the training data of every outer fold): choice of k and fusion weight (comments 5, 8)
    a = []
    for k in (16, 8, 32, 4, 64):
        a.append({"tag": f"yolo11s_all{k}", **YOLO16, "k": k})
        a.append({"tag": f"specpool_all{k}", **SPEC16, "k": k})
    F_["nested"] = a
    Path(outdir).mkdir(parents=True, exist_ok=True)
    for nm, C in F_.items():
        with open(Path(outdir) / f"{nm}.jsonl", "w") as f:
            for c in C:
                f.write(json.dumps(c) + "\n")
        print(f"  {nm:15s} {len(C):3d} configurations")


SETR16 = {"backbone": "deepsets_r", "selector": "all", "k": 16, "epochs": 80}


def make_configs_rev2(outdir):
    """Experiments of revision 1, part 2. All fixed BEFORE their results were seen (see ANALYSIS_PLAN.md). One file per stage."""
    st = lambda base, s: base + (f"_s{s}" if s else "")   # noqa: E731
    F_ = {}
    # stage 1: permutation-invariant control with the capacity of YOLO11s (comment 4)
    a = [{"tag": st("deepsetsR_all16", s), **SETR16, "seed": s} for s in range(5)]
    a += [{"tag": "deepsetsR_all16_lr03", **SETR16, "lr": 3e-4}]                                  # check of the learning rate
    a += [{"tag": st("yolo11s_all16_permtrain_e80", s), **YOLO16, "perturb": "block1", "epochs": 80, "seed": s}
          for s in range(5)]                                                                      # check: C3 trained twice as long
    F_["r2_kontrol"] = a
    # stage 2: the same control in the forward split (also for temporal_inner)
    F_["r2_temporal"] = [{"tag": f"deepsetsR_all16_s{s}", **SETR16, "seed": s} for s in range(5)]
    # stage 3: rolling retraining (every test date: train on all earlier dates; comments 9 and 10)
    a, b = [], []
    for s in range(5):
        a += [{"tag": f"yolo11s_all16_s{s}", **YOLO16, "seed": s}, {"tag": f"specpool_all16_s{s}", **SPEC16, "seed": s},
              {"tag": f"pls_anchor_yolo11s_all16_s{s}", **YOLO16, "anchor": "pls", "seed": s},
              {"tag": f"pls_anchor_specpool_all16_s{s}", **SPEC16, "anchor": "pls", "seed": s}]
        b += [{"tag": f"yolo11s_all16_s{s}", **YOLO16, "seed": s}, {"tag": f"specpool_all16_s{s}", **SPEC16, "seed": s}]
    F_["r2_bergulir"], F_["r2_bergulir_dalam"] = a, b
    # stage 4: random 70/15/15 split (10 repetitions) for the networks
    F_["r2_acak"] = b
    # stage 5: without the 57 flagged eggs, 5 seeds, including control C3 (comment 2)
    F_["r2_bersih"] = b + [{"tag": f"yolo11s_all16_permtrain_s{s}", **YOLO16, "perturb": "block1", "seed": s} for s in range(5)]
    # stage 6: spatial tests with retraining: seeds 3-4 of the existing ones, 5 seeds of the new ones (comment 7)
    a = []
    for kd in ("block4", "block8", "block16", "nocentre0.707", "norim0.707", "flat", "block2", "block32"):
        for s in (range(5) if kd in ("flat", "block2", "block32") else (3, 4)):
            a.append({"tag": st(f"yolo11s_all16_{kd.replace('.', '')}", s), **YOLO16, "perturb": kd, "seed": s})
    F_["r2_spasial"] = a
    # stages 7 and 8: seeds 1-4 of the other backbones, HSI-specific networks and reduced sensors (seed 0 existed)
    a, b = [], []
    for s in range(1, 5):
        for bb in ("yolo11n-cls", "yolo11m-cls", "resnet18", "mobilenet_v3_small", "efficientnet_b0"):
            a.append({"tag": f"{bb.replace('-cls', '')}_all16_s{s}", "backbone": bb, "selector": "all", "k": 16, "seed": s})
        a.append({"tag": f"hybridsn_bin75_s{s}", "backbone": "hybridsn", "selector": "bin", "k": 75, "epochs": 80, "seed": s})
        a.append({"tag": f"ssftt_bin75_s{s}", "backbone": "ssftt", "selector": "bin", "k": 75, "epochs": 80, "seed": s})
        for k in (8, 5, 3):
            b.append({"tag": f"yolo11s_led_k{k}_s{s}", "backbone": "yolo11s-cls", "selector": "led", "k": k, "seed": s})
            b.append({"tag": f"yolo11s_concrete_k{k}_s{s}", "backbone": "yolo11s-cls", "selector": "concrete", "k": k, "seed": s})
            b.append({"tag": f"specpool_concrete_k{k}_s{s}", "backbone": "specpool", "selector": "concrete", "k": k,
                      "epochs": 150, "lr": 3e-3, "seed": s})
        b.append({"tag": f"yolo11s_vip5_s{s}", "backbone": "yolo11s-cls", "selector": "fixed", "bands": [499, 510, 520, 659, 672], "seed": s})
        b.append({"tag": f"yolo11s_rgb_s{s}", "backbone": "yolo11s-cls", "selector": "rgb", "seed": s})
    F_["r2_backbone"], F_["r2_sensor"] = a, b
    Path(outdir).mkdir(parents=True, exist_ok=True)
    for nm, C in F_.items():
        with open(Path(outdir) / f"{nm}.jsonl", "w") as f:
            for c in C:
                f.write(json.dumps(c) + "\n")
        print(f"  {nm:18s} {len(C):3d} configurations")


def make_configs_rev3(outdir):
    """Last experiments of revision 1: the architecture is selected in inner folds, for image networks and for networks that
    do not see the arrangement of the pixels. Fixed on 27 December 2026, before their results were seen (ANALYSIS_PLAN.md, part 2)."""
    st = lambda base, s: base + (f"_s{s}" if s else "")   # noqa: E731
    CITRA = {bb.replace("-cls", "") + "_all16": {"backbone": bb, "selector": "all", "k": 16}
             for bb in ("mobilenet_v3_small", "efficientnet_b0", "yolo11n-cls", "yolo11m-cls", "resnet18")}
    LR03 = {"deepsetsR_all16_lr03": {**SETR16, "lr": 3e-4}}
    ACAK = {f"{t}_permtrain": {**CITRA[t], "perturb": "block1"} for t in ("mobilenet_v3_small_all16", "efficientnet_b0_all16")}
    F_ = {}
    # stage 1: C2-L with a learning rate of 3e-4, seeds 1-4 (seed 0 existed); the two best backbones on permuted pixels, 5 seeds
    F_["r3_lodo"] = [{"tag": st("deepsetsR_all16_lr03", s), **LR03["deepsetsR_all16_lr03"], "seed": s} for s in range(1, 5)] + \
                    [{"tag": st(t, s), **c, "seed": s} for s in range(5) for t, c in ACAK.items()]
    # stage 2: inner folds (seed 0) for the choice of the architecture; YOLO11s and C1 are already in runs_nested
    F_["r3_nested"] = [{"tag": t, **c} for t, c in {
        **CITRA, "yolo11s_all16_permtrain": {**YOLO16, "perturb": "block1"}, **ACAK, "deepsets_all16": SETS16,
        "deepsetsR_all16": SETR16, **LR03}.items()]
    # stage 3: forward split for all candidates that did not exist yet (also for temporal_inner)
    F_["r3_temporal"] = [{"tag": f"{t}_s{s}", **c, "seed": s} for s in range(5) for t, c in {**CITRA, **LR03, **ACAK}.items()]
    Path(outdir).mkdir(parents=True, exist_ok=True)
    for nm, C in F_.items():
        with open(Path(outdir) / f"{nm}.jsonl", "w") as f:
            for c in C:
                f.write(json.dumps(c) + "\n")
        print(f"  {nm:18s} {len(C):3d} configurations")


class HostData:
    """Cubes stay in RAM (one memmap shared by all processes); only the current batch is on the GPU. GPU memory falls from
    about 12 GB of data + model to a few GB. The next batch is prepared in a background thread in pinned memory, so the
    GPU hardly waits."""
    CHUNK = 32

    def __init__(self, arr, rows, dev, ahead=4):
        self.a, self.rows, self.device, self.ahead = arr, np.asarray(rows), dev, ahead
        self.shape, self.cuda = (len(rows),) + arr.shape[1:], dev.type == "cuda"
        self.pool, self.free = ThreadPoolExecutor(ahead), queue.Queue()
        for _ in range(ahead + 1):
            t = torch.empty((self.CHUNK,) + arr.shape[1:], dtype=torch.float16)
            self.free.put((t.pin_memory() if self.cuda else t, None))

    def _gather(self, idx):
        buf, ev = self.free.get()
        if ev is not None:
            ev.synchronize()                       # the copy to the GPU that uses this buffer must finish first
        out = buf.numpy()
        for j, i in enumerate(self.rows[idx]):
            np.copyto(out[j], self.a[i])
        return buf, len(idx)

    def _send(self, item):
        buf, n = item
        ev = None
        if self.cuda:
            x = buf[:n].to(self.device, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record()
        else:
            x = buf[:n].clone()
        self.free.put((buf, ev))
        return x

    def stream(self, batches):
        """Yield a float16 tensor on the GPU for every list of indices (numpy), in order."""
        parts = [np.asarray(b) for b in batches]
        chunks = [(k, b[i:i + self.CHUNK]) for k, b in enumerate(parts) for i in range(0, len(b), self.CHUNK)]
        it, fut = iter(chunks), deque()

        def more():
            c = next(it, None)
            if c is not None:
                fut.append((c[0], self.pool.submit(self._gather, c[1])))
        for _ in range(self.ahead):
            more()
        cur, acc = 0, []
        try:
            while fut:
                k, f = fut.popleft()
                item = f.result()
                try:
                    x = self._send(item)
                except BaseException:                # e.g. GPU out of memory: do not lose the buffer
                    self.free.put((item[0], None))
                    raise
                more()
                if k != cur:
                    yield acc[0] if len(acc) == 1 else torch.cat(acc)
                    cur, acc = k, []
                acc.append(x)
                del x
            if acc:
                yield acc[0] if len(acc) == 1 else torch.cat(acc)
        finally:                                     # stopped half-way: return the queued buffers
            for _, f in fut:
                self.free.put((f.result()[0], None))

    def __getitem__(self, b):
        b = b.cpu().numpy() if torch.is_tensor(b) else np.asarray(b)
        return next(iter(list(self.stream([b]))))


def batches_of(data, idx_list):
    """One interface for the two ways of storing the data: tensor on the GPU or HostData (RAM)."""
    if isinstance(data, HostData):
        yield from data.stream([i.cpu().numpy() if torch.is_tensor(i) else i for i in idx_list])
    else:
        for i in idx_list:
            yield data[torch.as_tensor(i, device=data.device)]


def cache_path(d, res):
    return Path(d) / f"data_f16_r{res}.npy"


def build_cache(d, res):
    """Create once a version with `res` pixels from data_f16.npy (256 pixels, ~48 GB) -> ~12 GB, shared by all processes."""
    d, out = Path(d), cache_path(d, res)
    if out.exists():
        print(f"cache exists: {out}", flush=True)
        return
    arr = np.load(d / "data_f16.npy", mmap_mode="r")
    f = max(1, arr.shape[-1] // res)
    S, t0 = arr.shape[-1] // f, time.time()
    need = arr.shape[0] * arr.shape[1] * S * S * 2
    st = os.statvfs(d)
    if st.f_bavail * st.f_frsize < need * 1.1:
        raise SystemExit(f"not enough disk space in {d}: {need / 1e9:.0f} GB needed")
    tmp = out.with_suffix(".sebagian.npy")
    w = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(arr.shape[0], arr.shape[1], S, S))
    for i in range(0, arr.shape[0], 16):
        ch = torch.from_numpy(np.array(arr[i:i + 16])).float()
        w[i:i + 16] = (F.avg_pool2d(ch, f) if f > 1 else ch).half().numpy()
        if i % 160 == 0:
            print(f"  cache {i}/{arr.shape[0]} eggs ({time.time() - t0:.0f} s)", flush=True)
    w.flush()
    del w
    os.replace(tmp, out)
    print(f"cache finished: {out} ({need / 1e9:.1f} GB, {time.time() - t0:.0f} s)", flush=True)


def load_host(d, man, dev, res):
    d = Path(d)
    build_cache(d, res)
    arr = np.load(cache_path(d, res), mmap_mode="r")
    rows = man["row"].to_numpy()
    mk = torch.from_numpy(np.load(d / "masks.npy")[rows]).float()[:, None]
    f = mk.shape[-1] // arr.shape[-1]
    masks = ((F.avg_pool2d(mk, f) if f > 1 else mk)[:, 0] > 0.5).to(dev)
    return HostData(arr, rows, dev), masks


def cap_gpu(gb, dev):
    """Limit the GPU memory of this process, so that our own process fails and not another service on the same GPU."""
    if gb and dev.type == "cuda":
        total = torch.cuda.get_device_properties(dev).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, gb * 2 ** 30 / total), dev)


def with_retry(fn, label="", tries=20, wait=60):
    """The GPU is shared: if memory is exhausted for the moment, wait and try again."""
    for t in range(tries):
        try:
            return fn()
        except torch.cuda.OutOfMemoryError as e:
            msg = str(e).split(". ")[0]
        gc.collect()                               # outside the except block: tensors and generators in the traceback are released
        torch.cuda.empty_cache()
        print(f"!! GPU out of memory during {label} (attempt {t + 1}/{tries}): {msg}; waiting {wait} s", flush=True)
        time.sleep(wait)
    raise SystemExit(f"GPU still out of memory: {label}")


def load_data(d, man, dev, res):
    """Load the cubes to the GPU at resolution `res`: from the cache if it exists, otherwise from data_f16.npy (average pooling)."""
    d = Path(d)
    arr = np.load(cache_path(d, res) if cache_path(d, res).exists() else d / "data_f16.npy", mmap_mode="r")
    rows = man["row"].to_numpy()
    f = max(1, arr.shape[-1] // res)   # reduction factor, e.g. 256 -> 128 = 2
    S = arr.shape[-1] // f
    data = torch.empty((len(rows), arr.shape[1], S, S), dtype=torch.float16, device=dev)
    for i in range(0, len(rows), 16):    # load in steps to keep the temporary GPU memory small
        ch = torch.from_numpy(np.array(arr[rows[i:i + 16]])).to(dev).float()
        data[i:i + 16] = (F.avg_pool2d(ch, f) if f > 1 else ch).half()
        del ch
    mk = torch.from_numpy(np.load(d / "masks.npy")[rows]).float().to(dev)[:, None]
    fm = mk.shape[-1] // S
    masks = ((F.avg_pool2d(mk, fm) if fm > 1 else mk)[:, 0] > 0.5)
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return data, masks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make_configs")
    ap.add_argument("--make_configs_nca", nargs=2, metavar=("NCA", "TEMPORAL"))
    ap.add_argument("--make_configs_tf")
    ap.add_argument("--make_configs_rev1", metavar="FOLDER")
    ap.add_argument("--make_configs_rev2", metavar="FOLDER")
    ap.add_argument("--make_configs_rev3", metavar="FOLDER")
    ap.add_argument("--anchor_csv", default="", help="spectra_reference.csv (required for configurations with anchor=pls)")
    ap.add_argument("--split", default="lodo", choices=["lodo", "temporal", "nested", "temporal_inner", "rolling",
                                                          "rolling_inner", "random"])
    ap.add_argument("--cut", default="18Dec", help="forward split: train up to this date, test on later dates")
    ap.add_argument("--data")
    ap.add_argument("--configs")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--only", default="", help="run only these tags (comma-separated)")
    ap.add_argument("--epochs", type=int, default=0, help="override the number of epochs (quick test)")
    ap.add_argument("--max_folds", type=int, default=0, help="limit the number of folds (quick test)")
    ap.add_argument("--res", type=int, default=256, help="input resolution (128 = about 11 GB of data on the GPU)")
    ap.add_argument("--ram", action="store_true", help="keep the cubes in RAM, send batches (saves GPU memory)")
    ap.add_argument("--gpu_cap", type=float, default=0, help="GPU memory limit of this process (GB); 0 = no limit")
    ap.add_argument("--build_cache", action="store_true", help="only create the cache for the resolution --res")
    ap.add_argument("--exclude", default="", help="CSV with a column 'Sample ID': eggs to leave out (sensitivity analysis)")
    a = ap.parse_args()
    if a.make_configs:
        return make_configs(a.make_configs)
    if a.make_configs_nca:
        return make_configs_nca(*a.make_configs_nca)
    if a.make_configs_tf:
        return make_configs_tf(a.make_configs_tf)
    if a.make_configs_rev1:
        return make_configs_rev1(a.make_configs_rev1)
    if a.make_configs_rev2:
        return make_configs_rev2(a.make_configs_rev2)
    if a.make_configs_rev3:
        return make_configs_rev3(a.make_configs_rev3)

    d = Path(a.data)
    if a.build_cache:
        return build_cache(d, a.res)
    man = pd.read_csv(d / "manifest.csv")
    if a.exclude:
        ex = set(pd.read_csv(a.exclude)["Sample ID"].astype(str))
        n0 = len(man)
        man = man[~man["Sample ID"].isin(ex)].reset_index(drop=True)
        print(f"[rank {a.rank}] left out {n0 - len(man)} eggs ({len(man)} remain)", flush=True)
    wl = np.array(json.load(open(d / "meta.json"))["wavelengths"])
    ngpu = torch.cuda.device_count()
    dev = torch.device(f"cuda:{a.rank % ngpu}" if ngpu else "cpu")
    t0 = time.time()
    cap_gpu(a.gpu_cap, dev)
    data, masks = (load_host if a.ram else load_data)(d, man, dev, a.res)
    y = man["y"].to_numpy()
    dates = man["date"].to_numpy()
    if dev.type == "cuda":
        free, total = torch.cuda.mem_get_info(dev)
        print(f"[rank {a.rank}] free GPU memory after loading: {free/2**30:.1f} / {total/2**30:.0f} GiB", flush=True)
    print(f"[rank {a.rank}] data {tuple(data.shape)} in {'RAM -> ' if a.ram else ''}{dev} ({(time.time()-t0)/60:.1f} min)", flush=True)

    cfgs = [json.loads(l) for l in open(a.configs) if l.strip()]
    if a.only:
        keep = set(a.only.split(","))
        cfgs = [c for c in cfgs if c["tag"] in keep]
    if any(c.get("anchor") for c in cfgs):
        import baseline as BL
        df, X, _, _ = BL.load(a.anchor_csv)
        pos = {sid.upper(): i for i, sid in enumerate(df["Sample ID"])}
        idx = [pos[str(s).upper()] for s in man["Sample ID"]]
        ANCHOR["X"], ANCHOR["g"] = X[idx], dates
        assert (df["y"].to_numpy()[idx] == y).all(), "label CSV != manifest"
        print(f"[rank {a.rank}] CSV spectra for the PLS anchor: {X[idx].shape}", flush=True)
    def inner(tr, name):
        """Five date-grouped folds within the training indices `tr`: [(name, inner training, inner validation)]."""
        from sklearn.model_selection import GroupKFold
        return [(f"{name}in{j}", tr[i], tr[v]) for j, (i, v) in
                enumerate(GroupKFold(min(5, len(np.unique(dates[tr])))).split(tr, y[tr], dates[tr]))]
    mon = {"Nov": 11, "Dec": 12, "Jan": 13, "Feb": 14}
    key = lambda s: (mon[s[2:]], int(s[:2]))   # noqa: E731
    if a.split in ("nested", "temporal_inner", "rolling", "rolling_inner", "random"):
        if a.split == "nested":
            jobs = [z for f in sorted(np.unique(dates)) for z in inner(np.where(dates != f)[0], f"{f}__")]
        elif a.split == "temporal_inner":
            jobs = inner(np.where([key(d) <= key(a.cut) for d in dates])[0], "")
        elif a.split == "random":              # the same splits as random_split in paper_statistics.py
            from sklearn.model_selection import train_test_split
            jobs = []
            for r in range(10):
                a1, tmp = train_test_split(np.arange(len(y)), test_size=.30, stratify=y, random_state=r)
                va, ts = train_test_split(tmp, test_size=.50, stratify=y[tmp], random_state=r)
                jobs.append((f"rand{r}", np.sort(np.r_[a1, va]), np.sort(ts)))
        else:                                    # rolling: test date d, trained on all dates before d
            jobs = []
            first = sorted((d for d in np.unique(dates) if key(d) > key(a.cut)), key=key)[1:]    # the first one = the forward split
            for d in first:
                t = np.where([key(x) < key(d) for x in dates])[0]
                jobs += [(d, t, np.where(dates == d)[0])] if a.split == "rolling" else inner(t, f"{d}__")
        if a.max_folds:
            jobs = jobs[:a.max_folds]
        mine = jobs[a.rank::a.world]
        print(f"[rank {a.rank}] split {a.split}: {len(jobs)} fold, {len(mine)} for this rank", flush=True)
    elif a.split == "temporal":
        is_tr = np.array([key(d) <= key(a.cut) for d in dates])
        splits = [("temporal", np.where(is_tr)[0], np.where(~is_tr)[0])]
        cfgs = cfgs[a.rank::a.world]       # one split: distribute the configurations over the GPUs
        mine = splits
        print(f"[rank {a.rank}] forward split: train on {is_tr.sum()} eggs ({len(set(dates[is_tr]))} dates), "
              f"test on {(~is_tr).sum()} eggs ({len(set(dates[~is_tr]))} dates)", flush=True)
    else:
        folds = sorted(np.unique(dates))
        if a.max_folds:
            folds = folds[:a.max_folds]
        mine = [(f, np.where(dates != f)[0], np.where(dates == f)[0])
                for i, f in enumerate(folds) if i % a.world == a.rank]
    n_all = len(cfgs) * len(mine)
    n_done = sum((Path(a.out) / c["tag"] / f"fold_{m[0]}.json").exists() for c in cfgs for m in mine)
    t_start, n_new = time.time(), 0
    print(f"[rank {a.rank}] {n_all} jobs, {n_done} already done", flush=True)
    for cfg in cfgs:
        if a.epochs:
            cfg["epochs"] = a.epochs
        od = Path(a.out) / cfg["tag"]
        od.mkdir(parents=True, exist_ok=True)
        json.dump(cfg, open(od / "config.json", "w"))
        for fd, tr, te in mine:
            fp = od / f"fold_{fd}.json"
            if fp.exists():
                continue
            t1 = time.time()
            s, hist, nm = with_retry(lambda: run_fold(cfg, data, masks, y, tr, te, wl, dev), f"{cfg['tag']} {fd}")
            acc = float(((s > 0.5).astype(int) == y[te]).mean())
            tmp = fp.with_suffix(f".tmp{a.rank}")        # write, then rename: safe if the process is interrupted
            with open(tmp, "w") as fo:
                json.dump({"fold": fd, "ids": man["Sample ID"].iloc[te].tolist(), "y": y[te].tolist(),
                           "score": s.tolist(), "loss": hist, "selected_nm": nm, "sec": time.time() - t1}, fo)
            os.replace(tmp, fp)
            n_new += 1
            eta = (time.time() - t_start) / n_new * (n_all - n_done - n_new) / 3600
            print(f"[rank {a.rank}] {cfg['tag']:28s} fold {fd}: acc={acc:.3f} last_loss={hist[-1]:.3f} "
                  f"band={None if nm is None else [round(v) for v in nm]} ({time.time()-t1:.0f}s) "
                  f"| {n_done + n_new}/{n_all}, about {eta:.1f} jam"
                  + (f" | puncak GPU {torch.cuda.max_memory_reserved(dev) / 2 ** 30:.1f} GB" if ngpu else ""), flush=True)


if __name__ == "__main__":
    main()
