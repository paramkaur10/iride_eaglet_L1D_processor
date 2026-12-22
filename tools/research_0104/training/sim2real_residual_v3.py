#!/usr/bin/env python3
"""
sim2real_residual_v3.py: Full Track C v3 upgrade.
Key fixes over v2:
  1. 18-ch L1C-only features: adds multi-scale local B/G & R/G contrast + log-luminance + abs albedo.
  2. Exact full-scene Sim-to-Real scene_stats (eliminates train/test bge_z mismatch).
  3. Luminance-gated ResidualCorrector module (protects dark/shadow pixels, +/-0.42 lit headroom).
  4. ResNet34 U-Net, 256x256 crops (2.56 km), satellite-balanced sampling, EMA weights, AMP, 4-way TTA.
  5. Neutral-safe CIELAB loss + patch-mean chromaticity bias loss + spatial TV smoothness.
"""
import argparse
import copy
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import rasterio
import torch
import torch.nn as nn
from rasterio.enums import Resampling
from rasterio.transform import Affine
from scipy import ndimage

FOLDS = 4
PATCH = 256
BATCH = 12
STEPS = 1400
IN_CHANNELS = 18
MAX_LOG_DELTA = 0.42
FLOOR = 0.003
ENCODER_NAME = "resnet34"


def fast_norm_blur(arr, ok, size):
    """O(1)-per-pixel normalized two-pass box blur (Gaussian approximation, nodata-safe)."""
    w = ok.astype("float32")
    a = np.where(ok, arr, 0.0).astype("float32")
    num = ndimage.uniform_filter(ndimage.uniform_filter(a, size=size, mode="nearest"), size=size, mode="nearest")
    den = ndimage.uniform_filter(ndimage.uniform_filter(w, size=size, mode="nearest"), size=size, mode="nearest")
    return np.where(den > 1e-4, num / np.maximum(den, 1e-4), arr).astype("float32")


def scene_stats_vals(vals):
    """Compute scene normalization stats from (3, N) valid reflectance pixels."""
    vals = np.maximum(vals.astype("float32"), 1e-4)
    lo = np.percentile(vals, 2, axis=1).astype("float32")
    span = float(np.percentile((vals - lo[:, None]).ravel(), 98))
    lg = np.log(vals)
    x_med = float(np.median(lg[0] - lg[1]))
    y_arr = lg[2] - lg[1]
    y_med = float(np.median(y_arr))
    y_iqr = max(float(np.percentile(y_arr, 75) - np.percentile(y_arr, 25)), 0.02)
    g_med = float(np.median(lg[1]))
    return lo, max(span, 1e-4), x_med, y_med, y_iqr, g_med


def scene_stats(img, mask):
    vals = img[:, mask]
    if vals.shape[1] < 500:
        vals = img[:, np.isfinite(img).all(0) & (img > 1e-4).all(0)]
    return scene_stats_vals(vals)


def build_input(E_bal, P0, amap, e_st, p_st, ok):
    """
    18-channel strictly L1C-only input:
      0..2:   quicklook-stretched E_bal RGB
      3..4:   raw ln(E_R/E_G), ln(E_B/E_G)
      5..6:   full-scene centered ln(E_R/E_G), z-scored ln(E_B/E_G)
      7..9:   local contrast (310m R/G, 310m B/G, 750m B/G)
      10..12: quicklook-stretched P0 (01.03) RGB
      13..14: ln(P0_R/P0_G), ln(P0_B/P0_G)
      15:     around_map v in [0, 1]
      16:     scene-relative log luminance ln(E_G) - g_med
      17:     absolute albedo scale E_G / 0.30
    """
    lo_e, sp_e, xm_e, ym_e, yi_e, gm_e = e_st
    lo_p, sp_p = p_st[0], p_st[1]

    E_safe = np.maximum(E_bal, 1e-4).astype("float32")
    P_safe = np.maximum(P0, 1e-4).astype("float32")

    rgb_e = np.clip((E_safe - lo_e[:, None, None]) / sp_e, 0.0, 1.0) ** (1.0 / 1.6)
    lge = np.log(E_safe)
    rge = np.clip(lge[0] - lge[1], -1.5, 1.5)
    bge = np.clip(lge[2] - lge[1], -1.5, 1.5)
    rge_c = np.clip(rge - xm_e, -1.5, 1.5)
    bge_z = np.clip((bge - ym_e) / yi_e, -3.5, 3.5)

    rge_loc = np.clip((rge - fast_norm_blur(rge, ok, 31)) / 0.10, -3.5, 3.5)
    bge_loc = np.clip((bge - fast_norm_blur(bge, ok, 31)) / 0.10, -3.5, 3.5)
    bge_loc_wide = np.clip((bge - fast_norm_blur(bge, ok, 75)) / 0.12, -3.5, 3.5)

    rgb_p = np.clip((P_safe - lo_p[:, None, None]) / sp_p, 0.0, 1.0) ** (1.0 / 1.6)
    lgp = np.log(P_safe)
    rgp = np.clip(lgp[0] - lgp[1], -1.5, 1.5)
    bgp = np.clip(lgp[2] - lgp[1], -1.5, 1.5)

    v = np.where(np.isfinite(amap), np.clip(amap, 0.0, 1.0), 0.35).astype("float32")
    log_lum = np.clip(lge[1] - gm_e, -2.0, 2.0)
    abs_alb = np.clip(E_safe[1] / 0.30, 0.0, 1.5)

    feat = np.concatenate(
        [
            rgb_e,
            rge[None], bge[None],
            rge_c[None], bge_z[None],
            rge_loc[None], bge_loc[None], bge_loc_wide[None],
            rgb_p,
            rgp[None], bgp[None],
            v[None],
            log_lum[None],
            abs_alb[None],
        ],
        axis=0,
    ).astype("float32")
    feat[:, ~ok] = 0.0
    return feat


class ResidualCorrector(nn.Module):
    """Zero-initialized, luminance-gated, zero-mean chromaticity residual U-Net."""

    def __init__(self, encoder_name=ENCODER_NAME, encoder_weights="imagenet"):
        super().__init__()
        import segmentation_models_pytorch as smp

        self.unet = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=IN_CHANNELS,
            classes=3,
        )
        for mod in self.unet.segmentation_head.modules():
            if isinstance(mod, nn.Conv2d):
                nn.init.zeros_(mod.weight)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)

    def forward(self, x):
        raw = self.unet(x)
        lum_p = x[:, 10:13].mean(dim=1, keepdim=True)
        gate = torch.clamp((lum_p - 0.05) / 0.25, 0.20, 1.0)
        delta = MAX_LOG_DELTA * torch.tanh(raw) * gate
        return delta - delta.mean(dim=1, keepdim=True)


@torch.no_grad()
def predict_delta_map(net, feat, device, tile=512, stride=352):
    """Tiled inference with 4-way D4 TTA and smooth cosine-weighted overlap blending."""
    _, H, W = feat.shape
    acc = np.zeros((3, H, W), dtype="float32")
    wgt = np.zeros((H, W), dtype="float32")

    def blend_window(sh, sw):
        wy = 0.20 + 0.80 * np.sin(np.linspace(0.0, np.pi, sh, dtype="float32"))
        wx = 0.20 + 0.80 * np.sin(np.linspace(0.0, np.pi, sw, dtype="float32"))
        return wy[:, None] * wx[None, :]

    for y0 in range(0, H, stride):
        for x0 in range(0, W, stride):
            y1, x1 = min(y0 + tile, H), min(x0 + tile, W)
            sub = feat[:, y0:y1, x0:x1]
            sh, sw = sub.shape[1:]
            ph, pw = (32 - sh % 32) % 32, (32 - sw % 32) % 32
            if ph or pw:
                sub = np.pad(sub, ((0, 0), (0, ph), (0, pw)), mode="reflect")
            t0 = torch.from_numpy(sub[None]).to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                d0 = net(t0)[0]
                d1 = torch.flip(net(torch.flip(t0, [3]))[0], [2])
                d2 = torch.flip(net(torch.flip(t0, [2]))[0], [1])
                d3 = torch.flip(net(torch.flip(t0, [2, 3]))[0], [1, 2])
            dm = (0.25 * (d0 + d1 + d2 + d3)).float()[:, :sh, :sw].cpu().numpy()
            dm = dm - dm.mean(axis=0, keepdims=True)
            win = blend_window(sh, sw)
            acc[:, y0:y1, x0:x1] += dm * win[None]
            wgt[y0:y1, x0:x1] += win
    return acc / np.maximum(wgt[None], 1e-6)


def extract_crop(arr, y0, x0, size, is_mask=False):
    if arr.ndim == 2:
        h, w = arr.shape
        sub = arr[y0 : min(y0 + size, h), x0 : min(x0 + size, w)]
        ph, pw = size - sub.shape[0], size - sub.shape[1]
        if ph or pw:
            mode = "constant" if is_mask else "edge"
            sub = np.pad(sub, ((0, ph), (0, pw)), mode=mode)
        return sub.copy()
    _, h, w = arr.shape
    sub = arr[:, y0 : min(y0 + size, h), x0 : min(x0 + size, w)]
    ph, pw = size - sub.shape[1], size - sub.shape[2]
    if ph or pw:
        sub = np.pad(sub, ((0, 0), (0, ph), (0, pw)), mode="edge")
    return sub.copy()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repo", type=Path, default=Path("/repo"))
    ap.add_argument("--aux", type=Path)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--encoder", type=str, default=ENCODER_NAME)
    a = ap.parse_args()

    warnings.simplefilter("ignore", RuntimeWarning)
    sys.path.insert(0, str(a.repo / "tools"))
    sys.path.insert(0, str(a.repo / "dist"))
    import build_lut_v4 as bv  # noqa: E402

    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    tpl = bv.read_aux(a.aux or bv.newest_aux(a.repo / "aux"))
    lut = bv.Lut(tpl["axes"], tpl["window"])
    bal = np.asarray(tpl["balance"], "float64")
    shares = np.asarray(tpl["shares"], "float64")
    fit = json.loads((a.work / "fit.json").read_text())
    mean_off = np.asarray(fit.get("offsets", [0.035, 0.027, 0.047]), "float32")
    prods = bv.load_inventory(a.work)
    groups = bv.acquisition_groups(prods)
    t0 = time.time()
    say(f"Track C v3 | Device: {device} | encoder: {a.encoder} | patch: {PATCH} | steps/fold: {a.steps}")
    say(f"shares: {np.round(shares, 4)} | mean_off: {np.round(mean_off, 4)}")

    M_XYZ = torch.tensor(
        [[0.4124564, 0.3575761, 0.1804375],
         [0.2126729, 0.7151522, 0.0721750],
         [0.0193339, 0.1191920, 0.9503041]],
        dtype=torch.float32, device=device,
    )
    W_REF = torch.tensor([0.95047, 1.00000, 1.08883], dtype=torch.float32, device=device)

    def rgb03_to_lab(rgb_b3hw):
        c = torch.clamp(rgb_b3hw / 0.3, 0.0, 1.0)
        lin = torch.where(c <= 0.04045, c / 12.92, torch.pow((c + 0.055) / 1.055, 2.4))
        xyz = torch.einsum("ij,bjhw->bihw", M_XYZ, lin) / W_REF[None, :, None, None]
        eps = (6.0 / 29.0) ** 3
        f = torch.where(
            xyz > eps,
            torch.pow(torch.clamp(xyz, min=eps), 1.0 / 3.0),
            xyz / (3.0 * (6.0 / 29.0) ** 2) + 4.0 / 29.0,
        )
        L = 116.0 * f[:, 1] - 16.0
        aa = 500.0 * (f[:, 0] - f[:, 1])
        bb = 200.0 * (f[:, 1] - f[:, 2])
        return torch.stack([L, aa, bb], dim=1)

    data = {}
    for i, p in enumerate(prods):
        d = bv.load_pairs(a.work, p)
        eag_p = a.work / "eag10" / f"{p['stem']}.npz"
        comp, _ = bv.load_composite(a.work, p)
        if d is None or comp is None or not eag_p.exists() or not p.get("calibration_ok", True):
            continue
        ez = np.load(eag_p)
        E_raw = ez["refl"].astype("float32")
        if E_raw.shape[1:] != comp.shape[1:]:
            continue
        E_bal = E_raw / bal.astype("float32")[:, None, None]
        okE = np.isfinite(E_bal).all(0) & (E_bal > 1e-4).all(0)
        if okE.sum() < 4000:
            continue

        r_all, c_all = d["row"], d["col"]
        clear_id = int(np.bincount(ez["cls"][r_all, c_all]).argmax())
        ok_clear = ez["cls"] == clear_id

        amap = lut.around_map(np.where(okE[None], E_bal, np.nan), tpl["veg_share"]).astype("float32")
        ok_lut = okE & np.isfinite(amap)
        P0 = np.zeros_like(E_bal)
        P0[:, ok_lut] = lut.apply(tpl["q"], E_bal[:, ok_lut].T, amap[ok_lut]).T.astype("float32")

        e_st = scene_stats(E_bal, ok_lut & ok_clear)
        p_st = scene_stats(P0, ok_lut & ok_clear)
        feat_full = build_input(np.where(ok_lut[None], E_bal, 0.0), P0, amap, e_st, p_st, ok_lut)

        okS = np.isfinite(comp).all(0) & (comp > 1e-4).all(0)
        valid_tr = ok_lut & ok_clear & okS
        if valid_tr.sum() < 2000:
            continue
        kk_scene = float(np.median(P0[:, valid_tr].sum(0) / np.maximum(comp[:3, valid_tr].sum(0), 1e-5)))
        P0_norm = np.where(ok_lut[None], np.maximum(P0 / max(kk_scene, 1e-4), FLOOR), 0.0).astype("float32")

        s_valid_pts = comp[:, valid_tr]
        a_valid_pts = amap[valid_tr]
        rng_i = np.random.default_rng(1000 + i)
        n_sub = min(10_000, s_valid_pts.shape[1])
        sub_sel = rng_i.choice(s_valid_pts.shape[1], size=n_sub, replace=False)
        s4_sub = s_valid_pts[:, sub_sel].astype("float32")
        amap_sub = a_valid_pts[sub_sel].astype("float32")

        X = d["e_refl"].astype("float64") / bal
        S4 = d["s2"].astype("float64")
        ok_p = (X > 0).all(1) & (S4 > 0).all(1) & ok_lut[r_all, c_all]
        idx = np.flatnonzero(ok_p)
        if len(idx) < 2000:
            continue
        np.random.default_rng(i).shuffle(idx)
        idx = idx[:60_000]

        data[p["stem"]] = dict(
            p=p, group=groups[p["stem"]],
            feat_full=feat_full,
            P0_norm=P0_norm,
            comp=np.where(okS[None], comp, 0.0).astype("float32"),
            okE=ok_lut, valid_tr=valid_tr,
            s4_sub=s4_sub, amap_sub=amap_sub,
            r=r_all[idx], c=c_all[idx], E=X[idx], S=S4[idx], around=amap[r_all[idx], c_all[idx]],
        )

    say(f"Loaded {len(data)} products with precomputed 18-ch features ({time.time() - t0:.0f} s)")

    gl = sorted({d["group"] for d in data.values()})
    fold_of_group = {g: k % FOLDS for k, g in enumerate(gl)}
    for d in data.values():
        d["fold"] = fold_of_group[d["group"]]

    def make_sampler_weights(train_list):
        sat_cnt = {}
        for d in train_list:
            sat_cnt[d["p"]["sat"]] = sat_cnt.get(d["p"]["sat"], 0) + 1
        w = np.array([1.0 / np.sqrt(sat_cnt[d["p"]["sat"]]) for d in train_list], dtype="float64")
        return w / w.sum()

    def sample_batch(train_list, probs, rng):
        xs, p0s, tgts, ms = [], [], [], []
        tries = 0
        while len(xs) < BATCH and tries < BATCH * 20:
            tries += 1
            d = train_list[int(rng.choice(len(train_list), p=probs))]
            h, w = d["okE"].shape
            y0 = int(rng.integers(0, max(1, h - PATCH + 1)))
            x0 = int(rng.integers(0, max(1, w - PATCH + 1)))
            m = extract_crop(d["valid_tr"], y0, x0, PATCH, is_mask=True)
            if m.sum() < 600:
                continue

            if rng.random() < 0.65:
                feat = extract_crop(d["feat_full"], y0, x0, PATCH)
                p0_t = extract_crop(d["P0_norm"], y0, x0, PATCH)
                tg = extract_crop(d["comp"][:3], y0, x0, PATCH)
                g_glob = float(np.exp(rng.normal(0.0, 0.08)))
                feat[17] = np.clip(feat[17] * g_glob, 0.0, 1.5)
            else:
                s4 = extract_crop(d["comp"], y0, x0, PATCH)
                okp = m.copy()
                sh = np.clip(shares + rng.normal(0.0, 0.032, size=3), 0.05, 0.58).astype("float32")
                veil = np.clip(mean_off + rng.normal(0.0, [0.025, 0.018, 0.032]), 0.001, 0.14).astype("float32")
                sat_gain = np.exp(rng.normal(0.0, [0.045, 0.0, 0.085])).astype("float32")

                e_sub = ((1.0 - sh[:, None]) * d["s4_sub"][:3] + sh[:, None] * d["s4_sub"][3:4] + veil[:, None]) * sat_gain[:, None]
                e_sub = np.maximum(e_sub, 1e-4)
                e_st = scene_stats_vals(e_sub)
                p0_sub = lut.apply(tpl["q"], e_sub.T, d["amap_sub"]).T.astype("float32")
                p_st = scene_stats_vals(p0_sub)

                e_sim = ((1.0 - sh[:, None, None]) * s4[:3] + sh[:, None, None] * s4[3:4] + veil[:, None, None]) * sat_gain[:, None, None]
                e_sim = np.maximum(e_sim, 1e-4)
                am = lut.around_map(np.where(okp[None], e_sim, np.nan), tpl["veg_share"]).astype("float32")
                am = np.where(np.isfinite(am), am, 0.35)
                p0_in = np.zeros_like(e_sim)
                p0_in[:, okp] = lut.apply(tpl["q"], e_sim[:, okp].T, am[okp]).T.astype("float32")
                kk_s = float(np.median(p0_in[:, okp].sum(0) / np.maximum(s4[:3, okp].sum(0), 1e-5)))
                p0_t = np.where(okp[None], np.maximum(p0_in / max(kk_s, 1e-4), FLOOR), 0.0).astype("float32")
                tg = s4[:3]
                feat = build_input(e_sim, p0_in, am, e_st, p_st, okp)

            krot = int(rng.integers(0, 4))
            m_c = m.copy()
            if krot:
                feat = np.rot90(feat, krot, axes=(1, 2)).copy()
                p0_t = np.rot90(p0_t, krot, axes=(1, 2)).copy()
                tg = np.rot90(tg, krot, axes=(1, 2)).copy()
                m_c = np.rot90(m_c, krot).copy()
            if rng.random() < 0.5:
                feat = feat[:, :, ::-1].copy()
                p0_t = p0_t[:, :, ::-1].copy()
                tg = tg[:, :, ::-1].copy()
                m_c = m_c[:, ::-1].copy()

            xs.append(feat)
            p0s.append(p0_t)
            tgts.append(tg)
            ms.append(m_c.astype("float32"))
        return (
            torch.from_numpy(np.stack(xs)).to(device, non_blocking=True),
            torch.from_numpy(np.stack(p0s)).to(device, non_blocking=True),
            torch.from_numpy(np.stack(tgts)).to(device, non_blocking=True),
            torch.from_numpy(np.stack(ms)).to(device, non_blocking=True),
        )

    fold_ckpts = []
    for k in range(FOLDS):
        train_list = [d for d in data.values() if d["fold"] != k]
        test_list = [d for d in data.values() if d["fold"] == k]
        if not test_list:
            continue
        probs = make_sampler_weights(train_list)
        net = ResidualCorrector(encoder_name=a.encoder, encoder_weights="imagenet").to(device)
        ema_net = copy.deepcopy(net).eval()
        for p_ in ema_net.parameters():
            p_.requires_grad_(False)

        enc_params = list(net.unet.encoder.parameters())
        enc_ids = {id(p_) for p_ in enc_params}
        dec_params = [p_ for p_ in net.parameters() if id(p_) not in enc_ids]
        opt = torch.optim.AdamW(
            [{"params": enc_params, "lr": 1.8e-4}, {"params": dec_params, "lr": 6.0e-4}],
            weight_decay=3e-4,
        )
        warmup = 100

        def lr_lambda(step):
            if step < warmup:
                return float(step + 1) / float(warmup)
            prog = float(step - warmup) / float(max(1, a.steps - warmup))
            return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        rng = np.random.default_rng(700 + k)
        t1 = time.time()
        net.train()

        for step in range(a.steps):
            xb, p0b, tgb, mb = sample_batch(train_list, probs, rng)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                delta = net(xb)
            delta = delta.float()
            pred = p0b * torch.exp(delta)
            lp = rgb03_to_lab(pred)
            lt = rgb03_to_lab(tgb)
            de = torch.sqrt(((lp - lt) ** 2).sum(dim=1) + 1e-4)

            is_dark = (tgb.sum(dim=1) < 0.14).float()
            is_g = (1.0 - is_dark) * (lt[:, 1] < -2.0).float()
            is_strong_g = (1.0 - is_dark) * (lt[:, 1] < -5.0).float()
            is_r = (1.0 - is_dark) * (1.0 - is_g) * (tgb[:, 0] > 1.08 * tgb[:, 1]).float()

            w_pix = 1.0 + 0.30 * is_g + 0.30 * is_r + 0.15 * is_dark
            loss_de = (de * mb * w_pix).sum() / (mb * w_pix).sum().clamp_min(1.0)
            loss_g_sign = (torch.relu(lp[:, 1] + 1.0) * is_strong_g * mb).sum() / (is_strong_g * mb).sum().clamp_min(1.0)

            m_sum = mb.sum(dim=(1, 2)).clamp_min(1.0)
            mean_lp_ab = (lp[:, 1:3] * mb[:, None]).sum(dim=(2, 3)) / m_sum[:, None]
            mean_lt_ab = (lt[:, 1:3] * mb[:, None]).sum(dim=(2, 3)) / m_sum[:, None]
            loss_bias = torch.sqrt(((mean_lp_ab - mean_lt_ab) ** 2).sum(dim=1) + 1e-4).mean()

            loss_reg = (delta ** 2).mean()
            loss_tv = (delta[:, :, 1:, :] - delta[:, :, :-1, :]).abs().mean() + (
                delta[:, :, :, 1:] - delta[:, :, :, :-1]
            ).abs().mean()

            loss = loss_de + 0.12 * loss_bias + 0.08 * loss_g_sign + 0.15 * loss_reg + 0.08 * loss_tv
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()

            ema_decay = min(0.995, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for pe, p_ in zip(ema_net.parameters(), net.parameters()):
                    pe.lerp_(p_, 1.0 - ema_decay)
                for be, b_ in zip(ema_net.buffers(), net.buffers()):
                    be.copy_(b_)

        ema_net.eval()
        ckpt = a.out / f"fold_{k}.pt"
        torch.save({"encoder": a.encoder, "state_dict": ema_net.state_dict()}, ckpt)
        fold_ckpts.append(ckpt)
        for d in test_list:
            dmap = predict_delta_map(ema_net, d["feat_full"], device)
            d["pred_delta"] = dmap[:, d["r"], d["c"]].T
        say(f"fold {k + 1}/{FOLDS}: trained {len(train_list)}, predicted {len(test_list)} ({time.time() - t1:.0f} s)")

    names = ["01.03 table", "Track C v3 (Full Fix)"]
    rows = []
    for d in data.values():
        E, S = d["E"], d["S"]
        T = S[:, :3]
        P0 = lut.apply(tpl["q"], E, d["around"])
        P_res = P0 * np.exp(d["pred_delta"])
        outs = {names[0]: P0, names[1]: P_res}

        lt = bv.srgb_to_lab(bv.show(T))
        s = T.sum(1)
        dark = s < np.percentile(s, 15)
        green = ~dark & (lt[:, 1] < -2)
        red = ~dark & ~green & (T[:, 0] / T[:, 1] > 1.08)

        for ver in names:
            P = np.maximum(outs[ver], FLOOR)
            kk = float(np.median(P.sum(1) / np.maximum(T.sum(1), 1e-6)))
            lp = bv.srgb_to_lab(bv.show(P / kk))
            de = np.linalg.norm(lp - lt, axis=1)
            rows.append(dict(
                product=d["p"]["label"], sat=d["p"]["sat"], version=ver,
                err=float(de.mean()),
                err_red=float(de[red].mean()) if red.sum() > 50 else np.nan,
                err_green=float(de[green].mean()) if green.sum() > 50 else np.nan,
                err_dark=float(de[dark].mean()),
                green_pct=float(100 * (lp[green, 1] < 0).mean()) if green.sum() > 50 else np.nan,
                red_rg=float(np.median(P[red, 0] / P[red, 1])) if red.sum() > 50 else np.nan,
                green_rg=float(np.median(P[green, 0] / P[green, 1])) if green.sum() > 50 else np.nan,
            ))

    summary = []
    for ver in names:
        sel = [r for r in rows if r["version"] == ver]
        summary.append({"version": ver, "n": len(sel)} | {
            c_: round(float(np.nanmean([r[c_] for r in sel])), 2)
            for c_ in ("err", "err_red", "err_green", "err_dark", "green_pct", "red_rg", "green_rg")
        })
    say("\n=== TRACK C v3: 31 SCENES (4-fold leave-acq-out, L1C-only) ===")
    say(bv.table_text(summary))

    by_p = {}
    for r in rows:
        by_p.setdefault(r["product"], {})[r["version"]] = r
    wins = sum(v[names[1]]["err"] < v[names[0]]["err"] for v in by_p.values())
    say(f"Beat 01.03 on {wins} / {len(by_p)} products")

    by_sat = {}
    for v in by_p.values():
        a_, b_ = v[names[0]], v[names[1]]
        by_sat.setdefault(a_["sat"], []).append((a_["err"], b_["err"], a_["green_pct"], b_["green_pct"]))
    say("\nBY SATELLITE:")
    for sat, vals in sorted(by_sat.items()):
        arr = np.array(vals, float)
        say(
            f"  {sat} (n={len(vals):2d}): err {np.nanmean(arr[:,0]):.2f} -> {np.nanmean(arr[:,1]):.2f} "
            f"({np.nanmean(arr[:,1]-arr[:,0]):+.2f}) | green% {np.nanmean(arr[:,2]):.1f}% -> {np.nanmean(arr[:,3]):.1f}%"
        )

    erows = []
    try:
        import rome_dig as rd  # noqa: E402

        enrico = [
            ("IME04 India 9Dec",
             Path("/var/tmp/enrico/l1c/IME04_1CSP__RGB3_20261209T052600_20261209T052602_20261209T115805_05248_R004_O_A02.zip"),
             Path("/var/tmp/enrico/s2_cache/IME04_20261209T052600_2026-12-08.tif")),
            ("IME05 29Nov",
             Path("/var/tmp/enrico/l1c/IME05_1CSP__RGB3_20261129T092401_20261129T092403_20261130T200518_09219_R027_O_A02.zip"),
             Path("/var/tmp/enrico/s2_cache/IME05_20261129T092401_2026-11-30.tif")),
            ("IME03 14Nov",
             Path("/var/tmp/enrico/l1c/IME03_1CSP__RGB3_20261114T102032_20261114T102034_20261127T210330_04871_R007_O_A02.zip"),
             Path("/var/tmp/enrico/s2_cache/IME03_20261114T102032_2026-11-15.tif")),
        ]
        nets = []
        for ck in fold_ckpts:
            payload = torch.load(ck, map_location=device)
            m = ResidualCorrector(encoder_name=payload["encoder"], encoder_weights=None).to(device)
            m.load_state_dict(payload["state_dict"])
            m.eval()
            nets.append(m)

        for label, zpath, s2path in enrico:
            if not zpath.exists() or not s2path.exists():
                continue
            l1c_tif, mnames = rd.members(zpath)
            cal, _ = rd.l1c_calibration(zpath, mnames)
            gains = np.array([cal[b][0] for b in (1, 2, 3)], dtype="float32")
            offs = np.array([cal[b][1] for b in (1, 2, 3)], dtype="float32")
            with rasterio.open(l1c_tif) as src:
                h10, w10 = src.height // 5, src.width // 5
                dn = src.read([1, 2, 3], out_shape=(3, h10, w10), resampling=Resampling.average).astype("float32")
                tf10 = src.transform * Affine.scale(src.width / w10, src.height / h10)
                crs = src.crs
            okE = (dn > 0).all(0)
            E_bal = (dn * gains[:, None, None] + offs[:, None, None]) / bal.astype("float32")[:, None, None]
            okE &= np.isfinite(E_bal).all(0) & (E_bal > 1e-4).all(0)
            okE = ndimage.binary_erosion(okE, iterations=2)

            amap = lut.around_map(np.where(okE[None], E_bal, np.nan), tpl["veg_share"]).astype("float32")
            ok_lut = okE & np.isfinite(amap)
            P0 = np.zeros_like(E_bal)
            P0[:, ok_lut] = lut.apply(tpl["q"], E_bal[:, ok_lut].T, amap[ok_lut]).T.astype("float32")
            e_st = scene_stats(E_bal, ok_lut)
            p_st = scene_stats(P0, ok_lut)
            feat = build_input(np.where(ok_lut[None], E_bal, 0.0), P0, amap, e_st, p_st, ok_lut)
            dmap = np.mean([predict_delta_map(m, feat, device) for m in nets], axis=0)
            P_res = np.where(ok_lut[None], np.maximum(P0 * np.exp(dmap), FLOOR), np.nan)
            P0_nan = np.where(ok_lut[None], np.maximum(P0, FLOOR), np.nan)

            with rasterio.open(s2path) as ref:
                T_full = ref.read().astype("float32")
                T_full = np.where(T_full > 0, T_full, np.nan)
                G0 = rd.onto(E_bal[1:2], tf10, crs, ref)[0]
                both = np.isfinite(T_full[:3]).all(0) & np.isfinite(G0)
                dr, dc, _ = rd.phase_shift(rd.edges(T_full[1], both), rd.edges(G0, both))
                moved = Affine.translation(dc * ref.transform.a, dr * ref.transform.e) * tf10
                P0_s2 = rd.onto(P0_nan, moved, crs, ref)
                Pr_s2 = rd.onto(P_res, moved, crs, ref)

            ok = np.isfinite(T_full[:3]).all(0) & np.isfinite(P0_s2).all(0) & np.isfinite(Pr_s2).all(0)
            ok = ndimage.binary_erosion(ok, iterations=2)
            T = T_full[:3, ok].T
            lt = bv.srgb_to_lab(bv.show(T))
            s = T.sum(1)
            dark = s < np.percentile(s, 15)
            green = ~dark & (lt[:, 1] < -2)
            red = ~dark & ~green & (T[:, 0] / T[:, 1] > 1.08)
            for ver, P_arr in [(names[0], P0_s2[:, ok].T), (names[1], Pr_s2[:, ok].T)]:
                kk = float(np.median(P_arr.sum(1) / np.maximum(T.sum(1), 1e-6)))
                lp = bv.srgb_to_lab(bv.show(P_arr / kk))
                de = np.linalg.norm(lp - lt, axis=1)
                erows.append(dict(
                    scene=label, version=ver,
                    err=round(float(de.mean()), 2),
                    err_red=round(float(de[red].mean()), 2) if red.sum() > 50 else np.nan,
                    err_green=round(float(de[green].mean()), 2) if green.sum() > 50 else np.nan,
                    err_dark=round(float(de[dark].mean()), 2),
                    green_pct=round(float(100 * (lp[green, 1] < 0).mean()), 1) if green.sum() > 50 else np.nan,
                    red_rg=round(float(np.median(P_arr[red, 0] / P_arr[red, 1])), 2) if red.sum() > 50 else np.nan,
                    green_rg=round(float(np.median(P_arr[green, 0] / P_arr[green, 1])), 2) if green.sum() > 50 else np.nan,
                ))
        say("\n=== ENRICO'S 3 REAL 2m SCENES (Track C v3 4-fold EMA ensemble, L1C-only) ===")
        say(bv.table_text(erows))
    except Exception as exc:
        say(f"\n[Enrico eval skipped: {exc}]")

    (a.out / "report.txt").write_text("\n".join(lines) + "\n")
    (a.out / "scores.json").write_text(json.dumps(rows, indent=2))
    (a.out / "enrico_scores.json").write_text(json.dumps(erows, indent=2))
    print(f"\nwritten: {a.out}/report.txt")


if __name__ == "__main__":
    main()
