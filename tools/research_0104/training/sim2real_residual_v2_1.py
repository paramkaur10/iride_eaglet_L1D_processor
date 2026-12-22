#!/usr/bin/env python3
"""
sim2real_residual_v2.py: Track C v2.
Zero-init ResNet18 U-Net predicting a bounded chromaticity residual on 01.03:
    P = P_0103 * exp(0.35 * tanh(net(x)))
Upgrades over v1:
  1. Sees 01.03's own output P0 (scale-invariant stretch + ratios) + around_map (13 ch total, zero S2 leakage).
  2. Real lut.around_map + realistic per-band veil/gain jitter in Sim-to-Real patches.
  3. Neutral-preserving CIELAB loss (gentler class weighting + L2 residual anchor).
  4. Saves checkpoints and evaluates the 4-fold ensemble directly on Enrico's 3 real 2m L1C failure scenes.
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
from rasterio.enums import Resampling
from rasterio.transform import Affine
from scipy import ndimage

FOLDS = 4
PATCH = 128
BATCH = 32
STEPS = 1200
MAX_LOG_DELTA = 0.35
FLOOR = 0.003


def scene_stats_vals(vals):
    vals = np.maximum(vals.astype("float32"), 1e-4)
    lo = np.percentile(vals, 2, axis=1).astype("float32")
    span = float(np.percentile((vals - lo[:, None]).ravel(), 98))
    lg = np.log(vals)
    x_med = float(np.median(lg[0] - lg[1]))
    y_arr = lg[2] - lg[1]
    y_med = float(np.median(y_arr))
    y_iqr = max(float(np.percentile(y_arr, 75) - np.percentile(y_arr, 25)), 0.02)
    return lo, max(span, 1e-4), x_med, y_med, y_iqr


def scene_stats(img, mask):
    vals = img[:, mask]
    if vals.shape[1] < 500:
        vals = img[:, np.isfinite(img).all(0) & (img > 1e-4).all(0)]
    return scene_stats_vals(vals)


def build_input(E_bal, P0, amap, e_st, p_st, ok):
    """
    13-channel strictly L1C-only input (100% invariant to absolute brightness scale of P0):
      0..2:   quicklook-stretched E_bal RGB
      3..4:   raw ln(E_R/E_G), ln(E_B/E_G)
      5..6:   scene-centered ln(E_R/E_G), z-scored ln(E_B/E_G)
      7..9:   quicklook-stretched P0 (01.03) RGB
      10..11: ln(P0_R/P0_G), ln(P0_B/P0_G)
      12:     around_map v in [0, 1]
    """
    lo_e, sp_e, xm_e, ym_e, yi_e = e_st
    lo_p, sp_p = p_st[0], p_st[1]

    rgb_e = np.clip((E_bal - lo_e[:, None, None]) / sp_e, 0.0, 1.0) ** (1.0 / 1.6)
    lge = np.log(np.maximum(E_bal, 1e-4))
    rge = np.clip(lge[0] - lge[1], -1.5, 1.5)
    bge = np.clip(lge[2] - lge[1], -1.5, 1.5)
    rge_c = np.clip(rge - xm_e, -1.5, 1.5)
    bge_z = np.clip((bge - ym_e) / yi_e, -3.0, 3.0)

    rgb_p = np.clip((P0 - lo_p[:, None, None]) / sp_p, 0.0, 1.0) ** (1.0 / 1.6)
    lgp = np.log(np.maximum(P0, 1e-4))
    rgp = np.clip(lgp[0] - lgp[1], -1.5, 1.5)
    bgp = np.clip(lgp[2] - lgp[1], -1.5, 1.5)

    v = np.where(np.isfinite(amap), np.clip(amap, 0.0, 1.0), 0.35).astype("float32")
    feat = np.concatenate(
        [rgb_e, rge[None], bge[None], rge_c[None], bge_z[None], rgb_p, rgp[None], bgp[None], v[None]],
        axis=0,
    ).astype("float32")
    feat[:, ~ok] = 0.0
    return feat


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repo", type=Path, default=Path("/repo"))
    ap.add_argument("--aux", type=Path)
    ap.add_argument("--steps", type=int, default=STEPS)
    a = ap.parse_args()

    warnings.simplefilter("ignore", RuntimeWarning)
    sys.path.insert(0, str(a.repo / "tools"))
    sys.path.insert(0, str(a.repo / "dist"))
    import build_lut_v4 as bv  # noqa: E402
    import segmentation_models_pytorch as smp  # noqa: E402
    import torch  # noqa: E402

    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
    say(f"Device: {device} | steps/fold: {a.steps} | shares: {np.round(shares, 4)} | mean_off: {np.round(mean_off, 4)}")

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
        f = torch.where(xyz > eps, torch.pow(torch.clamp(xyz, min=eps), 1.0 / 3.0), xyz / (3.0 * (6.0 / 29.0) ** 2) + 4.0 / 29.0)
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

        okS = np.isfinite(comp).all(0) & (comp > 1e-4).all(0)
        valid_tr = ok_lut & ok_clear & okS
        kk_scene = float(np.median(P0[:, valid_tr].sum(0) / np.maximum(comp[:3, valid_tr].sum(0), 1e-5)))
        P0_norm = np.where(ok_lut[None], np.maximum(P0 / max(kk_scene, 1e-4), FLOOR), 0.0).astype("float32")

        X = d["e_refl"].astype("float64") / bal
        S4 = d["s2"].astype("float64")
        ok_p = (X > 0).all(1) & (S4 > 0).all(1) & ok_lut[r_all, c_all]
        idx = np.flatnonzero(ok_p)
        if len(idx) < 2000:
            continue
        np.random.default_rng(i).shuffle(idx)
        idx = idx[:60_000]

        s_pts = comp[:, valid_tr]
        a_pts = amap[valid_tr]
        rng_i = np.random.default_rng(1000 + i)
        sel_i = rng_i.choice(s_pts.shape[1], size=min(10_000, s_pts.shape[1]), replace=False)
        data[p["stem"]] = dict(
            p=p, group=groups[p["stem"]],
            s4_sub=s_pts[:, sel_i].astype("float32"),
            amap_sub=a_pts[sel_i].astype("float32"),
            E_bal=np.where(okE[None], E_bal, 0.0).astype("float32"),
            P0=np.where(ok_lut[None], P0, 0.0).astype("float32"),
            P0_norm=P0_norm, amap=amap,
            comp=np.where(okS[None], comp, 0.0).astype("float32"),
            okE=ok_lut, valid_tr=valid_tr, e_st=e_st, p_st=p_st,
            r=r_all[idx], c=c_all[idx], E=X[idx], S=S4[idx], around=amap[r_all[idx], c_all[idx]],
        )

    say(f"Loaded {len(data)} products ({time.time() - t0:.0f} s)")

    gl = sorted({d["group"] for d in data.values()})
    fold_of_group = {g: k % FOLDS for k, g in enumerate(gl)}
    for d in data.values():
        d["fold"] = fold_of_group[d["group"]]

    def sample_batch(train_list, rng):
        xs, p0s, tgts, ms = [], [], [], []
        while len(xs) < BATCH:
            d = train_list[rng.integers(len(train_list))]
            h, w = d["okE"].shape
            if h < PATCH or w < PATCH:
                continue
            y0, x0 = rng.integers(0, h - PATCH + 1), rng.integers(0, w - PATCH + 1)
            m = d["valid_tr"][y0:y0 + PATCH, x0:x0 + PATCH]
            if m.sum() < 300:
                continue

            # 65% real EAGLET-2 patch, 35% realistic Eq.(1)+veil Sim-to-Real patch
            if rng.random() < 0.65:
                ep = d["E_bal"][:, y0:y0 + PATCH, x0:x0 + PATCH].copy()
                p0_in = d["P0"][:, y0:y0 + PATCH, x0:x0 + PATCH].copy()
                p0_t = d["P0_norm"][:, y0:y0 + PATCH, x0:x0 + PATCH].copy()
                am = d["amap"][y0:y0 + PATCH, x0:x0 + PATCH].copy()
                tg = d["comp"][:3, y0:y0 + PATCH, x0:x0 + PATCH].copy()
                okp = d["okE"][y0:y0 + PATCH, x0:x0 + PATCH].copy()
                # Small global scale jitter (leaves ratios & P0 exact)
                g_glob = float(np.exp(rng.normal(0.0, 0.06)))
                e_st = (d["e_st"][0] * g_glob, d["e_st"][1] * g_glob, d["e_st"][2], d["e_st"][3], d["e_st"][4])
                p_st = (d["p_st"][0] * g_glob, d["p_st"][1] * g_glob, d["p_st"][2], d["p_st"][3], d["p_st"][4])
                feat = build_input(ep * g_glob, p0_in * g_glob, am, e_st, p_st, okp)
            else:
                s4 = d["comp"][:, y0:y0 + PATCH, x0:x0 + PATCH].copy()
                okp = m.copy()
                sh = np.clip(shares + rng.normal(0.0, 0.025, size=3), 0.05, 0.55).astype("float32")
                # Realistic satellite veil around A02 mean [0.035, 0.027, 0.047]
                veil = np.clip(mean_off + rng.normal(0.0, [0.018, 0.014, 0.022]), 0.002, 0.11).astype("float32")
                sat_gain = np.exp(rng.normal(0.0, [0.03, 0.0, 0.05])).astype("float32")
                e_sim = ((1.0 - sh[:, None, None]) * s4[:3] + sh[:, None, None] * s4[3:4] + veil[:, None, None]) * sat_gain[:, None, None]
                e_sim = np.maximum(e_sim, 1e-4)
                am = lut.around_map(np.where(okp[None], e_sim, np.nan), tpl["veg_share"]).astype("float32")
                am = np.where(np.isfinite(am), am, 0.35)
                p0_in = np.zeros_like(e_sim)
                p0_in[:, okp] = lut.apply(tpl["q"], e_sim[:, okp].T, am[okp]).T.astype("float32")
                kk_s = float(np.median(p0_in[:, okp].sum(0) / np.maximum(s4[:3, okp].sum(0), 1e-5)))
                p0_t = np.where(okp[None], np.maximum(p0_in / max(kk_s, 1e-4), FLOOR), 0.0).astype("float32")
                tg = s4[:3]
                e_sub = (1.0 - sh[:, None]) * d['s4_sub'][:3] + sh[:, None] * d['s4_sub'][3:4] + veil[:, None]
                e_sub = np.maximum(e_sub, 1e-4)
                e_st = scene_stats_vals(e_sub)
                p0_sub = lut.apply(tpl['q'], e_sub.T, d['amap_sub']).T.astype('float32')
                p_st = scene_stats_vals(p0_sub)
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
            torch.from_numpy(np.stack(xs)).to(device),
            torch.from_numpy(np.stack(p0s)).to(device),
            torch.from_numpy(np.stack(tgts)).to(device),
            torch.from_numpy(np.stack(ms)).to(device),
        )

    @torch.no_grad()
    def predict_delta_map(net, feat, tile=512, stride=384):
        _, H, W = feat.shape
        acc = np.zeros((3, H, W), dtype="float32")
        wgt = np.zeros((H, W), dtype="float32")
        for y0 in range(0, H, stride):
            for x0 in range(0, W, stride):
                y1, x1 = min(y0 + tile, H), min(x0 + tile, W)
                sub = feat[:, y0:y1, x0:x1]
                sh, sw = sub.shape[1:]
                ph, pw = (32 - sh % 32) % 32, (32 - sw % 32) % 32
                if ph or pw:
                    sub = np.pad(sub, ((0, 0), (0, ph), (0, pw)), mode="reflect")
                t_in = torch.from_numpy(sub[None]).to(device)
                g1 = torch.clamp((t_in[:, 7:10].mean(dim=1, keepdim=True) - 0.05) / 0.25, 0.25, 1.0)
                d1 = (MAX_LOG_DELTA * torch.tanh(net(t_in)) * g1)[0]
                t_fl = torch.flip(t_in, [3])
                g2 = torch.clamp((t_fl[:, 7:10].mean(dim=1, keepdim=True) - 0.05) / 0.25, 0.25, 1.0)
                d2 = torch.flip((MAX_LOG_DELTA * torch.tanh(net(t_fl)) * g2)[0], [2])
                dm = (0.5 * (d1 + d2))[:, :sh, :sw].cpu().numpy()
                dm = dm - dm.mean(axis=0, keepdims=True)
                acc[:, y0:y1, x0:x1] += dm
                wgt[y0:y1, x0:x1] += 1.0
        return acc / np.maximum(wgt[None], 1.0)

    fold_ckpts = []
    for k in range(FOLDS):
        train_list = [d for d in data.values() if d["fold"] != k]
        test_list = [d for d in data.values() if d["fold"] == k]
        if not test_list:
            continue
        net = smp.Unet(encoder_name="resnet18", encoder_weights="imagenet", in_channels=13, classes=3).to(device)
        for mod in net.segmentation_head.modules():
            if isinstance(mod, torch.nn.Conv2d):
                torch.nn.init.zeros_(mod.weight)
                if mod.bias is not None:
                    torch.nn.init.zeros_(mod.bias)

        ema_net = copy.deepcopy(net).eval()
        for p_ in ema_net.parameters():
            p_.requires_grad_(False)
        opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=3e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
        rng = np.random.default_rng(400 + k)
        t1 = time.time()
        net.train()
        for step in range(a.steps):
            xb, p0b, tgb, mb = sample_batch(train_list, rng)
            lum_p = xb[:, 7:10].mean(dim=1, keepdim=True)
            gate = torch.clamp((lum_p - 0.05) / 0.25, 0.25, 1.0)
            delta = MAX_LOG_DELTA * torch.tanh(net(xb)) * gate
            delta = delta - delta.mean(dim=1, keepdim=True)
            pred = p0b * torch.exp(delta)
            lp = rgb03_to_lab(pred)
            lt = rgb03_to_lab(tgb)
            de = torch.sqrt(((lp - lt) ** 2).sum(dim=1) + 1e-4)
            # Gentler class weighting (preserves neutral scenes!) + small green-hue hinge
            is_g = (lt[:, 1] < -2.0).float()
            is_r = (tgb[:, 0] > 1.08 * tgb[:, 1]).float()
            w_pix = 1.0 + 0.35 * is_g + 0.35 * is_r
            loss_de = (de * mb * w_pix).sum() / (mb * w_pix).sum().clamp_min(1.0)
            loss_g_sign = (torch.relu(lp[:, 1] + 0.5) * is_g * mb).sum() / (is_g * mb).sum().clamp_min(1.0)
            loss = loss_de + 0.15 * loss_g_sign + 0.25 * (delta ** 2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sched.step()
            ema_d = min(0.995, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for pe, p_ in zip(ema_net.parameters(), net.parameters()):
                    pe.lerp_(p_, 1.0 - ema_d)
                for be, b_ in zip(ema_net.buffers(), net.buffers()):
                    be.copy_(b_)
        ema_net.eval()
        ckpt = a.out / f"fold_{k}.pt"
        torch.save(ema_net.state_dict(), ckpt)
        fold_ckpts.append(ckpt)
        for d in test_list:
            feat = build_input(d["E_bal"], d["P0"], d["amap"], d["e_st"], d["p_st"], d["okE"])
            dmap = predict_delta_map(net, feat)
            d["pred_delta"] = dmap[:, d["r"], d["c"]].T
        say(f"fold {k + 1}/{FOLDS}: trained {len(train_list)}, predicted {len(test_list)} ({time.time() - t1:.0f} s)")

    # ---- Score 31 scenes (4-fold leave-acquisition-out) -------------------------------------------
    names = ["01.03 table", "Track C v2.1 (FullStats+Gate+EMA)"]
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
    say("\n=== TRACK C v2.1: 31 SCENES (4-fold leave-acq-out, L1C-only) ===")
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
        say(f"  {sat} (n={len(vals):2d}): err {np.nanmean(arr[:,0]):.2f} -> {np.nanmean(arr[:,1]):.2f} ({np.nanmean(arr[:,1]-arr[:,0]):+.2f}) | green% {np.nanmean(arr[:,2]):.1f}% -> {np.nanmean(arr[:,3]):.1f}%")

    # ---- Evaluate 4-fold ensemble directly on Enrico's 3 real 2m L1C scenes -----------------------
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
            m = smp.Unet(encoder_name="resnet18", encoder_weights=None, in_channels=13, classes=3).to(device)
            m.load_state_dict(torch.load(ck, map_location=device))
            m.eval()
            nets.append(m)

        erows = []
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
            dmap = np.mean([predict_delta_map(m, feat) for m in nets], axis=0)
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
                    green_pct=round(float(100 * (lp[green, 1] < 0).mean()), 1) if green.sum() > 50 else np.nan,
                    red_rg=round(float(np.median(P_arr[red, 0] / P_arr[red, 1])), 2) if red.sum() > 50 else np.nan,
                    green_rg=round(float(np.median(P_arr[green, 0] / P_arr[green, 1])), 2) if green.sum() > 50 else np.nan,
                ))
        say("\n=== ENRICO'S 3 REAL 2m SCENES (4-fold ensemble, L1C-only) ===")
        say(bv.table_text(erows))
    except Exception as exc:
        say(f"\n[Enrico eval skipped: {exc}]")

    (a.out / "report.txt").write_text("\n".join(lines) + "\n")
    (a.out / "scores.json").write_text(json.dumps(rows, indent=2))
    print(f"\nwritten: {a.out}/report.txt")


if __name__ == "__main__":
    main()