#!/usr/bin/env python3
"""
sim2real_residual_test.py: Track C.
Zero-initialized pretrained ResNet18 U-Net predicting a bounded colour residual on top of 01.03:
    P = P_0103 * exp(0.45 * tanh(net(x)))
Trained end-to-end on differentiable CIELAB dE loss (with extra weight on green & red surfaces)
using BOTH real EAGLET-2 scenes AND Sim-to-Real Eq.(1)+random-veil patches synthesized from the
training folds' Sentinel-2 composites. Zero Sentinel-2 at inference; 4-fold leave-acquisition-out.
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

FOLDS = 4
PATCH = 128
BATCH = 32
STEPS = 1200
MAX_LOG_DELTA = 0.45
FLOOR = 0.003


def build_input(E_bal, lo, span, x_med, y_med, y_iqr, ok):
    """
    7-channel L1C-only input:
      0..2: quicklook-stretched RGB (spatial/texture context for pretrained conv1)
      3..4: raw ln(R/G), ln(B/G)
      5..6: scene-centered ln(R/G)-med, z-scored ln(B/G) [immune to 0.30 inter-sat shift]
    """
    rgb = np.clip((E_bal - lo[:, None, None]) / max(span, 1e-4), 0.0, 1.0) ** (1.0 / 1.6)
    lg = np.log(np.maximum(E_bal, 1e-4))
    rg = np.clip(lg[0] - lg[1], -1.5, 1.5)
    bg = np.clip(lg[2] - lg[1], -1.5, 1.5)
    rg_c = np.clip(rg - x_med, -1.5, 1.5)
    bg_z = np.clip((bg - y_med) / max(y_iqr, 0.02), -3.0, 3.0)
    feat = np.concatenate([rgb, rg[None], bg[None], rg_c[None], bg_z[None]], axis=0).astype("float32")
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
    prods = bv.load_inventory(a.work)
    groups = bv.acquisition_groups(prods)
    t0 = time.time()
    say(f"Device: {device} | steps/fold: {a.steps} | shares: {np.round(shares, 4)}")

    # Differentiable CIELAB (D65) matching 0..0.3 display
    M_XYZ = torch.tensor(
        [[0.4124564, 0.3575761, 0.1804375],
         [0.2126729, 0.7151522, 0.0721750],
         [0.0193339, 0.1191920, 0.9503041]],
        dtype=torch.float32, device=device,
    )
    W_REF = torch.tensor([0.95047, 1.00000, 1.08883], dtype=torch.float32, device=device)

    def rgb03_to_lab(rgb_b3hw):
        # Match bv.show(rho): clip(rho / 0.3, 0, 1) treated as sRGB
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
        ok_clear = (ez["cls"] == clear_id)

        # Precompute 01.03 L1D on full 10 m image
        amap = lut.around_map(np.where(okE[None], E_bal, np.nan), tpl["veg_share"])
        P0 = np.zeros_like(E_bal)
        ok_lut = okE & np.isfinite(amap)
        P0[:, ok_lut] = lut.apply(tpl["q"], E_bal[:, ok_lut].T, amap[ok_lut]).T.astype("float32")

        vals = E_bal[:, okE & ok_clear]
        if vals.shape[1] < 1000:
            vals = E_bal[:, okE]
        lo = np.percentile(vals, 2, axis=1).astype("float32")
        span = float(np.percentile((vals - lo[:, None]).ravel(), 98))
        lg_v = np.log(np.maximum(vals, 1e-4))
        x_med = float(np.median(lg_v[0] - lg_v[1]))
        y_arr = lg_v[2] - lg_v[1]
        y_med = float(np.median(y_arr))
        y_iqr = max(float(np.percentile(y_arr, 75) - np.percentile(y_arr, 25)), 0.02)

        okS = np.isfinite(comp).all(0) & (comp > 1e-4).all(0)
        valid_tr = ok_lut & ok_clear & okS
        # Scene brightness scale between P0 and S2 RGB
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

        data[p["stem"]] = dict(
            p=p, group=groups[p["stem"]],
            E_bal=np.where(okE[None], E_bal, 0.0).astype("float32"),
            P0_norm=P0_norm, comp=np.where(okS[None], comp, 0.0).astype("float32"),
            okE=okE, valid_tr=valid_tr,
            lo=lo, span=span, x_med=x_med, y_med=y_med, y_iqr=y_iqr,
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

            # 60% real EAGLET-2 patch, 40% Sim-to-Real Eq.(1)+veil synthesized from S2 composite
            if rng.random() < 0.6:
                ep = d["E_bal"][:, y0:y0 + PATCH, x0:x0 + PATCH].copy()
                p0 = d["P0_norm"][:, y0:y0 + PATCH, x0:x0 + PATCH].copy()
                tg = d["comp"][:3, y0:y0 + PATCH, x0:x0 + PATCH].copy()
                okp = d["okE"][y0:y0 + PATCH, x0:x0 + PATCH].copy()
                # Global brightness jitter ONLY (never destroy B/G!) + small realistic additive veil
                g_glob = float(np.exp(rng.normal(0.0, 0.08)))
                veil = rng.uniform(-0.008, 0.015, size=(3, 1, 1)).astype("float32")
                ep_aug = np.maximum(ep * g_glob + veil, 1e-4)
                lo_a = d["lo"] * g_glob + veil[:, 0, 0]
                span_a = d["span"] * g_glob
                feat = build_input(ep_aug, lo_a, span_a, d["x_med"], d["y_med"], d["y_iqr"], okp)
            else:
                s4 = d["comp"][:, y0:y0 + PATCH, x0:x0 + PATCH].copy()
                okp = m.copy()
                sh = np.clip(shares + rng.normal(0.0, 0.02, size=3), 0.05, 0.55).astype("float32")
                veil = rng.uniform(0.005, 0.055, size=(3, 1, 1)).astype("float32")
                e_sim = (1.0 - sh[:, None, None]) * s4[:3] + sh[:, None, None] * s4[3:4] + veil
                e_sim = np.maximum(e_sim, 1e-4)
                # Run 01.03 LUT on simulated patch (pixel-wise approximate around_map=0.35 or local mean)
                p0 = np.zeros_like(e_sim)
                p0[:, okp] = lut.apply(tpl["q"], e_sim[:, okp].T, np.full(okp.sum(), 0.35)).T.astype("float32")
                kk_s = float(np.median(p0[:, okp].sum(0) / np.maximum(s4[:3, okp].sum(0), 1e-5)))
                p0 = np.where(okp[None], np.maximum(p0 / max(kk_s, 1e-4), FLOOR), 0.0).astype("float32")
                tg = s4[:3]
                vals = e_sim[:, okp]
                lo_a = np.percentile(vals, 2, axis=1).astype("float32")
                span_a = float(np.percentile((vals - lo_a[:, None]).ravel(), 98))
                lg_v = np.log(np.maximum(vals, 1e-4))
                xm = float(np.median(lg_v[0] - lg_v[1]))
                ya = lg_v[2] - lg_v[1]
                ym = float(np.median(ya))
                yi = max(float(np.percentile(ya, 75) - np.percentile(ya, 25)), 0.02)
                feat = build_input(e_sim, lo_a, span_a, xm, ym, yi, okp)

            krot = int(rng.integers(0, 4))
            m_c = m.copy()
            if krot:
                feat = np.rot90(feat, krot, axes=(1, 2)).copy()
                p0 = np.rot90(p0, krot, axes=(1, 2)).copy()
                tg = np.rot90(tg, krot, axes=(1, 2)).copy()
                m_c = np.rot90(m_c, krot).copy()
            if rng.random() < 0.5:
                feat = feat[:, :, ::-1].copy()
                p0 = p0[:, :, ::-1].copy()
                tg = tg[:, :, ::-1].copy()
                m_c = m_c[:, ::-1].copy()

            xs.append(feat)
            p0s.append(p0)
            tgts.append(tg)
            ms.append(m_c.astype("float32"))
        return (
            torch.from_numpy(np.stack(xs)).to(device),
            torch.from_numpy(np.stack(p0s)).to(device),
            torch.from_numpy(np.stack(tgts)).to(device),
            torch.from_numpy(np.stack(ms)).to(device),
        )

    @torch.no_grad()
    def predict_delta_map(net, d, tile=512, stride=384):
        feat = build_input(d["E_bal"], d["lo"], d["span"], d["x_med"], d["y_med"], d["y_iqr"], d["okE"])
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
                d1 = MAX_LOG_DELTA * torch.tanh(net(t_in))[0]
                d2 = torch.flip(MAX_LOG_DELTA * torch.tanh(net(torch.flip(t_in, [3])))[0], [2])
                dm = (0.5 * (d1 + d2))[:, :sh, :sw].cpu().numpy()
                acc[:, y0:y1, x0:x1] += dm
                wgt[y0:y1, x0:x1] += 1.0
        return acc / np.maximum(wgt[None], 1.0)

    for k in range(FOLDS):
        train_list = [d for d in data.values() if d["fold"] != k]
        test_list = [d for d in data.values() if d["fold"] == k]
        if not test_list:
            continue
        net = smp.Unet(encoder_name="resnet18", encoder_weights="imagenet", in_channels=7, classes=3).to(device)
        # Zero-init final head so model starts at exact 01.03!
        for mod in net.segmentation_head.modules():
            if isinstance(mod, torch.nn.Conv2d):
                torch.nn.init.zeros_(mod.weight)
                if mod.bias is not None:
                    torch.nn.init.zeros_(mod.bias)

        opt = torch.optim.AdamW(net.parameters(), lr=6e-4, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
        rng = np.random.default_rng(300 + k)
        t1 = time.time()
        net.train()
        for step in range(a.steps):
            xb, p0b, tgb, mb = sample_batch(train_list, rng)
            delta = MAX_LOG_DELTA * torch.tanh(net(xb))
            # Zero-mean delta across RGB so network shifts CHROMATICITY without drifting scene brightness
            delta = delta - delta.mean(dim=1, keepdim=True)
            pred = p0b * torch.exp(delta)
            lp = rgb03_to_lab(pred)
            lt = rgb03_to_lab(tgb)
            de = torch.sqrt(((lp - lt) ** 2).sum(dim=1) + 1e-4)
            # Upweight green (a* < -2) and red/soil (R/G > 1.08) confusion pixels
            w_pix = torch.ones_like(mb)
            w_pix = w_pix + 0.8 * (lt[:, 1] < -2.0).float() + 0.8 * (tgb[:, 0] > 1.08 * tgb[:, 1]).float()
            loss = (de * mb * w_pix).sum() / (mb * w_pix).sum().clamp_min(1.0)
            loss = loss + 0.05 * (delta ** 2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sched.step()
        net.eval()
        for d in test_list:
            dmap = predict_delta_map(net, d)
            dm = dmap[:, d["r"], d["c"]].T
            dm = dm - dm.mean(axis=1, keepdims=True)
            d["pred_delta"] = dm
        say(f"fold {k + 1}/{FOLDS}: trained {len(train_list)}, predicted {len(test_list)} ({time.time() - t1:.0f} s)")

    # ---- Score against 01.03 (exact same metrics) ------------------------------------------------
    names = ["01.03 table", "Sim2Real Residual-Net on 01.03"]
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
    say("\n=== TRACK C: SIM2REAL RESIDUAL CIELAB-NET ON 01.03 (4-fold leave-acq-out, L1C-only) ===")
    say(bv.table_text(summary))

    # Count wins per product
    by_p = {}
    for r in rows:
        by_p.setdefault(r["product"], {})[r["version"]] = r["err"]
    wins = sum(v[names[1]] < v[names[0]] for v in by_p.values())
    say(f"Beat 01.03 on {wins} / {len(by_p)} products")

    (a.out / "report.txt").write_text("\n".join(lines) + "\n")
    (a.out / "scores.json").write_text(json.dumps(rows, indent=2))
    print(f"\nwritten: {a.out}/report.txt")


if __name__ == "__main__":
    main()