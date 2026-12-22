#!/usr/bin/env python3
"""
ratio_inversion_test.py: L1C-only test predicting material-intrinsic log(NIR / G)
and analytically inverting the Eq. (1) NIR leak using only the AUX shares & balance.
Zero Sentinel-2 reference at inference. 4-fold acquisition split.
"""
import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

PAIRS_PER_PRODUCT = 200_000
FLOOR = 0.003
FOLDS = 4
PATCH, BATCH, STEPS = 96, 16, 1500
CHANNELS = 32
IN_CH = 4  # ln(R/G), ln(B/G), ln(G) - scene_median(ln(G)), valid mask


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
    shares = np.asarray(tpl["shares"], "float64")  # [s_R, s_G, s_B]
    prods = bv.load_inventory(a.work)
    groups = bv.acquisition_groups(prods)
    t0 = time.time()
    say(f"Device: {device} | AUX shares: {np.round(shares, 4)} | balance: {np.round(bal, 4)}")

    data = {}
    for i, p in enumerate(prods):
        d = bv.load_pairs(a.work, p)
        eag = a.work / "eag10" / f"{p['stem']}.npz"
        if d is None or not eag.exists() or not p.get("calibration_ok", True):
            continue
        E_raw = np.load(eag)["refl"].astype("float32")
        E_bal = E_raw / bal.astype("float32")[:, None, None]
        okE = np.isfinite(E_bal).all(0) & (E_bal > 1e-4).all(0)
        if okE.sum() < 4000:
            continue

        lg = np.log(np.where(okE[None], np.maximum(E_bal, 1e-4), 1.0))
        x_rg = np.where(okE, lg[0] - lg[1], 0.0)
        x_bg = np.where(okE, lg[2] - lg[1], 0.0)
        g_med = float(np.median(lg[1][okE]))
        x_br = np.where(okE, lg[1] - g_med, 0.0)
        inp = np.stack([x_rg, x_bg, x_br, okE.astype("float32")], axis=0).astype("float32")

        r, c = d["row"], d["col"]
        X = d["e_refl"].astype("float64")
        S4 = d["s2"].astype("float64")
        around = lut.around_map(np.where(okE[None], E_bal, np.nan), tpl["veg_share"])[r, c]
        ok = (X > 0).all(1) & (S4 > 0).all(1) & np.isfinite(around) & okE[r, c]
        idx = np.flatnonzero(ok)
        if len(idx) < 4000:
            continue
        np.random.default_rng(i).shuffle(idx)
        idx = idx[:PAIRS_PER_PRODUCT]
        r, c = r[idx], c[idx]

        # Material-intrinsic target: log(S2_NIR / S2_Green), clipped to physical bounds
        log_ratio = np.clip(np.log(S4[idx, 3] / np.maximum(S4[idx, 1], 1e-4)), -2.5, 3.0)
        target = np.full(E_raw.shape[1:], np.nan, "float32")
        target[r, c] = log_ratio.astype("float32")

        data[p["stem"]] = dict(
            p=p, group=groups[p["stem"]], inp=inp, target=target,
            r=r, c=c, X=X[idx], S=S4[idx, :3], N=S4[idx, 3],
            log_ratio=log_ratio, around=around[idx],
        )

    say(f"{len(data)} products loaded ({time.time() - t0:.0f} s)")

    gl = sorted({d["group"] for d in data.values()})
    fold_of_group = {g: k % FOLDS for k, g in enumerate(gl)}
    for d in data.values():
        d["fold"] = fold_of_group[d["group"]]

    class TinyUNet(torch.nn.Module):
        def __init__(self, ch=CHANNELS):
            super().__init__()
            self.enc1 = torch.nn.Sequential(
                torch.nn.Conv2d(IN_CH, ch, 3, padding=1), torch.nn.GroupNorm(4, ch), torch.nn.SiLU(),
                torch.nn.Conv2d(ch, ch, 3, padding=1), torch.nn.GroupNorm(4, ch), torch.nn.SiLU(),
            )
            self.enc2 = torch.nn.Sequential(
                torch.nn.MaxPool2d(2),
                torch.nn.Conv2d(ch, ch * 2, 3, padding=1), torch.nn.GroupNorm(8, ch * 2), torch.nn.SiLU(),
                torch.nn.Conv2d(ch * 2, ch * 2, 3, padding=1), torch.nn.GroupNorm(8, ch * 2), torch.nn.SiLU(),
            )
            self.bot = torch.nn.Sequential(
                torch.nn.MaxPool2d(2),
                torch.nn.Conv2d(ch * 2, ch * 2, 3, padding=2, dilation=2), torch.nn.GroupNorm(8, ch * 2), torch.nn.SiLU(),
                torch.nn.Conv2d(ch * 2, ch * 2, 3, padding=4, dilation=4), torch.nn.GroupNorm(8, ch * 2), torch.nn.SiLU(),
            )
            self.dec2 = torch.nn.Sequential(
                torch.nn.Conv2d(ch * 4, ch, 3, padding=1), torch.nn.GroupNorm(4, ch), torch.nn.SiLU(),
            )
            self.dec1 = torch.nn.Sequential(
                torch.nn.Conv2d(ch * 2 + IN_CH, ch, 3, padding=1), torch.nn.GroupNorm(4, ch), torch.nn.SiLU(),
                torch.nn.Conv2d(ch, 1, 1),
            )

        def forward(self, x):
            e1 = self.enc1(x)
            e2 = self.enc2(e1)
            b = self.bot(e2)
            u2 = torch.nn.functional.interpolate(b, size=e2.shape[-2:], mode="bilinear", align_corners=False)
            d2 = self.dec2(torch.cat([u2, e2], dim=1))
            u1 = torch.nn.functional.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
            return self.dec1(torch.cat([u1, e1, x], dim=1))[:, 0]

    def sample_batch(train_list, rng):
        xs, ys = [], []
        while len(xs) < BATCH:
            d = train_list[rng.integers(len(train_list))]
            h, w = d["target"].shape
            if h < PATCH or w < PATCH:
                continue
            y0, x0 = rng.integers(0, h - PATCH + 1), rng.integers(0, w - PATCH + 1)
            t = d["target"][y0:y0 + PATCH, x0:x0 + PATCH]
            if np.isfinite(t).sum() < 50:
                continue
            xp = d["inp"][:, y0:y0 + PATCH, x0:x0 + PATCH].copy()
            # Random flips + brightness jitter for gain invariance
            if rng.random() < 0.5:
                xp, t = xp[:, :, ::-1].copy(), t[:, ::-1].copy()
            if rng.random() < 0.5:
                xp, t = xp[:, ::-1, :].copy(), t[::-1, :].copy()
            xp[2] += rng.normal(0.0, 0.15)
            xs.append(xp)
            ys.append(t)
        return torch.from_numpy(np.stack(xs)).to(device), torch.from_numpy(np.stack(ys)).to(device)

    torch.set_num_threads(max(1, os.cpu_count() or 1))
    for k in range(FOLDS):
        train_list = [d for d in data.values() if d["fold"] != k]
        test_list = [d for d in data.values() if d["fold"] == k]
        if not test_list:
            continue
        net = TinyUNet().to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
        rng = np.random.default_rng(100 + k)
        t1 = time.time()
        net.train()
        for step in range(a.steps):
            xb, yb = sample_batch(train_list, rng)
            pred = net(xb)
            m = torch.isfinite(yb)
            loss = torch.nn.functional.smooth_l1_loss(pred[m], yb[m], beta=0.2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            for d in test_list:
                inp_t = torch.from_numpy(d["inp"][None]).to(device)
                pred_map = net(inp_t)[0].cpu().numpy()
                d["pred_log_ratio"] = np.clip(pred_map[d["r"], d["c"]], -2.5, 3.0)
        say(f"fold {k + 1}/{FOLDS}: trained {len(train_list)}, predicted {len(test_list)} ({time.time() - t1:.0f} s)")

    def invert_eq1(X_raw, log_r):
        """Analytical Eq. (1) inversion using AUX balance & shares only."""
        E = X_raw / bal[None, :]
        r_hat = np.exp(log_r)
        sR, sG, sB = shares
        rho_G = E[:, 1] / np.maximum((1.0 - sG) + sG * r_hat, 1e-4)
        rho_N = r_hat * rho_G
        rho_R = (E[:, 0] - sR * rho_N) / (1.0 - sR)
        rho_B = (E[:, 2] - sB * rho_N) / (1.0 - sB)
        return np.stack([rho_R, rho_G, rho_B], axis=1)

    names = ["01.03 table", "Ratio-Net + Eq1 (L1C-only)", "Oracle-Ratio + Eq1 (upper bound)"]
    rows, r2s = [], []

    for d in data.values():
        truth_lr = d["log_ratio"]
        pred_lr = d["pred_log_ratio"]
        r2 = float(1.0 - np.mean((truth_lr - pred_lr) ** 2) / max(np.var(truth_lr), 1e-12))
        r2s.append(r2)

        outs = {
            names[0]: lut.apply(tpl["q"], d["X"] / bal, d["around"]),
            names[1]: invert_eq1(d["X"], pred_lr),
            names[2]: invert_eq1(d["X"], truth_lr),
        }
        T = d["S"]
        lt = bv.srgb_to_lab(bv.show(T))
        s = T.sum(1)
        dark = s < np.percentile(s, 15)
        green = ~dark & (lt[:, 1] < -2)
        red = ~dark & ~green & (T[:, 0] / T[:, 1] > 1.08)

        for name in names:
            P = np.maximum(np.nan_to_num(outs[name], nan=FLOOR), FLOOR)
            kk = float(np.median(P.sum(1) / np.maximum(T.sum(1), 1e-6)))
            lp = bv.srgb_to_lab(bv.show(P / kk))
            de = np.linalg.norm(lp - lt, axis=1)
            rows.append(dict(
                product=d["p"]["label"], version=name,
                err=float(de.mean()),
                err_red=float(de[red].mean()) if red.sum() > 50 else np.nan,
                err_green=float(de[green].mean()) if green.sum() > 50 else np.nan,
                green_pct=float(100.0 * (lp[green, 1] < 0).mean()) if green.sum() > 50 else np.nan,
                red_rg=float(np.median(P[red, 0] / P[red, 1])) if red.sum() > 50 else np.nan,
                green_rg=float(np.median(P[green, 0] / P[green, 1])) if green.sum() > 50 else np.nan,
            ))

    say(f"\nMean R2 of log(NIR/G) (L1C-only, 4-fold): {np.mean(r2s):.3f}")
    summary = []
    for name in names:
        sel = [r for r in rows if r["version"] == name]
        summary.append({"version": name, "n": len(sel)} | {
            c_: round(float(np.nanmean([r[c_] for r in sel])), 2)
            for c_ in ("err", "err_red", "err_green", "green_pct", "red_rg", "green_rg")
        })
    say("\nOVERALL (L1C-only, zero Sentinel-2 at inference)")
    say(bv.table_text(summary))

    (a.out / "report.txt").write_text("\n".join(lines) + "\n")
    (a.out / "scores.json").write_text(json.dumps(rows, indent=2))
    print(f"\nwritten: {a.out}/report.txt")


if __name__ == "__main__":
    main()