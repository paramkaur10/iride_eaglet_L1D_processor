#!/usr/bin/env python3
"""
vegnet_10m_test.py: Stage-1 L1C-only test.
Trains a pretrained U-Net (4-fold leave-acquisition-out) with heavy radiometric/veil
jitter to predict P(NDVI > 0.35) from EAGLET-2 L1C alone, then plugs p_veg into:
  1. The existing 01.03 AUX LUT (replacing colour-derived around_map)
  2. A refitted leave-acquisition-out Semantic-LUT (2-bin and 5-bin)
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

PAIRS_PER_PRODUCT = 100_000
FOLDS = 4
PATCH = 128
BATCH = 32
STEPS = 600
STEP_XY = 0.04
MIN_CELL = 40
NDVI_THRESH = 0.35


def build_features(E_bal, lo, span, ok):
    """5-channel input: quicklook-stretched RGB (for pretrained conv1) + ln(R/G), ln(B/G)."""
    rgb = np.clip((E_bal - lo[:, None, None]) / max(span, 1e-4), 0.0, 1.0) ** (1.0 / 1.6)
    lg = np.log(np.maximum(E_bal, 1e-4))
    rg = np.clip(lg[0] - lg[1], -1.5, 1.5)
    bg = np.clip(lg[2] - lg[1], -1.5, 1.5)
    feat = np.concatenate([rgb, rg[None], bg[None]], axis=0).astype("float32")
    feat[:, ~ok] = 0.0
    return feat


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repo", type=Path, default=Path("/repo"))
    ap.add_argument("--aux", type=Path)
    ap.add_argument("--encoder", type=str, default="resnet18")
    ap.add_argument("--steps", type=int, default=STEPS)
    a = ap.parse_args()

    warnings.simplefilter("ignore", RuntimeWarning)
    sys.path.insert(0, str(a.repo / "tools"))
    import build_lut_v4 as bv  # noqa: E402
    import segmentation_models_pytorch as smp  # noqa: E402
    import torch  # noqa: E402
    import torch.nn.functional as F  # noqa: E402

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
    prods = bv.load_inventory(a.work)
    groups = bv.acquisition_groups(prods)
    t0 = time.time()
    say(f"Device: {device} | encoder: {a.encoder} | steps/fold: {a.steps}")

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

        # Infer clear class ID in eag10["cls"] from known-clear pairs
        r_all, c_all = d["row"], d["col"]
        clear_id = int(np.bincount(ez["cls"][r_all, c_all]).argmax())
        ok_clear = (ez["cls"] == clear_id)

        # Scene stretch stats (same recipe as L1D quicklook)
        vals = E_bal[:, okE & ok_clear]
        if vals.shape[1] < 1000:
            vals = E_bal[:, okE]
        lo = np.percentile(vals, 2, axis=1).astype("float32")
        span = float(np.percentile((vals - lo[:, None]).ravel(), 98))

        # Dense Sentinel-2 NDVI > 0.35 target
        okS = np.isfinite(comp).all(0) & (comp > 0).all(0)
        ndvi_map = (comp[3] - comp[0]) / np.maximum(comp[3] + comp[0], 1e-5)
        veg_map = (ndvi_map > NDVI_THRESH).astype("float32")
        valid_train = okE & ok_clear & okS

        # Scoring pairs
        X = d["e_refl"].astype("float64") / bal
        S4 = d["s2"].astype("float64")
        around = lut.around_map(np.where(okE[None], E_bal, np.nan), tpl["veg_share"])[r_all, c_all]
        ok_p = (X > 0).all(1) & (S4 > 0).all(1) & np.isfinite(around) & okE[r_all, c_all]
        idx = np.flatnonzero(ok_p)
        if len(idx) < 2000:
            continue
        np.random.default_rng(i).shuffle(idx)
        idx = idx[:PAIRS_PER_PRODUCT]

        data[p["stem"]] = dict(
            p=p, group=groups[p["stem"]],
            E_bal=np.where(okE[None], E_bal, 0.0).astype("float32"),
            okE=okE, lo=lo, span=span,
            veg_map=veg_map, valid_train=valid_train,
            r=r_all[idx], c=c_all[idx], E=X[idx], S=S4[idx],
            around=around[idx].astype("float32"),
            veg_true=(bv.ndvi(S4[idx]) > NDVI_THRESH).astype("float32"),
        )

    say(f"Loaded {len(data)} products with dense S2 composites ({time.time() - t0:.0f} s)")

    gl = sorted({d["group"] for d in data.values()})
    fold_of_group = {g: k % FOLDS for k, g in enumerate(gl)}
    for d in data.values():
        d["fold"] = fold_of_group[d["group"]]

    def sample_batch(train_list, rng):
        xs, ys, ms = [], [], []
        while len(xs) < BATCH:
            d = train_list[rng.integers(len(train_list))]
            h, w = d["okE"].shape
            if h < PATCH or w < PATCH:
                continue
            y0, x0 = rng.integers(0, h - PATCH + 1), rng.integers(0, w - PATCH + 1)
            m = d["valid_train"][y0:y0 + PATCH, x0:x0 + PATCH]
            if m.sum() < 200:
                continue
            ep = d["E_bal"][:, y0:y0 + PATCH, x0:x0 + PATCH].copy()
            okp = d["okE"][y0:y0 + PATCH, x0:x0 + PATCH].copy()
            vp = d["veg_map"][y0:y0 + PATCH, x0:x0 + PATCH].copy()
            m = m.copy()

            # Dihedral spatial augmentation (flips + 90-deg rotations)
            krot = int(rng.integers(0, 4))
            if krot:
                ep = np.rot90(ep, krot, axes=(1, 2)).copy()
                okp = np.rot90(okp, krot).copy()
                vp = np.rot90(vp, krot).copy()
                m = np.rot90(m, krot).copy()
            if rng.random() < 0.5:
                ep, okp, vp, m = ep[:, :, ::-1].copy(), okp[:, ::-1].copy(), vp[:, ::-1].copy(), m[:, ::-1].copy()

            # Heavy radiometric + veil domain randomization (simulates sat drift & low-sun haze)
            g_glob = float(np.exp(rng.normal(0.0, 0.12)))
            g_band = np.exp(rng.normal(0.0, 0.06, size=(3, 1, 1))).astype("float32")
            veil = rng.normal(0.0, 0.015, size=(3, 1, 1)).astype("float32")
            ep_aug = np.maximum(ep * (g_glob * g_band) + veil, 1e-4)
            lo_aug = d["lo"] * g_glob * g_band[:, 0, 0] + veil[:, 0, 0] + rng.normal(0.0, 0.005, size=3).astype("float32")
            span_aug = d["span"] * g_glob * float(np.exp(rng.normal(0.0, 0.1)))

            xs.append(build_features(ep_aug, lo_aug, span_aug, okp))
            ys.append(vp)
            ms.append(m.astype("float32"))
        return (
            torch.from_numpy(np.stack(xs)).to(device),
            torch.from_numpy(np.stack(ys)).to(device),
            torch.from_numpy(np.stack(ms)).to(device),
        )

    @torch.no_grad()
    def predict_scene(net, d, tile=512, stride=384):
        feat = build_features(d["E_bal"], d["lo"], d["span"], d["okE"])
        _, H, W = feat.shape
        acc = np.zeros((H, W), dtype="float32")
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
                # 2-way flip TTA
                p1 = torch.sigmoid(net(t_in))[0, 0]
                p2 = torch.flip(torch.sigmoid(net(torch.flip(t_in, [3])))[0, 0], [1])
                prob = (0.5 * (p1 + p2))[:sh, :sw].cpu().numpy()
                acc[y0:y1, x0:x1] += prob
                wgt[y0:y1, x0:x1] += 1.0
        return acc / np.maximum(wgt, 1.0)

    # ---- 4-fold VegNet training & inference -------------------------------------------------------
    for k in range(FOLDS):
        train_list = [d for d in data.values() if d["fold"] != k]
        test_list = [d for d in data.values() if d["fold"] == k]
        if not test_list:
            continue
        net = smp.Unet(encoder_name=a.encoder, encoder_weights="imagenet", in_channels=5, classes=1).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
        rng = np.random.default_rng(200 + k)
        t1 = time.time()
        net.train()
        for step in range(a.steps):
            xb, yb, mb = sample_batch(train_list, rng)
            logits = net(xb)[:, 0]
            bce = F.binary_cross_entropy_with_logits(logits, yb, reduction="none")
            loss_bce = (bce * mb).sum() / mb.sum().clamp_min(1.0)
            probs = torch.sigmoid(logits) * mb
            yt = yb * mb
            dice = 1.0 - (2.0 * (probs * yt).sum() + 1.0) / (probs.sum() + yt.sum() + 1.0)
            loss = loss_bce + 0.5 * dice
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        net.eval()
        f1s, accs = [], []
        for d in test_list:
            pmap = predict_scene(net, d)
            pv = pmap[d["r"], d["c"]]
            d["p_veg"] = pv
            pred_b = pv > 0.5
            true_b = d["veg_true"] > 0.5
            tp = (pred_b & true_b).sum()
            fp = (pred_b & ~true_b).sum()
            fn = (~pred_b & true_b).sum()
            f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
            accs.append((pred_b == true_b).mean())
        say(f"fold {k + 1}/{FOLDS}: trained {len(train_list)}, predicted {len(test_list)} | "
            f"veg Acc={100 * np.mean(accs):.1f}%, F1={np.mean(f1s):.3f} ({time.time() - t1:.0f} s)")

    # ---- Semantic-LUT evaluation (leave-acquisition-out) ------------------------------------------
    for d in data.values():
        E, S = d["E"], d["S"]
        k = float(np.median(E.sum(1) / np.maximum(S[:, :3].sum(1), 1e-6)))
        d["z"] = (np.log(np.maximum(S[:, :3] * k, 1e-5)) - np.log(np.maximum(E, 1e-5))).astype("float32")
        d["x"] = np.log(np.maximum(E[:, 0], 1e-4) / np.maximum(E[:, 1], 1e-4)).astype("float32")
        d["y"] = np.log(np.maximum(E[:, 2], 1e-4) / np.maximum(E[:, 1], 1e-4)).astype("float32")

    allx = np.concatenate([d["x"] for d in data.values()])
    ally = np.concatenate([d["y"] for d in data.values()])
    lo_x, hi_x = np.percentile(allx, [0.5, 99.5])
    lo_y, hi_y = np.percentile(ally, [0.5, 99.5])
    nx = int(np.ceil((hi_x - lo_x) / STEP_XY)) + 1
    ny = int(np.ceil((hi_y - lo_y) / STEP_XY)) + 1

    edges = {
        "v_old": [0.15, 0.35, 0.6],
        "v_bin": [0.5],
        "v_soft": [0.15, 0.35, 0.65, 0.85],
        "v_oracle": [0.5],
    }
    sizes = dict(x=nx, y=ny, **{k: len(e) + 1 for k, e in edges.items()})
    cands = {
        "Emp LUT (colour-v)": "v_old",
        "Emp LUT + VegNet (2-bin)": "v_bin",
        "Emp LUT + VegNet (5-bin)": "v_soft",
        "Emp LUT + Oracle veg": "v_oracle",
    }

    def get_feat(d, name):
        if name == "v_old":
            return d["around"]
        if name in ("v_bin", "v_soft"):
            return d["p_veg"]
        return d["veg_true"]

    def make_key(d, vname=None):
        bx = np.clip(((d["x"] - lo_x) / STEP_XY).astype(int), 0, nx - 1)
        by = np.clip(((d["y"] - lo_y) / STEP_XY).astype(int), 0, ny - 1)
        if vname is None:
            return bx * ny + by
        bv_ = np.digitize(get_feat(d, vname), edges[vname])
        return np.ravel_multi_index([bx, by, bv_], [nx, ny, sizes[vname]])

    groups_u = sorted({d["group"] for d in data.values()})
    levels = [None] + list(cands.values())
    sz_of = {lv: (nx * ny if lv is None else nx * ny * sizes[lv]) for lv in levels}
    sums = {lv: {g: np.zeros((4, sz_of[lv])) for g in groups_u} for lv in levels}

    for d in data.values():
        half = len(d["x"]) // 2
        d_tr = {k_: v[:half] if isinstance(v, np.ndarray) else v for k_, v in d.items()}
        for lv in levels:
            kk = make_key(d_tr, lv)
            s = sums[lv][d["group"]]
            s[0] += np.bincount(kk, minlength=sz_of[lv])
            for b_ in range(3):
                s[1 + b_] += np.bincount(kk, weights=d_tr["z"][:, b_], minlength=sz_of[lv])
    total = {lv: sum(sums[lv].values()) for lv in levels}

    def lut_predict(d_sc, g, vname):
        n = len(d_sc["x"])
        zhat = np.full((n, 3), np.nan)
        for lv in (vname, None):
            t = total[lv] - sums[lv][g]
            kk = make_key(d_sc, lv)
            cnt = t[0][kk]
            use = np.isnan(zhat[:, 0]) & (cnt >= MIN_CELL)
            for b_ in range(3):
                zhat[use, b_] = t[1 + b_][kk[use]] / cnt[use]
        rest = np.isnan(zhat[:, 0])
        if rest.any():
            t = total[None] - sums[None][g]
            zhat[rest] = (t[1:].sum(1) / max(t[0].sum(), 1))[None, :]
        return zhat

    all_versions = ["01.03 table", "01.03 table (v=VegNet)"] + list(cands.keys())
    rows = []
    for d in data.values():
        half = len(d["x"]) // 2
        d_sc = {k_: v[half:] if isinstance(v, np.ndarray) else v for k_, v in d.items()}
        E, S = d_sc["E"], d_sc["S"]
        T = S[:, :3]
        outs = {
            "01.03 table": lut.apply(tpl["q"], E, d_sc["around"]),
            "01.03 table (v=VegNet)": lut.apply(tpl["q"], E, d_sc["p_veg"]),
        }
        for cname, vname in cands.items():
            outs[cname] = E * np.exp(lut_predict(d_sc, d["group"], vname))

        lt = bv.srgb_to_lab(bv.show(T))
        s = T.sum(1)
        dark = s < np.percentile(s, 15)
        green = ~dark & (lt[:, 1] < -2)
        red = ~dark & ~green & (T[:, 0] / T[:, 1] > 1.08)

        for ver in all_versions:
            P = outs[ver]
            kk = float(np.median(P.sum(1) / np.maximum(T.sum(1), 1e-6)))
            lp = bv.srgb_to_lab(bv.show(P / kk))
            de = np.linalg.norm(lp - lt, axis=1)
            rows.append(dict(
                product=d["p"]["label"], sat=d["p"]["sat"], version=ver,
                err=float(de.mean()),
                err_red=float(de[red].mean()) if red.sum() > 50 else np.nan,
                err_green=float(de[green].mean()) if green.sum() > 50 else np.nan,
                green_pct=float(100 * (lp[green, 1] < 0).mean()) if green.sum() > 50 else np.nan,
                red_rg=float(np.median(P[red, 0] / P[red, 1])) if red.sum() > 50 else np.nan,
                green_rg=float(np.median(P[green, 0] / P[green, 1])) if green.sum() > 50 else np.nan,
            ))

    summary = []
    for ver in all_versions:
        sel = [r for r in rows if r["version"] == ver]
        summary.append({"version": ver, "n": len(sel)} | {
            c_: round(float(np.nanmean([r[c_] for r in sel])), 2)
            for c_ in ("err", "err_red", "err_green", "green_pct", "red_rg", "green_rg")
        })
    say("\nSTAGE-1 10m VEGNET + SEMANTIC-LUT (leave-acquisition-out, L1C-only)")
    say(bv.table_text(summary))

    (a.out / "report.txt").write_text("\n".join(lines) + "\n")
    (a.out / "scores.json").write_text(json.dumps(rows, indent=2))
    print(f"\nwritten: {a.out}/report.txt")


if __name__ == "__main__":
    main()