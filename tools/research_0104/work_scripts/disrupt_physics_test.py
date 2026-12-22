#!/usr/bin/env python3
"""
disrupt_physics_test.py:
  Track A (31 scenes in --work): test scene-anchored B/G & R/G in a leave-acquisition-out LUT
          to remove the ~0.30 inter-satellite / haze B/G shift.
  Track B (Enrico's 2 m L1C zips + S2 cache): test whether 2 m veil-cancelling local slopes
          Cov(R,G)/Var(G), Cov(B,G)/Var(G) and 2 m spatial texture (CV) separate vegetation
          from soil/roofs where raw R/G collapses.
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.windows import Window
from scipy import ndimage

TRAIN_PER_PRODUCT = 150_000
SCORE_PER_PRODUCT = 30_000
MIN_CELL = 40
STEP = 0.04


def roc_auc(pos_vals, neg_vals):
    """Exact Mann-Whitney AUC (0.5 = random, 1.0 = perfect separation)."""
    p = pos_vals[np.isfinite(pos_vals)]
    n = neg_vals[np.isfinite(neg_vals)]
    if len(p) < 50 or len(n) < 50:
        return np.nan
    rng = np.random.default_rng(0)
    if len(p) > 20_000:
        p = rng.choice(p, 20_000, replace=False)
    if len(n) > 20_000:
        n = rng.choice(n, 20_000, replace=False)
    all_v = np.concatenate([p, n])
    order = np.argsort(all_v)
    ranks = np.empty_like(order, dtype="float64")
    ranks[order] = np.arange(1, len(all_v) + 1)
    auc = (ranks[: len(p)].sum() - len(p) * (len(p) + 1) / 2.0) / (len(p) * len(n))
    return float(max(auc, 1.0 - auc))


def fisher_sep(a, b):
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 50 or len(b) < 50:
        return np.nan
    denom = np.sqrt(0.5 * (np.var(a) + np.var(b)))
    return float(abs(np.mean(a) - np.mean(b)) / max(denom, 1e-9))


def run_track_a(work, repo, aux_path):
    sys.path.insert(0, str(repo / "tools"))
    import build_lut_v4 as bv

    tpl = bv.read_aux(aux_path or bv.newest_aux(repo / "aux"))
    lut = bv.Lut(tpl["axes"], tpl["window"])
    bal = np.asarray(tpl["balance"], "float64")
    prods = bv.load_inventory(work)
    group_of = bv.acquisition_groups(prods)
    rng = np.random.default_rng(0)

    data = {}
    for p in prods:
        d = bv.load_pairs(work, p)
        eag = work / "eag10" / f"{p['stem']}.npz"
        if d is None or not eag.exists() or not p.get("calibration_ok", True):
            continue
        img = np.load(eag)["refl"].astype("float64") / bal[:, None, None]
        img = np.where(np.isfinite(img) & (img > 0), img, np.nan)
        around = lut.around_map(img, tpl["veg_share"])

        # Scene-level chromaticity anchors (computed purely from L1C!)
        ok_im = np.isfinite(img).all(0) & (img > 1e-4).all(0)
        lg_im = np.log(np.where(ok_im[None], np.maximum(img, 1e-4), 1.0))
        x_im = lg_im[0, ok_im] - lg_im[1, ok_im]
        y_im = lg_im[2, ok_im] - lg_im[1, ok_im]
        br_im = img[:, ok_im].mean(0)
        x_med, y_med = float(np.median(x_im)), float(np.median(y_im))
        y_iqr = max(float(np.percentile(y_im, 75) - np.percentile(y_im, 25)), 0.02)
        # Bright-pixel neutral anchor (top 15% brightest non-saturated pixels)
        hi_mask = br_im >= np.percentile(br_im, 85)
        x_hi = float(np.median(x_im[hi_mask]))
        y_hi = float(np.median(y_im[hi_mask]))

        E = d["e_refl"].astype("float64") / bal
        S = d["s2"].astype("float64")
        r, c = d["row"], d["col"]
        x = np.log(np.maximum(E[:, 0], 1e-4) / np.maximum(E[:, 1], 1e-4))
        y = np.log(np.maximum(E[:, 2], 1e-4) / np.maximum(E[:, 1], 1e-4))
        # Within-scene percentile rank of y (B/G)
        y_sorted = np.sort(y_im[::max(1, len(y_im) // 50_000)])
        y_pct = np.searchsorted(y_sorted, y) / max(len(y_sorted), 1)

        f = dict(
            x=x, y=y, v=around[r, c],
            xr=x - x_med, yr=y - y_med,
            xh=x - x_hi, yh=y - y_hi,
            yz=(y - y_med) / y_iqr,
            yp=y_pct,
        )
        k = float(np.median(E.sum(1) / np.maximum(S[:, :3].sum(1), 1e-6)))
        z = np.log(np.maximum(S[:, :3] * k, 1e-5)) - np.log(np.maximum(E, 1e-5))
        ok = (E > 0).all(1) & (S[:, :3] > 0).all(1) & np.isfinite(z).all(1)
        ok &= np.all([np.isfinite(v) for v in f.values()], axis=0)
        idx = np.flatnonzero(ok)
        if len(idx) < 2000:
            continue
        rng.shuffle(idx)
        idx = idx[: TRAIN_PER_PRODUCT + SCORE_PER_PRODUCT]
        data[p["stem"]] = dict(
            p=p, group=group_of[p["stem"]], E=E[idx], S=S[idx], z=z[idx].astype("float32"),
            f={k_: v[idx].astype("float32") for k_, v in f.items()},
            ntrain=min(TRAIN_PER_PRODUCT, len(idx)), nscore=min(SCORE_PER_PRODUCT, len(idx)),
        )

    # Quantile edges for continuous 1D axes
    cands = {
        "Emp Base (x, y, v)": ("x", "y", "v"),
        "Scene-Med Centered (xr, yr, v)": ("xr", "yr", "v"),
        "Bright-Anchor Centered (xh, yh, v)": ("xh", "yh", "v"),
        "Raw + Scene-Rel B/G (x, y, yr_bin)": ("x", "y", "yr_bin"),
        "Raw + B/G Quantile (x, y, yp_bin)": ("x", "y", "yp_bin"),
        "Raw + Z-scored B/G (x, y, yz_bin)": ("x", "y", "yz_bin"),
    }
    # Discretize helper axes
    bounds = {}
    for ax in ("x", "y", "xr", "yr", "xh", "yh"):
        vals = np.concatenate([d["f"][ax] for d in data.values()])
        lo, hi = np.percentile(vals, [0.5, 99.5])
        bounds[ax] = (lo, hi, int(np.ceil((hi - lo) / STEP)) + 1)

    edges = {
        "v": [0.15, 0.35, 0.6],
        "yr_bin": [-0.08, -0.02, 0.02, 0.08],
        "yp_bin": [0.2, 0.4, 0.6, 0.8],
        "yz_bin": [-0.9, -0.3, 0.3, 0.9],
    }

    def get_bin(f, ax):
        if ax in bounds:
            lo, _, n = bounds[ax]
            return np.clip(((f[ax] - lo) / STEP).astype(int), 0, n - 1), n
        src = ax.replace("_bin", "")
        return np.digitize(f[src], edges[ax]), len(edges[ax]) + 1

    def make_key(f, lv):
        bs, szs = zip(*[get_bin(f, ax) for ax in lv])
        return np.ravel_multi_index(bs, szs), int(np.prod(szs))

    groups = sorted({d["group"] for d in data.values()})
    levels = list(cands.values()) + [("x", "y"), ("xr", "yr"), ("xh", "yh")]
    levels = list(dict.fromkeys(levels))
    sums = {}
    for lv in levels:
        _, sz = make_key(next(iter(data.values()))["f"], lv)
        sums[lv] = {g: np.zeros((4, sz)) for g in groups}
        for d in data.values():
            n = d["ntrain"]
            fs = {k_: v[:n] for k_, v in d["f"].items()}
            kk, _ = make_key(fs, lv)
            s = sums[lv][d["group"]]
            s[0] += np.bincount(kk, minlength=sz)
            for b_ in range(3):
                s[1 + b_] += np.bincount(kk, weights=d["z"][:n, b_], minlength=sz)
    total = {lv: sum(sums[lv].values()) for lv in levels}

    def predict(d, lv_top):
        n = d["nscore"]
        fs = {k_: v[-n:] for k_, v in d["f"].items()}
        fb2 = lv_top[:2]
        zhat = np.full((n, 3), np.nan)
        for lv in (lv_top, fb2):
            t = total[lv] - sums[lv][d["group"]]
            kk, _ = make_key(fs, lv)
            cnt = t[0][kk]
            use = np.isnan(zhat[:, 0]) & (cnt >= MIN_CELL)
            for b_ in range(3):
                zhat[use, b_] = t[1 + b_][kk[use]] / cnt[use]
        rest = np.isnan(zhat[:, 0])
        if rest.any():
            t = total[fb2] - sums[fb2][d["group"]]
            zhat[rest] = (t[1:].sum(1) / max(t[0].sum(), 1))[None, :]
        return zhat

    names = ["01.03 table"] + list(cands)
    rows = []
    for d in data.values():
        n = d["nscore"]
        E, S = d["E"][-n:], d["S"][-n:]
        T = S[:, :3]
        outs = {"01.03 table": lut.apply(tpl["q"], E, d["f"]["v"][-n:])}
        for cname, lv in cands.items():
            outs[cname] = E * np.exp(predict(d, lv))
        lt = bv.srgb_to_lab(bv.show(T))
        s = T.sum(1)
        dark = s < np.percentile(s, 15)
        green = ~dark & (lt[:, 1] < -2)
        red = ~dark & ~green & (T[:, 0] / T[:, 1] > 1.08)
        for name in names:
            P = outs[name]
            kk = float(np.median(P.sum(1) / np.maximum(T.sum(1), 1e-6)))
            lp = bv.srgb_to_lab(bv.show(P / kk))
            de = np.linalg.norm(lp - lt, axis=1)
            rows.append(dict(
                version=name, err=float(de.mean()),
                err_red=float(de[red].mean()) if red.sum() > 50 else np.nan,
                err_green=float(de[green].mean()) if green.sum() > 50 else np.nan,
                green_pct=float(100 * (lp[green, 1] < 0).mean()) if green.sum() > 50 else np.nan,
                red_rg=float(np.median(P[red, 0] / P[red, 1])) if red.sum() > 50 else np.nan,
            ))

    summary = []
    for name in names:
        sel = [r for r in rows if r["version"] == name]
        summary.append({"version": name, "n": len(sel)} | {
            c_: round(float(np.nanmean([r[c_] for r in sel])), 2)
            for c_ in ("err", "err_red", "err_green", "green_pct", "red_rg")
        })
    print("\n=== TRACK A: SCENE-ANCHORED CHROMATICITY (31 scenes, leave-acq-out) ===")
    print(bv.table_text(summary))


def block_2m_stats(l1c_tif, gains, offsets, f=10):
    """
    Compute 2 m block features in f x f (~20 m) cells in streaming chunks:
      0..2: mean R, G, B
      3:    2 m local slope Cov(R, G) / Var(G)  [veil-free dR/dG]
      4:    2 m local slope Cov(B, G) / Var(G)  [veil-free dB/dG]
      5:    2 m texture CV = std(G) / mean(G)
      6:    2 m spectral-contrast ratio std(B) / std(G) [veil-free]
      7:    2 m spectral-contrast ratio std(R) / std(G) [veil-free]
    """
    with rasterio.open(l1c_tif) as src:
        H, W = src.height, src.width
        nb_r, nb_c = H // f, W // f
        tf = src.transform * Affine.scale(f, f)
        crs = src.crs
        out = np.full((8, nb_r, nb_c), np.nan, dtype="float32")
        chunk_b = 50  # 50 blocks = 500 rows at a time
        for br0 in range(0, nb_r, chunk_b):
            br1 = min(br0 + chunk_b, nb_r)
            win = Window(0, br0 * f, nb_c * f, (br1 - br0) * f)
            dn = src.read([1, 2, 3], window=win).astype("float64")
            ok = (dn > 0).all(0)
            rho = dn * gains[:, None, None] + offsets[:, None, None]
            ok &= (rho > 1e-4).all(0)
            nr = br1 - br0
            R = rho[0].reshape(nr, f, nb_c, f)
            G = rho[1].reshape(nr, f, nb_c, f)
            B = rho[2].reshape(nr, f, nb_c, f)
            M = ok.reshape(nr, f, nb_c, f)
            cnt = M.sum((1, 3))
            good = cnt >= 0.8 * f * f
            cnt_s = np.maximum(cnt, 1.0)

            mR = np.where(M, R, 0.0).sum((1, 3)) / cnt_s
            mG = np.where(M, G, 0.0).sum((1, 3)) / cnt_s
            mB = np.where(M, B, 0.0).sum((1, 3)) / cnt_s

            dR = np.where(M, R - mR[:, None, :, None], 0.0)
            dG = np.where(M, G - mG[:, None, :, None], 0.0)
            dB = np.where(M, B - mB[:, None, :, None], 0.0)

            vR = (dR * dR).sum((1, 3)) / cnt_s
            vG = (dG * dG).sum((1, 3)) / cnt_s
            vB = (dB * dB).sum((1, 3)) / cnt_s
            cRG = (dR * dG).sum((1, 3)) / cnt_s
            cBG = (dB * dG).sum((1, 3)) / cnt_s

            tex_ok = good & (vG > 1e-7)
            out[0, br0:br1] = np.where(good, mR, np.nan)
            out[1, br0:br1] = np.where(good, mG, np.nan)
            out[2, br0:br1] = np.where(good, mB, np.nan)
            out[3, br0:br1] = np.where(tex_ok, np.clip(cRG / np.maximum(vG, 1e-9), 0.1, 4.0), np.nan)
            out[4, br0:br1] = np.where(tex_ok, np.clip(cBG / np.maximum(vG, 1e-9), 0.1, 4.0), np.nan)
            out[5, br0:br1] = np.where(good, np.sqrt(np.maximum(vG, 0.0)) / np.maximum(mG, 1e-4), np.nan)
            out[6, br0:br1] = np.where(tex_ok, np.clip(np.sqrt(vB / np.maximum(vG, 1e-9)), 0.1, 4.0), np.nan)
            out[7, br0:br1] = np.where(tex_ok, np.clip(np.sqrt(vR / np.maximum(vG, 1e-9)), 0.1, 4.0), np.nan)
    return out, tf, crs


def run_track_b(repo):
    sys.path.insert(0, str(repo / "dist"))
    import rome_dig as rd

    scenes = [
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
    print("\n=== TRACK B: 2m VEIL-CANCELLING LOCAL SLOPES & TEXTURE (Veg vs Soil/Roof AUC & Medians) ===")
    for label, zpath, s2path in scenes:
        if not zpath.exists() or not s2path.exists():
            continue
        l1c_tif, names = rd.members(zpath)
        cal, _ = rd.l1c_calibration(zpath, names)
        gains = np.array([cal[b][0] for b in (1, 2, 3)])
        offsets = np.array([cal[b][1] for b in (1, 2, 3)])
        feats, btf, bcrs = block_2m_stats(l1c_tif, gains, offsets, f=10)

        with rasterio.open(s2path) as ref:
            T = ref.read().astype("float32")
            T = np.where(T > 0, T, np.nan)
            G0 = rd.onto(feats[1:2], btf, bcrs, ref)[0]
            both = np.isfinite(T[:3]).all(0) & np.isfinite(G0)
            dr, dc, _ = rd.phase_shift(rd.edges(T[1], both), rd.edges(G0, both))
            moved = Affine.translation(dc * ref.transform.a, dr * ref.transform.e) * btf
            F_s2 = rd.onto(feats, moved, bcrs, ref)

        ok = np.isfinite(T[:3]).all(0) & np.isfinite(F_s2[:3]).all(0)
        ok = ndimage.binary_erosion(ok, iterations=2)
        t3 = T[:3, ok].T
        lt = rd.lab(np.clip(t3 / 0.3, 0, 1))
        s = t3.sum(1)
        dark = s < np.percentile(s, 15)
        if T.shape[0] >= 4 and np.isfinite(T[3, ok]).mean() > 0.5:
            ndvi = (T[3, ok] - T[0, ok]) / np.maximum(T[3, ok] + T[0, ok], 1e-5)
            veg = ~dark & (ndvi > 0.35) & (lt[:, 1] < -1.0)
            soil = ~dark & (ndvi < 0.25) & (t3[:, 0] / t3[:, 1] > 1.06)
        else:
            veg = ~dark & (lt[:, 1] < -2.0)
            soil = ~dark & ~veg & (t3[:, 0] / t3[:, 1] > 1.08)

        f_ok = F_s2[:, ok]
        raw_rg = f_ok[0] / np.maximum(f_ok[1], 1e-4)
        raw_bg = f_ok[2] / np.maximum(f_ok[1], 1e-4)
        metrics = [
            ("raw R/G (10-20m mean)", raw_rg),
            ("raw B/G (10-20m mean)", raw_bg),
            ("2m slope dR/dG (veil-free)", f_ok[3]),
            ("2m slope dB/dG (veil-free)", f_ok[4]),
            ("2m std(R)/std(G) (veil-free)", f_ok[7]),
            ("2m std(B)/std(G) (veil-free)", f_ok[6]),
            ("2m texture CV=std(G)/G", f_ok[5]),
        ]
        print(f"\n[{label}] veg={veg.sum()} px, soil/roof={soil.sum()} px")
        print(f"  {'feature':30} {'veg_med':>8} {'soil_med':>9} {'AUC':>7} {'Fisher':>7}")
        for mname, arr in metrics:
            v_m, s_m = float(np.nanmedian(arr[veg])), float(np.nanmedian(arr[soil]))
            auc = roc_auc(arr[veg], arr[soil])
            fsh = fisher_sep(arr[veg], arr[soil])
            print(f"  {mname:30} {v_m:8.3f} {s_m:9.3f} {auc:7.3f} {fsh:7.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--repo", type=Path, default=Path("/repo"))
    ap.add_argument("--aux", type=Path, default=None)
    a = ap.parse_args()
    warnings.simplefilter("ignore", RuntimeWarning)
    run_track_a(a.work, a.repo, a.aux)
    run_track_b(a.repo)


if __name__ == "__main__":
    main()