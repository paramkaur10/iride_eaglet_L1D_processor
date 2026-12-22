#!/usr/bin/env python3
"""
veil_anchor_test.py: Track B v2 (L1C-only, leave-acquisition-out).
Tests whether estimating per-scene excess veil / dark-object shift directly from L1C
(via Dark-Object Subtraction OR local covariance/regression intersection intercepts)
and anchoring each scene to the training-fold reference before 01.03's LUT beats 01.03.
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np

SCORE_PER_PRODUCT = 40_000
FLOOR = 0.002


def estimate_veil_methods(E_bal, okE, ok_clear):
    """Return dict of 3-vector scene anchors computed strictly from L1C."""
    m = okE & ok_clear
    if m.sum() < 1000:
        m = okE
    vals = E_bal[:, m]  # (3, N)
    s = vals.sum(0)

    # 1. Per-band dark quantiles (classic DOS)
    dos_p05 = np.percentile(vals, 0.5, axis=1)
    dos_p1 = np.percentile(vals, 1.0, axis=1)
    dos_p2 = np.percentile(vals, 2.0, axis=1)

    # 2. Median of darkest 5% pixels by total brightness (darkest-object RGB)
    dark5 = vals[:, s <= np.percentile(s, 5.0)]
    dark5_med = np.median(dark5, axis=1)

    # 3. Covariance/regression intersection intercepts on local 8x8 (80 m) tiles
    #    E_R = m_R * E_G + b_R,  E_B = m_B * E_G + b_B  -> intercept (b_R, 0, b_B) tracks excess veil
    blk = 8
    _, H, W = E_bal.shape
    nh, nw = H // blk, W // blk
    R = E_bal[0, : nh * blk, : nw * blk].reshape(nh, blk, nw, blk)
    G = E_bal[1, : nh * blk, : nw * blk].reshape(nh, blk, nw, blk)
    B = E_bal[2, : nh * blk, : nw * blk].reshape(nh, blk, nw, blk)
    M = m[: nh * blk, : nw * blk].reshape(nh, blk, nw, blk)
    cnt = M.sum((1, 3))
    good = cnt >= int(0.8 * blk * blk)
    cs = np.maximum(cnt, 1.0)
    mR = np.where(M, R, 0.0).sum((1, 3)) / cs
    mG = np.where(M, G, 0.0).sum((1, 3)) / cs
    mB = np.where(M, B, 0.0).sum((1, 3)) / cs
    dR = np.where(M, R - mR[:, None, :, None], 0.0)
    dG = np.where(M, G - mG[:, None, :, None], 0.0)
    dB = np.where(M, B - mB[:, None, :, None], 0.0)
    vG = (dG * dG).sum((1, 3)) / cs
    cRG = (dR * dG).sum((1, 3)) / cs
    cBG = (dB * dG).sum((1, 3)) / cs
    # Keep lower-brightness textured tiles (shadows/slopes, not bright mixed roofs)
    if good.sum() > 20:
        g_thr = np.percentile(mG[good], 50.0)
        sel = good & (vG > 2e-5) & (mG <= g_thr)
    else:
        sel = good & (vG > 2e-5)
    if sel.sum() >= 10:
        slR = np.clip(cRG[sel] / vG[sel], 0.4, 2.0)
        slB = np.clip(cBG[sel] / vG[sel], 0.4, 2.0)
        bR = float(np.median(mR[sel] - slR * mG[sel]))
        bB = float(np.median(mB[sel] - slB * mG[sel]))
        reg_int = np.array([bR, 0.0, bB], dtype="float64")
    else:
        reg_int = np.zeros(3, dtype="float64")

    return dict(
        dos_p05=dos_p05,
        dos_p1=dos_p1,
        dos_p2=dos_p2,
        dark5=dark5_med,
        reg_int=reg_int,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--repo", type=Path, default=Path("/repo"))
    ap.add_argument("--aux", type=Path, default=None)
    a = ap.parse_args()

    warnings.simplefilter("ignore", RuntimeWarning)
    sys.path.insert(0, str(a.repo / "tools"))
    import build_lut_v4 as bv  # noqa: E402

    tpl = bv.read_aux(a.aux or bv.newest_aux(a.repo / "aux"))
    lut = bv.Lut(tpl["axes"], tpl["window"])
    bal = np.asarray(tpl["balance"], "float64")
    prods = bv.load_inventory(a.work)
    group_of = bv.acquisition_groups(prods)
    rng = np.random.default_rng(0)

    items = []
    for p in prods:
        d = bv.load_pairs(a.work, p)
        eag_p = a.work / "eag10" / f"{p['stem']}.npz"
        if d is None or not eag_p.exists() or not p.get("calibration_ok", True):
            continue
        ez = np.load(eag_p)
        E_bal = ez["refl"].astype("float64") / bal[:, None, None]
        okE = np.isfinite(E_bal).all(0) & (E_bal > 1e-4).all(0)
        if okE.sum() < 4000:
            continue
        r_all, c_all = d["row"], d["col"]
        clear_id = int(np.bincount(ez["cls"][r_all, c_all]).argmax())
        ok_clear = ez["cls"] == clear_id

        anchors = estimate_veil_methods(E_bal, okE, ok_clear)
        X = d["e_refl"].astype("float64") / bal
        S4 = d["s2"].astype("float64")
        ok_p = (X > 0).all(1) & (S4 > 0).all(1) & okE[r_all, c_all]
        idx = np.flatnonzero(ok_p)
        if len(idx) < 2000:
            continue
        rng.shuffle(idx)
        idx = idx[:SCORE_PER_PRODUCT]
        items.append(dict(
            p=p, group=group_of[p["stem"]],
            E_bal=np.where(okE[None], E_bal, np.nan),
            r=r_all[idx], c=c_all[idx], E=X[idx], S=S4[idx],
            anchors=anchors,
        ))

    # Print anchor spread across scenes to inspect the physics
    print(f"Loaded {len(items)} scenes. Anchor spread (min / median / max across scenes):")
    for mname in items[0]["anchors"]:
        arr = np.stack([it["anchors"][mname] for it in items])
        print(f"  {mname:8s}: med={np.round(np.median(arr, 0), 4)}  iqr={np.round(np.percentile(arr, 75, 0) - np.percentile(arr, 25, 0), 4)}")

    variants = [
        ("01.03 baseline", None, None, 0.0),
        ("Add veil: DOS p0.5 (a=1.0)", "dos_p05", "add", 1.0),
        ("Add veil: DOS p1.0 (a=0.5)", "dos_p1", "add", 0.5),
        ("Add veil: DOS p1.0 (a=1.0)", "dos_p1", "add", 1.0),
        ("Add veil: dark5    (a=0.5)", "dark5", "add", 0.5),
        ("Add veil: dark5    (a=1.0)", "dark5", "add", 1.0),
        ("Add veil: Cov-Reg  (a=0.5)", "reg_int", "add", 0.5),
        ("Add veil: Cov-Reg  (a=1.0)", "reg_int", "add", 1.0),
        ("Mult ratio: dark5  (a=0.5)", "dark5", "mult", 0.5),
        ("Mult ratio: dark5  (a=1.0)", "dark5", "mult", 1.0),
    ]

    rows = []
    for it in items:
        train_its = [o for o in items if o["group"] != it["group"]]
        T = it["S"][:, :3]
        lt = bv.srgb_to_lab(bv.show(T))
        s = T.sum(1)
        dark = s < np.percentile(s, 15)
        green = ~dark & (lt[:, 1] < -2)
        red = ~dark & ~green & (T[:, 0] / T[:, 1] > 1.08)

        for vname, aname, mode, alpha in variants:
            if aname is None:
                img_a = it["E_bal"]
                E_a = it["E"]
            else:
                ref = np.median(np.stack([o["anchors"][aname] for o in train_its]), axis=0)
                cur = it["anchors"][aname]
                if mode == "add":
                    delta = alpha * (cur - ref)
                    img_a = np.maximum(it["E_bal"] - delta[:, None, None], FLOOR)
                    E_a = np.maximum(it["E"] - delta[None, :], FLOOR)
                else:
                    # Multiplicative chromaticity ratio anchor (keeps G fixed)
                    ratio_cur = cur / max(cur[1], 1e-4)
                    ratio_ref = ref / max(ref[1], 1e-4)
                    gain = (ratio_ref / np.maximum(ratio_cur, 1e-4)) ** alpha
                    img_a = np.maximum(it["E_bal"] * gain[:, None, None], FLOOR)
                    E_a = np.maximum(it["E"] * gain[None, :], FLOOR)

            amap = lut.around_map(img_a, tpl["veg_share"])
            P = lut.apply(tpl["q"], E_a, amap[it["r"], it["c"]])
            kk = float(np.median(P.sum(1) / np.maximum(T.sum(1), 1e-6)))
            lp = bv.srgb_to_lab(bv.show(P / kk))
            de = np.linalg.norm(lp - lt, axis=1)
            rows.append(dict(
                product=it["p"]["label"], sat=it["p"]["sat"], version=vname,
                err=float(de.mean()),
                err_red=float(de[red].mean()) if red.sum() > 50 else np.nan,
                err_green=float(de[green].mean()) if green.sum() > 50 else np.nan,
                green_pct=float(100 * (lp[green, 1] < 0).mean()) if green.sum() > 50 else np.nan,
                red_rg=float(np.median(P[red, 0] / P[red, 1])) if red.sum() > 50 else np.nan,
                green_rg=float(np.median(P[green, 0] / P[green, 1])) if green.sum() > 50 else np.nan,
            ))

    summary = []
    for vname, *_ in variants:
        sel = [r for r in rows if r["version"] == vname]
        summary.append({"version": vname, "n": len(sel)} | {
            c_: round(float(np.nanmean([r[c_] for r in sel])), 2)
            for c_ in ("err", "err_red", "err_green", "green_pct", "red_rg", "green_rg")
        })
    print("\n=== TRACK B v2: IN-SCENE VEIL & RATIO ANCHORING BEFORE 01.03 (leave-acq-out) ===")
    print(bv.table_text(summary))


if __name__ == "__main__":
    main()