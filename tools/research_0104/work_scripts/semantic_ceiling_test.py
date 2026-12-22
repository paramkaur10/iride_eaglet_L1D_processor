#!/usr/bin/env python3
"""
semantic_ceiling_test.py: 15-second ceiling test.
If a 2 m vision model supplies a true surface/vegetation prior (p_veg, or class
{veg, soil/roof, water}) into a LUT—with ZERO per-scene Sentinel-2 calibration
and ZERO brittle Eq. (1) subtraction—how far does error drop below 01.03?
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np

TRAIN_PER_PRODUCT = 150_000
SCORE_PER_PRODUCT = 30_000
MIN_CELL = 40
STEP = 0.04


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--repo", type=Path, default=Path("/repo"))
    ap.add_argument("--aux", type=Path)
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

    data = {}
    for p in prods:
        d = bv.load_pairs(a.work, p)
        eag = a.work / "eag10" / f"{p['stem']}.npz"
        if d is None or not eag.exists() or not p.get("calibration_ok", True):
            continue
        img = np.load(eag)["refl"].astype("float64") / bal[:, None, None]
        img = np.where(np.isfinite(img) & (img > 0), img, np.nan)
        around = lut.around_map(img, tpl["veg_share"])
        E = d["e_refl"].astype("float64") / bal
        S = d["s2"].astype("float64")
        r, c = d["row"], d["col"]

        ndvi = bv.ndvi(S)
        # Binary veg (what a 2 m binary veg classifier outputs)
        veg_bin = (ndvi > 0.35).astype("float32")
        # 4-class surface prior: 0=water/dark, 1=soil/roof, 2=sparse veg, 3=dense veg
        surf = np.where(ndvi < 0.0, 0, np.where(ndvi < 0.25, 1, np.where(ndvi < 0.5, 2, 3))).astype("float32")
        # Continuous NDVI (upper bound of a 2 m NDVI regressor)
        ndvi_c = np.clip(ndvi, -0.5, 0.95).astype("float32")

        f = dict(
            x=np.log(np.maximum(E[:, 0], 1e-4) / np.maximum(E[:, 1], 1e-4)),
            y=np.log(np.maximum(E[:, 2], 1e-4) / np.maximum(E[:, 1], 1e-4)),
            v=around[r, c],
            vb=veg_bin,
            sc=surf,
            nd=ndvi_c,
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

    allx = np.concatenate([d["f"]["x"] for d in data.values()])
    ally = np.concatenate([d["f"]["y"] for d in data.values()])
    lo_x, hi_x = np.percentile(allx, [0.5, 99.5])
    lo_y, hi_y = np.percentile(ally, [0.5, 99.5])
    nx = int(np.ceil((hi_x - lo_x) / STEP)) + 1
    ny = int(np.ceil((hi_y - lo_y) / STEP)) + 1

    edges = dict(v=[0.15, 0.35, 0.6], vb=[0.5], sc=[0.5, 1.5, 2.5], nd=[0.0, 0.15, 0.30, 0.45, 0.60, 0.75])
    sizes = dict(x=nx, y=ny, **{k: len(e) + 1 for k, e in edges.items()})
    cands = {
        "LUT (x, y, colour-v)": ("x", "y", "v"),
        "LUT + 2-class veg oracle": ("x", "y", "vb"),
        "LUT + 4-class surface oracle": ("x", "y", "sc"),
        "LUT + 7-bin NDVI oracle": ("x", "y", "nd"),
    }

    def bins(f, n):
        if n == "x":
            return np.clip(((f["x"] - lo_x) / STEP).astype(int), 0, nx - 1)
        if n == "y":
            return np.clip(((f["y"] - lo_y) / STEP).astype(int), 0, ny - 1)
        return np.digitize(f[n], edges[n])

    def key(f, lv):
        return np.ravel_multi_index([bins(f, n) for n in lv], [sizes[n] for n in lv])

    all_levels = [("x", "y")] + list(cands.values())
    size_of = {lv: int(np.prod([sizes[n] for n in lv])) for lv in all_levels}
    groups = sorted({d["group"] for d in data.values()})
    sums = {lv: {g: np.zeros((4, size_of[lv])) for g in groups} for lv in all_levels}

    for d in data.values():
        n = d["ntrain"]
        fs = {k_: v[:n] for k_, v in d["f"].items()}
        for lv in all_levels:
            kk = key(fs, lv)
            s = sums[lv][d["group"]]
            s[0] += np.bincount(kk, minlength=size_of[lv])
            for b_ in range(3):
                s[1 + b_] += np.bincount(kk, weights=d["z"][:n, b_], minlength=size_of[lv])
    total = {lv: sum(sums[lv].values()) for lv in all_levels}

    def predict(d, lv_top):
        n = d["nscore"]
        fs = {k_: v[-n:] for k_, v in d["f"].items()}
        zhat = np.full((n, 3), np.nan)
        for lv in (lv_top, ("x", "y")):
            t = total[lv] - sums[lv][d["group"]]
            kk = key(fs, lv)
            cnt = t[0][kk]
            use = np.isnan(zhat[:, 0]) & (cnt >= MIN_CELL)
            for b_ in range(3):
                zhat[use, b_] = t[1 + b_][kk[use]] / cnt[use]
        rest = np.isnan(zhat[:, 0])
        if rest.any():
            t = total[("x", "y")] - sums[("x", "y")][d["group"]]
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
                product=d["p"]["label"], version=name,
                err=float(de.mean()),
                err_red=float(de[red].mean()) if red.sum() > 50 else np.nan,
                err_green=float(de[green].mean()) if green.sum() > 50 else np.nan,
                green_pct=float(100 * (lp[green, 1] < 0).mean()) if green.sum() > 50 else np.nan,
                red_rg=float(np.median(P[red, 0] / P[red, 1])) if red.sum() > 50 else np.nan,
                green_rg=float(np.median(P[green, 0] / P[green, 1])) if green.sum() > 50 else np.nan,
            ))

    summary = []
    for name in names:
        sel = [r for r in rows if r["version"] == name]
        summary.append({"version": name, "n": len(sel)} | {
            c_: round(float(np.nanmean([r[c_] for r in sel])), 2)
            for c_ in ("err", "err_red", "err_green", "green_pct", "red_rg", "green_rg")
        })
    print("\nSEMANTIC-LUT CEILING (leave-acquisition-out, ZERO Sentinel-2 calibration)")
    print(bv.table_text(summary))


if __name__ == "__main__":
    main()