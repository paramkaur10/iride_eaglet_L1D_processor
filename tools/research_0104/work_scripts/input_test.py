#!/usr/bin/env python3
"""
input_test.py: would the colour table tell roofs from trees (and shadows from water) if it also knew brightness?

In the L1C, red roofs and trees have almost the same colour ratios (the near-infrared leak makes trees reddish), so a
table on ln(R/G), ln(B/G) and 'vegetation around' must treat them alike: roofs lose their red. This test trains
small tables on the real EAGLET / Sentinel-2 pairs of a LUT build (10 m, aligned) with more inputs, and scores each
product with tables that never saw it (its acquisition left out, as the LUT build scores):

    01.03 table           the colour AUX file as it is
    A  01.03 inputs       ln(R/G), ln(B/G), vegetation around
    B  A + scene          + brightness against the scene's median (independent of the satellite's gain)
    C  A + surroundings   + brightness against the ~100 m around it (roofs stand out, trees and shadows sink)
    D  A + both

Every table here is fitted the same simple way (per cell, the mean of ln(Sentinel-2 / EAGLET), cells with few pairs
fall back to fewer inputs), so A against B, C, D is fair; the 01.03 table is shown for reference. Scores as the LUT
build (CIELAB dE at Sentinel-2's brightness), plus the colour error and the colour ratios on what Sentinel-2 shows
red (roofs, bare soil), green, and dark. Reads only; changes nothing.

In the image of the LUT tools or of the processor, from the repository folder:
    docker run --rm --network none -u 0 -e PYTHONDONTWRITEBYTECODE=1 -v "$PWD:/repo" -v /var/tmp:/var/tmp \\
        ipf-ime-msi-l1d:01.03 python /repo/dist/input_test.py --work /var/tmp/opt2/work/refit_dec --out /var/tmp/roofs
"""
import argparse
import json
import math
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import ndimage

TRAIN_PER_PRODUCT = 150_000       # pairs per product for training
SCORE_PER_PRODUCT = 30_000        # pairs per product for scoring
MIN_CELL = 40                     # pairs a cell needs (after leaving the product out), else fewer inputs
SURROUND = 9                      # 10 m cells: ~90 m around
STEP = 0.04                       # ln(R/G), ln(B/G) bin width
V_EDGES = [0.15, 0.35, 0.6]       # vegetation around: 4 bins
B_EDGES = [-0.9, -0.45, -0.15, 0.15, 0.45]   # ln(brightness / scene median): 6 bins
L_EDGES = [-0.35, -0.15, -0.05, 0.05, 0.15, 0.35]  # ln(brightness / surroundings): 7 bins
CANDIDATES = {"A 01.03 inputs": ("x", "y", "v"), "B A + scene": ("x", "y", "v", "b"),
              "C A + surroundings": ("x", "y", "v", "l"), "D A + both": ("x", "y", "v", "b", "l")}


def sun_elevation(start, lat, lon):
    t = datetime.strptime(start[:15], "%Y%m%dT%H%M%S")
    g = 2 * math.pi / 365 * (t.timetuple().tm_yday - 1 + (t.hour - 12) / 24)
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g)
            + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    eqt = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g) - 0.014615 * math.cos(2 * g)
                    - 0.040849 * math.sin(2 * g))
    ha = math.radians((t.hour * 60 + t.minute + t.second / 60 + eqt + 4 * lon) / 4 - 180)
    la = math.radians(lat)
    return math.degrees(math.asin(math.sin(la) * math.sin(decl) + math.cos(la) * math.cos(decl) * math.cos(ha)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, required=True, help="a LUT build folder (pairs/, eag10/, inventory.json)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repo", type=Path, default=Path("/repo"), help="the repository (its tools/ and aux/)")
    ap.add_argument("--aux", type=Path, help="colour AUX file (default: the newest in <repo>/aux)")
    a = ap.parse_args()
    warnings.simplefilter("ignore", RuntimeWarning)
    sys.path.insert(0, str(a.repo / "tools"))
    import build_lut_v4 as bv            # noqa: E402
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    tpl = bv.read_aux(a.aux or bv.newest_aux(a.repo / "aux"))
    lut = bv.Lut(tpl["axes"], tpl["window"])
    bal = np.asarray(tpl["balance"], "float64")
    prods = bv.load_inventory(a.work)
    group_of = bv.acquisition_groups(prods)
    fitz = np.load(a.work / "lut_fit.npz") if (a.work / "lut_fit.npz").exists() else None
    trained = {str(s) for s in fitz["real_stems"]} if fitz is not None and "real_stems" in fitz.files else None
    say(f"LUT build {a.work}: {len(prods)} products; table of {Path(tpl['path']).name}")

    # ---- per product: inputs and targets -------------------------------------------------------------------------
    data = {}
    for p in prods:
        d = bv.load_pairs(a.work, p)
        eag = a.work / "eag10" / f"{p['stem']}.npz"
        if d is None or not eag.exists() or not p.get("calibration_ok", True):
            continue
        img = np.load(eag)["refl"].astype("float64") / bal[:, None, None]
        img = np.where(np.isfinite(img) & (img > 0), img, np.nan)
        around = lut.around_map(img, tpl["veg_share"])
        m = np.nanmean(img, axis=0)
        okm = np.isfinite(m)
        scene = float(np.nanmedian(m))
        num = ndimage.uniform_filter(np.where(okm, m, 0.0), SURROUND, mode="constant")
        den = ndimage.uniform_filter(okm.astype("float64"), SURROUND, mode="constant")
        local = np.where(den > 0.3, num / np.maximum(den, 1e-9), np.nan)
        E = d["e_refl"].astype("float64") / bal
        S = d["s2"].astype("float64")
        r, c = d["row"], d["col"]
        mm = E.mean(1)
        f = dict(x=np.log(np.maximum(E[:, 0], 1e-4) / np.maximum(E[:, 1], 1e-4)),
                 y=np.log(np.maximum(E[:, 2], 1e-4) / np.maximum(E[:, 1], 1e-4)),
                 v=around[r, c], b=np.log(np.maximum(mm, 1e-4) / scene),
                 l=np.log(np.maximum(mm, 1e-4) / np.maximum(local[r, c], 1e-4)))
        k = float(np.median(E.sum(1) / np.maximum(S[:, :3].sum(1), 1e-6)))
        z = np.log(np.maximum(S[:, :3] * k, 1e-5)) - np.log(np.maximum(E, 1e-5))
        ok = (E > 0).all(1) & (S[:, :3] > 0).all(1) & np.isfinite(z).all(1)
        ok &= np.all([np.isfinite(v) for v in f.values()], axis=0)
        for b_ in range(3):                                   # changes on the ground, leftover clouds: out
            med = np.median(z[ok, b_])
            mad = 1.4826 * np.median(np.abs(z[ok, b_] - med))
            ok &= np.abs(z[:, b_] - med) < 5 * max(mad, 1e-3)
        idx = np.flatnonzero(ok)
        if len(idx) < 2000:
            continue
        rng.shuffle(idx)
        idx = idx[:TRAIN_PER_PRODUCT + SCORE_PER_PRODUCT]
        bb = p["bbox_ll"]
        data[p["stem"]] = dict(
            p=p, group=group_of[p["stem"]], E=E[idx], S=S[idx], z=z[idx].astype("float32"),
            f={n: v[idx].astype("float32") for n, v in f.items()},
            ntrain=min(TRAIN_PER_PRODUCT, len(idx)), nscore=min(SCORE_PER_PRODUCT, len(idx)),
            sun=sun_elevation(p["sensing"], (bb[1] + bb[3]) / 2, (bb[0] + bb[2]) / 2),
            train=(trained is None or p["stem"] in trained))
    say(f"{len(data)} products with pairs; {sum(d['train'] for d in data.values())} of them train the tables "
        f"(those the LUT build trained on)")

    # ---- the cells -----------------------------------------------------------------------------------------------
    allx = np.concatenate([d["f"]["x"] for d in data.values()])
    ally = np.concatenate([d["f"]["y"] for d in data.values()])
    lo_x, hi_x = np.percentile(allx, [0.5, 99.5])
    lo_y, hi_y = np.percentile(ally, [0.5, 99.5])
    nx, ny = int(np.ceil((hi_x - lo_x) / STEP)) + 1, int(np.ceil((hi_y - lo_y) / STEP)) + 1
    edges = dict(v=V_EDGES, b=B_EDGES, l=L_EDGES)
    sizes = dict(x=nx, y=ny, v=len(V_EDGES) + 1, b=len(B_EDGES) + 1, l=len(L_EDGES) + 1)

    def bins(f, n):
        if n == "x":
            return np.clip(((f["x"] - lo_x) / STEP).astype(int), 0, nx - 1)
        if n == "y":
            return np.clip(((f["y"] - lo_y) / STEP).astype(int), 0, ny - 1)
        return np.digitize(f[n], edges[n])

    def key(f, names):
        return np.ravel_multi_index([bins(f, n) for n in names], [sizes[n] for n in names])

    levels = {cand: [names[:i] for i in range(len(names), 1, -1)] for cand, names in CANDIDATES.items()}
    levels = {cand: [lv for lv in lvls if lv == lvls[0] or lv in (("x", "y", "v"), ("x", "y"))]
              for cand, lvls in levels.items()}
    all_levels = sorted({lv for lvls in levels.values() for lv in lvls}, key=len)
    size_of = {lv: int(np.prod([sizes[n] for n in lv])) for lv in all_levels}
    say(f"cells: ln(R/G) {nx} x ln(B/G) {ny} (step {STEP}), vegetation around 4, scene brightness 6, "
        f"surroundings 7; a cell needs {MIN_CELL} pairs, else fewer inputs")

    # sums per acquisition group and level: count and sum of z per band
    groups = sorted({d["group"] for d in data.values() if d["train"]})
    sums = {lv: {g: np.zeros((4, size_of[lv])) for g in groups} for lv in all_levels}
    for d in data.values():
        if not d["train"]:
            continue
        n = d["ntrain"]
        fs = {k_: v[:n] for k_, v in d["f"].items()}
        for lv in all_levels:
            kk = key(fs, lv)
            s = sums[lv][d["group"]]
            s[0] += np.bincount(kk, minlength=size_of[lv])
            for b_ in range(3):
                s[1 + b_] += np.bincount(kk, weights=d["z"][:n, b_], minlength=size_of[lv])
    total = {lv: sum(sums[lv].values()) for lv in all_levels}

    def predict(d, cand):
        """ln(Sentinel-2 / EAGLET) for d's scoring pairs, from tables without d's acquisition"""
        n = d["nscore"]
        fs = {k_: v[-n:] for k_, v in d["f"].items()}
        zhat = np.full((n, 3), np.nan)
        for lv in levels[cand]:
            t = total[lv] - (sums[lv][d["group"]] if d["group"] in sums[lv] else 0)
            kk = key(fs, lv)
            cnt = t[0][kk]
            use = np.isnan(zhat[:, 0]) & (cnt >= MIN_CELL)
            for b_ in range(3):
                zhat[use, b_] = t[1 + b_][kk[use]] / cnt[use]
        rest = np.isnan(zhat[:, 0])
        if rest.any():
            t = total[("x", "y")] - (sums[("x", "y")][d["group"]] if d["group"] in sums[("x", "y")] else 0)
            zhat[rest] = (t[1:].sum(1) / max(t[0].sum(), 1))[None, :]
        return zhat, float(rest.mean())

    # ---- scores ----------------------------------------------------------------------------------------------------
    names = ["as delivered", "01.03 table"] + list(CANDIDATES)
    rows = []
    for d in data.values():
        n = d["nscore"]
        E, S = d["E"][-n:], d["S"][-n:]
        T, veg = S[:, :3], bv.ndvi(S) > 0.4
        outs = {"as delivered": E * bal, "01.03 table": lut.apply(tpl["q"], E, d["f"]["v"][-n:])}
        for cand in CANDIDATES:
            zhat, _ = predict(d, cand)
            outs[cand] = E * np.exp(zhat)
        lt = bv.srgb_to_lab(bv.show(T))
        s = T.sum(1)
        dark = s < np.percentile(s, 15)
        green = ~dark & (lt[:, 1] < -2)
        red = ~dark & ~green & (T[:, 0] / T[:, 1] > 1.08)
        sun = d["sun"]
        band = "sun below 30" if sun < 30 else "sun 30 to 45" if sun < 45 else "sun 45 and above"
        for name in names:
            P = outs[name]
            kk = float(np.median(P.sum(1) / np.maximum(T.sum(1), 1e-6)))
            lp = bv.srgb_to_lab(bv.show(P / kk))
            de = np.linalg.norm(lp - lt, axis=1)
            rows.append(dict(
                product=d["p"]["label"], satellite=d["p"]["sat"], sun=band, version=name,
                err=de.mean(), err_red=de[red].mean() if red.sum() > 50 else np.nan,
                err_green=de[green].mean() if green.sum() > 50 else np.nan,
                err_dark=de[dark].mean(), green_pct=100 * (lp[green, 1] < 0).mean() if green.sum() > 50 else np.nan,
                red_rg=np.median(P[red, 0] / P[red, 1]) if red.sum() > 50 else np.nan,
                red_rg_s2=np.median(T[red, 0] / T[red, 1]) if red.sum() > 50 else np.nan,
                dark_bg=np.median(P[dark, 2] / P[dark, 1]), dark_bg_s2=np.median(T[dark, 2] / T[dark, 1]),
                red_pct=100 * red.mean()))

    cols = ["err", "err_red", "err_green", "err_dark", "green_pct", "red_rg", "dark_bg"]

    def table(rs, by=None):
        out = []
        keys_ = sorted({r[by] for r in rs}) if by else [None]
        for kv in keys_:
            for name in names:
                sel = [r for r in rs if r["version"] == name and (by is None or r[by] == kv)]
                if not sel:
                    continue
                row = ({by: kv} if by else {}) | {"version": name, "products": len(sel)}
                for c_ in cols:
                    row[c_] = round(float(np.nanmean([r[c_] for r in sel])), 2)
                out.append(row)
            if by is None:
                s2 = [r for r in rs if r["version"] == names[0]]
                out.append({"version": "Sentinel-2 (target)", "products": len(s2), "err": "", "err_red": "",
                            "err_green": "", "err_dark": "", "green_pct": "",
                            "red_rg": round(float(np.nanmean([r["red_rg_s2"] for r in s2])), 2),
                            "dark_bg": round(float(np.nanmean([r["dark_bg_s2"] for r in s2])), 2)})
        return bv.table_text(out)

    say("\nCOLUMNS: err = colour error (CIELAB dE at Sentinel-2's brightness, lower is better); err_red, err_green, "
        "err_dark = the same on what Sentinel-2 shows red (roofs, soil), green, dark (darkest 15%: shadows, water, "
        "dark trees); green_pct = Sentinel-2 green shown green; red_rg = R/G of the red (Sentinel-2 below); "
        "dark_bg = B/G of the dark (Sentinel-2 below)")
    say("\nAVERAGE OVER THE PRODUCTS (each scored with tables that never saw its acquisition)")
    say(table(rows))
    say("\nBY SUN HEIGHT")
    say(table(rows, "sun"))
    say("\nPER SATELLITE")
    say(table(rows, "satellite"))
    say("\nEACH PRODUCT: colour error, and the error on red (roofs, soil)")
    per = {}
    for r in rows:
        per.setdefault(r["product"], {"product": r["product"], "sun": r["sun"], "red_pct": round(r["red_pct"], 1)})
        per[r["product"]][r["version"][:1] if r["version"][1] == " " else r["version"]] = \
            f"{r['err']:.1f} / {r['err_red']:.1f}"
    say(bv.table_text(list(per.values())))
    for cand in CANDIDATES:
        fb = np.mean([predict(d, cand)[1] for d in data.values()])
        say(f"{cand}: {100 * fb:.1f}% of the scored pairs fell in cells too empty even for ln(R/G), ln(B/G)")
    (a.out / "report.txt").write_text("\n".join(lines) + "\n")
    (a.out / "scores.json").write_text(json.dumps(rows, default=float, indent=0))
    print(f"\nwritten: {a.out}/report.txt, scores.json")


if __name__ == "__main__":
    main()
