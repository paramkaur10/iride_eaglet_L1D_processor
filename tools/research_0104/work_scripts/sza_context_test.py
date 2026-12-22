#!/usr/bin/env python3
"""
sza_context_test.py: test whether solar-elevation (SZA) awareness or a local
spatial-texture feature improves leave-acquisition-out colour scoring on EAGLET-2
pairs in a LUT build folder, compared against 01.03 and baseline ln(R/G), ln(B/G), v.

Reads only; changes nothing. Designed to run in `eaglet-lut-tools` against `--work`.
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

TRAIN_PER_PRODUCT = 150_000
SCORE_PER_PRODUCT = 30_000
MIN_CELL = 40
SURROUND = 9
STEP = 0.04
V_EDGES = [0.15, 0.35, 0.6]
# Solar elevation bins (degrees): <30 (low sun), 30..45 (mid-low), >=45 (higher sun)
SUN_EDGES = [30.0, 45.0]
# Local spatial contrast (10 m grid std / mean over ~50 m window): 4 bins
TEX_EDGES = [0.05, 0.12, 0.25]


def sun_elevation(sensing, lat, lon):
    if not sensing or lat is None or lon is None:
        return np.nan
    try:
        t = datetime.strptime(str(sensing)[:15], "%Y%m%dT%H%M%S")
        g = 2 * math.pi / 365 * (t.timetuple().tm_yday - 1 + (t.hour - 12) / 24)
        decl = (
            0.006918
            - 0.399912 * math.cos(g)
            + 0.070257 * math.sin(g)
            - 0.006758 * math.cos(2 * g)
            + 0.000907 * math.sin(2 * g)
            - 0.002697 * math.cos(3 * g)
            + 0.00148 * math.sin(3 * g)
        )
        eqt = 229.18 * (
            0.000075
            + 0.001868 * math.cos(g)
            - 0.032077 * math.sin(g)
            - 0.014615 * math.cos(2 * g)
            - 0.040849 * math.sin(2 * g)
        )
        ha = math.radians((t.hour * 60 + t.minute + t.second / 60 + eqt + 4 * lon) / 4 - 180)
        la = math.radians(lat)
        arg = math.sin(la) * math.sin(decl) + math.cos(la) * math.cos(decl) * math.cos(ha)
        return math.degrees(math.asin(max(-1.0, min(1.0, arg))))
    except Exception:
        return np.nan


def local_texture_map(img_3hw, win=5):
    """
    Lightweight spatial contrast proxy on 10 m grid: mean across bands of local
    coefficient of variation (std / mean) over a `win` x `win` pixel window (~50 m).
    """
    m = np.nanmean(img_3hw, axis=0)
    ok = np.isfinite(m) & (m > 1e-4)
    m_safe = np.where(ok, m, 0.0)
    cnt = ndimage.uniform_filter(ok.astype("float64"), size=win, mode="nearest")
    mean_w = ndimage.uniform_filter(m_safe, size=win, mode="nearest") / np.maximum(cnt, 1e-9)
    sq_w = ndimage.uniform_filter(m_safe * m_safe, size=win, mode="nearest") / np.maximum(cnt, 1e-9)
    var_w = np.maximum(sq_w - mean_w * mean_w, 0.0)
    cv = np.sqrt(var_w) / np.maximum(mean_w, 1e-4)
    return np.where(cnt > 0.3, cv, np.nan)


def rayleigh_adjust_rgb(E_n3, sun_deg, k_ray=(0.004, 0.008, 0.018)):
    """
    First-order airmass-scaled Rayleigh offset subtraction:
      airmass ~ 1 / sin(elevation) for elevation > 5 deg.
    Subtractive (not multiplicative) so low-sun blue shift doesn't skew ln(B/G).
    """
    if not np.isfinite(sun_deg) or sun_deg <= 5.0:
        return E_n3.copy()
    airmass = 1.0 / max(math.sin(math.radians(sun_deg)), 0.087)
    # Reference airmass at 45 deg elevation (~1.414) so mid-sun stays near neutral
    delta_am = max(0.0, airmass - 1.0 / math.sin(math.radians(45.0)))
    shift = delta_am * np.array(k_ray, dtype="float64")[None, :]
    return np.maximum(E_n3 - shift, 1e-4)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, required=True, help="LUT build folder (pairs/, eag10/, inventory.json)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repo", type=Path, default=Path("/repo"))
    ap.add_argument("--aux", type=Path, default=None)
    args = ap.parse_args()

    warnings.simplefilter("ignore", RuntimeWarning)
    sys.path.insert(0, str(args.repo / "tools"))
    import build_lut_v4 as bv  # noqa: E402

    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    tpl = bv.read_aux(args.aux or bv.newest_aux(args.repo / "aux"))
    lut = bv.Lut(tpl["axes"], tpl["window"])
    bal = np.asarray(tpl["balance"], "float64")
    prods = bv.load_inventory(args.work)
    group_of = bv.acquisition_groups(prods)
    fitz_path = args.work / "lut_fit.npz"
    fitz = np.load(fitz_path) if fitz_path.exists() else None
    trained = {str(s) for s in fitz["real_stems"]} if fitz is not None and "real_stems" in fitz.files else None

    say(f"LUT build {args.work}: {len(prods)} products; AUX {Path(tpl['path']).name}")

    candidates = {
        "Base (x, y, v)": ("x", "y", "v"),
        "SZA-binned (x, y, v, s)": ("x", "y", "v", "s"),
        "Rayleigh-adj (xr, yr, v)": ("xr", "yr", "v"),
        "Texture (x, y, v, t)": ("x", "y", "v", "t"),
        "Rayleigh + Tex (xr, yr, v, t)": ("xr", "yr", "v", "t"),
    }

    data = {}
    for p in prods:
        d = bv.load_pairs(args.work, p)
        eag = args.work / "eag10" / f"{p['stem']}.npz"
        if d is None or not eag.exists() or not p.get("calibration_ok", True):
            continue

        img = np.load(eag)["refl"].astype("float64") / bal[:, None, None]
        img = np.where(np.isfinite(img) & (img > 0), img, np.nan)
        around = lut.around_map(img, tpl["veg_share"])
        tex_map = local_texture_map(img, win=5)

        bb = p.get("bbox_ll")
        lat = (bb[1] + bb[3]) / 2.0 if bb and len(bb) == 4 else None
        lon = (bb[0] + bb[2]) / 2.0 if bb and len(bb) == 4 else None
        sun = sun_elevation(p.get("sensing"), lat, lon)

        E = d["e_refl"].astype("float64") / bal
        S = d["s2"].astype("float64")
        r, c = d["row"], d["col"]

        E_ray = rayleigh_adjust_rgb(E, sun)

        f = {
            "x": np.log(np.maximum(E[:, 0], 1e-4) / np.maximum(E[:, 1], 1e-4)),
            "y": np.log(np.maximum(E[:, 2], 1e-4) / np.maximum(E[:, 1], 1e-4)),
            "xr": np.log(np.maximum(E_ray[:, 0], 1e-4) / np.maximum(E_ray[:, 1], 1e-4)),
            "yr": np.log(np.maximum(E_ray[:, 2], 1e-4) / np.maximum(E_ray[:, 1], 1e-4)),
            "v": around[r, c],
            "t": tex_map[r, c],
            "s": np.full(len(E), sun if np.isfinite(sun) else 37.5, dtype="float64"),
        }

        k = float(np.median(E.sum(1) / np.maximum(S[:, :3].sum(1), 1e-6)))
        z = np.log(np.maximum(S[:, :3] * k, 1e-5)) - np.log(np.maximum(E, 1e-5))

        ok = (E > 0).all(1) & (S[:, :3] > 0).all(1) & np.isfinite(z).all(1)
        ok &= np.all([np.isfinite(v) for v in f.values()], axis=0)
        for b_ in range(3):
            med = np.median(z[ok, b_])
            mad = 1.4826 * np.median(np.abs(z[ok, b_] - med))
            ok &= np.abs(z[:, b_] - med) < 5 * max(mad, 1e-3)

        idx = np.flatnonzero(ok)
        if len(idx) < 2000:
            continue
        rng.shuffle(idx)
        idx = idx[: TRAIN_PER_PRODUCT + SCORE_PER_PRODUCT]

        data[p["stem"]] = {
            "p": p,
            "group": group_of[p["stem"]],
            "E": E[idx],
            "S": S[idx],
            "z": z[idx].astype("float32"),
            "f": {k_: v[idx].astype("float32") for k_, v in f.items()},
            "ntrain": min(TRAIN_PER_PRODUCT, len(idx)),
            "nscore": min(SCORE_PER_PRODUCT, len(idx)),
            "sun": sun,
            "train": (trained is None or p["stem"] in trained),
        }

    say(f"{len(data)} products with valid pairs; {sum(d['train'] for d in data.values())} in training set")
    if not data:
        raise SystemExit("No usable products found.")

    all_x = np.concatenate([np.concatenate([d["f"]["x"], d["f"]["xr"]]) for d in data.values()])
    all_y = np.concatenate([np.concatenate([d["f"]["y"], d["f"]["yr"]]) for d in data.values()])
    lo_x, hi_x = np.percentile(all_x, [0.5, 99.5])
    lo_y, hi_y = np.percentile(all_y, [0.5, 99.5])
    nx = int(np.ceil((hi_x - lo_x) / STEP)) + 1
    ny = int(np.ceil((hi_y - lo_y) / STEP)) + 1

    edges = {"v": V_EDGES, "s": SUN_EDGES, "t": TEX_EDGES}
    sizes = {
        "x": nx,
        "y": ny,
        "xr": nx,
        "yr": ny,
        "v": len(V_EDGES) + 1,
        "s": len(SUN_EDGES) + 1,
        "t": len(TEX_EDGES) + 1,
    }

    def bins(feat, name):
        if name in ("x", "xr"):
            return np.clip(((feat[name] - lo_x) / STEP).astype(int), 0, nx - 1)
        if name in ("y", "yr"):
            return np.clip(((feat[name] - lo_y) / STEP).astype(int), 0, ny - 1)
        return np.digitize(feat[name], edges[name])

    def make_key(feat, names):
        return np.ravel_multi_index([bins(feat, n) for n in names], [sizes[n] for n in names])

    # Fallback hierarchy per candidate: full tuple -> (x, y, v) -> (x, y) -> global mean
    fallback_targets = [("x", "y", "v"), ("x", "y")]
    levels_by_cand = {}
    for cand, names in candidates.items():
        chain = [names]
        for fb in fallback_targets:
            if fb not in chain:
                chain.append(fb)
        levels_by_cand[cand] = chain

    all_levels = sorted({lv for ch in levels_by_cand.values() for lv in ch}, key=len)
    size_of = {lv: int(np.prod([sizes[n] for n in lv])) for lv in all_levels}

    groups = sorted({d["group"] for d in data.values() if d["train"]})
    sums = {lv: {g: np.zeros((4, size_of[lv]), dtype="float64") for g in groups} for lv in all_levels}

    for d in data.values():
        if not d["train"]:
            continue
        n = d["ntrain"]
        fs = {k_: v[:n] for k_, v in d["f"].items()}
        g = d["group"]
        for lv in all_levels:
            kk = make_key(fs, lv)
            s = sums[lv][g]
            s[0] += np.bincount(kk, minlength=size_of[lv])
            for b_ in range(3):
                s[1 + b_] += np.bincount(kk, weights=d["z"][:n, b_], minlength=size_of[lv])

    total = {lv: sum(sums[lv].values()) for lv in all_levels}

    def predict(d, cand):
        n = d["nscore"]
        fs = {k_: v[-n:] for k_, v in d["f"].items()}
        zhat = np.full((n, 3), np.nan, dtype="float64")
        g = d["group"]
        for lv in levels_by_cand[cand]:
            t = total[lv] - (sums[lv][g] if g in sums[lv] else 0.0)
            kk = make_key(fs, lv)
            cnt = t[0][kk]
            use = np.isnan(zhat[:, 0]) & (cnt >= MIN_CELL)
            for b_ in range(3):
                zhat[use, b_] = t[1 + b_][kk[use]] / cnt[use]
        rest = np.isnan(zhat[:, 0])
        if rest.any():
            t = total[("x", "y")] - (sums[("x", "y")][g] if g in sums[("x", "y")] else 0.0)
            zhat[rest] = (t[1:].sum(axis=1) / max(float(t[0].sum()), 1.0))[None, :]
        return zhat, float(rest.mean())

    names_all = ["as delivered", "01.03 table"] + list(candidates.keys())
    rows = []

    for d in data.values():
        n = d["nscore"]
        E, S = d["E"][-n:], d["S"][-n:]
        T = S[:, :3]
        outs = {
            "as delivered": E * bal,
            "01.03 table": lut.apply(tpl["q"], E, d["f"]["v"][-n:]),
        }
        for cand in candidates:
            zhat, _ = predict(d, cand)
            outs[cand] = E * np.exp(zhat)

        lt = bv.srgb_to_lab(bv.show(T))
        s_tot = T.sum(axis=1)
        dark = s_tot < np.percentile(s_tot, 15)
        green = ~dark & (lt[:, 1] < -2)
        red = ~dark & ~green & (T[:, 0] / np.maximum(T[:, 1], 1e-6) > 1.08)

        sun = d["sun"]
        band = "sun < 30" if sun < 30 else ("sun 30-45" if sun < 45 else "sun >= 45")

        for name in names_all:
            P = outs[name]
            kk = float(np.median(P.sum(axis=1) / np.maximum(T.sum(axis=1), 1e-6)))
            lp = bv.srgb_to_lab(bv.show(P / kk))
            de = np.linalg.norm(lp - lt, axis=1)
            rows.append({
                "product": d["p"].get("label", d["p"]["stem"]),
                "satellite": d["p"].get("sat", "UNK"),
                "sun": band,
                "version": name,
                "err": float(np.nanmean(de)),
                "err_red": float(np.nanmean(de[red])) if red.sum() > 50 else np.nan,
                "err_green": float(np.nanmean(de[green])) if green.sum() > 50 else np.nan,
                "green_pct": float(100.0 * np.mean(lp[green, 1] < 0)) if green.sum() > 50 else np.nan,
                "dark_bg": float(np.nanmedian(P[dark, 2] / np.maximum(P[dark, 1], 1e-6))),
                "dark_bg_s2": float(np.nanmedian(T[dark, 2] / np.maximum(T[dark, 1], 1e-6))),
            })

    metric_cols = ["err", "err_red", "err_green", "green_pct", "dark_bg"]

    def summarize(rs, by=None):
        out = []
        keys_ = sorted({r[by] for r in rs}) if by else [None]
        for kv in keys_:
            for name in names_all:
                sel = [r for r in rs if r["version"] == name and (by is None or r[by] == kv)]
                if not sel:
                    continue
                row = ({by: kv} if by else {}) | {"version": name, "n": len(sel)}
                for m_ in metric_cols:
                    row[m_] = round(float(np.nanmean([r[m_] for r in sel])), 2)
                out.append(row)
            if by is None:
                s2 = [r for r in rs if r["version"] == names_all[0]]
                out.append({
                    "version": "Sentinel-2 (target)",
                    "n": len(s2),
                    "err": "",
                    "err_red": "",
                    "err_green": "",
                    "green_pct": "",
                    "dark_bg": round(float(np.nanmean([r["dark_bg_s2"] for r in s2])), 2),
                })
        return bv.table_text(out)

    say("\nOVERALL (leave-acquisition-out)")
    say(summarize(rows))
    say("\nBY SOLAR ELEVATION")
    say(summarize(rows, "sun"))
    say("\nBY SATELLITE")
    say(summarize(rows, "satellite"))

    for cand in candidates:
        fb_rate = np.mean([predict(d, cand)[1] for d in data.values()])
        say(f"Fallback rate [{cand}]: {100.0 * fb_rate:.1f}% fell back to global mean")

    (args.out / "report.txt").write_text("\n".join(lines) + "\n")
    (args.out / "scores.json").write_text(json.dumps(rows, indent=2))
    say(f"\nWrote {args.out / 'report.txt'} and {args.out / 'scores.json'}")


if __name__ == "__main__":
    main()