#!/usr/bin/env python3
"""
lut_blend.py: between the current colour LUT and the one build_lut_v4.py just fitted, which table keeps vegetation as
green as Sentinel-2 shows it and still fixes the red the current LUT takes away from everything else (the blue
mountain shadows of IME07 25 Nov 2026)?

Every candidate is a table the AUX file can hold: the new colour balance and vegetation table, and a q that is the
current q (re-expressed for the new balance) and the new q mixed in the log, with a weight w of the new one:
    blend w        the same w in every cell
    veg lo..hi     w = hi for colours that are not vegetation, down to lo for colours that are (veg_share)
Scored as build_lut_v4.py scores: each product with a new q fitted without it (nor its pass, nor its ground), against
Sentinel-2. Besides the tool's scores: Sentinel-2's own share of green vegetation, and how far red/green and
blue/green are from Sentinel-2 where Sentinel-2 sees no vegetation (all of it, and the dark part: the shadows).

In the tools image (tools/docker), with the repository's tools mounted as the image's tools/, as
tools/lut_tool.sh does it, on the work folder of a build_lut_v4.py run:
    TOOLS=$PWD/tools bash tools/lut_tool.sh lut_blend.py /lut/work/<run>                    # the scores
    TOOLS=$PWD/tools bash tools/lut_tool.sh lut_blend.py /lut/work/<run> --write "blend 0"  # its AUX file, in
                                                                                  # <run>/aux_blend_0/aux/
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

APP = Path("/opt/ipf-ime-msi-l1d/iride_eaglet_processor_v2-main")
sys.path.insert(0, str(APP / "tools"))
import build_lut_v4 as b   # noqa: E402

DARK = 0.07                     # Sentinel-2 mean reflectance below which a pixel counts as dark (shadow)


def reexpress(qc, bal_c, bal_n, axes):
    """the current q as a table for the new balance: same output for the same EAGLET pixel (vegetation around kept)"""
    bc, bn = np.asarray(bal_c, "float64"), np.asarray(bal_n, "float64")
    dx = (np.log(bn[0] / bc[0]) - np.log(bn[1] / bc[1])) / axes["x"][1]
    dy = (np.log(bn[2] / bc[2]) - np.log(bn[1] / bc[1])) / axes["y"][1]
    nx, ny, nv = qc.shape[1:]
    gx, gy, gv = np.meshgrid(np.arange(nx) + dx, np.arange(ny) + dy, np.arange(nv), indexing="ij")
    return np.stack([ndimage.map_coordinates(qc[k].astype("float64"), [gx, gy, gv], order=1, mode="nearest")
                     * (bn[k] / bc[k]) for k in range(3)])


def candidates(qc_new_grid, qn, veg_share):
    lc, ln_ = np.log(np.maximum(qc_new_grid, 1e-6)), np.log(np.maximum(qn, 1e-6))
    out = {}
    for w in (0.0, 0.25, 0.5, 0.75):
        out[f"blend {w:g}"] = np.exp((1 - w) * lc + w * ln_)
    vs = np.clip(np.asarray(veg_share, "float64"), 0, 1)[None, :, :, None]
    for lo, hi in ((0.0, 1.0), (0.25, 1.0), (0.5, 1.0), (0.25, 0.75)):
        w = hi - (hi - lo) * vs
        out[f"veg {lo:g}..{hi:g}"] = np.exp((1 - w) * lc + w * ln_)
    return out


def ratio_bias(P, T, m, a, c=1):
    """median of (P_a/P_c) / (T_a/T_c) - 1 over the pixels m, in %"""
    if m.sum() < 50:
        return float("nan")
    r = np.log(np.maximum(P[m, a], 1e-6) / np.maximum(P[m, c], 1e-6)) - np.log(np.maximum(T[m, a], 1e-6) / np.maximum(T[m, c], 1e-6))
    return 100 * (float(np.exp(np.median(r))) - 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work", type=Path)
    ap.add_argument("--write", help="write the AUX file of this candidate (its name as printed) into "
                                    "<work>/aux_<name>/aux/")
    a = ap.parse_args()
    work = a.work
    import json
    name = re.search(r"current AUX: (\S+)", (work / "summary.txt").read_text()).group(1)
    tpl = b.read_aux(APP / "aux" / name)
    prods = json.loads((work / "inventory.json").read_text())
    fit = b.load_fit(work)
    lut = b.Lut(tpl["axes"], tpl["window"])
    qc_new_grid = reexpress(tpl["q"], tpl["balance"], fit["balance"], tpl["axes"])

    if a.write:
        cands = candidates(qc_new_grid, fit["q"], fit["veg_share"])
        if a.write not in cands:
            raise SystemExit(f"no candidate {a.write!r}; there are: {', '.join(cands)}")
        f2 = dict(fit)
        f2["q"] = np.clip(cands[a.write], 0.05, 20.0).astype("float32")
        out = work / ("aux_" + re.sub(r"[^0-9a-z]+", "_", a.write.lower()).strip("_"))   # one folder per candidate
        out.mkdir(exist_ok=True)
        n_used = sum(1 for r in json.loads((work / "fit.json").read_text())["products"] if r["used_for"])
        path = b.aux_stage(out, tpl, f2, re.search(r"baseline (\w+)", (work / "summary.txt").read_text()).group(1), n_used)
        print(f"written: {path}")
        return

    keys = ("n", "num", "den", "veg")
    src = {k: fit[f"src_{k}"] for k in keys}
    total = {k: src[k].sum(0) for k in keys}
    stems = list(fit["source_stems"])
    real_stems = [str(s_) for s_ in fit["real_stems"]] if "real_stems" in fit else []
    real = {k: fit[f"real_{k}"] for k in keys} if real_stems else None
    k_groups = float(fit["k_groups"]) if "k_groups" in fit else b.K_GROUPS
    q_sim_all = fit["q_sim"] if "q_sim" in fit else fit["q"]
    group_of = b.acquisition_groups(prods)
    acq = {}
    for key in sorted({group_of.get(st) for st in real_stems}):
        idx = [i for i, st in enumerate(real_stems) if group_of.get(st) == key]
        acq[key] = {k: real[k][idx].sum(0) for k in keys}
    rng = np.random.default_rng(1)

    rows = {}
    s2_green = []
    for p in prods:
        d = b.load_pairs(work, p)
        eag = work / "eag10" / f"{p['stem']}.npz"
        if not p.get("calibration_ok", True) or d is None or not eag.exists():
            continue
        i = rng.choice(len(d["e_dn"]), b.SCORE_PAIRS, replace=False) if len(d["e_dn"]) > b.SCORE_PAIRS else np.arange(len(d["e_dn"]))
        X, S = d["e_refl"][i].astype("float64"), d["s2"][i].astype("float64")
        T = S[:, :3]
        nd = b.ndvi(S)
        veg, bare = nd > 0.4, nd < 0.3
        dark = bare & (T.mean(1) < DARK)
        rr, cc = d["row"][i], d["col"][i]
        img = np.load(eag)["refl"].astype("float64")
        grp = group_of.get(p["stem"])
        drop = [k for k, st in enumerate(stems) if st and group_of.get(st) == grp]
        q_sim_loo = lut.finish({key: total[key] - src[key][drop].sum(0) for key in keys})[0] if drop else q_sim_all
        q_loo = lut.consensus(q_sim_loo, [g for key, g in acq.items() if key != grp], k_groups)[0]
        if veg.sum() >= 50:
            s2_green.append(100 * float((b.srgb_to_lab(b.show(T[veg]))[:, 1] < 0).mean()))
        tables = {"current LUT": (tpl["q"], tpl["veg_share"], tpl["balance"]),
                  "new LUT": (q_loo, fit["veg_share"], fit["balance"])}
        for cname, q in candidates(qc_new_grid, q_loo, fit["veg_share"]).items():
            tables[cname] = (q, fit["veg_share"], fit["balance"])
        maps = {}
        for cname, (q, vs, bal) in tables.items():
            bal = np.asarray(bal, "float64")
            mk = (cname == "current LUT")
            if mk not in maps:
                maps[mk] = b.Lut(tpl["axes"], tpl["window"]).around_map(img / bal[:, None, None], vs)
            P = lut.apply(np.asarray(q), X / bal, maps[mk][rr, cc])
            sc = b.scores(P, T, veg)
            sc.update(rg_bare=ratio_bias(P, T, bare, 0), bg_bare=ratio_bias(P, T, bare, 2),
                      rg_dark=ratio_bias(P, T, dark, 0), bg_dark=ratio_bias(P, T, dark, 2),
                      rg_veg=ratio_bias(P, T, veg, 0))
            rows.setdefault(cname, []).append(sc)
        print(f"  {p['label']}: scored", flush=True)

    print(f"\n{len(s2_green)} products with vegetation. Sentinel-2 itself shows {np.mean(s2_green):.0f}% of its vegetation "
          "as green.\nAverages over the products (colour_err: lower is better; veg_green: aim at Sentinel-2's share; "
          "rg/bg: red/green and blue/green against Sentinel-2 in %, aim at 0; bare = no vegetation in Sentinel-2, "
          f"dark = bare and Sentinel-2 below {DARK})")
    cols = ["colour_err", "colour_err_veg", "veg_green_pct", "rg_veg", "rg_bare", "bg_bare", "rg_dark", "bg_dark"]
    print(f"  {'table':16}" + "".join(f"{c:>15}" for c in cols))
    for cname, rs in rows.items():
        vals = [np.nanmean([r[c] for r in rs]) for c in cols]
        print(f"  {cname:16}" + "".join(f"{v:15.2f}" for v in vals))


if __name__ == "__main__":
    main()
