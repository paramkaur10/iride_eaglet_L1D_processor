#!/usr/bin/env python3
"""
roof_cells.py: why does the colour table take the red out of this scene's roofs?

One scene (an L1C and its Sentinel-2 file, as s2_compare.py), on Sentinel-2's 20 m grid after the L1C's shift is
measured: the table's inputs from the L1C exactly as the processor makes them (balanced bands, ln(R/G), ln(B/G),
'vegetation around' from 10 m blocks), and Sentinel-2's colour as the target. Pixels are sorted by what Sentinel-2
shows: red (roofs, bare soil), green, dark (darkest 15%), the rest. Three questions:

  1. Do this scene's roofs and trees fall in the same table cells?
  2. The best this kind of table could ever do on this scene: one fitted on THIS scene alone (each cell: the mean
     correction its own pixels need; cells with fewer than 30 pixels use the colour ratios alone). If even that leaves the roofs grey, no table on these inputs can fix them,
     and the fix needs outside information. If it makes them red, the table can, and lacks training like this.
  4. If 'vegetation around' were perfect (from Sentinel-2's green): what the 01.03 table and the best table for
     this scene would make of the roofs. Tells whether a better vegetation detector would fix them.
  3. What the training taught the cells the roofs fall in: of the training pairs of the LUT build (--work) in those
     cells, how many are Sentinel-2 red, green, dark; and what the 01.03 table makes of the roofs.

Reads only; changes nothing. Uses rome_dig.py (same folder) and the repository's tools/build_lut_v4.py.

In the processor's image, from the repository folder:
    docker run --rm --network none -u 0 -e PYTHONDONTWRITEBYTECODE=1 -v "$PWD:/repo" -v /var/tmp:/var/tmp \\
        ipf-ime-msi-l1d:01.03 python /repo/dist/roof_cells.py --l1c <L1C zip> --s2 <Sentinel-2 tif> \\
        --work /var/tmp/opt2/work/refit_dec --out <folder>
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import Affine
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rome_dig as rd           # noqa: E402

DISPLAY = 0.3
MIN_CELL = 30            # pixels a cell of the scene's own table needs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--l1c", type=Path, required=True)
    ap.add_argument("--s2", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True, help="the LUT build folder (pairs/, eag10/)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repo", type=Path, default=Path("/repo"))
    ap.add_argument("--aux", type=Path, help="colour AUX file (default: the newest in <repo>/aux)")
    a = ap.parse_args()
    warnings.simplefilter("ignore", RuntimeWarning)
    sys.path.insert(0, str(a.repo / "src"))
    sys.path.insert(0, str(a.repo / "tools"))
    import build_lut_v4 as bv            # noqa: E402
    a.out.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    tpl = bv.read_aux(a.aux or bv.newest_aux(a.repo / "aux"))
    lut = bv.Lut(tpl["axes"], tpl["window"])
    bal = np.asarray(tpl["balance"], "float64")

    # ---- the scene: the processor's inputs at 10 m, then onto Sentinel-2's 20 m grid --------------------------------
    l1c_tif, names = rd.members(a.l1c)
    cal, _ = rd.l1c_calibration(a.l1c, names)
    gains = np.array([cal[b][0] for b in (1, 2, 3)])
    offsets = np.array([cal[b][1] for b in (1, 2, 3)])
    with rasterio.open(l1c_tif) as src:
        px_m = abs(src.transform.a)
    f = max(1, int(round(10.0 / px_m)))
    R, btf, bcrs = rd.block_means(l1c_tif, f, lambda dn: dn * gains[:, None, None] + offsets[:, None, None])
    E10 = np.where(np.isfinite(R) & (R > 0), R / bal[:, None, None], np.nan)
    around10 = lut.around_map(E10, tpl["veg_share"])
    around10 = np.where(np.isfinite(E10).all(0), around10, np.nan)
    with rasterio.open(a.s2) as ref:
        T = ref.read().astype("float64")
        T = np.where(T > 0, T, np.nan)
        G0 = rd.onto(R[1:2], btf, bcrs, ref)[0]
        both = np.isfinite(T).all(0) & np.isfinite(G0)
        dr, dc, peak = rd.phase_shift(rd.edges(T[1], both), rd.edges(G0, both))
        dx, dy = dc * ref.transform.a, dr * ref.transform.e
        moved = Affine.translation(dx, dy) * btf
        X = rd.onto(np.concatenate([E10, around10[None]]), moved, bcrs, ref)
    say(f"{a.l1c.stem}: shift {dx:+.0f} m east, {dy:+.0f} m north (peak {peak:.3f}); table "
        f"{Path(tpl['path']).name}")
    ok = np.isfinite(T).all(0) & np.isfinite(X).all(0) & (np.nan_to_num(X[:3]) > 0).all(0)
    E, v, S = X[:3, ok].T, X[3, ok], T[:, ok].T
    # a perfect "vegetation around": Sentinel-2's own green (CIELAB a* < -2), over the processor's window
    lab_all = np.full(T.shape[1:], np.nan)
    lab_all[ok] = bv.srgb_to_lab(bv.show(S))[:, 1]
    veg_s2 = np.where(ok, (np.nan_to_num(lab_all) < -2).astype("float64"), 0.0)
    win = max(1, int(round(tpl["window"] * 10.0 / abs(ref.transform.a)))) if np.isscalar(tpl["window"]) else 1
    num_v = ndimage.uniform_filter(veg_s2, win, mode="constant")
    den_v = ndimage.uniform_filter(ok.astype("float64"), win, mode="constant")
    v_s2 = np.clip(num_v / np.maximum(den_v, 1e-6), 0, 1)[ok]
    lt = bv.srgb_to_lab(bv.show(S))
    s = S.sum(1)
    dark = s < np.percentile(s, 15)
    green = ~dark & (lt[:, 1] < -2)
    red = ~dark & ~green & (S[:, 0] / S[:, 1] > 1.08)
    rest = ~(dark | green | red)
    classes = [("red (roofs, soil)", red), ("green", green), ("dark", dark), ("the rest", rest)]
    say(f"{ok.sum()} pixels of 20 m: red {100 * red.mean():.1f}%, green {100 * green.mean():.1f}%, "
        f"dark {100 * dark.mean():.1f}%, the rest {100 * rest.mean():.1f}%")

    # ---- 1. shared cells ---------------------------------------------------------------------------------------------
    shape = lut.shape
    cell = np.ravel_multi_index(np.rint(lut.index(E, v)).astype(int), shape)
    cell2 = np.ravel_multi_index(np.rint(lut.index(E)).astype(int), shape[:2])
    size, size2 = int(np.prod(shape)), int(np.prod(shape[:2]))
    say("\n1. DO ROOFS AND TREES FALL IN THE SAME TABLE CELLS? (this scene)")
    for label, c_, sz in (("cells of ln(R/G), ln(B/G), vegetation around (the table)", cell, size),
                          ("cells of ln(R/G), ln(B/G) only", cell2, size2)):
        n_red = np.bincount(c_[red], minlength=sz)
        n_green = np.bincount(c_[green], minlength=sz)
        n_all = np.bincount(c_, minlength=sz)
        share_green = n_green[c_[red]] / np.maximum(n_all[c_[red]], 1)
        say(f"   {label}:")
        say(f"      the roofs' cells hold, on average, {100 * share_green.mean():.0f}% green pixels of this scene "
            f"(and {100 * (n_red[c_[red]] / np.maximum(n_all[c_[red]], 1)).mean():.0f}% red)")
        say(f"      roofs in cells where green outnumbers red: {100 * (n_green[c_[red]] > n_red[c_[red]]).mean():.0f}%")
    say("   median L1C inputs (balanced): " + "; ".join(
        f"{lab} ln(R/G) {np.median(np.log(E[m, 0] / E[m, 1])):+.3f}, ln(B/G) {np.median(np.log(E[m, 2] / E[m, 1])):+.3f}, "
        f"veg around {np.median(v[m]):.2f}" for lab, m in classes[:2]))

    # ---- 2. the best table for this scene ----------------------------------------------------------------------------
    k = float(np.median(S.sum(1) / E.sum(1)))
    z = np.log(np.maximum(S / k, 1e-5)) - np.log(np.maximum(E, 1e-5))
    n = np.bincount(cell, minlength=size)
    zc = np.stack([np.bincount(cell, weights=z[:, b], minlength=size) / np.maximum(n, 1) for b in range(3)], 1)
    n2 = np.bincount(cell2, minlength=size2)
    zc2 = np.stack([np.bincount(cell2, weights=z[:, b], minlength=size2) / np.maximum(n2, 1) for b in range(3)], 1)
    zbest = np.where((n[cell] >= MIN_CELL)[:, None], zc[cell],                   # cells with few pixels: no
                     np.where((n2[cell2] >= MIN_CELL)[:, None], zc2[cell2], z.mean(0)))   # vegetation around, or none
    outs = {"L1C (balanced)": E, "01.03 table": lut.apply(tpl["q"], E, v), "best table for this scene": E * np.exp(zbest)}

    def stats(P, m):
        kk = float(np.median(P.sum(1) / S.sum(1)))
        de = np.linalg.norm(bv.srgb_to_lab(bv.show(P[m] / kk)) - lt[m], axis=1)
        return de.mean(), np.median(P[m, 0] / P[m, 1]), np.median(P[m, 2] / P[m, 1])

    say("\n2. THE BEST THIS TABLE COULD DO ON THIS SCENE (fitted on the scene itself), against the 01.03 table")
    say(f"   {'':28}" + "".join(f"{lab:>22}" for lab, _ in classes))
    say(f"   {'colour error (dE)':28}")
    for name, P in outs.items():
        say(f"   {name:28}" + "".join(f"{stats(P, m)[0]:22.2f}" for _, m in classes))
    say(f"   {'R/G, B/G':28}")
    say(f"   {'Sentinel-2':28}" + "".join(
        f"{np.median(S[m, 0] / S[m, 1]):16.2f} {np.median(S[m, 2] / S[m, 1]):5.2f}" for _, m in classes))
    for name, P in outs.items():
        say(f"   {name:28}" + "".join(f"{stats(P, m)[1]:16.2f} {stats(P, m)[2]:5.2f}" for _, m in classes))

    # ---- 4. with a perfect vegetation input -------------------------------------------------------------------------
    cell_s2 = np.ravel_multi_index(np.rint(lut.index(E, v_s2)).astype(int), shape)
    n4 = np.bincount(cell_s2, minlength=size)
    zc4 = np.stack([np.bincount(cell_s2, weights=z[:, b], minlength=size) / np.maximum(n4, 1) for b in range(3)], 1)
    z4 = np.where((n4[cell_s2] >= MIN_CELL)[:, None], zc4[cell_s2],
                  np.where((n2[cell2] >= MIN_CELL)[:, None], zc2[cell2], z.mean(0)))
    outs4 = {"01.03 table, as made": outs["01.03 table"],
             "01.03 table, perfect veg": lut.apply(tpl["q"], E, v_s2),
             "best table, as made": outs["best table for this scene"],
             "best table, perfect veg": E * np.exp(z4)}
    say("\n4. IF THE TABLE KNEW WHERE THE VEGETATION IS ('vegetation around' from Sentinel-2's green instead of from "
        "the L1C's colours)")
    say(f"   vegetation around, median: roofs {np.median(v[red]):.2f} -> {np.median(v_s2[red]):.2f}, "
        f"green {np.median(v[green]):.2f} -> {np.median(v_s2[green]):.2f}")
    say(f"   {'':28}" + "".join(f"{lab:>22}" for lab, _ in classes))
    say(f"   {'colour error (dE)':28}")
    for name, P in outs4.items():
        say(f"   {name:28}" + "".join(f"{stats(P, m)[0]:22.2f}" for _, m in classes))
    say(f"   {'R/G, B/G':28}")
    say(f"   {'Sentinel-2':28}" + "".join(
        f"{np.median(S[m, 0] / S[m, 1]):16.2f} {np.median(S[m, 2] / S[m, 1]):5.2f}" for _, m in classes))
    for name, P in outs4.items():
        say(f"   {name:28}" + "".join(f"{stats(P, m)[1]:16.2f} {stats(P, m)[2]:5.2f}" for _, m in classes))
    for name, P in outs4.items():
        say(f"   {name:28} whole scene dE {stats(P, np.ones(len(S), bool))[0]:.2f}")

    # ---- 3. what the training put in the roofs' cells ----------------------------------------------------------------
    prods = bv.load_inventory(a.work)
    tn = {c_: np.zeros(size) for c_ in ("red", "green", "dark", "rest")}
    tr = np.zeros((size, 3))
    for p in prods:
        d = bv.load_pairs(a.work, p)
        eag = a.work / "eag10" / f"{p['stem']}.npz"
        if d is None or not eag.exists() or not p.get("calibration_ok", True):
            continue
        img = np.load(eag)["refl"].astype("float64") / bal[:, None, None]
        img = np.where(np.isfinite(img) & (img > 0), img, np.nan)
        av = lut.around_map(img, tpl["veg_share"])[d["row"], d["col"]]
        Ep = d["e_refl"].astype("float64") / bal
        Sp = d["s2"].astype("float64")[:, :3]
        okp = (Ep > 0).all(1) & (Sp > 0).all(1) & np.isfinite(av)
        Ep, Sp, av = Ep[okp], Sp[okp], av[okp]
        cp = np.ravel_multi_index(np.rint(lut.index(Ep, av)).astype(int), shape)
        lp = bv.srgb_to_lab(bv.show(Sp))
        sp = Sp.sum(1)
        dk = sp < np.percentile(sp, 15)
        gr = ~dk & (lp[:, 1] < -2)
        rdm = ~dk & ~gr & (Sp[:, 0] / Sp[:, 1] > 1.08)
        for name, m in (("red", rdm), ("green", gr), ("dark", dk), ("rest", ~(dk | gr | rdm))):
            tn[name] += np.bincount(cp[m], minlength=size)
        tr += np.stack([np.bincount(cp, weights=np.log(Sp[:, b] / Sp[:, 1]), minlength=size) for b in range(3)], 1)
    tall = sum(tn.values())
    rc = cell[red]
    say(f"\n3. WHAT THE TRAINING PUT IN THE CELLS THIS SCENE'S ROOFS FALL IN ({len(prods)} products of {a.work.name})")
    say(f"   training pairs per roof pixel's cell: median {np.median(tall[rc]):.0f}; "
        f"roofs in cells with no training pair: {100 * (tall[rc] == 0).mean():.0f}%, with fewer than 100: "
        f"{100 * (tall[rc] < 100).mean():.0f}%")
    w = np.bincount(rc, minlength=size)
    tot = (w * tall).sum()
    say("   of the training pairs in those cells (each cell weighted by this scene's roofs in it): " + ", ".join(
        f"{name} {100 * (w * tn[name]).sum() / max(tot, 1):.0f}%" for name in ("red", "green", "dark", "rest")))
    rg_train = np.exp(tr[:, 0] / np.maximum(tall, 1))
    say(f"   Sentinel-2 R/G the training saw in those cells: median {np.median(rg_train[rc][tall[rc] > 0]):.2f}; "
        f"this scene's roofs on Sentinel-2: {np.median(S[red, 0] / S[red, 1]):.2f}")
    (a.out / "report.txt").write_text("\n".join(lines) + "\n")
    print(f"\nwritten: {a.out}/report.txt")


if __name__ == "__main__":
    main()
