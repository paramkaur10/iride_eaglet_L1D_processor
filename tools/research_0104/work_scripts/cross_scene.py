#!/usr/bin/env python3
"""
cross_scene.py: does a colour table trained on one scene work on another scene of the same kind of place?

roof_cells.py showed that a table fitted on the scene itself halves 01.03's colour error, roofs included. That is
flattering (scored on what it learnt from). Here each scene is scored with a table trained on the OTHER scenes only:
if that still beats 01.03 clearly, the LUT build lacks training like these scenes, and the fix is to add them.

Each scene: an L1C and its Sentinel-2 file; the L1C's shift is measured and the processor's table inputs (balanced
bands, ln(R/G), ln(B/G), 'vegetation around' from 10 m blocks) are put on Sentinel-2's 20 m grid. Versions, per scene:

    01.03 table              the colour AUX file as it is
    own table                fitted on this scene (flattering: the upper bound)
    table of the others      fitted on the other scenes only (the fair test)
    ... + perfect veg        the same with 'vegetation around' from Sentinel-2's green

Scores: colour error (CIELAB dE at Sentinel-2's brightness) and R/G, B/G, for the whole scene and for what Sentinel-2
shows red (roofs, soil), green, dark (darkest 15%) and the rest. Reads only; changes nothing.

--dark: before anything, each scene's red and blue are shifted (green unchanged) so that its darkest 1% (found in the
L1C, as the processor could) take the colour that the darkest 1% have on Sentinel-2 in the OTHER scenes: a haze
correction from the product itself, with one constant colour that a processor could carry in its AUX file. The
'L1C (balanced)' line then shows the L1C so corrected; the 01.03 table is applied to it too.
Uses rome_dig.py (same folder) and the repository's tools/build_lut_v4.py.

In the processor's image, from the repository folder:
    docker run --rm --network none -u 0 -e PYTHONDONTWRITEBYTECODE=1 -v "$PWD:/repo" -v /var/tmp:/var/tmp \\
        ipf-ime-msi-l1d:01.03 python /repo/dist/cross_scene.py --scene <L1C zip> <Sentinel-2 tif> \\
        --scene <L1C zip> <Sentinel-2 tif> [--scene ...] --out <folder>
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

MIN_CELL = 30
DARK_PCT = 1                  # the darkest 1% of the scene
FLOOR = 0.002
CLASSES = ("whole scene", "red (roofs, soil)", "green", "dark", "the rest")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", nargs=2, action="append", required=True, metavar=("L1C", "S2"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repo", type=Path, default=Path("/repo"))
    ap.add_argument("--aux", type=Path)
    ap.add_argument("--dark", action="store_true",
                    help="first correct each scene's red and blue from its own darkest pixels (see the report)")
    a = ap.parse_args()
    if len(a.scene) < 2:
        raise SystemExit("give two scenes or more")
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
    shape = lut.shape
    size, size2 = int(np.prod(shape)), int(np.prod(shape[:2]))

    def prep(l1c, s2):
        l1c, s2 = Path(l1c), Path(s2)
        l1c_tif, names = rd.members(l1c)
        cal, _ = rd.l1c_calibration(l1c, names)
        gains = np.array([cal[b][0] for b in (1, 2, 3)])
        offsets = np.array([cal[b][1] for b in (1, 2, 3)])
        with rasterio.open(l1c_tif) as src:
            f = max(1, int(round(10.0 / abs(src.transform.a))))
        R, btf, bcrs = rd.block_means(l1c_tif, f, lambda dn: dn * gains[:, None, None] + offsets[:, None, None])
        E10 = np.where(np.isfinite(R) & (R > 0), R / bal[:, None, None], np.nan)
        av10 = lut.around_map(E10, tpl["veg_share"])
        av10 = np.where(np.isfinite(E10).all(0), av10, np.nan)
        with rasterio.open(s2) as ref:
            T = ref.read([1, 2, 3]).astype("float64")
            T = np.where(T > 0, T, np.nan)
            G0 = rd.onto(R[1:2], btf, bcrs, ref)[0]
            both = np.isfinite(T).all(0) & np.isfinite(G0)
            dr, dc, peak = rd.phase_shift(rd.edges(T[1], both), rd.edges(G0, both))
            dx, dy = dc * ref.transform.a, dr * ref.transform.e
            X = rd.onto(np.concatenate([E10, av10[None]]), Affine.translation(dx, dy) * btf, bcrs, ref)
            px = abs(ref.transform.a)
        ok = np.isfinite(T).all(0) & np.isfinite(X).all(0) & (np.nan_to_num(X[:3]) > 0).all(0)
        E, v, S = X[:3, ok].T, X[3, ok], T[:, ok].T
        lt = bv.srgb_to_lab(bv.show(S))
        a_star = np.full(ok.shape, np.nan)
        a_star[ok] = lt[:, 1]
        win = max(1, int(round(tpl["window"] * 10.0 / px)))
        g = np.where(ok, (np.nan_to_num(a_star) < -2).astype("float64"), 0.0)
        v_s2 = np.clip(ndimage.uniform_filter(g, win, mode="constant")
                       / np.maximum(ndimage.uniform_filter(ok.astype("float64"), win, mode="constant"), 1e-6), 0, 1)[ok]
        s = S.sum(1)
        dark = s < np.percentile(s, 15)
        green = ~dark & (lt[:, 1] < -2)
        red = ~dark & ~green & (S[:, 0] / S[:, 1] > 1.08)
        masks = dict(zip(CLASSES, (np.ones(len(S), bool), red, green, dark, ~(dark | green | red))))
        k = float(np.median(S.sum(1) / E.sum(1)))
        z = np.log(np.maximum(S / k, 1e-5)) - np.log(np.maximum(E, 1e-5))
        name = l1c.name[:5] + " " + l1c.name[17:25]
        darkest = E.sum(1) <= np.percentile(E.sum(1), DARK_PCT)        # by the L1C: what the processor can do
        d_E = np.median(E[darkest], axis=0)
        darkest_s2 = S.sum(1) <= np.percentile(S.sum(1), DARK_PCT)
        d_S = np.median(S[darkest_s2], axis=0)
        say(f"{name}: {l1c.name}; shift {dx:+.0f} m east, {dy:+.0f} m north (peak {peak:.3f}); {ok.sum()} pixels; "
            + ", ".join(f"{c} {100 * m.mean():.1f}%" for c, m in list(masks.items())[1:]))
        say(f"   its darkest {DARK_PCT}%: L1C R/G {d_E[0] / d_E[1]:.2f}, B/G {d_E[2] / d_E[1]:.2f}; Sentinel-2's darkest "
            f"R/G {d_S[0] / d_S[1]:.2f}, B/G {d_S[2] / d_S[1]:.2f}")
        return dict(name=name, E=E, v=v, v_s2=v_s2, S=S, lt=lt, masks=masks, z=z, d_E=d_E, d_S=d_S)

    def cells(sc, vv):
        return (np.ravel_multi_index(np.rint(lut.index(sc["E"], vv)).astype(int), shape),
                np.ravel_multi_index(np.rint(lut.index(sc["E"])).astype(int), shape[:2]))

    def fit(scs, veg_key):
        """sums per cell (table inputs and colour ratios only) over the scenes scs"""
        n, zs, n2, zs2, zt, nt = np.zeros(size), np.zeros((size, 3)), np.zeros(size2), np.zeros((size2, 3)), 0, 0
        for sc in scs:
            c3, c2 = cells(sc, sc[veg_key])
            n += np.bincount(c3, minlength=size)
            n2 += np.bincount(c2, minlength=size2)
            for b in range(3):
                zs[:, b] += np.bincount(c3, weights=sc["z"][:, b], minlength=size)
                zs2[:, b] += np.bincount(c2, weights=sc["z"][:, b], minlength=size2)
            zt, nt = zt + sc["z"].sum(0), nt + len(sc["z"])
        return n, zs, n2, zs2, zt / max(nt, 1)

    def apply(tab, sc, veg_key):
        n, zs, n2, zs2, zmean = tab
        c3, c2 = cells(sc, sc[veg_key])
        z = np.where((n[c3] >= MIN_CELL)[:, None], zs[c3] / np.maximum(n[c3], 1)[:, None],
                     np.where((n2[c2] >= MIN_CELL)[:, None], zs2[c2] / np.maximum(n2[c2], 1)[:, None], zmean))
        return sc["E"] * np.exp(z), float((n[c3] < MIN_CELL).mean())

    def stats(sc, P, m):
        kk = float(np.median(P.sum(1) / sc["S"].sum(1)))
        de = np.linalg.norm(bv.srgb_to_lab(bv.show(P[m] / kk)) - sc["lt"][m], axis=1)
        return de.mean(), np.median(P[m, 0] / P[m, 1]), np.median(P[m, 2] / P[m, 1])

    scenes = [prep(l1c, s2) for l1c, s2 in a.scene]
    if a.dark:
        say(f"\n--dark: each scene's red and blue shifted so that its darkest {DARK_PCT}% (by the L1C) take the colour of "
            "the darkest of the OTHER scenes on Sentinel-2 (median R/G, B/G); green unchanged")
        for i, sc in enumerate(scenes):
            ref = np.median([[o["d_S"][0] / o["d_S"][1], o["d_S"][2] / o["d_S"][1]]
                             for j, o in enumerate(scenes) if j != i], axis=0)
            d = sc["d_E"]
            c = np.array([d[0] - ref[0] * d[1], 0.0, d[2] - ref[1] * d[1]])
            sc["E"] = np.maximum(sc["E"] - c, FLOOR)
            k = float(np.median(sc["S"].sum(1) / sc["E"].sum(1)))
            sc["z"] = np.log(np.maximum(sc["S"] / k, 1e-5)) - np.log(np.maximum(sc["E"], 1e-5))
            say(f"   {sc['name']}: taken off R {c[0]:+.4f}, B {c[2]:+.4f} (balanced reflectance; green "
                f"{d[1]:.4f} in the darkest); target dark R/G {ref[0]:.2f}, B/G {ref[1]:.2f}")
    summary = []
    for i, sc in enumerate(scenes):
        others = [o for j, o in enumerate(scenes) if j != i]
        outs = {"L1C (balanced)": sc["E"], "01.03 table": lut.apply(tpl["q"], sc["E"], sc["v"])}
        notes = {}
        for label, scs, vk in (("own table", [sc], "v"), ("table of the others", others, "v"),
                               ("own table + perfect veg", [sc], "v_s2"),
                               ("table of the others + perfect veg", others, "v_s2")):
            outs[label], notes[label] = apply(fit(scs, vk), sc, vk)
        say(f"\n{sc['name']} (the others: {', '.join(o['name'] for o in others)})")
        say(f"   colour error (dE)                 " + "".join(f"{c:>20}" for c in CLASSES))
        for name, P in outs.items():
            say(f"   {name:34}" + "".join(f"{stats(sc, P, m)[0]:20.2f}" for m in sc["masks"].values()))
        say(f"   R/G, B/G")
        say(f"   {'Sentinel-2':34}" + "".join(
            f"{np.median(sc['S'][m, 0] / sc['S'][m, 1]):14.2f} {np.median(sc['S'][m, 2] / sc['S'][m, 1]):5.2f}"
            for m in sc["masks"].values()))
        for name, P in outs.items():
            say(f"   {name:34}" + "".join(f"{stats(sc, P, m)[1]:14.2f} {stats(sc, P, m)[2]:5.2f}"
                                          for m in sc["masks"].values()))
        say("   pixels in cells the table of the others had too few pairs for (colour ratios alone used): "
            f"{100 * notes['table of the others']:.0f}%")
        summary.append({n_: [stats(sc, P, m)[0] for m in sc["masks"].values()] for n_, P in outs.items()})
    say("\nAVERAGE OVER THE SCENES, colour error (dE)")
    say(f"   {'':34}" + "".join(f"{c:>20}" for c in CLASSES))
    for name in summary[0]:
        say(f"   {name:34}" + "".join(f"{np.mean([s_[name][j] for s_ in summary]):20.2f}"
                                      for j in range(len(CLASSES))))
    (a.out / "report.txt").write_text("\n".join(lines) + "\n")
    print(f"\nwritten: {a.out}/report.txt")


if __name__ == "__main__":
    main()
