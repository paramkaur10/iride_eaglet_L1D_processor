#!/usr/bin/env python3
"""
opt2_check.py: on one scene, is option 2 (the 01.04 test build) closer to Sentinel-2 than 01.03, and where not.

    python opt2_check.py --l1d0103 <01.03 L1D zip> --l1d0104 <01.04 L1D zip> --s2 <Sentinel-2 tif of readme_figure>
                         --map <vegetation map tif> --table <table.npz> --aux <01.03 colour AUX xml> --out <folder>

Everything is compared on the Sentinel-2 download's own grid (20 m): both L1Ds averaged onto it, the map read on it.

report.txt   colour error against Sentinel-2 (CIELAB dE as the LUT builds score it: each version brought to
             Sentinel-2's brightness, reflectance 0 to 0.3) and, of the pixels Sentinel-2 shows green, the share each
             version shows green; for the whole scene and by last year's NDVI (the map). The colours (R/G, B/G) of
             Sentinel-2, 01.03 and 01.04 by NDVI, the change 01.04 made, and what the table asks for at each NDVI node.
scene.jpg    the whole scene: Sentinel-2, 01.03, 01.04 drawn the same way (each brought to Sentinel-2's brightness,
             then Sentinel-2's own stretch), and the map
crops.jpg    four 3 km crops the same way: the greenest fields, the densest city, where 01.04 is most worse, where
             it is most better
"""
import argparse
import sys
import zipfile
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw
from rasterio.warp import Resampling, reproject
from scipy import ndimage

DISPLAY = 0.3                    # reflectance 0 to 0.3, as the LUT builds score colours
GAMMA = 1.6                      # pictures: as the quicklook
BINS = [(-9, 0.05, "water, no vegetation (<0.05)"), (0.05, 0.15, "0.05 to 0.15"), (0.15, 0.30, "0.15 to 0.30"),
        (0.30, 0.50, "0.30 to 0.50"), (0.50, 9, "0.50 and more")]
CROP = 150                       # pixels of 20 m: 3 km


def lab(rgb):
    """CIELAB (D65) of sRGB values 0..1, rows of 3 (as build_lut_v4.srgb_to_lab)"""
    c = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    xyz = c @ np.array([[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169],
                        [0.019334, 0.119193, 0.950227]]).T
    xyz = xyz / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.column_stack([np.where(xyz[:, 1] > 0.008856, 116 * np.cbrt(xyz[:, 1]) - 16, 903.3 * xyz[:, 1]),
                            500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])])


def l1d_image(zp):
    with zipfile.ZipFile(zp) as zf:
        name = next(n for n in zf.namelist() if "/IMG_DATA/" in n and n.endswith(".tif"))
    return f"/vsizip/{Path(zp).resolve()}/{name}"


def on_grid(path, ref, count, src_nodata, resampling):
    out = np.full((count, ref.height, ref.width), np.nan, "float32")
    with rasterio.open(path) as src:
        for i in range(count):
            reproject(rasterio.band(src, i + 1), out[i], src_nodata=src_nodata, dst_transform=ref.transform,
                      dst_crs=ref.crs, dst_nodata=np.nan, resampling=resampling)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("l1d0103", "l1d0104", "s2", "map", "table", "aux", "out"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    ap.add_argument("--src", type=Path, default=Path("/repo/src"), help="the processor's src folder")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    # ---- everything on the Sentinel-2 grid -----------------------------------------------------------------------
    with rasterio.open(a.s2) as ref:
        T = ref.read().astype("float32")
        T = np.where(T > 0, T, np.nan)
        P3 = on_grid(l1d_image(a.l1d0103), ref, 3, 0, Resampling.average) * 1e-4 - 0.1
        P4 = on_grid(l1d_image(a.l1d0104), ref, 3, 0, Resampling.average) * 1e-4 - 0.1
        G = on_grid(a.map, ref, 1, np.nan, Resampling.average)[0]
        h, w = ref.height, ref.width
        res = abs(ref.transform.a)
    ok = np.isfinite(T).all(0) & np.isfinite(P3).all(0) & np.isfinite(P4).all(0)
    ok &= (np.nan_to_num(T) > 0).all(0) & (np.nan_to_num(P3) > 0).all(0) & (np.nan_to_num(P4) > 0).all(0)
    ok = ndimage.binary_erosion(ok, iterations=2)          # averaged edge pixels are part no data
    n = int(ok.sum())
    say(f"Compared on the Sentinel-2 grid ({res:.0f} m, {w} x {h}): {n} pixels with all three; last year's map on "
        f"{100 * np.isfinite(G[ok]).mean():.1f}% of them, its median NDVI {np.nanmedian(G[ok]):.2f}")

    t, p3, p4, g = T[:, ok].T, P3[:, ok].T, P4[:, ok].T, G[ok]
    k3 = float(np.median(p3.sum(1) / t.sum(1)))
    k4 = float(np.median(p4.sum(1) / t.sum(1)))
    lt = lab(np.clip(t / DISPLAY, 0, 1))
    l3 = lab(np.clip(p3 / k3 / DISPLAY, 0, 1))
    l4 = lab(np.clip(p4 / k4 / DISPLAY, 0, 1))
    de3 = np.linalg.norm(l3 - lt, axis=1)
    de4 = np.linalg.norm(l4 - lt, axis=1)
    green = lt[:, 1] < -2                                  # Sentinel-2 shows it green
    say(f"Brightness against Sentinel-2: 01.03 x{k3:.2f}, 01.04 x{k4:.2f} (each is brought to Sentinel-2's)")

    # ---- scores by last year's NDVI ------------------------------------------------------------------------------
    say("\nCOLOUR ERROR AGAINST SENTINEL-2 (CIELAB dE, lower is better) and GREEN (of the pixels Sentinel-2 shows "
        "green, the share shown green)")
    say(f"{'last year NDVI':30} {'pixels':>7} {'dE 01.03':>9} {'dE 01.04':>9} {'S2 green':>9} "
        f"{'green 01.03':>12} {'green 01.04':>12}")
    groups = [("whole scene", np.ones(len(g), bool)), ("no map", ~np.isfinite(g))]
    groups += [(lab_, np.isfinite(g) & (g >= lo) & (g < hi)) for lo, hi, lab_ in BINS]
    for name, m in groups:
        if m.sum() < 100:
            continue
        gm = m & green
        g3 = f"{100 * (l3[gm, 1] < 0).mean():.0f}%" if gm.sum() >= 100 else "-"
        g4 = f"{100 * (l4[gm, 1] < 0).mean():.0f}%" if gm.sum() >= 100 else "-"
        say(f"{name:30} {100 * m.mean():6.1f}% {de3[m].mean():9.2f} {de4[m].mean():9.2f} {100 * gm.sum() / m.sum():8.0f}% "
            f"{g3:>12} {g4:>12}")

    say("\nCOLOURS (median R/G and B/G of the reflectance; Sentinel-2 is the target) and THE CHANGE 01.04 MADE "
        "(median 01.04 / 01.03 per band)")
    say(f"{'last year NDVI':30} {'S2 R/G':>7} {'01.03':>6} {'01.04':>6} | {'S2 B/G':>7} {'01.03':>6} {'01.04':>6} | "
        f"{'red':>5} {'green':>5} {'blue':>5}")
    for name, m in groups:
        if m.sum() < 100:
            continue
        rg = [np.median(x[m, 0] / x[m, 1]) for x in (t, p3, p4)]
        bg = [np.median(x[m, 2] / x[m, 1]) for x in (t, p3, p4)]
        ch = np.median(p4[m] / p3[m], 0)
        say(f"{name:30} {rg[0]:7.2f} {rg[1]:6.2f} {rg[2]:6.2f} | {bg[0]:7.2f} {bg[1]:6.2f} {bg[2]:6.2f} | "
            f"{ch[0]:5.2f} {ch[1]:5.2f} {ch[2]:5.2f}")

    # ---- what the table asks for ---------------------------------------------------------------------------------
    sys.path.insert(0, str(a.src))
    from iride_eaglet_processor.colour_correction import ColourCorrection
    q3 = ColourCorrection(a.aux).q
    z = np.load(a.table)
    q4, nodes = z["q4"].astype("float64"), z["g_nodes"]
    rel = q4 / np.maximum(q3[..., None], 1e-12)
    used = (np.abs(q3 - 1) > 1e-6).any(0)                  # the colours the 01.03 table changes
    say(f"\nTHE TABLE ({z['aux']}, made {z['made']}, {int(z['sources'])} sources, {int(z['sources_with_map'])} with "
        f"the map, {int(z['acquisitions'])} acquisitions of real pairs): its factor over 01.03, on the colours 01.03 "
        f"changes, as red/green and blue/green (below 1: less red or blue against green, so greener), 10th, 50th, "
        f"90th percentile; the processor uses at most x{float(z['max_adjust']):.1f} either way")
    for j, gn in enumerate(nodes):
        r = rel[..., j]
        x, y = (r[0] / r[1])[used], (r[2] / r[1])[used]
        say(f"  NDVI {gn:5.2f}: red/green {np.percentile(x, 10):.2f} {np.median(x):.2f} {np.percentile(x, 90):.2f}   "
            f"blue/green {np.percentile(y, 10):.2f} {np.median(y):.2f} {np.percentile(y, 90):.2f}")

    # ---- pictures ------------------------------------------------------------------------------------------------
    vals = T[:, ok]
    lo = np.percentile(vals, 2, axis=1)
    hi = lo + float(np.percentile((vals - lo[:, None]).ravel(), 98))

    def draw(R):
        rgb = np.clip((np.moveaxis(R, 0, -1) - lo) / (hi - lo), 0, 1) ** (1 / GAMMA)
        rgb[~ok] = 1.0
        return (255 * rgb).astype("uint8")

    def draw_map(M):
        x = np.clip((M + 0.1) / 0.9, 0, 1)[..., None]
        rgb = (1 - x) * np.array([0.62, 0.52, 0.42]) + x * np.array([0.05, 0.50, 0.10])
        rgb = np.where((M < 0.05)[..., None], np.array([0.30, 0.50, 0.85]), rgb)
        rgb[~np.isfinite(M) | ~ok] = 1.0
        return (255 * rgb).astype("uint8")

    pics = [("Sentinel-2 L1C", draw(T)), ("01.03", draw(P3 / k3)), ("01.04 (option 2)", draw(P4 / k4)),
            ("last year's NDVI (brown 0, green 0.8, blue water)", draw_map(G))]

    def sheet(rows, scale, path, title):
        ch, cw = rows[0][1][0].shape[:2]
        ch, cw = int(ch * scale), int(cw * scale)
        pad, top, head = 12, 46, 24
        img = Image.new("RGB", (pad + 4 * (cw + pad), top + len(rows) * (head + ch + pad)), "white")
        d = ImageDraw.Draw(img)
        d.text((pad, 12), title, fill="black")
        for i, (label, cells) in enumerate(rows):
            y = top + i * (head + ch + pad)
            for j, (cap, arr) in enumerate(zip([p[0] for p in pics], cells)):
                x = pad + j * (cw + pad)
                d.text((x, y + 4), f"{label}: {cap}" if label and j == 0 else cap, fill="black")
                img.paste(Image.fromarray(arr).resize((cw, ch), Image.LANCZOS), (x, y + head))
        img.save(path, quality=90)

    scale = min(1.0, 900 / w)
    sheet([("", [p[1] for p in pics])], scale, a.out / "scene.jpg",
          "Sentinel-2, 01.03 and 01.04 drawn the same way: each at Sentinel-2's brightness, Sentinel-2's stretch")

    # four 3 km crops, picked on windows that are all valid
    win = ndimage.uniform_filter(ok.astype("float32"), CROP, mode="constant")
    s2g = np.zeros((h, w), "float32")
    s2g[ok] = green
    gv = np.where(ok & np.isfinite(G), G, np.nan)
    worse = np.zeros((h, w), "float32")
    worse[ok] = de4 - de3
    nonwater = np.zeros((h, w), "float32")
    nonwater[ok] = np.isfinite(g) & (g >= 0.05)
    means = {k_: ndimage.uniform_filter(v_, CROP, mode="constant")
             for k_, v_ in (("green", s2g), ("ndvi", np.nan_to_num(gv, nan=0.0)), ("worse", worse),
                            ("nonwater", nonwater))}
    cand = win > 0.999
    cand[:CROP // 2, :] = cand[-CROP // 2:, :] = cand[:, :CROP // 2] = cand[:, -CROP // 2:] = False
    crops = []
    if cand.any():
        city = cand & (means["nonwater"] > 0.97)
        picks = [("greenest fields", np.where(cand, means["green"], -np.inf).argmax()),
                 ("densest city", np.where(city if city.any() else cand, means["ndvi"], np.inf).argmin()),
                 ("01.04 most worse", np.where(cand, means["worse"], -np.inf).argmax()),
                 ("01.04 most better", np.where(cand, means["worse"], np.inf).argmin())]
        for label, flat in picks:
            r, c = np.unravel_index(flat, (h, w))
            sl = (slice(r - CROP // 2, r + CROP // 2), slice(c - CROP // 2, c + CROP // 2))
            m = np.zeros((h, w), bool)
            m[sl] = True
            mm = m[ok]
            crops.append((f"{label} (dE {de3[mm].mean():.1f} -> {de4[mm].mean():.1f})", [p[1][sl] for p in pics]))
        sheet(crops, 2.0, a.out / "crops.jpg", "3 km crops, drawn as the whole scene")
        say("\nCROPS (crops.jpg): " + "; ".join(c[0] for c in crops))
    (a.out / "report.txt").write_text("\n".join(lines) + "\n")
    print(f"\nwritten: {a.out}/report.txt, scene.jpg, crops.jpg")


if __name__ == "__main__":
    main()
