#!/usr/bin/env python3
"""
s2_compare.py: L1D products of one scene (01.03, 01.04, ...) against Sentinel-2, all drawn the same way.

    python s2_compare.py --l1d <L1D zip or folder> --l1d <L1D zip or folder> ... --s2 <tif or folders> --out <folder>
                         [--l1c <L1C zip or folder>] [--sat IME03] [--src /repo/src]

Each --l1d is a zip, label=zip, or a folder searched for L1D zips (a run's working directories): each L1D is named by
the processor version in its STAC (processing:software); of several L1Ds of one version, the newest is taken;
01.03=<folder> takes only the 01.03 L1Ds of that folder. With
--sat only that satellite's. The L1C (--l1c, or else searched in the --l1d folders) and the Sentinel-2 file (--s2: a
tif, or folders such as dist/s2_cache searched for <satellite>_<sensing start>_*.tif) are found by satellite and
sensing start. What was taken is printed first.

The L1C's shift against Sentinel-2 is measured first (as rome_dig.py); every L1D is moved by it and averaged onto
Sentinel-2's 20 m grid. Report: colour error (CIELAB dE as the LUT builds score it, each version at Sentinel-2's
brightness; the L1C as delivered is scored too) and colours (R/G, B/G) for the whole scene and for what Sentinel-2
shows green, red (roofs, soil), dark (shadows, water, dense trees) and the rest, and by Sentinel-2 brightness (the bins of
tools/shadow_check.py); the sun's height at sensing. Pictures: scene.jpg and windows.jpg
(full resolution: Rome's places when the scene is Rome, otherwise the greenest 1 km and the 1 km with the most red
roofs and bare soil). Reads only; changes nothing. Uses rome_dig.py (same folder).
"""
import argparse
import json
import math
import re
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw
from rasterio.transform import Affine
from rasterio.warp import transform as warp_transform
from rasterio.windows import Window
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rome_dig as rd           # noqa: E402

DISPLAY, GAMMA = 0.3, 1.6
WINDOW_M = 1000
NAME = re.compile(r"^(IME\d{2})_1([CD])SP__RGB3_(\d{8}T\d{6})_")


BRIGHT_EDGES = [0.0, 0.03, 0.05, 0.07, 0.09, 0.12, 0.16, 0.25, 1.5]   # Sentinel-2 brightness bins (tools/shadow_check.py)


def sun_elevation(start, lat, lon):
    """sun elevation (degrees) at sensing start YYYYMMDDTHHMMSS (UTC) over lat, lon (NOAA approximation)"""
    t = datetime.strptime(start, "%Y%m%dT%H%M%S")
    g = 2 * math.pi / 365 * (t.timetuple().tm_yday - 1 + (t.hour - 12) / 24)
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g)
            + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    eqt = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g) - 0.014615 * math.cos(2 * g)
                    - 0.040849 * math.sin(2 * g))
    ha = math.radians((t.hour * 60 + t.minute + t.second / 60 + eqt + 4 * lon) / 4 - 180)
    la = math.radians(lat)
    return math.degrees(math.asin(math.sin(la) * math.sin(decl) + math.cos(la) * math.cos(decl) * math.cos(ha)))


def version_of(zp):
    """the processor version in the L1D's STAC (processing:software), or "?" """
    try:
        with zipfile.ZipFile(zp) as zf:
            for n in zf.namelist():
                if n.lower().endswith(".json") and n.count("/") <= 1:
                    sw = json.loads(zf.read(n)).get("properties", {}).get("processing:software", {})
                    if sw:
                        return str(next(iter(sw.values())))
    except Exception:
        pass
    return "?"


def find_products(a):
    """{label: L1D zip}, the L1C zip and the Sentinel-2 tif, from the arguments"""
    l1d, folders = {}, []
    for item in a.l1d:
        label, _, path = item.rpartition("=") if "=" in item else ("", "", item)
        path = Path(path)
        if path.is_dir():
            folders.append(path)
            found = {}
            for z in path.rglob("IME*_1DSP__RGB3_*.zip"):
                m = NAME.match(z.name)
                if m and (not a.sat or m.group(1) == a.sat):
                    found.setdefault(version_of(z), []).append(z)
            if re.fullmatch(r"\d\d\.\d\d", label):          # 01.03=<folder>: only that version's L1Ds
                found = {v: zs for v, zs in found.items() if v == label}
                if not found:
                    raise SystemExit(f"no L1D of {label} in {path}")
            for v, zs in found.items():
                z = max(zs, key=lambda q: q.stat().st_mtime)
                l1d[v if not label or label == v else f"{label} {v}"] = z
                if len(zs) > 1:
                    print(f"   {len(zs)} L1Ds of {v} in {path}: the newest taken")
        else:
            l1d[label or version_of(path)] = path
    if not l1d:
        raise SystemExit("no L1D found")
    keys = {NAME.match(z.name).group(1, 3) for z in l1d.values()}
    if len(keys) > 1:
        raise SystemExit(f"L1Ds of more than one acquisition: {sorted(keys)} (give --sat, or the zips)")
    sat, start = keys.pop()
    l1c = a.l1c
    if l1c is None or l1c.is_dir():
        cands = [z for f in ([l1c] if l1c else folders) for z in f.rglob(f"{sat}_1CSP__RGB3_{start}_*.zip")]
        if not cands:
            raise SystemExit(f"no L1C of {sat} {start} found")
        l1c = min(cands, key=lambda q: len(str(q)))
    files = [f for f in a.s2 if f.is_file()]
    if files:
        s2 = files[0]
    else:
        cands = sorted({c for f in a.s2 if f.is_dir() for c in f.rglob(f"{sat}_{start}_*.tif")}, key=lambda c: c.name)
        if not cands:
            raise SystemExit(f"no Sentinel-2 file {sat}_{start}_*.tif in {', '.join(map(str, a.s2))}")
        s2 = cands[-1]
    return dict(sorted(l1d.items())), l1c, s2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--l1d", action="append", required=True, help="L1D zip, label=zip, or a folder; repeat")
    ap.add_argument("--s2", type=Path, nargs="+", required=True,
                    help="Sentinel-2 tif, or folders to search, such as dist/s2_cache")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--l1c", type=Path, help="L1C zip or folder (default: searched in the --l1d folders)")
    ap.add_argument("--sat", help="only this satellite's L1Ds in the folders, e.g. IME03")
    ap.add_argument("--src", type=Path, default=Path("/repo/src"), help="the processor's src folder")
    a = ap.parse_args()
    sys.path.insert(0, str(a.src))
    a.out.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    versions, a.l1c, a.s2 = find_products(a)
    say(f"L1C         {a.l1c}")
    for n, z in versions.items():
        say(f"L1D {n:7} {z}")
    say(f"Sentinel-2  {a.s2}\n")

    l1c_tif, names = rd.members(a.l1c)
    cal, _ = rd.l1c_calibration(a.l1c, names)
    gains = np.array([cal[b][0] for b in (1, 2, 3)])
    offsets = np.array([cal[b][1] for b in (1, 2, 3)])
    with rasterio.open(l1c_tif) as src:
        px_m = abs(src.transform.a)
    f = max(1, int(round(10.0 / px_m)))

    def l1c_rho(dn):
        return dn * gains[:, None, None] + offsets[:, None, None]

    def l1d_rho(v):
        return v * 1e-4 - 0.1

    R, btf, bcrs = rd.block_means(l1c_tif, f, l1c_rho)
    D = {n: rd.block_means(rd.members(Path(z))[0], f, l1d_rho)[0] for n, z in versions.items()}
    with rasterio.open(a.s2) as ref:
        T = ref.read().astype("float32")
        T = np.where(T > 0, T, np.nan)
        s2_tf, s2_crs = ref.transform, ref.crs
        G0 = rd.onto(R[1:2], btf, bcrs, ref)[0]
        both = np.isfinite(T).all(0) & np.isfinite(G0)
        dr, dc, peak = rd.phase_shift(rd.edges(T[1], both), rd.edges(G0, both))
        dx, dy = dc * s2_tf.a, dr * s2_tf.e
        moved = Affine.translation(dx, dy) * btf
        V = {"L1C": rd.onto(R, moved, bcrs, ref)}
        V.update({n: rd.onto(v, moved, bcrs, ref) for n, v in D.items()})
    say(f"{a.l1c.stem}: the L1C must move {dx:+.0f} m east and {dy:+.0f} m north to lie on Sentinel-2 "
        f"({np.hypot(dx, dy):.0f} m, correlation peak {peak:.3f}); the L1Ds are moved by it")
    cx, cy = s2_tf * (T.shape[2] / 2, T.shape[1] / 2)
    lon_c, lat_c = (v[0] for v in warp_transform(s2_crs, "EPSG:4326", [cx], [cy]))
    start = NAME.match(a.l1c.name).group(3)
    sun = sun_elevation(start, lat_c, lon_c)
    say(f"sun {sun:.0f} degrees above the horizon at {start[9:11]}:{start[11:13]} UTC: a shadow is "
        f"{1 / math.tan(math.radians(sun)):.1f} times as long as the building or tree is tall")
    ok = np.isfinite(T).all(0)
    for v in V.values():
        ok &= np.isfinite(v).all(0) & (np.nan_to_num(v) > 0).all(0)
    ok = ndimage.binary_erosion(ok, iterations=2)
    t = T[:, ok].T
    lt = rd.lab(np.clip(t / DISPLAY, 0, 1))
    k = {n: float(np.median(v[:, ok].T.sum(1) / t.sum(1))) for n, v in V.items()}
    labs = {n: rd.lab(np.clip(v[:, ok].T / k[n] / DISPLAY, 0, 1)) for n, v in V.items()}
    de = {n: np.linalg.norm(labs[n] - lt, axis=1) for n in V}
    s = t.sum(1)
    dark = s < np.percentile(s, 15)
    green = ~dark & (lt[:, 1] < -2)
    red = ~dark & ~green & (t[:, 0] / t[:, 1] > 1.08)
    classes = [("whole scene", np.ones(len(t), bool)), ("Sentinel-2 green", green),
               ("Sentinel-2 red (roofs, soil)", red), ("Sentinel-2 dark (shadows, water, dense trees)", dark),
               ("the rest", ~(dark | green | red))]
    say(f"\n{int(ok.sum())} pixels of 20 m; brightness against Sentinel-2: "
        + ", ".join(f"{n} x{k[n]:.2f}" for n in V))
    say("colour error against Sentinel-2 (CIELAB dE, lower is better)")
    say(f"   {'':46} {'share':>6} " + " ".join(f"{n:>10}" for n in V))
    for name, m in classes:
        say(f"   {name:46} {100 * m.mean():5.1f}% " + " ".join(f"{de[n][m].mean():10.2f}" for n in V))
    say(f"   {'green shown green':46} {'':6} " + " ".join(f"{100 * (labs[n][green, 1] < 0).mean():9.0f}%"
                                                         for n in V))
    say("colours, median R/G and B/G (Sentinel-2 is the target)")
    say(f"   {'':46} {'Sentinel-2':>10} " + " ".join(f"{n:>10}" for n in V))
    for name, m in classes:
        def rgbg(x):
            return f"{np.median(x[m, 0] / x[m, 1]):.2f} {np.median(x[m, 2] / x[m, 1]):.2f}"
        say(f"   {name:46} {rgbg(t):>10} " + " ".join(f"{rgbg(V[n][:, ok].T):>10}" for n in V))

    say("by Sentinel-2 brightness (mean of R, G, B), darkest first: shadows, water and dark trees at the top; "
        "colour error and B/G (bluer = higher)")
    say(f"   {'Sentinel-2 brightness':22} {'share':>6} " + " ".join(f"{'dE ' + n:>10}" for n in V)
        + f" {'B/G S2':>8} " + " ".join(f"{'B/G ' + n:>10}" for n in V))
    b = s / 3
    for lo_b, hi_b in zip(BRIGHT_EDGES[:-1], BRIGHT_EDGES[1:]):
        m = (b >= lo_b) & (b < hi_b)
        if m.sum() < 50:
            continue
        say(f"   {f'{lo_b:.2f} to {hi_b:.2f}':22} {100 * m.mean():5.1f}% "
            + " ".join(f"{de[n][m].mean():10.2f}" for n in V)
            + f" {np.median(t[m, 2] / t[m, 1]):8.2f} "
            + " ".join(f"{np.median(V[n][:, ok].T[m, 2] / V[n][:, ok].T[m, 1]):10.2f}" for n in V))

    vals = T[:, ok]
    lo = np.percentile(vals, 2, axis=1)
    hi = lo + float(np.percentile((vals - lo[:, None]).ravel(), 98))

    def draw(X, valid=None, kk=1.0):
        rgb = np.clip((np.moveaxis(X / kk, 0, -1) - lo) / (hi - lo), 0, 1) ** (1 / GAMMA)
        rgb = np.nan_to_num(rgb, nan=1.0)
        if valid is not None:
            rgb[~valid] = 1.0
        return (255 * rgb).astype("uint8")

    def sheet(rows, path, title, cell):
        pad, top, head = 12, 40, 22
        ncol = max(len(r[1]) for r in rows)
        img = Image.new("RGB", (pad + ncol * (cell + pad), top + len(rows) * (head + cell + pad)), "white")
        d = ImageDraw.Draw(img)
        d.text((pad, 12), title, fill="black")
        for i, (label, cells) in enumerate(rows):
            y = top + i * (head + cell + pad)
            for j, (cap, arr) in enumerate(cells):
                x = pad + j * (cell + pad)
                d.text((x, y + 4), f"{label}: {cap}" if label and j == 0 else cap, fill="black")
                im = Image.fromarray(arr)
                zz = cell / max(im.size)
                im = im.resize((max(1, round(im.width * zz)), max(1, round(im.height * zz))),
                               Image.NEAREST if zz > 1 else Image.LANCZOS)
                img.paste(im, (x, y + head))
        img.save(path, quality=90)

    sheet([("", [("Sentinel-2", draw(T, ok))] + [(n, draw(V[n], ok, k[n])) for n in V])], a.out / "scene.jpg",
          f"{a.l1c.stem[:40]}: moved onto Sentinel-2, all drawn the same way (each at Sentinel-2's brightness)", 600)

    def window_row(name, x, y):
        cells = []
        with rasterio.open(a.s2) as s2src:
            cs, rs = ~s2src.transform * (x, y)
            ns = int(round(WINDOW_M / abs(s2src.transform.a)))
            s2w = s2src.read([1, 2, 3], window=Window(int(round(cs - ns / 2)), int(round(rs - ns / 2)), ns, ns),
                             boundless=True, fill_value=0).astype("float64")
        cells.append(("Sentinel-2 (20 m)", draw(s2w, (s2w > 0).all(0) & np.isfinite(s2w).all(0))))
        for n, z in versions.items():
            with rasterio.open(rd.members(Path(z))[0]) as src:
                col, row = ~src.transform * (x - dx, y - dy)
                m = int(round(WINDOW_M / abs(src.transform.a)))
                v = src.read([1, 2, 3], window=Window(int(round(col - m / 2)), int(round(row - m / 2)), m, m),
                             boundless=True, fill_value=0).astype("float64")
            good = (v > 0).all(0)
            if good.mean() < 0.5:
                return None
            cells.append((n, draw(np.where(good, l1d_rho(v), np.nan), good, k[n])))
        return name, cells

    def auto_spots():
        ws = int(round(WINDOW_M / abs(s2_tf.a)))
        Tn = np.nan_to_num(T)
        a2 = rd.lab(np.clip(Tn.reshape(3, -1).T / DISPLAY, 0, 1))[:, 1].reshape(Tn.shape[1:])
        s2sum = Tn.sum(0)
        dk = s2sum < np.percentile(s2sum[ok], 15)
        gr = ok & ~dk & (a2 < -2)
        rd2 = ok & ~dk & ~gr & (Tn[0] / np.maximum(Tn[1], 1e-6) > 1.08)
        full = ndimage.uniform_filter(ok.astype("float32"), ws, mode="constant") > 0.98
        spots = []
        for label, mask in (("greenest 1 km (by Sentinel-2)", gr),
                            ("most red roofs and bare soil (by Sentinel-2)", rd2)):
            share = np.where(full, ndimage.uniform_filter(mask.astype("float32"), ws, mode="constant"), -1.0)
            r, c = np.unravel_index(int(share.argmax()), share.shape)
            spots.append((label, s2_tf.c + (c + 0.5) * s2_tf.a, s2_tf.f + (r + 0.5) * s2_tf.e))
        return spots

    spots = []
    for name, lat, lon in rd.WINDOWS:
        xs, ys = warp_transform("EPSG:4326", s2_crs, [lon], [lat])
        spots.append((name, xs[0], ys[0]))
    rows_w = [r for r in (window_row(*sp) for sp in spots) if r is not None]
    if not rows_w:
        rows_w = [r for r in (window_row(*sp) for sp in auto_spots()) if r is not None]
    if rows_w:
        sheet(rows_w, a.out / "windows.jpg", f"{WINDOW_M / 1000:.1f} km at full resolution, moved onto Sentinel-2; "
              "all drawn the same way", 440)
    (a.out / "report.txt").write_text("\n".join(lines) + "\n")
    print(f"\nwritten: {a.out}/report.txt, scene.jpg, windows.jpg")


if __name__ == "__main__":
    main()
