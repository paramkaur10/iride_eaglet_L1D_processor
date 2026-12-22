#!/usr/bin/env python3
"""
opt2_build.py: what the option 2 test build of the processor carries in aux/vegetation_map/.

    opt2_build.py table <LUT build work folder> --aux <colour AUX file of 01.03> --cache <maps> --out table.npz
    opt2_build.py map <L1C zip> --out <stem>_vegetation_map.tif

table   the colour table with last year's vegetation map as a fourth input, made exactly as map_table_test.py makes
        "last year's map, 100 m" (the version that scored 7.1 against 7.6), but from every product and chip of the
        build (what we would ship) and on top of the 01.03 table itself (the AUX file given): the simulation (Sentinel-2
        made into what EAGLET's bands see, with the AUX file's near-infrared shares) gives how each colour's factor
        changes with the map's NDVI; that, on the 01.03 table, then corrected where the real EAGLET / Sentinel-2 pairs
        of two acquisitions or more agree. The processor uses it as map_table_test.py's with_map: the 01.03 colour
        changed by at most x1.5 either way, faded out on water, snow and sea glint and over bright ground.
map     last year's map for one L1C: the median NDVI of the clear Sentinel-2 L2A passes of the same weeks one year
        before (385 to 345 days before the image), at 30 m, averaged over ~100 m, on the L1C's own UTM grid at 10 m,
        as a GeoTIFF (NaN where no clear pass).

Both download from the Copernicus Data Space what is not in the cache (CDSE_CLIENT_ID and CDSE_CLIENT_SECRET from
the environment, or asked for). In the LUT tools image, with the private scripts (map_table_test.py,
prior_map_test.py, ambiguity_test.py) mounted as /chk; the command is in the message that came with this file.
"""
import argparse
import csv
import json
import os
import re
import sys
import warnings
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import Affine

APP = Path("/opt/ipf-ime-msi-l1d/iride_eaglet_processor_v2-main")
sys.path.insert(0, str(APP / "tools"))
sys.path.insert(0, os.environ.get("OPT2_SCRIPTS", "/chk"))
import build_lut_v4 as b        # noqa: E402
import map_table_test as mt     # noqa: E402
import prior_map_test as pm     # noqa: E402

L1C_NAME = re.compile(r"^(IME\d{2})_1CSP__RGB3_(\d{8}T\d{6})_")


def table(a):
    warnings.simplefilter("ignore", RuntimeWarning)
    work, cache = a.work, a.cache
    aux = b.read_aux(a.aux)
    name = Path(a.aux).stem
    lut = b.Lut(aux["axes"], aux["window"])
    q3 = aux["q"].astype("float64")
    shares, bal, vs = aux["shares"].astype("float64"), aux["balance"].astype("float64"), aux["veg_share"]
    fit = b.load_fit(work)
    q_sim_fit = fit["q_sim"] if "q_sim" in fit else fit["q"]
    k_groups = float(fit["k_groups"]) if "k_groups" in fit else b.K_GROUPS
    real_stems = {str(s) for s in fit["real_stems"]} if "real_stems" in fit else set()
    prods = [p for p in json.loads((work / "inventory.json").read_text()) if p.get("calibration_ok", True)]
    group_of = b.acquisition_groups(prods)
    cdse_box = [None]
    b.log(f"{name}: shares {' / '.join(f'{x:.3f}' for x in shares)}, balance {' / '.join(f'{x:.3f}' for x in bal)}, "
          f"table {q3.shape}")

    # 1. the simulation, every chip and footprint: sums without the map and with last year's map (~100 m)
    b.log("\n1. THE SIMULATION (Sentinel-2 made into EAGLET's bands)")
    chip_dir = work / "s2_chips"
    sources = []
    listing = chip_dir / "chips.csv"
    if listing.exists():
        for c in csv.DictReader(listing.open()):
            if (chip_dir / c["file"]).exists():
                sources.append(dict(kind="chip", key=f"chip_{Path(c['file']).stem}", name=c["place"], chip=c))
    for p in prods:
        if (work / "s2" / f"{p['stem']}_composite.tif").exists():
            sources.append(dict(kind="footprint", key=p["stem"], name=p["label"], p=p))
    s3 = s4 = None
    n_map = 0
    for s in sources:
        if s["kind"] == "chip":
            with rasterio.open(chip_dir / s["chip"]["file"]) as src:
                arr, bd, epsg = src.read(), src.bounds, src.crs.to_epsg()
            S = arr[:4].astype("float32") / 10000.0
            ok = (arr[4] == 1) & (arr[:4] > 0).all(0)
            day = s["chip"].get("day") or ""
            when = datetime.fromisoformat(day if re.match(r"\d{4}-\d\d-\d\d$", day) else "2026-08-01")
            when = when.replace(tzinfo=timezone.utc)
            p = dict(bounds=[bd.left, bd.bottom, bd.right, bd.top], epsg=epsg)
        else:
            p = s["p"]
            S, _ = b.load_composite(work, p)
            ok = np.isfinite(S).all(0) & (np.nan_to_num(S) > 0).all(0)
            when = b.utc(p["time"])
        h, w = ok.shape
        Sv = S[:, ok].T.astype("float64")
        Ev = b.simulate(Sv, shares, b.SHARE_JITTER)
        img = np.full((3, h, w), np.nan)
        img[:, ok] = Ev.T
        v_all = lut.around_map(img, vs)[ok]
        del img
        raw = mt.year_map(cdse_box, cache, s["key"], p, when, h, w, a.offline)
        G = pm.around(raw, mt.KINDS["year"][1]) if raw is not None else None
        i = mt.rng.choice(len(Sv), mt.PER_SOURCE, replace=False) if len(Sv) > mt.PER_SOURCE else np.arange(len(Sv))
        E, T, v = Ev[i], Sv[i, :3], v_all[i]
        s3 = mt.add(s3, mt.sums(lut, E, T, v))
        share = 0.0
        if G is not None:
            g = G[ok][i]
            good = np.isfinite(g)
            if good.sum() > 1000:
                s4 = mt.add(s4, mt.sums(lut, E[good], T[good], v[good], g[good]))
                share, n_map = float(good.mean()), n_map + 1
        b.log(f"   {s['kind']:9} {s['name'][:34]:34} {len(i):8d} pixels, last year's map on {100 * share:3.0f}%")
    if s4 is None:
        raise SystemExit("no source with last year's map: nothing to make the table from")

    # 2. the real pairs, with the map read where the processor reads it (the L1C's own position)
    b.log("\n2. THE REAL PAIRS")
    acq = {}
    for p in prods:
        if p["stem"] not in real_stems:
            continue
        d = b.load_pairs(work, p)
        eag = work / "eag10" / f"{p['stem']}.npz"
        if d is None or not eag.exists():
            continue
        z = np.load(eag)
        refl = z["refl"].astype("float64")
        fix = Affine(*z["fix"]) if "fix" in z.files else Affine.identity()
        _, w, h, tf = b.grid_of(p["bounds"])
        raw = mt.year_map(cdse_box, cache, p["stem"], p, b.utc(p["time"]), h, w, a.offline)
        if raw is None:
            b.log(f"   {p['label']}: no map, left out")
            continue
        G = pm.around(raw, mt.KINDS["year"][1])
        around = lut.around_map(refl / bal[:, None, None], vs)
        rr, cc = d["row"], d["col"]
        X, S = d["e_refl"].astype("float64"), d["s2"].astype("float64")
        g = mt.at_processor(G, tf, fix, rr, cc)
        v = around[rr, cc]
        sel = b.recent(d, b.SHARE_MAX_DT) if "dt" in d else np.ones(len(X), bool)
        coef, _ = b.robust_fit(b.simulate(S[sel], shares)[:, [1]], X[sel, 1])
        Bx, T = X / bal, coef[0] * S[:, :3]
        ok = (Bx > 0).all(1) & (T > 0).all(1) & np.isfinite(v)
        zz = np.log(np.maximum(T, 1e-6)) - np.log(np.maximum(lut.apply(q_sim_fit, Bx, v), 1e-6))
        for k in range(3):
            med = np.median(zz[ok, k])
            mad = 1.4826 * np.median(np.abs(zz[ok, k] - med))
            ok &= np.abs(zz[:, k] - med) < b.REAL_CLIP * max(mad, 1e-3)
        good = ok & np.isfinite(g)
        if good.sum() >= 1000:
            grp = group_of.get(p["stem"])
            acq[grp] = mt.add(acq.get(grp), mt.sums(lut, Bx[good], T[good], v[good], g[good]))
        b.log(f"   {p['label']:22} {int(good.sum())} pairs with the map")

    # 3. the table: the simulation's dependence on the map, on the 01.03 table, then the real pairs' consensus
    q_sim3 = lut.finish(s3)[0]
    q_sim4 = mt.finish4(s4, q_sim3)
    base = q3[..., None] * q_sim4 / np.maximum(q_sim3[..., None], 1e-12)
    q4, n_groups = lut.consensus(np.clip(base, 0.05, 20.0), list(acq.values()), k_groups)
    rel = q4 / np.maximum(q3[..., None], 1e-12)
    b.log(f"\n3. THE TABLE {q4.shape}: from {len(sources)} sources ({n_map} with last year's map) and "
          f"{len(acq)} acquisitions of real pairs; factor against 01.03, 5th to 95th percentile: "
          + ", ".join(f"{band} {np.percentile(rel[k], 5):.2f} to {np.percentile(rel[k], 95):.2f}"
                      for k, band in enumerate(("red", "green", "blue"))))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, q4=q4.astype("float32"), g_nodes=mt.G_NODES, aux=name, max_adjust=mt.MAX_ADJUST,
                        map_from=mt.MAP_FROM, map_full=mt.MAP_FULL, bright_full=mt.BRIGHT_FULL,
                        bright_none=mt.BRIGHT_NONE, sources=len(sources), sources_with_map=n_map,
                        acquisitions=len(acq), made=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    b.log(f"written: {a.out}")


def vegetation_map(a):
    z = Path(a.l1c)
    m = L1C_NAME.match(z.name)
    if not m:
        raise SystemExit(f"not an EAGLET-2 L1C RGB3 zip: {z.name}")
    with zipfile.ZipFile(z) as zf:
        tif = next(n for n in zf.namelist() if "/IMG_DATA/" in n and n.endswith(".tif"))
    with rasterio.open(f"/vsizip/{z.resolve()}/{tif}") as src:
        p = dict(stem=z.stem, bounds=list(src.bounds), epsg=src.crs.to_epsg())
    when = datetime.strptime(m.group(2), "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
    t0, t1 = when + timedelta(days=mt.YEAR[0]), when + timedelta(days=mt.YEAR[1])
    b.log(f"{z.stem}: EPSG {p['epsg']}, last year's Sentinel-2 L2A from {t0:%Y-%m-%d} to {t1:%Y-%m-%d}")
    nd, n = pm.fetch_map(b.CDSE(), p, t0, t1)
    _, w, h, tf = b.grid_of(p["bounds"])
    k = int(round(pm.MAP_RES / b.RES))
    raw = np.where(nd == pm.NODATA, np.nan, nd / 10000.0).astype("float32")
    raw = np.repeat(np.repeat(raw, k, 0), k, 1)[:h, :w]
    G = pm.around(raw, mt.KINDS["year"][1]).astype("float32")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(a.out, "w", driver="GTiff", width=w, height=h, count=1, dtype="float32", crs=f"EPSG:{p['epsg']}",
                       transform=tf, nodata=float("nan"), compress="deflate", tiled=True) as dst:
        dst.write(G, 1)
        dst.update_tags(CONTENT="last year's Sentinel-2 NDVI (median of the clear L2A passes), ~100 m",
                        PASSES_FROM=f"{t0:%Y-%m-%d}", PASSES_TO=f"{t1:%Y-%m-%d}", FOR_PRODUCT=z.stem)
    ok = np.isfinite(G)
    b.log(f"written: {a.out} ({w} x {h} cells of 10 m), a value on {100 * ok.mean():.0f}% of them, median NDVI "
          f"{np.nanmedian(G):.2f}, median number of clear passes {int(np.median(n[n > 0])) if (n > 0).any() else 0}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("table")
    t.add_argument("work", type=Path)
    t.add_argument("--aux", type=Path, required=True, help="the colour AUX file of 01.03 (the processor's own)")
    t.add_argument("--cache", type=Path, required=True, help="prior_map_test.py's maps")
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--offline", action="store_true", help="download nothing: sources without a map are left out")
    v = sub.add_parser("map")
    v.add_argument("l1c", type=Path)
    v.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    table(a) if a.cmd == "table" else vegetation_map(a)


if __name__ == "__main__":
    main()
