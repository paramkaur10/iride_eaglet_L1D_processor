#!/usr/bin/env python3
"""
shadow_check.py: are the dark pixels of the L1D (mountain shadows, dark forest) bluer than Sentinel-2's?

For each L1D, with its L1C next to it and a Sentinel-2 L1C image in the cache of tools/readme_figure.py, on the same
grid: the median reflectance (%) of red, green and blue in Sentinel-2, in the L1D and in the L1C, for the pixels the
cloud mask calls clear, in bins of Sentinel-2 brightness (the mean of its three bands), darkest first. The L1D is
made to look like Sentinel-2 L1C, so in every bin its three numbers should be close to Sentinel-2's.

In the processor's image, from the repository folder:
    docker run --rm --network none -u 0 -v "$PWD:/repo" -v <folder>:/own:ro ipf-ime-msi-l1d:01.03 \
        python /repo/tools/shadow_check.py /own [--cache /repo/dist/s2_cache]
<folder>: L1D zips with their L1C zips (a working directory of docker/test_image.sh holds both). Sentinel-2 comes
from the cache of tools/readme_figure.py. Uses tools/l1d_panels.py and tools/readme_figure.py.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from rasterio.enums import Resampling

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import l1d_panels as lp      # noqa: E402
import readme_figure as rf   # noqa: E402

EDGES = [0.0, 0.03, 0.05, 0.07, 0.09, 0.12, 0.16, 0.25, 1.5]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("items", nargs="+")
    ap.add_argument("--cache", type=Path, default=REPO / "dist" / "s2_cache")
    ap.add_argument("--px", type=int, default=1000, help="side of the comparison grid in pixels")
    a = ap.parse_args()
    l1ds, l1cs = lp.find_products(a.items, "D"), lp.find_products(a.items, "C")
    for key in sorted(l1ds):
        tifs = sorted(a.cache.glob(f"{key[0]}_{key[1]}_*.tif"))
        if not tifs or key not in l1cs:
            print(f"{key[0]} {key[1]}: no Sentinel-2 in {a.cache} or no L1C next to the L1D, skipped")
            continue
        p = lp.load(l1ds[key], l1cs[key], a.px)
        g = p["g"]
        s2 = rf.s2_on_grid(tifs[-1], g)
        c = lp.Product(l1cs[key])
        gains, offsets = lp.calibration(c)
        dn_c = lp.read_scaled(c.gdal(c.image()), g["shape"], Resampling.average, [1, 2, 3]).astype("float32")
        refl_c = dn_c * gains[:, None, None].astype("float32") + offsets[:, None, None].astype("float32")
        use = p["valid"] & (p["clm"] == 1) & np.isfinite(s2).all(0) & (dn_c > 0).all(0)
        bright = np.nanmean(s2, axis=0)
        print(f"\n{key[0]} {key[1]} (Sentinel-2 {tifs[-1].name}): median reflectance in %, red green blue, "
              f"clear pixels")
        print(f"  {'S2 brightness':14} {'pixels':>8}   {'Sentinel-2':^17}   {'L1D':^17}   {'L1C':^17}   "
              f"blue/green: S2  L1D")
        for lo, hi in zip(EDGES[:-1], EDGES[1:]):
            m = use & (bright >= lo) & (bright < hi)
            n = int(m.sum())
            if n < 50:
                continue
            s, d, l1 = (np.median(x[:, m], axis=1) * 100 for x in (s2, p["refl_d"], refl_c))
            cols = "   ".join(" ".join(f"{v:5.1f}" for v in x) for x in (s, d, l1))
            print(f"  {lo:.2f} to {hi:.2f}   {n:8}   {cols}   {'':10}{s[2] / s[1]:.2f} {d[2] / d[1]:.2f}")


if __name__ == "__main__":
    main()
