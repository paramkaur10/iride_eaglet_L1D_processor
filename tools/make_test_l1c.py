#!/usr/bin/env python3
"""
make_test_l1c.py: a test L1C product of any size, made from a real one, for the memory test of a large scene
(PDGS: a 15415 x 19881 pixel product stopped 01.02 with exit code 137) and for the saturation rule.

The image is the real one repeated to the size asked, mirrored at each repeat so that no seam is sharp; everything
else in the product (XML, STAC, previews) is copied unchanged, under the same product name. With --ceiling, every
pixel with a band above that DN gets its three bands at it (with a little noise), as the camera clips.

In the processor's image, from the repository folder:
    docker run --rm -u 0 -v /var/tmp:/var/tmp -v "$PWD/tools:/tools:ro" ipf-ime-msi-l1d:01.03 \\
        python /tools/make_test_l1c.py <L1C zip> /var/tmp/big_l1c [--size 15415 19881] [--ceiling 43000]
then: MEMORY=8g docker/test_image.sh /var/tmp/big_l1c/<the same zip name>
"""
import argparse
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import rasterio

STRIP = 512           # rows written at a time


def mirrored(n_out, n_in):
    """indices 0..n_in-1 for n_out positions, the source repeated and mirrored: 0 1 .. n-1 n-1 .. 1 0 0 1 .."""
    k = np.arange(n_out) % (2 * n_in)
    return np.where(k < n_in, k, 2 * n_in - 1 - k)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("l1c", type=Path, help="a real L1C RGB3 product zip")
    ap.add_argument("out", type=Path, help="folder for the test product (same zip name)")
    ap.add_argument("--size", type=int, nargs=2, default=(15415, 19881), metavar=("WIDTH", "HEIGHT"))
    ap.add_argument("--ceiling", type=int, help="DN at which to clip, the three bands together")
    a = ap.parse_args()

    stem = a.l1c.stem
    member = f"{stem}/IMG_DATA/{stem}.tif"
    with zipfile.ZipFile(a.l1c) as zf:
        if member not in zf.namelist():
            raise SystemExit(f"{a.l1c.name}: no {member}")
    a.out.mkdir(parents=True, exist_ok=True)
    out_zip = a.out / a.l1c.name
    if out_zip.resolve() == a.l1c.resolve():
        raise SystemExit("the output folder must not be the folder of the real product")

    with rasterio.open(f"/vsizip/{a.l1c.resolve()}/{member}") as src:
        img = src.read()
        profile = dict(driver="GTiff", count=3, dtype="uint16", crs=src.crs, transform=src.transform,
                       nodata=src.nodata, tiled=True, blockxsize=512, blockysize=512, compress="LZW",
                       predictor=2, BIGTIFF="IF_SAFER", photometric="RGB")
    W, H = a.size
    rows, cols = mirrored(H, img.shape[1]), mirrored(W, img.shape[2])
    rng = np.random.default_rng(0)
    clipped = 0
    with tempfile.TemporaryDirectory(dir=a.out) as tmp:
        tif = Path(tmp) / f"{stem}.tif"
        with rasterio.open(tif, "w", width=W, height=H, **profile) as dst:
            for r0 in range(0, H, STRIP):
                r1 = min(H, r0 + STRIP)
                block = img[:, rows[r0:r1]][:, :, cols]
                if a.ceiling:
                    over = (block > a.ceiling).any(0)
                    n = int(over.sum())
                    if n:
                        noisy = a.ceiling + rng.integers(-120, 121, (3, n))
                        block[:, over] = np.clip(noisy, 1, 65535).astype("uint16")
                        clipped += n
                dst.write(block, window=rasterio.windows.Window(0, r0, W, r1 - r0))
        with zipfile.ZipFile(a.l1c) as zin, zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zout:
            for info in zin.infolist():
                if info.filename == member:
                    zout.write(tif, member, compress_type=zipfile.ZIP_STORED)
                elif not info.is_dir():
                    zout.writestr(info, zin.read(info.filename))
    print(f"{out_zip}: {W} x {H} pixels ({W * H / 1e6:.0f} Mpx) from {img.shape[2]} x {img.shape[1]}"
          + (f"; {clipped} pixels clipped at DN {a.ceiling}" if a.ceiling else "")
          + f"; {out_zip.stat().st_size / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
