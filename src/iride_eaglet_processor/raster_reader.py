# raster_reader.py
"""
Eaglet-2 L1C product reader.

Reads the single 3-band GeoTIFF from IMG_DATA/ by fixed band index
(Band 1/2/3 = Red/Green/Blue per the L1C product spec), applies per-band
radiometric calibration (DN * gain + offset -> TOA reflectance, then
x10000 to match the model's expected input convention), and preserves
nodata (raw DN == 0) through calibration.

Calibration gain/offset are read live from each product, never cached or
hardcoded: from the product XML's Rescaling_Factors (exact values), with the
STAC sidecar's rounded raster:scale/offset only as a fallback (see
calibration.py).
"""

from pathlib import Path

import numpy as np
import rasterio

from iride_eaglet_processor.calibration import load_calibration


BAND_INDICES = [1, 2, 3]   # Red, Green, Blue — fixed order per L1C spec
NODATA_VALUE = 0


class CalibrationError(ValueError):
    """a gain or offset of the product is not a finite number"""


def find_single_tif(img_data_path):
    img_data_path = Path(img_data_path)
    tif_files = sorted([
        p for p in img_data_path.iterdir()
        if p.is_file()
        and p.suffix.lower() in (".tif", ".tiff")
        and ".CLM." not in p.name
        and ".COM." not in p.name
        and ".COL." not in p.name
    ])
    if len(tif_files) == 0:
        raise FileNotFoundError(f"No product .tif found in: {img_data_path}")
    if len(tif_files) > 1:
        raise ValueError(
            f"Expected exactly one product .tif in {img_data_path}, "
            f"found {len(tif_files)}: {[p.name for p in tif_files]}"
        )
    return tif_files[0]


def read_product(product_root, json_path, logger):
    """
    Returns dict with:
      image      HWC float32, calibrated (TOA reflectance x10000), nodata=0
      calibration {band_index: (gain, offset)} used, and calibration_source
      profile    rasterio profile of the source tif (for output georeferencing)
      resolution pixel size in metres, read from the raster's own geotransform
                 (GSD varies per acquisition — never trust a stored constant)
      tif_path   path to the source tif
    """
    product_root = Path(product_root)
    img_data_path = product_root / "IMG_DATA"
    if not img_data_path.exists():
        raise FileNotFoundError(f"IMG_DATA not found: {img_data_path}")

    tif_path = find_single_tif(img_data_path)
    logger.info(f"Product raster: {tif_path}")

    calibration, calibration_source = load_calibration(product_root, json_path, logger)
    logger.info(f"Calibration source: {calibration_source}")

    bands = []
    with rasterio.open(tif_path) as src:
        profile = src.profile.copy()
        resolution = abs(src.transform.a)
        logger.info(f"Resolution from geotransform: {resolution:.6f} m")

        for band_idx in BAND_INDICES:
            raw = src.read(band_idx)
            raw_nodata_mask = (raw == NODATA_VALUE)

            scale, offset = calibration[band_idx]
            arr = raw.astype("float32") * scale + offset   # -> reflectance 0-1
            arr = arr * 10000.0                            # -> reflectance x10000

            # Calibration shifts raw-nodata pixels away from exactly 0
            # (0*scale + offset != 0 in general; offset is not always -scale).
            # Re-zero them so nodata stays nodata downstream.
            arr[raw_nodata_mask] = 0.0

            logger.info(
                f"Band {band_idx} calibrated | min={np.nanmin(arr):.2f} | "
                f"max={np.nanmax(arr):.2f} | nodata_pixels={int(raw_nodata_mask.sum())}"
            )
            bands.append(arr)

    image = np.stack(bands, axis=-1)
    logger.info(f"Calibrated image stack: {image.shape}")

    return {
        "image": image,
        "profile": profile,
        "resolution": resolution,
        "tif_path": tif_path,
        "calibration": calibration,
        "calibration_source": calibration_source,
    }

STRIP_ROWS = 512           # rows read and calibrated at a time by read_downsampled


def read_downsampled(product_root, json_path, logger, dst_res, eps=1e-6):
    """
    The product on the cloud model's grid, read and calibrated one band at a time and in strips of rows, so the
    full-resolution image is never held as such. In 01.02 reading the image and finding its footprint took about
    50 bytes per pixel at full resolution; here about 5 (one band in a GDAL in-memory dataset, plus the valid pixels).

    Each band is calibrated exactly as read_product does it (reflectance x 10000, 0 where its raw DN is 0), strip by
    strip, into an in-memory dataset (GDAL MEM) of the full band, which is then downsampled to dst_res metres as
    resampling.downsample_to_target_resolution does it (bilinear, the same output size): each band gets the same
    values as downsampling the three bands of read_product's image together. The valid pixels are the ones
    footprint.get_valid_footprint finds on the whole image: any band (as float32) further than eps from 0. Its
    other test, finite values, always holds here: a gain or offset that is not a finite number is an error
    (CalibrationError), before anything is read.

    Returns a dict:
      image_inf  (3, h, w) float32, the bands on the dst_res grid (reflectance x 10000), red, green, blue
      valid      (H, W) bool, the valid pixels at full resolution
      shape      (H, W)
      profile, resolution, tif_path, calibration, calibration_source: as read_product
    """
    from rasterio.enums import Resampling
    from rasterio.windows import Window

    product_root = Path(product_root)
    img_data_path = product_root / "IMG_DATA"
    if not img_data_path.exists():
        raise FileNotFoundError(f"IMG_DATA not found: {img_data_path}")

    tif_path = find_single_tif(img_data_path)
    logger.info(f"Product raster: {tif_path}")

    calibration, calibration_source = load_calibration(product_root, json_path, logger)
    logger.info(f"Calibration source: {calibration_source}")
    for band_idx in BAND_INDICES:
        scale, offset = calibration[band_idx]
        if not (np.isfinite(scale) and np.isfinite(offset)):
            raise CalibrationError(f"Band {band_idx}: gain {scale} or offset {offset} is not a finite number "
                                   f"({calibration_source})")

    bands = []
    with rasterio.open(tif_path) as src:
        profile = src.profile.copy()
        resolution = abs(src.transform.a)
        logger.info(f"Resolution from geotransform: {resolution:.6f} m")
        H, W = src.height, src.width
        factor = resolution / dst_res                      # as downsample_to_target_resolution
        out_h, out_w = max(1, int(round(H * factor))), max(1, int(round(W * factor)))
        valid = np.zeros((H, W), dtype=bool)

        for band_idx in BAND_INDICES:
            scale, offset = calibration[band_idx]
            # read_product's raw.astype("float32") * scale + offset, then x 10000: the same numbers in the same
            # type (float32 for the gains of the XML and the STAC, plain floats), computed in place
            dtype = np.result_type(np.float32, scale, offset)
            low, high, n_nodata = np.inf, -np.inf, 0
            with rasterio.open(f"/vsimem/l1d_band_{band_idx}", "w+", driver="MEM", width=W, height=H, count=1,
                               dtype=str(dtype)) as band:
                for r0 in range(0, H, STRIP_ROWS):
                    win = Window(0, r0, W, min(STRIP_ROWS, H - r0))
                    raw = src.read(band_idx, window=win)
                    raw_nodata_mask = (raw == NODATA_VALUE)
                    arr = raw.astype(dtype)
                    arr *= scale
                    arr += offset                          # -> reflectance 0-1
                    arr *= 10000.0                         # -> reflectance x10000
                    arr[raw_nodata_mask] = 0.0             # nodata stays nodata (see read_product)
                    low, high = min(low, float(np.nanmin(arr))), max(high, float(np.nanmax(arr)))
                    n_nodata += int(raw_nodata_mask.sum())
                    # footprint.get_valid_footprint: |value| > eps on the float32 image (NODATA_VALUE is 0)
                    a32 = arr if arr.dtype == np.float32 else arr.astype("float32")
                    rows = valid[r0:r0 + win.height]
                    rows |= a32 > eps
                    rows |= a32 < -eps
                    band.write(arr, 1, window=win)
                bands.append(band.read(out_shape=(1, out_h, out_w),
                                       resampling=Resampling.bilinear).astype("float32")[0])
            logger.info(f"Band {band_idx} calibrated | min={low:.2f} | max={high:.2f} | nodata_pixels={n_nodata}")

    image_inf = np.stack(bands)
    logger.info(f"Calibrated image, read band by band and downsampled to {dst_res:g} m: {image_inf.shape} "
                f"(full resolution {W} x {H})")

    return {
        "image_inf": image_inf,
        "valid": valid,
        "shape": (H, W),
        "profile": profile,
        "resolution": resolution,
        "tif_path": tif_path,
        "calibration": calibration,
        "calibration_source": calibration_source,
    }
