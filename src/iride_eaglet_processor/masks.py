# masks.py

import numpy as np
import rasterio

# A pixel is cloud when the cloud model's probability of thick plus thin cloud (the cloud confidence,
# written as the COM layer) reaches this value, so the CLM is exactly COM >= 0.5 x 10000.
CLOUD_THRESHOLD = 0.5


def probs_to_four_class_map(probs, cloud_threshold=CLOUD_THRESHOLD):
    """
    The cloud model's classes, in the processor's order (inference.TO_PROCESSOR_ORDER):
      0 = clear
      1 = thick cloud
      2 = thin cloud
      3 = cloud shadow

    probs: (4, H, W) class probabilities, in the order above.
    Cloud where thick + thin cloud probability >= cloud_threshold: thick or thin, whichever of the two
    is more likely (thick on a tie). Every other pixel is cloud shadow when shadow is more likely than
    clear, clear otherwise.

    The most likely of the four classes (argmax) is not used: it leaves clear a cloud whose probability
    is split between thick and thin (clear 0.4, thick 0.3, thin 0.3 is 0.6 cloud), while it can call
    cloud a pixel at 0.4.
    """
    out = np.zeros(probs.shape[1:], dtype="uint8")
    out[probs[3] > probs[0]] = 3
    cloud = (probs[1] + probs[2]) >= cloud_threshold
    out[cloud] = 2
    out[cloud & (probs[1] >= probs[2])] = 1
    return out


def probs_to_cloud_confidence(probs):
    return (probs[1] + probs[2]).astype("float32")


COM_ROWS = 1024     # rows at a time when the cloud confidence is scaled to the COM's uint16


def full_resolution_cloud_layers(probs, valid, cloud_threshold=CLOUD_THRESHOLD):
    """
    The CLM and the COM at full resolution, from the cloud model's probabilities on its own grid: the same values
    as upsampling the four probabilities together (resampling.upsample_prob_stack, bilinear), then
    probs_to_four_class_map and probs_to_cloud_confidence, but each probability is upsampled on its own, so at most
    two full-resolution float arrays are held at a time instead of four (and no copy of them).

    probs: (4, h, w) float32 on the model's grid, clear, thick cloud, thin cloud, cloud shadow (the processor's
    order), the pixels the model did not read already set to clear. Or a list holding that one array, which is then
    emptied: the array is freed as soon as it is copied for the upsampling, when the caller keeps no other
    reference to it (process_l1c hands it over that way; on a large scene that is several hundred MB less).
    valid: (H, W) bool, the valid pixels at full resolution.
    Returns (clm, com):
      clm (H, W) uint8, as written: 0 no data, 1 clear, 2 thick cloud, 3 thin cloud, 4 cloud shadow;
      com (H, W) uint16, the cloud confidence (thick plus thin) x 10000, 0 where no data.
    """
    from rasterio.io import MemoryFile
    from rasterio.enums import Resampling

    H, W = valid.shape
    if isinstance(probs, list):
        probs = probs.pop()
    probs = np.ascontiguousarray(probs, dtype="float32")
    with MemoryFile() as memfile:
        with memfile.open(driver="GTiff", height=probs.shape[1], width=probs.shape[2], count=4,
                          dtype="float32") as ds:
            ds.write(probs)
            del probs           # the dataset holds them now

            def band(i):
                return ds.read(i + 1, out_shape=(H, W), resampling=Resampling.bilinear)

            clear = band(0)
            shadow = band(3) > clear
            del clear
            conf = band(1)
            thin = band(2)
            thick = conf >= thin
            conf += thin            # the cloud confidence, thick plus thin, in float32 as probs_to_cloud_confidence
            del thin

    clm = np.ones((H, W), dtype="uint8")
    clm[shadow] = 4
    del shadow
    cloud = conf >= cloud_threshold
    clm[cloud] = 3
    np.logical_and(cloud, thick, out=thick)
    clm[thick] = 2
    del cloud, thick
    clm[~valid] = 0

    conf[~valid] = 0.0
    com = np.empty((H, W), dtype="uint16")
    for r0 in range(0, H, COM_ROWS):
        com[r0:r0 + COM_ROWS] = np.clip(conf[r0:r0 + COM_ROWS] * 10000, 0, 10000).astype("uint16")
    return clm, com


def _strip_incompatible_metadata(profile):
    """
    reference_profile is copied from the source 3-band RGB product tif,
    which carries RGB-specific tags (photometric interpretation, color
    interpretation) that become invalid once repurposed for a single-band
    output. Left in place, some tools (SNAP, some QGIS backends) fail to
    open the resulting file with a parser error, since a 1-band raster
    claiming RGB photometric interpretation is an internally inconsistent
    GeoTIFF header. GDAL itself is often lenient about this and opens it
    anyway, which is why the issue doesn't show up in every tool.
    """
    profile = profile.copy()
    for key in ("photometric", "colorinterp"):
        profile.pop(key, None)
    return profile


def save_clm_output(out_path, clm_mask, reference_profile):
    """
    Cloud mask, IRIDE enrichment naming convention: <SCENE>.CLM.tif

    NOTE: clm_mask passed in here must already be in the OUTPUT encoding
    (0=nodata, 1=clear, 2=thick cloud, 3=thin cloud, 4=cloud shadow) -
    i.e. the model's native 0-3 classes shifted +1, with nodata pixels
    set to 0. This shift happens in process_l1c.py, not in this function.
    """
    profile = _strip_incompatible_metadata(reference_profile)
    profile.update({
        "driver": "GTiff",
        "height": clm_mask.shape[0],
        "width": clm_mask.shape[1],
        "count": 1,
        "dtype": "uint8",
        "compress": "lzw",
    })
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(clm_mask.astype("uint8"), 1)
        dst.set_band_description(
            1, "0_nodata_1_clear_2_thick_cloud_3_thin_cloud_4_shadow"
        )


def save_com_uint16(out_path, com, reference_profile):
    """
    The COM as full_resolution_cloud_layers gives it (uint16, cloud confidence x 10000), written as save_com_output
    writes it.
    """
    profile = _strip_incompatible_metadata(reference_profile)
    profile.update({
        "driver": "GTiff",
        "height": com.shape[0],
        "width": com.shape[1],
        "count": 1,
        "dtype": "uint16",
        "compress": "lzw",
    })
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(com.astype("uint16", copy=False), 1)
        dst.set_band_description(1, "cloud_confidence_x10000")


def save_com_output(out_path, cloud_conf, reference_profile):
    """
    Cloud confidence map, IRIDE enrichment naming convention: <SCENE>.COM.tif

    Encoding: uint16, scaled x10000 (0-10000 representing confidence 0.0-1.0).
    """
    profile = _strip_incompatible_metadata(reference_profile)
    conf_uint16 = np.clip(cloud_conf * 10000, 0, 10000).astype("uint16")
    profile.update({
        "driver": "GTiff",
        "height": cloud_conf.shape[0],
        "width": cloud_conf.shape[1],
        "count": 1,
        "dtype": "uint16",
        "compress": "lzw",
    })
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(conf_uint16, 1)
        dst.set_band_description(1, "cloud_confidence_x10000")