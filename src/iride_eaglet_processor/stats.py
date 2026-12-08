# stats.py

import numpy as np


def compute_cloud_stats(four_class_mask, valid_mask=None):
    """
    The cloud model's classes, in the processor's order (unshifted):
      0 = clear
      1 = thick cloud
      2 = thin cloud
      3 = cloud shadow

    Percentages here are computed over VALID pixels only (nodata excluded
    from the denominator). nodata_pct is computed separately, over the
    FULL scene, since it describes the scene's footprint rather than a
    class within it.
    """
    pixels = four_class_mask[valid_mask] if valid_mask is not None else four_class_mask.ravel()
    return cloud_stats_from_counts([int(np.count_nonzero(pixels == k)) for k in range(4)], four_class_mask.size)


def clm_class_counts(clm):
    """
    The pixels of each class of a CLM (as written: 0 no data, 1 clear, 2 thick cloud, 3 thin cloud, 4 cloud
    shadow), in the processor's order: [clear, thick cloud, thin cloud, cloud shadow]. No data is left out.
    """
    return [int(np.count_nonzero(clm == k)) for k in (1, 2, 3, 4)]


def cloud_stats_from_counts(class_counts, total_pixels):
    """
    The cloud statistics from the number of valid pixels of each class, [clear, thick cloud, thin cloud, cloud
    shadow] (clm_class_counts), and the number of pixels of the whole scene: the same dict as compute_cloud_stats,
    without holding a class map. Percentages over the valid pixels; nodata_pct over the whole scene.
    """
    clear_pixels, thick_cloud_pixels, thin_cloud_pixels, shadow_pixels = (int(c) for c in class_counts)
    total_pixels = int(total_pixels)
    valid_pixels = clear_pixels + thick_cloud_pixels + thin_cloud_pixels + shadow_pixels
    nodata_pixels = total_pixels - valid_pixels

    nodata_pct = 100.0 * nodata_pixels / total_pixels if total_pixels > 0 else float("nan")

    if valid_pixels == 0:
        return {
            "valid_pixels": 0,
            "nodata_pixels": nodata_pixels,
            "clear_pixels": 0,
            "thick_cloud_pixels": 0,
            "thin_cloud_pixels": 0,
            "shadow_pixels": 0,
            "cloud_pixels": 0,
            "nodata_pct": nodata_pct,
            "clear_pct": float("nan"),
            "thick_cloud_pct": float("nan"),
            "thin_cloud_pct": float("nan"),
            "shadow_pct": float("nan"),
            "cloud_pct": float("nan"),
        }

    cloud_pixels = thick_cloud_pixels + thin_cloud_pixels

    return {
        "valid_pixels": valid_pixels,
        "nodata_pixels": nodata_pixels,
        "clear_pixels": clear_pixels,
        "thick_cloud_pixels": thick_cloud_pixels,
        "thin_cloud_pixels": thin_cloud_pixels,
        "shadow_pixels": shadow_pixels,
        "cloud_pixels": cloud_pixels,
        "nodata_pct": nodata_pct,
        "clear_pct": 100.0 * clear_pixels / valid_pixels,
        "thick_cloud_pct": 100.0 * thick_cloud_pixels / valid_pixels,
        "thin_cloud_pct": 100.0 * thin_cloud_pixels / valid_pixels,
        "shadow_pct": 100.0 * shadow_pixels / valid_pixels,
        "cloud_pct": 100.0 * cloud_pixels / valid_pixels,
    }
