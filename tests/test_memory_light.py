# test_memory_light.py: 01.03 reads the image band by band and builds the CLM and COM one class probability at a
# time, to use less memory. The results must be exactly those of 01.02's whole-image steps (needs rasterio).
import json

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
from rasterio.transform import from_origin

from iride_eaglet_processor.footprint import get_valid_footprint
from iride_eaglet_processor.masks import (
    full_resolution_cloud_layers, probs_to_cloud_confidence, probs_to_four_class_map, save_com_output,
    save_com_uint16,
)
from iride_eaglet_processor.raster_reader import CalibrationError, read_downsampled, read_product
from iride_eaglet_processor.resampling import downsample_to_target_resolution, upsample_prob_stack
from iride_eaglet_processor.stats import clm_class_counts, cloud_stats_from_counts, compute_cloud_stats

PRODUCT_ID = "IME04_1CSP__RGB3_20261017T093952_20261017T093955_20261017T112249_04445_R037_O_A01"
GAINS = [(1.6e-05, -0.0006), (1.4e-05, 0.002), (1.87e-05, 0.0023)]


def make_product(tmp_path, gains=GAINS, gsd=1.93, shape=(611, 733)):
    """an L1C product folder: IMG_DATA/<ID>.tif (uint16, a no-data corner and some pixels with one band 0) and
    the STAC sidecar with the calibration"""
    root = tmp_path / PRODUCT_ID
    (root / "IMG_DATA").mkdir(parents=True)
    H, W = shape
    rs = np.random.default_rng(5)
    dn = rs.integers(1500, 42000, (3, H, W)).astype("uint16")
    dn[:, :40, :90] = 0                                   # no data
    dn[1, 300:303, 200:260] = 0                           # one band 0: still valid (the other two are not)
    with rasterio.open(root / "IMG_DATA" / f"{PRODUCT_ID}.tif", "w", driver="GTiff", width=W, height=H, count=3,
                       dtype="uint16", crs="EPSG:32633", transform=from_origin(500000, 4500000, gsd, gsd)) as dst:
        dst.write(dn)
    stac = {"id": PRODUCT_ID, "properties": {}, "assets": {"rgb": {
        "href": f"./IMG_DATA/{PRODUCT_ID}.tif",
        "bands": [{"eo:common_name": n, "raster:scale": g, "raster:offset": o}
                  for n, (g, o) in zip(("red", "green", "blue"), gains)]}}}
    json_path = root / f"{PRODUCT_ID}.json"
    json_path.write_text(json.dumps(stac))
    return root, json_path


@pytest.mark.parametrize("strip_rows", [512, 100, 7])
def test_band_by_band_reading_gives_the_01_02_image_and_footprint(tmp_path, logger, monkeypatch, strip_rows):
    import iride_eaglet_processor.raster_reader as reader
    monkeypatch.setattr(reader, "STRIP_ROWS", strip_rows)
    root, json_path = make_product(tmp_path)
    old = read_product(root, json_path, logger)                       # 01.02: the whole image, then the steps
    old_valid = get_valid_footprint(old["image"], nodata_value=0)
    old_inf = downsample_to_target_resolution(np.transpose(old["image"], (2, 0, 1)), src_res=old["resolution"],
                                              dst_res=5.0)
    new = read_downsampled(root, json_path, logger, 5.0)
    assert new["image_inf"].dtype == old_inf.dtype and new["image_inf"].shape == old_inf.shape
    np.testing.assert_array_equal(new["image_inf"], old_inf)
    np.testing.assert_array_equal(new["valid"], old_valid)
    assert new["shape"] == old["image"].shape[:2] and new["resolution"] == old["resolution"]
    assert new["calibration"] == old["calibration"] and new["tif_path"] == old["tif_path"]
    assert not new["valid"][:40, :90].any() and new["valid"][300:303, 200:260].all()
    band_lines = [m for m in logger.text("info") if m.startswith("Band ")]
    assert band_lines[:3] == band_lines[3:]            # the same min, max and no-data counts as read_product


def test_a_gain_that_is_not_a_number_is_refused_before_reading(tmp_path, logger):
    root, json_path = make_product(tmp_path, gains=[(float("nan"), 0.0), GAINS[1], GAINS[2]])
    with pytest.raises(CalibrationError, match="not a finite number"):
        read_downsampled(root, json_path, logger, 5.0)


def old_cloud_layers(probs, valid):
    """01.02: the four probabilities upsampled together, then the class map, the confidence and the COM"""
    H, W = valid.shape
    probs_full = upsample_prob_stack(probs, H, W)
    probs_full[:, ~valid] = 0.0
    probs_full[0, ~valid] = 1.0
    four_class = probs_to_four_class_map(probs_full)
    conf = probs_to_cloud_confidence(probs_full)
    four_class[~valid] = 0
    conf[~valid] = 0.0
    clm = (four_class.astype("uint16") + 1).astype("uint8")
    clm[~valid] = 0
    com = np.clip(conf * 10000, 0, 10000).astype("uint16")
    return clm, com, four_class


@pytest.mark.parametrize("shape, full", [((97, 131), (241, 330)), ((180, 150), (450, 377))])
def test_cloud_layers_one_probability_at_a_time_are_the_01_02_ones(shape, full, tmp_path):
    rs = np.random.default_rng(11)
    h, w = shape
    probs = rs.random((4, h, w)).astype("float32") ** 3
    probs[:, 10:30, 10:40] = [[[0.1]], [[0.3]], [[0.3]], [[0.3]]]        # a thick / thin tie, at 0.6 cloud
    probs[:, 40:60, 50:70] = [[[0.5]], [[0.25]], [[0.25]], [[0.0]]]      # exactly at the threshold
    probs /= probs.sum(0)
    probs[:, :8, :] = 0.0                                                 # not read by the model: clear
    probs[0, :8, :] = 1.0
    valid = np.ones(full, bool)
    valid[:25, :60] = False
    valid[200:205, :] = False

    old_clm, old_com, four_class = old_cloud_layers(probs, valid)
    clm, com = full_resolution_cloud_layers(probs, valid)
    handover = [probs.copy()]                                  # as process_l1c hands them over
    np.testing.assert_array_equal(full_resolution_cloud_layers(handover, valid)[0], clm)
    assert handover == []
    assert clm.dtype == np.uint8 and com.dtype == np.uint16
    np.testing.assert_array_equal(clm, old_clm)
    np.testing.assert_array_equal(com, old_com)
    assert set(np.unique(clm)) <= {0, 1, 2, 3, 4} and (clm == 2).any() and (clm == 3).any() and (clm == 4).any()

    # the statistics from the CLM's class counts are the 01.02 ones
    assert cloud_stats_from_counts(clm_class_counts(clm), clm.size) == compute_cloud_stats(four_class, valid)
    stats = cloud_stats_from_counts(clm_class_counts(clm), clm.size)
    assert stats["valid_pixels"] == int(valid.sum()) and stats["nodata_pixels"] == int((~valid).sum())
    assert stats["cloud_pixels"] == int(((clm == 2) | (clm == 3)).sum())

    # the COM file is the same whichever way it is written
    profile = dict(crs="EPSG:32633", transform=from_origin(500000, 4500000, 2.0, 2.0))
    conf = probs_to_cloud_confidence(upsample_prob_stack(probs, *full))
    conf[~valid] = 0.0
    save_com_output(tmp_path / "old.COM.tif", conf, profile)
    save_com_uint16(tmp_path / "new.COM.tif", com, profile)
    with rasterio.open(tmp_path / "old.COM.tif") as a, rasterio.open(tmp_path / "new.COM.tif") as b:
        np.testing.assert_array_equal(a.read(), b.read())
        assert a.profile == b.profile and a.descriptions == b.descriptions


def test_statistics_with_no_valid_pixel():
    stats = cloud_stats_from_counts([0, 0, 0, 0], 100)
    assert stats["valid_pixels"] == 0 and stats["nodata_pixels"] == 100 and stats["nodata_pct"] == 100.0
    assert np.isnan(stats["cloud_pct"])
