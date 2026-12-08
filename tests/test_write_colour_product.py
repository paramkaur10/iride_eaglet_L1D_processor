# test_write_colour_product.py: the full-resolution writer on a small GeoTIFF (needs rasterio).
import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
from rasterio.transform import from_origin

from iride_eaglet_processor.colour_correction import (
    ColourCorrection, write_colour_product, encode, display_range, SATURATED_DN,
)

GAINS, OFFSETS = [1.6e-05, 1.4e-05, 1.87e-05], [-0.0006, 0.002, 0.0023]


@pytest.fixture
def l1c_tif(tmp_path):
    """a 3-band uint16 image, 0.92 m pixels (blocks do not fit evenly), with a no-data corner"""
    rs = np.random.default_rng(3)
    H, W = 700, 913
    dn = rs.integers(2000, 30000, (3, H, W)).astype("uint16")
    dn[:, :50, :120] = 0
    path = tmp_path / "IME03_1CSP__RGB3_TEST.tif"
    with rasterio.open(path, "w", driver="GTiff", width=W, height=H, count=3, dtype="uint16",
                       crs="EPSG:32633", transform=from_origin(500000, 4500000, 0.92, 0.92)) as dst:
        dst.write(dn)
    return path, dn


@pytest.mark.parametrize("method", ["LUT", "CLASS_MODEL", "HYBRID"])
def test_written_values_are_the_method_applied_per_pixel(tmp_path, aux_v4, l1c_tif, logger, method):
    path, dn = l1c_tif
    cc = ColourCorrection(aux_v4, method=method)
    out = tmp_path / f"out_{method}.L1D.tif"
    info = write_colour_product(path, GAINS, OFFSETS, out, cc, logger, tile=256, strip=100)
    assert out.exists() and not list(tmp_path.glob("*.part")) and not list(tmp_path.glob("*.tiles.tif"))
    with rasterio.open(out) as src:
        got = src.read()
        assert src.dtypes[0] == "uint16" and src.nodata == 0 and src.count == 3
        assert src.transform == from_origin(500000, 4500000, 0.92, 0.92)
        # a Cloud Optimized GeoTIFF, LZW, with internal overviews
        structure = src.tags(ns="IMAGE_STRUCTURE")
        assert structure.get("LAYOUT") == "COG" and structure.get("COMPRESSION") == "LZW"
        assert src.overviews(1) and src.block_shapes[0] == (512, 512)
        assert src.tags()["COLOUR_METHOD"] == method
    valid = (dn > 0).all(0)
    assert (got[:, ~valid] == 0).all() and (got[:, valid] > 0).all()
    assert info["valid_pixels"] == int(valid.sum()) and info["method"] == method
    counts = np.stack([np.bincount(got[b][valid], minlength=65536) for b in range(3)])
    assert info["rescale"] == display_range(counts) and info["saturated_pixels"] == 0

    # recompute a sample of pixels the slow way, with an independent vegetation-around map
    rr, cc_ = np.nonzero(valid)
    pick = np.random.default_rng(0).choice(len(rr), 3000, replace=False)
    rr, cc_ = rr[pick], cc_[pick]
    rho = dn[:, rr, cc_].T.astype("float64") * GAINS + OFFSETS
    around = None
    if cc.needs_around:
        f = cc.block_factor(0.92)
        H, W = dn.shape[1:]
        X = np.where(valid, dn * np.array(GAINS)[:, None, None] + np.array(OFFSETS)[:, None, None], 0.0)
        nby, nbx = -(-H // f), -(-W // f)
        Xp = np.pad(X, ((0, 0), (0, nby * f - H), (0, nbx * f - W)))
        vp = np.pad(valid, ((0, nby * f - H), (0, nbx * f - W)))
        cnt = vp.reshape(nby, f, nbx, f).sum((1, 3))
        blocks = np.where((cnt > 0.5 * f * f)[..., None],
                          np.moveaxis(Xp.reshape(3, nby, f, nbx, f).sum((2, 4)), 0, -1) / np.maximum(cnt, 1)[..., None],
                          np.nan)
        around = cc.around_at(cc.around_map(blocks), rr, cc_, f)
    expected = encode(cc.apply(rho, around))
    assert np.abs(got[:, rr, cc_].T.astype(int) - expected.astype(int)).max() <= 1      # float32 block sums


def test_saturated_pixels_are_written_white(tmp_path, aux_v4, l1c_tif, logger):
    """a pixel with DN 65535 in any band: its three bands at the highest of its three reflectances"""
    path, dn = l1c_tif
    dn = dn.copy()
    dn[0, 300:310, 400:420] = SATURATED_DN                        # band 1 only
    dn[:, 500:505, 600:610] = SATURATED_DN                        # all three bands
    with rasterio.open(path, "r+") as dst:
        dst.write(dn)
    out = tmp_path / "out.L1D.tif"
    info = write_colour_product(path, GAINS, OFFSETS, out, ColourCorrection(aux_v4), logger, tile=256, strip=100)
    with rasterio.open(out) as src:
        got = src.read()
    sat = (dn >= SATURATED_DN).any(0)
    assert info["saturated_pixels"] == int(sat.sum()) == 200 + 50
    rho = dn[:, sat].T.astype("float64") * GAINS + OFFSETS
    white = encode(np.repeat(rho.max(1, keepdims=True), 3, axis=1))
    np.testing.assert_array_equal(got[:, sat].T, white)
    assert (got[0, ~sat] != got[1, ~sat]).any()                   # the rest keeps its colour
    # the display range leaves the saturated pixels out
    valid = (dn > 0).all(0) & ~sat
    counts = np.stack([np.bincount(got[b][valid], minlength=65536) for b in range(3)])
    assert info["rescale"] == display_range(counts)


# ---- 01.03: the L1C's own clipping level, and the pink check -------------------------------------------------
from iride_eaglet_processor.colour_correction import (   # noqa: E402
    find_saturation_level, saturation_threshold, SATURATION_MARGIN, PINK_WARN_SHARE,
)

CEILING = 43000          # where the A02 products of November 2026 clip, about


class Unchanged:
    """a colour correction that leaves the reflectance as it is: the pink check sees the L1C's own colours"""
    needs_around, method, name, version = False, "LUT", "TEST_UNCHANGED", 4

    def apply(self, rho, around=None):
        return np.array(rho, dtype="float64", copy=True)


def write_tif(path, dn):
    with rasterio.open(path, "w", driver="GTiff", width=dn.shape[2], height=dn.shape[1], count=3, dtype="uint16",
                       crs="EPSG:32633", transform=from_origin(500000, 4500000, 0.92, 0.92)) as dst:
        dst.write(dn)


@pytest.fixture
def clipped_tif(tmp_path):
    """a background that is neither bright nor pink (every band below DN 30000, green below DN 17000), a cloud
    clipped at CEILING (three equal bands, a little noise), a cloud edge with one band only at the ceiling, and a
    bright cloud that is not clipped (its bands differ by the band gains)"""
    rs = np.random.default_rng(7)
    H, W = 400, 500
    dn = rs.integers(2000, 30000, (3, H, W)).astype("int64")
    dn[1] = np.minimum(dn[1], 17000)
    dn[:, :30, :60] = 0                                                       # no data
    dn[:, 100:140, 100:150] = CEILING + rs.integers(-120, 121, (3, 40, 50))   # clipped: 2000 pixels
    dn[:, 200:210, 100:130] = [[[42500]], [[30500]], [[31500]]]               # one band near the ceiling: 300
    dn[:, 300:320, 300:350] = [[[31000]], [[36000]], [[34000]]]               # bright, not clipped: 1000
    path = tmp_path / "IME07_1CSP__RGB3_CLIPPED.tif"
    write_tif(path, dn.astype("uint16"))
    return path, dn.astype("uint16")


def test_the_clipping_level_is_found_in_the_image(clipped_tif):
    path, dn = clipped_tif
    with rasterio.open(path) as src:
        level, n = find_saturation_level(src, strip=64)
    assert n == 2000                                       # the clipped cloud only: its three bands are equal
    hi = dn[:, 100:140, 100:150].max(0)
    assert level == int(np.median(hi)) or abs(level - np.median(hi)) <= 1
    assert saturation_threshold(level) == int(np.floor(level * (1 - SATURATION_MARGIN)))
    assert saturation_threshold(None) == SATURATED_DN


def test_pixels_at_the_clipping_level_are_written_white(tmp_path, aux_v4, clipped_tif, logger):
    path, dn = clipped_tif
    out = tmp_path / "out.L1D.tif"
    info = write_colour_product(path, GAINS, OFFSETS, out, ColourCorrection(aux_v4), logger, tile=128, strip=64)
    level, threshold = info["saturation_level"], info["saturation_threshold"]
    assert abs(level - CEILING) < 120 and threshold == int(np.floor(level * (1 - SATURATION_MARGIN)))
    assert info["saturation_equal_pixels"] == 2000
    sat = (dn >= threshold).any(0)
    assert info["saturated_pixels"] == int(sat.sum()) == 2000 + 300          # the clipped cloud and its edge
    with rasterio.open(out) as src:
        got = src.read()
        assert str(threshold) in src.tags()["SATURATED"]
    rho = dn[:, sat].T.astype("float64") * GAINS + OFFSETS
    np.testing.assert_array_equal(got[:, sat].T, encode(np.repeat(rho.max(1, keepdims=True), 3, axis=1)))
    bright = got[:, 300:320, 300:350]                                        # not clipped: keeps its colour
    assert (bright[0] != bright[1]).all()
    assert any(f"clips at DN {level}" in m for m in logger.text("info"))
    assert any(f"DN {threshold} or above" in m for m in logger.text("info"))


def test_no_clipping_level_leaves_only_65535(tmp_path, aux_v4, l1c_tif, logger):
    path, dn = l1c_tif                                     # every band below DN 30000: nothing to find
    info = write_colour_product(path, GAINS, OFFSETS, tmp_path / "out.L1D.tif", ColourCorrection(aux_v4), logger,
                                tile=256, strip=100)
    assert info["saturation_level"] is None and info["saturation_threshold"] == SATURATED_DN
    assert any("no clipping level" in m for m in logger.text("info"))


@pytest.mark.parametrize("rows, warned", [(40, True), (1, False)])
def test_bright_pink_pixels_are_counted_and_warned_about(tmp_path, clipped_tif, logger, rows, warned):
    """pink in the L1D (here the L1C's own colours) and not found saturated: counted; a warning above
    PINK_WARN_SHARE of the valid pixels"""
    path, dn = clipped_tif
    dn = dn.copy()
    dn[:, 50:50 + rows, 300:400] = [[[22000]], [[20000]], [[18000]]]     # green 0.28, red and blue above 1.05 x
    write_tif(path, dn)
    info = write_colour_product(path, GAINS, OFFSETS, tmp_path / "out.L1D.tif", Unchanged(), logger,
                                tile=128, strip=64)
    assert info["pink_pixels"] == rows * 100
    share = info["pink_pixels"] / info["valid_pixels"]
    assert (share > PINK_WARN_SHARE) == warned
    assert bool([m for m in logger.text("warning") if "pink" in m]) == warned
