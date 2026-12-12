# test_colour_residual.py: Track C v2 package integrity, zero-sum delta, and write_colour_product integration.
# Needs the colour residual model package in models/ (models/README.md) and PyTorch; skipped without them.
import shutil

import numpy as np
import pytest

pytest.importorskip("torch")

from iride_eaglet_processor.colour_correction import (
    ColourCorrection, write_colour_product, encode, SATURATED_DN,
)
from iride_eaglet_processor.colour_residual import (
    ColourResidualModel, ColourResidualModelError, RESIDUAL_MODEL_DIR, check_residual_package,
)

pytestmark = pytest.mark.skipif(not (RESIDUAL_MODEL_DIR / "SHA256SUMS").is_file(),
                                reason="no colour residual model package in models/ (models/README.md)")

GAINS, OFFSETS = [1.6e-05, 1.4e-05, 1.87e-05], [-0.0006, 0.002, 0.0023]


def test_delivered_residual_package_passes_sha256_check():
    listed = check_residual_package(RESIDUAL_MODEL_DIR)
    assert (RESIDUAL_MODEL_DIR / "SHA256SUMS").is_file()
    for required in ("MODEL.md", "config.json", "run_residual.py",
                     "fold_0.pt", "fold_1.pt", "fold_2.pt", "fold_3.pt"):
        assert required in listed
    m = ColourResidualModel(RESIDUAL_MODEL_DIR, device="cpu")
    assert len(m.fold_paths) == 4 and m.max_log_delta == pytest.approx(0.35)


@pytest.mark.parametrize("tamper", ["missing_sums", "missing_file", "modified_file"])
def test_corrupted_residual_package_is_refused(tmp_path, tamper):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    for name in ("MODEL.md", "config.json", "run_residual.py", "SHA256SUMS"):
        shutil.copy2(RESIDUAL_MODEL_DIR / name, pkg / name)
    for k in range(4):
        (pkg / f"fold_{k}.pt").symlink_to(RESIDUAL_MODEL_DIR / f"fold_{k}.pt")

    if tamper == "missing_sums":
        (pkg / "SHA256SUMS").unlink()
    elif tamper == "missing_file":
        (pkg / "config.json").unlink()
    elif tamper == "modified_file":
        (pkg / "MODEL.md").write_text("tampered\n")

    with pytest.raises(ColourResidualModelError):
        check_residual_package(pkg)


def test_real_model_predict_delta_is_bounded_and_zero_sum(aux_v4):
    cc = ColourCorrection(aux_v4, method="LUT")
    m = ColourResidualModel(RESIDUAL_MODEL_DIR, device="cpu")
    m.tta_flip = False
    m.fold_paths = m.fold_paths[:1]

    tiny = np.full((6, 6, 3), 0.15, dtype="float64")
    amap_tiny = np.full((6, 6), 0.3, dtype="float64")
    d_tiny = m.predict_delta(tiny, amap_tiny, cc)
    assert d_tiny.shape == (3, 6, 6) and np.all(d_tiny == 0.0)

    rs = np.random.default_rng(19)
    blocks = rs.uniform(0.05, 0.35, (32, 40, 3))
    blocks[:4, :6, :] = np.nan
    amap = cc.around_map(blocks)
    delta = m.predict_delta(blocks, amap, cc)
    assert delta.shape == (3, 32, 40) and delta.dtype == np.float32
    assert np.isfinite(delta).all()
    assert np.abs(delta).max() <= m.max_log_delta + 1e-6
    assert np.abs(delta.sum(axis=0)).max() < 1e-5
    assert np.all(delta[:, :4, :6] == 0.0)


class _ConstResidual:
    """Fast deterministic residual model for writer integration tests."""

    def __init__(self, vec=(0.06, -0.09, 0.03)):
        self.vec = np.asarray(vec, dtype="float32")
        self.vec -= self.vec.mean()

    def describe(self):
        return "ConstResidual v1"

    def predict_delta(self, block_means, amap, cc):
        h, w = amap.shape
        out = np.broadcast_to(self.vec[:, None, None], (3, h, w)).copy()
        ok = np.isfinite(block_means).all(-1)
        out[:, ~ok] = 0.0
        return out

    delta_at = staticmethod(ColourResidualModel.delta_at)


def test_write_colour_product_applies_residual_on_lut_and_keeps_saturated_white(tmp_path, aux_v4, logger):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    rs = np.random.default_rng(21)
    H, W = 256, 320
    dn = rs.integers(3000, 28000, (3, H, W)).astype("uint16")
    dn[:, :20, :30] = 0
    dn[0, 120:130, 140:150] = SATURATED_DN
    tif = tmp_path / "scene.tif"
    with rasterio.open(tif, "w", driver="GTiff", width=W, height=H, count=3, dtype="uint16",
                       crs="EPSG:32633", transform=from_origin(500000, 4500000, 2.0, 2.0)) as dst:
        dst.write(dn)

    res = _ConstResidual((0.06, -0.09, 0.03))
    cc_lut = ColourCorrection(aux_v4, method="LUT")
    out_base = tmp_path / "base.tif"
    out_res = tmp_path / "res.tif"
    write_colour_product(tif, GAINS, OFFSETS, out_base, cc_lut, logger, tile=128, strip=100)
    info = write_colour_product(tif, GAINS, OFFSETS, out_res, cc_lut, logger, tile=128, strip=100, residual_model=res)

    assert info["method"] == "LUT" and info["residual_model"] == "ConstResidual v1"
    with rasterio.open(out_base) as s0, rasterio.open(out_res) as s1:
        g0, g1 = s0.read(), s1.read()
        assert s1.tags()["COLOUR_METHOD"] == "LUT"
        assert s1.tags()["COLOUR_RESIDUAL"] == "ConstResidual v1"

    valid = (dn > 0).all(0)
    sat = (dn >= SATURATED_DN).any(0)
    assert (g1[:, ~valid] == 0).all()
    np.testing.assert_array_equal(g1[:, sat], g0[:, sat])
    inner = np.zeros((H, W), bool)
    inner[50:100, 80:200] = True
    p0 = (g0[:, inner].astype("float64") - 1000.0) / 10000.0
    expected = encode((p0.T * np.exp(res.vec)).clip(min=0)).T
    assert np.abs(g1[:, inner].astype(int) - expected.astype(int)).max() <= 2

    cc_hyb = ColourCorrection(aux_v4, method="HYBRID")
    out_h0 = tmp_path / "h0.tif"
    out_h1 = tmp_path / "h1.tif"
    write_colour_product(tif, GAINS, OFFSETS, out_h0, cc_hyb, logger, tile=128, strip=100)
    info_h = write_colour_product(tif, GAINS, OFFSETS, out_h1, cc_hyb, logger, tile=128, strip=100, residual_model=res)
    assert info_h["residual_model"] is None
    with rasterio.open(out_h0) as a, rasterio.open(out_h1) as b:
        np.testing.assert_array_equal(a.read(), b.read())
