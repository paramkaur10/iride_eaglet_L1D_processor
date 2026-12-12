"""
colour_residual.py: Track C v2 residual colour correction for IRIDE Eaglet-2 L1D.

Loads the residual model package from models/colour_residual_eaglet2_fp32/ (same layout and
SHA256SUMS integrity check as models/clarity_eaglet2_fp32/):
    MODEL.md           architecture and validation scores
    config.json        tile, stride, max_log_delta, tta_flip, fold list
    run_residual.py    pure-PyTorch ResNet18 U-Net (no smp/timm/torch.jit)
    fold_0.pt..3.pt    weights_only=True float32 state dicts
    SHA256SUMS         SHA-256 of every file above

Every file is checked against SHA256SUMS at startup (ColourResidualModelError otherwise).
Folds are streamed one at a time during inference so memory stays bounded (~1.2 GiB peak on
2000 x 2000 10 m blocks) and zero weights remain resident during Clarity cloud masking.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from .inference import sha256_of

RESIDUAL_MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "colour_residual_eaglet2_fp32"


class ColourResidualModelError(Exception):
    """The colour residual model package is missing, incomplete, or fails SHA256SUMS."""


def check_residual_package(model_dir=RESIDUAL_MODEL_DIR):
    """Verify every file listed in SHA256SUMS inside model_dir. Returns {filename: sha256}."""
    model_dir = Path(model_dir)
    sums = model_dir / "SHA256SUMS"
    if not sums.is_file():
        raise ColourResidualModelError(
            f"no colour residual model package in {model_dir} (no SHA256SUMS there)"
        )
    listed = {}
    for line in sums.read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        name = name.lstrip("*")
        if Path(name).name != name:
            raise ColourResidualModelError(
                f"colour residual package in {model_dir}: SHA256SUMS lists {name}, not a file of the folder"
            )
        listed[name] = digest.lower()
    if not listed:
        raise ColourResidualModelError(f"colour residual package in {model_dir}: SHA256SUMS is empty")
    for name, digest in listed.items():
        path = model_dir / name
        if not path.is_file():
            raise ColourResidualModelError(f"colour residual package in {model_dir}: {name} is missing")
        if sha256_of(path) != digest:
            raise ColourResidualModelError(
                f"colour residual package in {model_dir}: {name} is not the delivered file "
                f"(its SHA-256 is not the one in SHA256SUMS)"
            )
    return listed


class ColourResidualModel:
    """Track C v2 4-fold residual chromaticity model, verified against SHA256SUMS."""

    def __init__(self, model_dir=RESIDUAL_MODEL_DIR, device="cpu"):
        self.model_dir = Path(model_dir)
        self.device = device
        self.checksums = check_residual_package(self.model_dir)

        cfg_path = self.model_dir / "config.json"
        if not cfg_path.is_file():
            raise ColourResidualModelError(f"colour residual package in {self.model_dir}: config.json missing")
        try:
            cfg = json.loads(cfg_path.read_text())
            self.name = str(cfg["name"])
            self.version = str(cfg["version"])
            self.tile = int(cfg.get("tile", 512))
            self.stride = int(cfg.get("stride", 384))
            self.max_log_delta = float(cfg.get("max_log_delta", 0.35))
            self.tta_flip = bool(cfg.get("tta_flip", True))
            models = list(cfg["models"])
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as e:
            raise ColourResidualModelError(f"invalid config.json in {self.model_dir}: {e}") from e

        if not models:
            raise ColourResidualModelError(f"config.json in {self.model_dir} lists no model folds")
        self.fold_paths = [self.model_dir / m for m in models]
        for p in self.fold_paths:
            if not p.is_file() or p.name not in self.checksums:
                raise ColourResidualModelError(
                    f"colour residual fold {p.name} missing or not listed in SHA256SUMS"
                )

        runner_path = self.model_dir / "run_residual.py"
        if not runner_path.is_file() or runner_path.name not in self.checksums:
            raise ColourResidualModelError(
                f"run_residual.py missing or not listed in SHA256SUMS in {self.model_dir}"
            )
        spec = importlib.util.spec_from_file_location("_colour_residual_runner", runner_path)
        if spec is None or spec.loader is None:
            raise ColourResidualModelError(f"cannot load {runner_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self._runner = mod

    def describe(self):
        return (
            f"{self.name} v{self.version} ({len(self.fold_paths)} folds, "
            f"tile {self.tile}, tta_flip={self.tta_flip})"
        )

    def predict_delta(self, block_means, amap, cc):
        """
        Compute zero-sum log-chromaticity residual delta (3, nby, nbx) float32 on the ~10 m block grid
        from strictly L1C-derived block_means (nby, nbx, 3) and around_map (nby, nbx).
        """
        e_bal = np.moveaxis(block_means / cc.balance, -1, 0)
        ok = np.isfinite(e_bal).all(0) & (np.nan_to_num(e_bal) > 0).all(0)
        p0 = np.zeros(e_bal.shape, dtype="float32")
        if ok.any():
            p0[:, ok] = cc.lut(block_means[ok], amap[ok]).T.astype("float32")
        return self._runner.predict_ensemble(
            self.fold_paths,
            e_bal.astype("float32"),
            p0,
            amap.astype("float32"),
            ok,
            device=self.device,
            tile=self.tile,
            stride=self.stride,
            max_log_delta=self.max_log_delta,
            tta_flip=self.tta_flip,
        )

    @staticmethod
    def delta_at(delta, rows, cols, f):
        """Bilinearly interpolate delta (3, nby, nbx) at full-resolution pixel coordinates (rows, cols)."""
        coords = [(np.asarray(rows) + 0.5) / f - 0.5, (np.asarray(cols) + 0.5) / f - 0.5]
        d = np.column_stack([
            ndimage.map_coordinates(delta[b], coords, order=1, mode="nearest")
            for b in range(3)
        ])
        d -= d.mean(axis=1, keepdims=True)
        return d
