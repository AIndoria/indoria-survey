"""Baseline-specific tensor preparation helpers, intentionally framework free."""

from __future__ import annotations

import base64
import gzip
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from PIL import Image, ImageOps


def _cutout_bytes(value: Any) -> bytes:
    if isinstance(value, dict) and isinstance(value.get("$binary"), str):
        return base64.b64decode(value["$binary"], validate=True)
    if isinstance(value, str):
        return base64.b64decode(value, validate=True)
    raise ValueError("unsupported ZTF alert cutout encoding")


def braai_m7_triplet(alert: dict[str, Any]) -> np.ndarray:
    """Prepare the m7 science/template/difference tensor as in the frozen notebook."""
    planes: list[np.ndarray] = []
    for name in ("Science", "Template", "Difference"):
        try:
            compressed = _cutout_bytes(alert[f"cutout{name}"]["stampData"])
            with gzip.GzipFile(fileobj=io.BytesIO(compressed), mode="rb") as stream:
                fits_bytes = stream.read()
            with fits.open(io.BytesIO(fits_bytes), memmap=False, checksum=False) as hdus:
                values = np.asarray(hdus[0].data)
            if values.ndim != 2 or not values.size:
                raise ValueError(f"{name} stamp must be a nonempty 2-D image")
            values = np.nan_to_num(values)
            if values.shape[0] > 63 or values.shape[1] > 63:
                raise ValueError(f"{name} stamp exceeds 63x63 model input")
            # keras.utils.normalize(..., axis=-1) normalizes each row of this 2-D plane.
            norm = np.linalg.norm(values, axis=-1, keepdims=True)
            norm[norm == 0] = 1
            values = values / norm
            if values.shape != (63, 63):
                values = np.pad(
                    values,
                    ((0, 63 - values.shape[0]), (0, 63 - values.shape[1])),
                    mode="constant",
                    constant_values=1e-9,
                )
            planes.append(values)
        except (KeyError, OSError, ValueError, TypeError) as error:
            raise ValueError(f"invalid {name} alert stamp") from error
    triplet = np.stack(planes, axis=-1)
    if triplet.shape != (63, 63, 3) or not np.isfinite(triplet).all():
        raise ValueError("invalid BRAAI m7 tensor")
    return triplet


def braai_alert(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise TypeError("alert JSON root must be an object")
    return value


def deepstreaks_vgg6_tensor(path: Path) -> np.ndarray:
    """Prepare one image using eval.py's grayscale, bilinear, /255 transform."""
    with Image.open(path) as source:
        grayscale = ImageOps.grayscale(source)
        resampling = getattr(Image, "Resampling", Image).BILINEAR
        resized = grayscale.resize((144, 144), resampling)
        data = np.asarray(resized) / 255.0
    tensor = np.expand_dims(data, axis=2)
    if tensor.shape != (144, 144, 1) or not np.isfinite(tensor).all():
        raise ValueError("invalid DeepStreaks VGG6 tensor")
    return tensor
