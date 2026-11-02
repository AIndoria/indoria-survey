"""Indoria adapter for frozen BRAAI d6_m7 inputs."""

from __future__ import annotations

import base64
import gzip
import io
import json
from pathlib import Path

import numpy as np
from astropy.io import fits


def triplet(path: Path) -> np.ndarray:
    alert = json.loads(path.read_text())
    planes = []
    for name in ("Science", "Template", "Difference"):
        stamp = alert[f"cutout{name}"]["stampData"]
        compressed = base64.b64decode(stamp["$binary"], validate=True)
        with gzip.GzipFile(fileobj=io.BytesIO(compressed), mode="rb") as stream:
            payload = stream.read()
        with fits.open(io.BytesIO(payload), memmap=False) as hdus:
            array = np.nan_to_num(np.asarray(hdus[0].data))
        if array.ndim != 2 or array.shape[0] > 63 or array.shape[1] > 63:
            raise ValueError(f"{name} cutout must be 2-D and no larger than 63x63")
        norm = np.linalg.norm(array, axis=-1, keepdims=True)
        norm[norm == 0] = 1
        array = array / norm
        if array.shape != (63, 63):
            array = np.pad(
                array,
                ((0, 63 - array.shape[0]), (0, 63 - array.shape[1])),
                mode="constant",
                constant_values=1e-9,
            )
        planes.append(array)
    return np.stack(planes, axis=-1)
