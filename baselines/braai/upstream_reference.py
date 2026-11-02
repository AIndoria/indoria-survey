"""Minimal frozen-notebook reference path (BRAAI upstream MIT license)."""

from __future__ import annotations

import base64
import gzip
import io
import json
from pathlib import Path

import numpy as np
from astropy.io import fits
from tensorflow.keras.utils import normalize as tf_norm


def make_triplet(path: Path) -> np.ndarray:
    alert = json.loads(path.read_text())
    cutout_dict = {}
    for cutout in ("science", "template", "difference"):
        item = alert[f"cutout{cutout.capitalize()}"]["stampData"]
        cutout_data = base64.b64decode(item["$binary"], validate=True)
        with gzip.open(io.BytesIO(cutout_data), "rb") as stream:  # noqa: SIM117 - Python 3.8 runtime
            with fits.open(io.BytesIO(stream.read())) as hdus:
                data = hdus[0].data
                cutout_dict[cutout] = np.nan_to_num(data)
                cutout_dict[cutout] = tf_norm(cutout_dict[cutout])
        shape = cutout_dict[cutout].shape
        if shape != (63, 63):
            cutout_dict[cutout] = np.pad(
                cutout_dict[cutout],
                [(0, 63 - shape[0]), (0, 63 - shape[1])],
                mode="constant",
                constant_values=1e-9,
            )
    triplet = np.zeros((63, 63, 3))
    triplet[:, :, 0] = cutout_dict["science"]
    triplet[:, :, 1] = cutout_dict["template"]
    triplet[:, :, 2] = cutout_dict["difference"]
    return triplet
