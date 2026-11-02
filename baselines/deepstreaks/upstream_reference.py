"""Inference/preprocessing subset from DeepStreaks eval.py (upstream MIT license)."""

import numpy as np
from PIL import Image, ImageOps


def prepare(path):
    data = np.zeros((1, 144, 144, 1))
    img = np.array(ImageOps.grayscale(Image.open(path)).resize((144, 144), Image.BILINEAR)) / 255.0
    img = np.expand_dims(img, 2)
    data[0, :] = img
    return data[0]
