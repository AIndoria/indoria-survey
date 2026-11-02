"""Indoria's model-specific adapter preprocessing for VGG6 branches."""

import numpy as np
from PIL import Image, ImageOps


def prepare(path):
    with Image.open(path) as source:
        gray = ImageOps.grayscale(source)
        resampling = getattr(Image, "Resampling", Image).BILINEAR
        resized = gray.resize((144, 144), resampling)
        array = np.asarray(resized) / 255.0
    return np.expand_dims(array, axis=2)
