from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from indoria.baselines.preprocessing import braai_alert, braai_m7_triplet, deepstreaks_vgg6_tensor

ROOT = Path(__file__).parents[2]


def test_synthetic_braai_triplet_has_frozen_order_normalization_and_padding():
    alert_path = ROOT / "data/fixtures/baselines/braai-synthetic-alert.json"
    triplet = braai_m7_triplet(braai_alert(alert_path))
    assert triplet.shape == (63, 63, 3)
    assert np.isfinite(triplet).all()
    # The 21x19 source controls are padded on bottom and right with 1e-9.
    assert np.all(triplet[21:, :, :] == 1e-9)
    assert np.all(triplet[:21, 19:, :] == 1e-9)
    # Nonzero source rows have unit L2 norm before padding.
    for channel in range(3):
        norms = np.linalg.norm(triplet[:21, :19, channel], axis=-1)
        assert np.allclose(norms[norms > 0], 1.0, atol=1e-7)


def test_braai_preprocessor_rejects_missing_and_oversized_stamps():
    alert = braai_alert(ROOT / "data/fixtures/baselines/braai-synthetic-alert.json")
    del alert["cutoutTemplate"]
    with pytest.raises(ValueError, match="Template"):
        braai_m7_triplet(alert)
    alert = braai_alert(ROOT / "data/fixtures/baselines/braai-synthetic-alert.json")
    import base64
    import gzip
    import io

    from astropy.io import fits

    buffer = io.BytesIO()
    fits.PrimaryHDU(np.zeros((64, 64), dtype=np.float32)).writeto(buffer)
    alert["cutoutScience"]["stampData"]["$binary"] = base64.b64encode(
        gzip.compress(buffer.getvalue(), mtime=0)
    ).decode("ascii")
    with pytest.raises(ValueError, match="Science"):
        braai_m7_triplet(alert)


def test_deepstreaks_synthetic_controls_match_grayscale_contract():
    path = ROOT / "data/fixtures/baselines/deepstreaks/short-line.png"
    tensor = deepstreaks_vgg6_tensor(path)
    assert tensor.shape == (144, 144, 1)
    assert tensor.dtype == np.float64
    assert tensor.min() == 0.0
    assert tensor.max() == 1.0
    assert np.isfinite(tensor).all()


def test_deepstreaks_bad_image_fails_instead_of_becoming_missing_input(tmp_path):
    path = tmp_path / "broken.png"
    path.write_text("not an image")
    with pytest.raises(OSError):
        deepstreaks_vgg6_tensor(path)
