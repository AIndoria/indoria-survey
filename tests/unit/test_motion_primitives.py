import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord

from indoria.motion.extract import Detection, mask_from_ztf_bits
from indoria.motion.link import fit_tracklet, tangent_xy


def test_ztf_mask_source_bits_allowed_bad_and_unknown_bits_masked():
    raw = np.array([[0, 2, 2048, 2050, 2051, 6141, 1 << 13]], dtype=np.uint16)
    mask, evidence = mask_from_ztf_bits(raw)
    assert mask.tolist() == [[False, False, False, False, True, True, True]]
    assert evidence["histogram"]["2050"] == 1
    assert evidence["per_bit"]["1"]["masked_pixels"] == 1
    assert evidence["per_bit"]["11"]["masked_pixels"] == 1
    assert evidence["unknown_bit_pixels"] == 1


def test_ztf_mask_rejects_non_integer_or_negative_values():
    with pytest.raises(ValueError):
        mask_from_ztf_bits(np.array([[1.0]]))


def test_tangent_plane_handles_ra_wrap_and_high_declination():
    xy = tangent_xy(np.array([359.999, 0.001]), np.array([80.0, 80.0]), 359.999, 80.0)
    assert xy[0] == pytest.approx([0, 0], abs=1e-8)
    assert xy[1, 0] == pytest.approx(1.25027, rel=1e-5)
    assert abs(xy[1, 1]) < 1e-3


def test_weighted_tracklet_fit_reconstructs_ra_wrap_motion():
    origin = SkyCoord(359.999, 80, unit="deg")
    covariance = ((0.25, 0.02), (0.02, 0.36))
    members = []
    for i, minute in enumerate((0, 10, 20, 30)):
        pos = origin.spherical_offsets_by(
            (minute * u.arcsec).to(u.deg), (0.2 * minute * u.arcsec).to(u.deg)
        )
        members.append(
            Detection(
                f"d{i}",
                f"e{i}",
                60000 + minute / 1440,
                pos.ra.deg,
                pos.dec.deg,
                covariance,
                0,
                0,
                100,
                1,
                100,
                2.5,
                1,
                0,
                (0.1, 0.1, 0),
            )
        )
    fit = fit_tracklet(members)
    assert fit.velocity_arcsec_min == pytest.approx((1.0, 0.2), abs=2e-6)
    assert fit.speed_arcsec_min == pytest.approx(np.hypot(1.0, 0.2), abs=2e-6)
    assert fit.chi2 < 1e-8
    assert fit.dof == 4
