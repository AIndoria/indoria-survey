import json

from astropy import units as u
from astropy.time import Time

from indoria.benchmark import curate_object_aware as curation


class _IdentityWcs:
    @staticmethod
    def pixel_to_world_values(x, y):
        return x, y

    @staticmethod
    def world_to_pixel_values(ra, dec):
        return ra, dec


def test_anchor_screen_emits_json_boolean_for_astropy_time_span(monkeypatch, tmp_path):
    monkeypatch.setattr(
        curation,
        "_anchor_wcs",
        lambda _path: ({"synthetic": True}, _IdentityWcs(), (3072, 3080)),
    )
    base = Time("2018-01-01T00:00:00", scale="utc")
    times = [base + offset * u.min for offset in (0, 10, 20, 30)]
    center_x, center_y = (3080 - 1) / 2, (3072 - 1) / 2
    rows = [{"ra_deg": center_x, "dec_deg": center_y} for _ in times]

    result = curation._anchor_screen(tmp_path / "unused.fits", rows, times)

    assert result["inside_position_count"] == 4
    assert result["inside_span_minutes"] >= 20
    assert result["screen_passed"] is True
    assert type(result["screen_passed"]) is bool
    json.dumps(result, allow_nan=False)
