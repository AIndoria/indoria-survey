import json
from datetime import UTC, datetime

import pytest

from indoria.benchmark.truth import parse_skybot, skybot_params


def test_skybot_standard_utc_scs_and_i41_parameters():
    params = skybot_params(datetime(2018, 8, 11, 6, 4, 1, tzinfo=UTC), 292.0, 12.0, 1.5)
    assert params[:5] == [
        ("-observer", "I41"),
        ("-objFilter", "100"),
        ("-refsys", "EQJ2000"),
        ("-output", "all"),
        ("-filter", "0"),
    ]
    assert dict(params)["TIME"] == "2018-08-11T06:04:01Z"
    assert dict(params)["RA"] == "292.0000000000"
    assert "EPOCH" not in dict(params) and "MAXREC" not in dict(params)
    assert dict(params)["-output"] == "all"


def test_skybot_sorts_numbered_asteroids_and_ignores_unNumbered():
    rows = [
        {"Num": "20", "Class": "Asteroid", "RA (hour)": "01 00 00", "DEC (deg)": "-2"},
        {"Num": "x", "Class": "Asteroid", "RA (hour)": "01 00 00", "DEC (deg)": "-2"},
        {"Num": "3", "Class": "Asteroid", "RA (hour)": "12:00:00", "DEC (deg)": "4"},
        {"Num": "1", "Class": "Comet", "RA (hour)": "01 00 00", "DEC (deg)": "0"},
    ]
    got = parse_skybot(json.dumps(rows).encode())
    assert [r["number"] for r in got] == [3, 20]
    assert got[0]["ra_deg"] == 180
    assert got[1]["ra_deg"] == 15


@pytest.mark.parametrize("body", [b"<html>failed</html>", b"not-json", b'{"error":"no"}', b"{}"])
def test_skybot_rejects_html_and_error_shapes(body):
    with pytest.raises((ValueError, TypeError)):
        parse_skybot(body)


def test_skybot_rejects_non_utc_and_invalid_cones():
    with pytest.raises(ValueError):
        skybot_params(datetime(2018, 1, 1), 1, 1, 1)
    with pytest.raises(ValueError):
        skybot_params(datetime(2018, 1, 1, tzinfo=UTC), 361, 1, 1)


def test_skybot_accepts_degree_field_and_orbital_subclass():
    rows = [{"Num": "8", "Class": "MBA", "RA (deg)": "123.5", "DEC (deg)": "-2"}]
    got = parse_skybot(json.dumps(rows).encode())
    assert got[0]["ra_deg"] == 123.5


def test_horizons_requests_exact_utc_instants_and_i41_site():
    from indoria.benchmark.truth import horizons_params

    params = dict(
        horizons_params(
            12345,
            [
                datetime(2018, 8, 11, 6, 4, 1, tzinfo=UTC),
                datetime(2018, 8, 11, 6, 4, 3, tzinfo=UTC),
            ],
        )
    )
    assert params["CENTER"] == "I41@399"
    assert params["QUANTITIES"] == "'1,9,36,37'"
    assert params["TLIST"] == ("'2018-Aug-11 06:04:01.000' '2018-Aug-11 06:04:03.000'")
    assert "\n" not in params["TLIST"]


def test_horizons_site_echo_must_match_i41_coordinates():
    from indoria.benchmark.truth import verify_horizons_observer

    body = json.dumps(
        {
            "result": "Center-site name: Palomar Mountain--ZTF\nCenter geodetic : 243.1402, 33.3572755, 1.66552 {E-lon(deg),Lat(deg),Alt(km)}"
        }
    ).encode()
    assert verify_horizons_observer(body)["altitude_km"] == 1.66552
    bad = json.dumps(
        {
            "result": "Center-site name: Palomar Observatory\nCenter geodetic : 243.1402, 33.3572755, 1.66552 {E-lon(deg),Lat(deg),Alt(km)}"
        }
    ).encode()
    with pytest.raises(ValueError):
        verify_horizons_observer(bad)


def test_skybot_actual_hms_and_dms_labels():
    rows = [
        {"Num": 42, "Class": "MB>Middle", "RA (hms)": "19 32 56.7411", "DEC (dms)": "+12 52 38.263"}
    ]
    got = parse_skybot(json.dumps(rows).encode())
    assert got[0]["number"] == 42
    assert abs(got[0]["ra_deg"] - 293.23642125) < 1e-6
    assert abs(got[0]["dec_deg"] - 12.8772953) < 1e-6


def test_horizons_ephemeris_units_missing_values_target_and_exact_time():
    from indoria.benchmark.truth import parse_horizons_ephemeris

    stamp = datetime(2018, 8, 3, 7, 37, 25, tzinfo=UTC)
    body = json.dumps(
        {
            "result": (
                "Target body name: 794844 (2007 RL145) {source: JPL#25}\n"
                "Center-site name: Palomar Mountain--ZTF\n"
                " Date__(UT)__HR:MN:SC.fff R.A._______(ICRF)_______DEC APmag S-brt "
                "RA_3sigma DEC_3sigma SMAA_3sig SMIA_3sig Theta Area_3sig\n"
                "$$SOE\n"
                "2018-Aug-03 07:37:25.000 m 293.444092980 14.697452015 n.a. "
                "19.216 n.a. 0.313 0.375 0.300 23.503 0.3538073\n"
                "$$EOE\n"
                "'RA_3sigma DEC_3sigma' = +/- 3 standard-deviations (sigmas). Units: ARCSECONDS"
            )
        }
    ).encode()
    row = parse_horizons_ephemeris(body, expected_number=794844, requested_utc=[stamp])[0]
    assert row["time_utc"] == "2018-08-03T07:37:25Z"
    assert row["ra_deg"] == 293.444092980
    assert row["predicted_v"] is None
    assert row["ra_3sigma_arcsec"] is None
    assert row["dec_3sigma_arcsec"] == 0.313
    assert row["ellipse_major_3sigma_arcsec"] == 0.375
    assert row["ellipse_minor_3sigma_arcsec"] == 0.3
    assert row["uncertainty_semantics"] == "formal_3sigma"
    wrong = body.replace(b"794844 (2007", b"794845 (2007")
    with pytest.raises(ValueError, match="target identity"):
        parse_horizons_ephemeris(wrong, expected_number=794844, requested_utc=[stamp])
    truncated = body.split(b"$$EOE")[0]
    with pytest.raises(ValueError):
        parse_horizons_ephemeris(truncated, expected_number=794844, requested_utc=[stamp])


def test_horizons_timestamp_mismatch_is_rejected():
    from indoria.benchmark.truth import parse_horizons_ephemeris

    body = json.dumps(
        {
            "result": (
                "Target body name: 12345 (test)\n$$SOE\n"
                "2018-Aug-03 07:37:26.000 m 293.4 14.6 19.0 0.3 0.3 0.3 0.4 0.3 20 0.3\n$$EOE"
            )
        }
    ).encode()
    with pytest.raises(ValueError, match="timestamp"):
        parse_horizons_ephemeris(
            body,
            expected_number=12345,
            requested_utc=[datetime(2018, 8, 3, 7, 37, 25, tzinfo=UTC)],
        )


@pytest.mark.parametrize("marker", ["r", "e", "t", "s", "*m", "Ct"])
def test_horizons_ephemeris_accepts_documented_observer_markers(marker):
    from indoria.benchmark.truth import parse_horizons_ephemeris

    stamp = datetime(2018, 8, 3, 7, 37, 25, tzinfo=UTC)
    body = json.dumps(
        {
            "result": (
                "Target body name: 12345 (test)\n$$SOE\n"
                f"2018-Aug-03 07:37:25.000 {marker} 293.4 14.6 19.0 0.3 "
                "0.3 0.3 0.4 0.3 20 0.3\n$$EOE"
            )
        }
    ).encode()

    row = parse_horizons_ephemeris(body, expected_number=12345, requested_utc=[stamp])[0]

    assert row["ra_deg"] == 293.4
    assert row["dec_deg"] == 14.6
