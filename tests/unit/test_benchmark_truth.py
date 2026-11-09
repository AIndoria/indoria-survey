import hashlib
import json
from datetime import UTC, datetime

import pytest

from indoria.benchmark.truth import (
    MPC_OBSCODES_DOCUMENTATION_URL,
    MPC_OBSCODES_URL,
    parse_skybot,
    parse_skybot_response,
    skybot_params,
)


def test_skybot_response_consumer_handles_empty_200_204_and_rejects_mismatch():
    assert parse_skybot_response(b"[]", "complete_empty_http_200") == []
    assert parse_skybot_response(None, "complete_empty_http_204") == []
    with pytest.raises(ValueError, match="actual nonempty JSON body"):
        parse_skybot_response(None, "complete_empty_http_200")
    with pytest.raises(ValueError, match="disagree"):
        parse_skybot_response(b"[]", "complete_nonempty")
    with pytest.raises(ValueError, match="no complete successful"):
        parse_skybot_response(b"[]", "request_failed")


def _i41_source_fixture() -> tuple[bytes, dict]:
    source_bytes = json.dumps(
        {
            "obscode": "I41",
            "longitude": "243.14022",
            "rhocosphi": "0.836322",
            "rhosinphi": "0.546875",
            "name": "Palomar Mountain--ZTF",
            "updated_at": "Thu, 29 Oct 2026 17:20:08 GMT",
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode()
    evidence = {
        "schema_name": "phase03_authoritative_observatory_source",
        "schema_version": 1,
        "source_uri": MPC_OBSCODES_URL,
        "source_documentation_uri": MPC_OBSCODES_DOCUMENTATION_URL,
        "request_method": "GET",
        "request_body": {"obscode": "I41"},
        "request_started_at_utc": "2026-11-06T00:00:00Z",
        "retrieved_at_utc": "2026-11-06T00:00:01Z",
        "response_url": MPC_OBSCODES_URL,
        "response_status": 200,
        "response_headers": {
            "content-type": "application/json",
            "content-length": str(len(source_bytes)),
        },
        "media_type": "application/json",
        "sha256": hashlib.sha256(source_bytes).hexdigest(),
        "size_bytes": len(source_bytes),
    }
    return source_bytes, evidence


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


def test_cadence_first_may_use_its_explicit_ten_degree_bound_without_raising_default():
    timestamp = datetime(2018, 1, 1, tzinfo=UTC)
    wide = skybot_params(timestamp, 1, 1, 9.5, maximum_radius_deg=10.0)
    assert float(dict(wide)["SR"]) == pytest.approx(9.5)
    with pytest.raises(ValueError, match="bounded cone radius"):
        skybot_params(timestamp, 1, 1, 2.01)
    with pytest.raises(ValueError, match="bounded cone radius"):
        skybot_params(timestamp, 1, 1, 10.01, maximum_radius_deg=10.0)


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

    source_bytes, source_evidence = _i41_source_fixture()

    body = json.dumps(
        {
            "result": "Center-site name: Palomar Mountain--ZTF\nCenter geodetic : 243.1402, 33.3572755, 1.66552 {E-lon(deg),Lat(deg),Alt(km)}"
        }
    ).encode()
    verified = verify_horizons_observer(
        body, source_bytes=source_bytes, source_evidence=source_evidence
    )
    assert verified["altitude_km"] == 1.66552
    assert verified["authoritative_source"]["source_sha256"] == source_evidence["sha256"]
    assert verified["authoritative_source"]["source_size_bytes"] == len(source_bytes)
    assert verified["original_i41_constants"] == {
        "longitude_east_deg": 243.14022,
        "rho_cos_phi": 0.836322,
        "rho_sin_phi": 0.546875,
    }
    assert abs(verified["comparison"]["rho_cos_delta"]) < verified["tolerances"]["rho_component"]
    bad = json.dumps(
        {
            "result": "Center-site name: Palomar Observatory\nCenter geodetic : 243.1402, 33.3572755, 1.66552 {E-lon(deg),Lat(deg),Alt(km)}"
        }
    ).encode()
    with pytest.raises(ValueError):
        verify_horizons_observer(bad, source_bytes=source_bytes, source_evidence=source_evidence)


def test_horizons_site_verification_requires_hash_checked_source_bytes():
    from indoria.benchmark.truth import verify_horizons_observer

    body = json.dumps(
        {
            "result": "Center-site name: Palomar Mountain--ZTF\nCenter geodetic : 243.1402, 33.3572755, 1.66552 {E-lon(deg),Lat(deg),Alt(km)}"
        }
    ).encode()
    source_bytes, evidence = _i41_source_fixture()
    with pytest.raises(TypeError):
        verify_horizons_observer(body)
    tampered = {**evidence, "sha256": "0" * 64}
    with pytest.raises(ValueError, match="source identity"):
        verify_horizons_observer(body, source_bytes=source_bytes, source_evidence=tampered)


def test_persisted_i41_provenance_rechecks_source_and_horizons_bytes(tmp_path):
    from indoria.benchmark.truth import (
        HORIZONS_URL,
        MPC_OBSCODES_PATH,
        verify_horizons_observer,
        verify_i41_truth_provenance,
    )

    source_bytes, evidence = _i41_source_fixture()
    source_path = tmp_path / MPC_OBSCODES_PATH
    source_path.parent.mkdir(parents=True)
    source_path.write_bytes(source_bytes)
    body = json.dumps(
        {
            "result": "Center-site name: Palomar Mountain--ZTF\nCenter geodetic : 243.1402, 33.3572755, 1.66552 {E-lon(deg),Lat(deg),Alt(km)}"
        }
    ).encode()
    horizons_path = tmp_path / "runs/horizons.json"
    horizons_path.parent.mkdir(parents=True)
    horizons_path.write_bytes(body)
    observer = verify_horizons_observer(body, source_bytes=source_bytes, source_evidence=evidence)
    truth = {
        "observer_metadata": observer,
        "sources": [
            {
                "request_url": HORIZONS_URL,
                "artifact": {
                    "path": "runs/horizons.json",
                    "sha256": hashlib.sha256(body).hexdigest(),
                    "size_bytes": len(body),
                    "kind": "horizons_response",
                    "media_type": "application/json",
                },
            }
        ],
    }

    verify_i41_truth_provenance(tmp_path, truth)
    source_path.write_bytes(source_bytes + b"changed")
    with pytest.raises(ValueError, match="artifact integrity"):
        verify_i41_truth_provenance(tmp_path, truth)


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
    assert row["time_utc"] == "2018-08-03T07:37:25.000Z"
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


def test_horizons_tlist_and_parser_preserve_leap_second_instants():
    from astropy.time import Time

    from indoria.benchmark.truth import horizons_params, parse_horizons_ephemeris

    requested = [
        Time("2016-12-31T23:59:60.000", format="isot", scale="utc"),
        Time("2017-01-01T00:00:00.000", format="isot", scale="utc"),
    ]
    params = dict(horizons_params(12345, requested))
    assert "'2016-Dec-31 23:59:60.000'" in params["TLIST"]
    assert "'2017-Jan-01 00:00:00.000'" in params["TLIST"]
    body = json.dumps(
        {
            "result": (
                "Target body name: 12345 (test)\n$$SOE\n"
                "2016-Dec-31 23:59:60.000 m 1 2 19 0.1 0.1 0.1 0.2 0.1 20 0.1\n"
                "2017-Jan-01 00:00:00.000 m 1.1 2 19 0.1 0.1 0.1 0.2 0.1 20 0.1\n"
                "$$EOE"
            )
        }
    ).encode()
    rows = parse_horizons_ephemeris(body, expected_number=12345, requested_utc=requested)
    assert rows[0]["time_utc"] == "2016-12-31T23:59:60.000Z"
    from indoria.benchmark.schemas import _utc

    _utc(rows[0]["time_utc"])


def test_i41_source_snapshot_requires_exact_record_and_identity():
    from indoria.benchmark.truth import parse_i41_observatory_source

    source_bytes, evidence = _i41_source_fixture()
    record = parse_i41_observatory_source(source_bytes, evidence)
    assert record["record"]["longitude_east_deg"] == 243.14022
    assert record["record"]["rho_cos_phi"] == 0.836322
    assert record["source_evidence"]["source_sha256"] == hashlib.sha256(source_bytes).hexdigest()
    bad_request = {**evidence, "request_body": {"obscode": "000"}}
    with pytest.raises(ValueError, match="source identity"):
        parse_i41_observatory_source(source_bytes, bad_request)
    bad_source = source_bytes.replace(b'"obscode":"I41"', b'"obscode":"000"')
    bad_source_evidence = {
        **evidence,
        "sha256": hashlib.sha256(bad_source).hexdigest(),
        "size_bytes": len(bad_source),
        "response_headers": {
            **evidence["response_headers"],
            "content-length": str(len(bad_source)),
        },
    }
    with pytest.raises(ValueError, match="source record"):
        parse_i41_observatory_source(bad_source, bad_source_evidence)
    with pytest.raises(ValueError, match="source evidence is missing"):
        parse_i41_observatory_source(source_bytes, None)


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
