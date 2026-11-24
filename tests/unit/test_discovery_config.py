import tomllib
from pathlib import Path

from indoria.discovery import linker
from indoria.discovery.config import FROZEN

TOML = tomllib.loads((Path(__file__).resolve().parents[2] / "configs/phase02/detect-link.toml").read_text())


def test_unchanged_scientific_values_equal_the_accepted_phase02_configuration():
    e, x = TOML["extraction"], FROZEN.extraction
    assert (x.threshold_sigma, x.min_area_px, x.deblend_thresholds, x.deblend_contrast) == (
        e["threshold_sigma"], e["min_area_px"], e["deblend_thresholds"], e["deblend_contrast"])
    assert (x.aperture_seeing_multiplier, x.minimum_snr, x.fwhm_seeing_ratio_min, x.fwhm_seeing_ratio_max, x.axis_ratio_max) == (
        e["aperture_seeing_multiplier"], e["minimum_snr"], e["fwhm_seeing_ratio_min"], e["fwhm_seeing_ratio_max"], e["axis_ratio_max"])
    s, y = TOML["stationary"], FROZEN.stationary
    assert (y.radius_arcsec, y.min_exposures, y.min_span_minutes, y.max_reduced_chi2) == (
        s["radius_arcsec"], s["min_exposures"], s["min_span_minutes"], s["max_reduced_chi2"])
    assert y.max_mahalanobis_squared == s["max_mahalanobis"] ** 2
    lk, k = TOML["linking"], FROZEN.linking
    for name in ("min_members", "min_span_minutes", "max_span_minutes", "min_speed_arcsec_min", "max_speed_arcsec_min",
                 "max_reduced_chi2", "max_mahalanobis", "max_residual_arcsec", "min_displacement_arcsec",
                 "min_displacement_sigma", "minimum_speed_snr", "maximum_missed_exposures", "minimum_seed_gap_minutes"):
        assert getattr(k, name) == lk[name], name
    assert TOML["covariance"]["global_scale"] == FROZEN.extraction.covariance_global_scale
    assert TOML["covariance"]["low_snr_inflation"] == FROZEN.extraction.low_snr_inflation


def test_linker_and_stationary_module_constants_equal_the_frozen_configuration():
    assert linker.TANGENT_DOMAIN_DEG == FROZEN.linking.tangent_domain_deg
    st = FROZEN.stationary
    assert (linker.STATIONARY_RADIUS_ARCSEC, linker.STATIONARY_TIE_ARCSEC, linker.STATIONARY_MIN_EXPOSURES,
            linker.STATIONARY_MIN_SPAN_MIN, linker.STATIONARY_MAX_REDUCED_CHI2, linker.STATIONARY_MAX_MAHALANOBIS_SQ) == (
        st.radius_arcsec, st.tie_arcsec, st.min_exposures, st.min_span_minutes, st.max_reduced_chi2, st.max_mahalanobis_squared)
    text = Path(linker.__file__).read_text()
    for literal in ("20 <= span_min <= 120", "3.5**2", "<= 1.5", "max(3.0, 5 * endpoint_sigma)", "speed_snr >= 5.0", "10 <= dt_min <= 120"):
        assert literal in text, literal


def test_config_identity_is_stable_and_changes_with_any_value():
    from dataclasses import replace

    from indoria.discovery.config import ExtractionConfig, FrozenBenchmarkConfig
    assert FROZEN.sha256() == FrozenBenchmarkConfig().sha256()
    assert replace(FROZEN, extraction=ExtractionConfig(clean=True)).sha256() != FROZEN.sha256()
