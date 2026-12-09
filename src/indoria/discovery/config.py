"""Frozen configuration for the prospective discovery-pipeline repair benchmark.

Every scientific value below is copied unchanged from the demonstrated retrospective V4 prototype
(`exploratory/independent-audit-2026-11-23/exp3_pipeline_remedies_ablation.py` and `exp5_...`) or
from the accepted Phase-02 configuration (`configs/phase02/detect-link.toml`). Nothing is tuned.
The canonical-JSON SHA-256 of `FrozenBenchmarkConfig` is the configuration identity pinned by the
pre-execution freeze.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field

SCHEMA = "indoria-discovery-benchmark-config-v1"


@dataclass(frozen=True)
class RegistrationConfig:
    reference_exposure: str = "chronologically_first"
    background_mesh_px: int = 64  # sep.Background bw=bh, masked, applied to each native exposure
    interpolation_order: int = 3  # cubic spline (V4: scipy map_coordinates order=3)
    outside_footprint: str = "nan_and_flagged_bad"
    mask_interpolation_order: int = 0
    spline_crop_margin_px: int = 16  # implementation detail of tiling; response decays as 0.27**k
    # photometric scaling (V4 values; exposure ratio to the all-frame window median on bright pixels)
    scale_bright_min_adu: float = 500.0
    scale_bright_max_adu: float = 20000.0
    scale_ratio_min: float = 0.2
    scale_ratio_max: float = 5.0
    scale_min_bright_samples: int = 100  # V4 exp5 value (exp3 used 50 on 1024^2 crops)
    scale_lattice_stride_px: int = 4  # deterministic subsample of the reference grid (impl.)
    # reference coverage / masking (V4)
    min_reference_frames: int = 3  # leave-one-out reference needs >=3 finite frames per pixel
    bright_core_exclusion_adu: float = 15000.0  # all-frame window median above this is marked bad
    reference_statistic: str = "nanmedian_of_other_frames"
    # measured registration scatter (V4: max(0.2 arcsec, measured), Phase-02 measurement rule)
    scatter_floor_arcsec: float = 0.2
    scatter_max_arcsec: float = 0.5
    scatter_min_matches: int = 20
    scatter_match_radius_arcsec: float = 2.0
    scatter_min_peak_snr: float = 20.0


@dataclass(frozen=True)
class ExtractionConfig:
    background_mesh_px: int = 64
    threshold_sigma: float = 3.0
    min_area_px: int = 5
    filter_kernel: tuple[tuple[int, ...], ...] = ((1, 2, 1), (2, 4, 2), (1, 2, 1))
    filter_kernel_divisor: int = 16
    filter_type: str = "matched"
    deblend_thresholds: int = 32
    deblend_contrast: float = 0.005
    clean: bool = False  # V4: clean=True erases faint sources (sep 1.4.1 cpeak/thresh mismatch)
    routine_object_flag_mask: int = 1  # SEP_OBJ_MERGED is routine deblending, not fatal
    aperture_seeing_multiplier: float = 1.5
    minimum_snr: float = 5.0
    fwhm_seeing_ratio_min: float = 0.6
    fwhm_seeing_ratio_max: float = 3.0
    axis_ratio_max: float = 3.5
    centroid_window_radius_sigma: float = 3.0
    registration_floor_arcsec: float = 0.2
    covariance_global_scale: float = 1.0
    low_snr_inflation: bool = True


@dataclass(frozen=True)
class DipoleFilterConfig:
    # V4 code values (the V4 docstring says 0.5 for the negative lobe; the code uses 0.55).
    negative_lobe_fraction: float = 0.55
    reference_to_peak_ratio: float = 1.5
    negative_patch_half_px: int = 4
    peak_patch_half_px: int = 2


@dataclass(frozen=True)
class TilingConfig:
    core_target_px: int = 1024
    halo_px: int = 128
    core_edge_alignment_px: int = 64  # core edges are multiples of the background mesh
    ownership: str = "half_open_core_[x0,x1)x[y0,y1)_of_reference_grid"
    detections_numbered_after_reconciliation: bool = True
    max_detections_per_exposure: int = 100000  # whole quadrant (historical 20000 was per 1024^2 ROI)


@dataclass(frozen=True)
class StationaryConfig:
    radius_arcsec: float = 1.0
    tie_arcsec: float = 0.1
    min_exposures: int = 3
    min_span_minutes: float = 20.0
    max_reduced_chi2: float = 3.0
    max_mahalanobis_squared: float = 9.0
    max_center_offset_arcsec: float = 1.0


@dataclass(frozen=True)
class LinkingConfig:
    min_members: int = 4
    min_span_minutes: float = 20.0
    max_span_minutes: float = 120.0
    min_speed_arcsec_min: float = 0.3
    max_speed_arcsec_min: float = 30.0
    max_reduced_chi2: float = 3.0
    max_mahalanobis: float = 3.5
    max_residual_arcsec: float = 1.5
    min_displacement_arcsec: float = 3.0
    min_displacement_sigma: float = 5.0
    minimum_speed_snr: float = 5.0
    maximum_missed_exposures: int = 2
    minimum_seed_gap_minutes: float = 10.0
    tangent_domain_deg: float = 1.0  # repaired path; historical 0.25 deg central-crop guard
    seed_pairs: int = 200000
    active_hypotheses: int = 100000
    final_hypotheses: int = 10000
    linker_seconds: float = 600.0


@dataclass(frozen=True)
class ArmBConfig:
    min_usable_products: int = 4  # below this the window is ARM_B_UNAVAILABLE (typed, sealed, not a crash)
    required_status: int = 1
    wcs_tolerance_arcsec: float = 0.05  # difference-product WCS must match the science WCS within this
    wcs_check_lattice: int = 5  # 5 x 5 pixel lattice over the grid
    reference_proxy: str = "background_subtracted_science_image"  # frozen Arm-B proxy for the reference peak
    magzp_required: bool = False  # not used by the pipeline, so not an availability contract


@dataclass(frozen=True)
class ResourceBounds:
    window_wall_seconds: int = 3600
    window_peak_rss_gib: float = 8.0
    window_scratch_disk_gib: float = 4.0
    benchmark_total_wall_hours: float = 24.0
    workers: int = 1
    numerical_threads: int = 4


@dataclass(frozen=True)
class FrozenBenchmarkConfig:
    schema: str = SCHEMA
    registration: RegistrationConfig = field(default_factory=RegistrationConfig)
    extraction: ExtractionConfig = field(default_factory=ExtractionConfig)
    dipole: DipoleFilterConfig = field(default_factory=DipoleFilterConfig)
    tiling: TilingConfig = field(default_factory=TilingConfig)
    stationary: StationaryConfig = field(default_factory=StationaryConfig)
    linking: LinkingConfig = field(default_factory=LinkingConfig)
    arm_b: ArmBConfig = field(default_factory=ArmBConfig)
    resources: ResourceBounds = field(default_factory=ResourceBounds)

    def canonical_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))

    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode()).hexdigest()


FROZEN = FrozenBenchmarkConfig()
