"""Comprehensive known-object model used ONLY after both arms are sealed.

Kinds cover numbered and provisional minor planets, comets and (for final candidate disposition
only) artificial objects. The model carries per-exposure predicted positions; how they are obtained
(ephemeris service, cone search) is the provider's concern and is injected through `TruthGate`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

KINDS = ("numbered_asteroid", "provisional_asteroid", "comet", "artificial")


@dataclass(frozen=True)
class KnownObject:
    key: str  # stable identity, e.g. "num:245948", "prov:2019 AB1", "comet:C/2020 F3"
    kind: str
    designation: str
    positions: dict  # exposure_id -> (ra_deg, dec_deg)
    v_mag: float | None = None
    source: str = "unspecified"
    sky_rate_arcsec_min: float | None = None
    uncertainty_arcsec: float | None = None

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown known-object kind {self.kind!r}")


@dataclass(frozen=True)
class WindowTruth:
    window_id: str
    objects: tuple[KnownObject, ...]
    exposure_times_tai_mjd: dict = field(default_factory=dict)
    # exposure_id -> bool per object key: object lies inside the usable quadrant footprint
    in_footprint: dict = field(default_factory=dict)
    sources_queried: tuple[str, ...] = ()
    # Never defaults to complete: only a provider that certified every required query may set it.
    coverage_complete: bool = False
    coverage_certificate: dict = field(default_factory=dict)
