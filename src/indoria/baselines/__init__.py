"""Framework-free contracts and provenance for isolated published ML baselines."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("indoria-survey")
except PackageNotFoundError:  # pragma: no cover - source checkout fallback
    __version__ = "0.1.0"

PLAN_ID = "phase-01"
PLAN_SHA256 = "3a6fb79cca699cd9023d757ad4112ca5b5685680e97d510cae9aad5e011b39fc"
