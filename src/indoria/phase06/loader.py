from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from astropy.io import fits
from astropy.time import Time, TimeDelta
from astropy.wcs import WCS

from indoria.phase06.contracts import IsolationError, ProvenanceError, SchemaError, safe_file
from indoria.provenance.hashing import sha256_file

_PRODUCT_NAME = re.compile(
    r"^ztf_(?P<pid>[0-9]{14})_(?P<field>[0-9]{6})_(?P<filter>zg|zr|zi)_"
    r"c(?P<ccdid>[0-9]{2})_o_q(?P<qid>[1-4])_(?P<kind>sciimg|mskimg)\.fits$"
)
_FILTER_HEADER = {"zg": "ZTF_g", "zr": "ZTF_r", "zi": "ZTF_i"}


@dataclass(frozen=True)
class ProductHeader:
    path: str
    exposure_id: str
    sha256: str
    size_bytes: int
    product_identity: tuple[str, int, int, int, str]
    product_kind: str
    exposure_seconds: float
    shape_yx: tuple[int, int]
    start_utc: str
    start_tai_mjd: float
    midpoint_tai_mjd: float
    wcs: WCS
    wcs_fingerprint: tuple[Any, ...]
    header_cards: dict[str, Any]


def _filename_identity(path: Path) -> tuple[tuple[str, int, int, int, str], str]:
    match = _PRODUCT_NAME.fullmatch(path.name)
    if match is None:
        raise SchemaError("frozen ZTF product filename is malformed")
    groups = match.groupdict()
    return (
        (
            groups["pid"],
            int(groups["field"]),
            int(groups["ccdid"]),
            int(groups["qid"]),
            groups["filter"],
        ),
        "science" if groups["kind"] == "sciimg" else "mask",
    )


def _parse_header_time(header: fits.Header, label: str) -> Time:
    value = header.get(label)
    if value is None:
        raise ProvenanceError(f"product header lacks required {label} time")
    try:
        if label in {"OBSJD", "JD"}:
            return Time(float(value), format="jd", scale="utc")
        if label in {"OBSMJD", "MJD-OBS"}:
            return Time(float(value), format="mjd", scale="utc")
        text = str(value).strip().replace(" ", "T", 1)
        parsed = datetime.fromisoformat(text)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return Time(parsed, scale="utc")
    except (TypeError, ValueError, OverflowError) as error:
        raise ProvenanceError(f"product header {label} time is malformed") from error


def _fingerprint(wcs: WCS) -> tuple[Any, ...]:
    celestial = wcs.celestial
    matrix = tuple(float(value) for value in celestial.pixel_scale_matrix.ravel())
    world = celestial.wcs
    return (
        tuple(str(value).strip() for value in world.ctype),
        tuple(str(value).strip() for value in world.cunit),
        tuple(float(value) for value in world.crpix),
        tuple(float(value) for value in world.crval),
        matrix,
        (
            str(world.radesys).strip().upper(),
            float(world.equinox) if math.isfinite(float(world.equinox)) else None,
            float(world.lonpole) if math.isfinite(float(world.lonpole)) else None,
            float(world.latpole) if math.isfinite(float(world.latpole)) else None,
        ),
    )


def load_product_header(root: Path, record: dict[str, Any]) -> ProductHeader:
    """Verify a frozen file while reading FITS headers only; image arrays stay unopened."""

    required = {
        "path",
        "sha256",
        "size_bytes",
        "product_identity",
        "product_kind",
        "exposure_id",
        "window_id",
        "window_ordinal",
        "exposure_ordinal",
        "status",
    }
    if not isinstance(record, dict) or not required.issubset(record):
        raise SchemaError("frozen product descriptor is incomplete")
    if record.get("status") != "downloaded":
        raise ProvenanceError("frozen product is not a completed acquisition")
    path = safe_file(root, str(record["path"]))
    expected_identity_raw = record["product_identity"]
    if not isinstance(expected_identity_raw, list) or len(expected_identity_raw) != 5:
        raise SchemaError("frozen product identity has invalid width")
    expected_identity = (
        str(expected_identity_raw[0]),
        int(expected_identity_raw[1]),
        int(expected_identity_raw[2]),
        int(expected_identity_raw[3]),
        str(expected_identity_raw[4]),
    )
    filename_identity, filename_kind = _filename_identity(path)
    expected_kind = str(record["product_kind"])
    if filename_identity != expected_identity or filename_kind != expected_kind:
        raise ProvenanceError("frozen product filename does not match its identity record")
    digest, size = sha256_file(path)
    if digest != record["sha256"] or size != int(record["size_bytes"]):
        raise ProvenanceError("frozen product bytes do not match their exact-file digest")

    # No HDU .data access is made here. Header-only WCS/time provenance is enough
    # for Package 0 and avoids opening candidate pixels or deriving pixel outcomes.
    try:
        with fits.open(
            path,
            mode="readonly",
            memmap=True,
            lazy_load_hdus=True,
            do_not_scale_image_data=True,
            checksum=False,
        ) as hdus:
            if not hdus:
                raise SchemaError("FITS product contains no HDUs")
            header = hdus[0].header.copy()
    except (OSError, ValueError, TypeError) as error:
        raise ProvenanceError("frozen product FITS header is unreadable") from error

    if int(header.get("NAXIS", -1)) != 2:
        raise SchemaError("frozen product primary header is not a two-dimensional image")
    try:
        shape = (int(header["NAXIS2"]), int(header["NAXIS1"]))
        exposure_seconds = float(header["EXPTIME"])
        filter_header = str(header["FILTER"]).strip()
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise SchemaError("frozen product identity/time header is incomplete") from error
    try:
        ccdid = int(header["CCDID"]) if "CCDID" in header else None
        qid = int(header["QID"]) if "QID" in header else None
    except (TypeError, ValueError, OverflowError) as error:
        raise SchemaError("frozen product CCD/quadrant header is malformed") from error
    if (
        min(shape) <= 0
        or not math.isfinite(exposure_seconds)
        or not 0 < exposure_seconds <= 300
        or (ccdid is not None and ccdid != expected_identity[2])
        or (qid is not None and qid != expected_identity[3])
        or (expected_kind == "science" and (ccdid is None or qid is None))
        or filter_header != _FILTER_HEADER[expected_identity[4]]
    ):
        raise ProvenanceError("frozen product header identity or exposure duration mismatch")
    if "FIELD" in header and int(header["FIELD"]) != expected_identity[1]:
        raise ProvenanceError("frozen product FITS field does not match the product identity")

    start = _parse_header_time(header, "OBSJD")
    if "OBSMJD" in header:
        secondary = _parse_header_time(header, "OBSMJD")
        if abs(float((secondary.tai - start.tai).to_value("sec"))) > 0.1:
            raise ProvenanceError("frozen product numeric UTC clocks disagree")
    if "SHUTOPEN" in header:
        secondary = _parse_header_time(header, "SHUTOPEN")
        if abs(float((secondary.tai - start.tai).to_value("sec"))) > 5.0:
            raise ProvenanceError("frozen product shutter clock is inconsistent")
    midpoint = start + TimeDelta(exposure_seconds / 2.0, format="sec")
    try:
        wcs = WCS(header, relax=False).celestial
        if not wcs.has_celestial or len(wcs.wcs.ctype) != 2:
            raise ValueError("celestial WCS is missing")
        if tuple(str(value).strip() for value in wcs.wcs.ctype) != ("RA---TAN", "DEC--TAN"):
            raise ValueError("celestial WCS axis is missing")
        fingerprint = _fingerprint(wcs)
        if fingerprint[5][0] not in {"ICRS", ""}:
            raise ValueError("celestial WCS is not in the expected ICRS frame")
        if not all(
            math.isfinite(value) for value in fingerprint[2] + fingerprint[3] + fingerprint[4]
        ):
            raise ValueError("celestial WCS contains non-finite coordinates")
    except (ValueError, RuntimeError, TypeError) as error:
        raise ProvenanceError("frozen product celestial WCS is invalid") from error

    cards = {
        key: header.get(key)
        for key in (
            "OBSJD",
            "OBSMJD",
            "SHUTOPEN",
            "EXPTIME",
            "FILTER",
            "FIELD",
            "CCDID",
            "QID",
        )
    }
    return ProductHeader(
        path=str(record["path"]),
        exposure_id=str(record["exposure_id"]),
        sha256=digest,
        size_bytes=size,
        product_identity=expected_identity,
        product_kind=expected_kind,
        exposure_seconds=exposure_seconds,
        shape_yx=shape,
        start_utc=start.utc.isot + "Z",
        start_tai_mjd=float(start.tai.mjd),
        midpoint_tai_mjd=float(midpoint.tai.mjd),
        wcs=wcs,
        wcs_fingerprint=fingerprint,
        header_cards=cards,
    )


def verify_pair(science: ProductHeader, mask: ProductHeader) -> None:
    if science.product_identity != mask.product_identity:
        raise ProvenanceError("science and mask products do not share one exact identity")
    if science.product_kind != "science" or mask.product_kind != "mask":
        raise ProvenanceError("science/mask product roles are reversed or duplicated")
    if science.shape_yx != mask.shape_yx:
        raise ProvenanceError("science and mask image shapes differ")
    if abs(science.exposure_seconds - mask.exposure_seconds) > 1e-9:
        raise ProvenanceError("science and mask exposure durations differ")
    if abs(science.midpoint_tai_mjd - mask.midpoint_tai_mjd) * 86400 > 0.001:
        raise ProvenanceError("science and mask exposure midpoints differ")
    if science.wcs_fingerprint != mask.wcs_fingerprint:
        raise ProvenanceError("science and mask WCS headers differ")


def validate_no_links_or_escapes(root: Path, *, writable: bool) -> dict[str, int]:
    root = root.resolve(strict=True)
    inodes: set[tuple[int, int]] = set()
    files = 0
    bytes_total = 0
    for directory, dirs, names in __import__("os").walk(root, followlinks=False):
        dpath = Path(directory)
        if dpath.is_symlink():
            raise IsolationError("isolated tree contains a symlinked directory")
        for name in dirs + names:
            path = dpath / name
            if path.is_symlink():
                raise IsolationError("isolated tree contains a symlink")
            try:
                path.resolve(strict=True).relative_to(root)
            except (OSError, ValueError) as error:
                raise IsolationError("isolated tree path escapes its root") from error
            if path.is_file():
                stat = path.stat()
                if stat.st_nlink != 1:
                    raise IsolationError("isolated tree contains a hardlinked file")
                inode = (stat.st_dev, stat.st_ino)
                if inode in inodes:
                    raise IsolationError("isolated tree contains duplicate hardlinked paths")
                inodes.add(inode)
                files += 1
                bytes_total += stat.st_size
                if writable and not (stat.st_mode & 0o200):
                    raise IsolationError("output file is not writable")
                if not writable and (stat.st_mode & 0o222):
                    raise IsolationError("evidence file is writable")
            elif not path.is_dir():
                raise IsolationError("isolated tree contains a non-regular filesystem object")
    return {"files": files, "bytes": bytes_total}


def compare_member_to_product(member: dict[str, Any], product: ProductHeader) -> dict[str, Any]:
    if str(member["exposure_id"]) != product.exposure_id:
        raise ProvenanceError("member does not resolve to the exact exposure product")
    delta_seconds = abs(float(member["time_tai_mjd"]) - product.midpoint_tai_mjd) * 86400.0
    ra, dec = map(float, member["position_icrs_deg"])
    px, py = product.wcs.world_to_pixel_values(ra, dec)
    if (
        not math.isfinite(float(px))
        or not math.isfinite(float(py))
        or not (-0.5 <= float(px) < product.shape_yx[1] - 0.5)
        or not (-0.5 <= float(py) < product.shape_yx[0] - 0.5)
    ):
        raise ProvenanceError("frozen member position lies outside its exact product WCS")
    if delta_seconds > 0.001:
        raise ProvenanceError("frozen member TAI midpoint differs from the exact product clock")
    return {"member_pixel_zero_based": [float(px), float(py)], "time_delta_seconds": delta_seconds}
