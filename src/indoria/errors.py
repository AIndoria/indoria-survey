class IndoriaError(Exception):
    """Expected operational error with a stable code."""

    code = "indoria_error"


class ArchiveError(IndoriaError):
    code = "archive_error"


class IntegrityError(IndoriaError):
    code = "integrity_error"


class OfflineError(IndoriaError):
    code = "offline_cache_miss"


class FitsError(IndoriaError):
    code = "fits_error"
