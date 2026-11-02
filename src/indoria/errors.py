class IndoriaError(Exception):
    code = "indoria_error"
    exit_code = 1


class ConfigurationError(IndoriaError):
    code = "configuration_error"
    exit_code = 2


class SelectionError(IndoriaError):
    code = "selection_error"
    exit_code = 2


class ArchiveError(IndoriaError):
    code = "archive_error"
    exit_code = 3


class DeadlineError(ArchiveError):
    code = "deadline_exceeded"


class IntegrityError(IndoriaError):
    code = "integrity_error"
    exit_code = 4


class OfflineError(IndoriaError):
    code = "offline_cache_miss"
    exit_code = 4


class FitsError(IndoriaError):
    code = "fits_error"
    exit_code = 5


class CapacityError(FitsError):
    code = "capacity_exceeded"


class ReplayError(IndoriaError):
    code = "replay_error"
    exit_code = 5
