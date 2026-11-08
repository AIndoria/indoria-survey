import pytest

from indoria.benchmark.discovery import DiscoveryContractError
from indoria.benchmark.ibe_corpus import _validate_campaign_budget


def _budget(
    *,
    horizons: int = 0,
    attempts: int = 258,
    response_bytes: int = 12295879,
    archive_product_bytes: int = 0,
):
    return {
        "logical_requests": {
            "sbdb": 2,
            "most": 128,
            "most_table": 0,
            "ibe": 128,
            "horizons": horizons,
        },
        "attempts_charged": attempts,
        "response_bytes_charged": response_bytes,
        "active_seconds_charged": 3383.2252226930577,
        "archive_product_bytes_charged": archive_product_bytes,
    }


def _later_ledger():
    return {
        "sbdb_requests": 2,
        "most_requests": 128,
        "most_table_requests": 0,
        "ibe_requests": 128,
        "horizons_requests": 5,
        "total_logical_requests": 263,
        "attempts": 263,
        "response_bytes": 12296609,
        "active_seconds": 3387.4028078910196,
        "archive_products": 0,
        "archive_product_bytes": 0,
    }


def test_ibe_corpus_accepts_its_original_campaign_budget_prefix():
    _validate_campaign_budget(_budget(), later_campaign_ledger=None)


def test_ibe_corpus_accepts_only_a_sealed_later_campaign_ledger():
    actual = _budget(horizons=5, attempts=263, response_bytes=12296609)
    actual["active_seconds_charged"] = 3387.4028078910196
    _validate_campaign_budget(actual, later_campaign_ledger=_later_ledger())


@pytest.mark.parametrize(
    "mutation",
    [
        lambda budget, ledger: budget["logical_requests"].__setitem__("horizons", 4),
        lambda budget, ledger: budget.__setitem__("attempts_charged", 264),
        lambda budget, ledger: budget.__setitem__("response_bytes_charged", 12296610),
        lambda budget, ledger: ledger.__setitem__("ibe_requests", 127),
        lambda budget, ledger: ledger.__setitem__("archive_product_bytes", 100),
    ],
)
def test_ibe_corpus_rejects_unsealed_or_mismatched_later_activity(mutation):
    budget = _budget(horizons=5, attempts=263, response_bytes=12296609)
    budget["active_seconds_charged"] = 3387.4028078910196
    ledger = _later_ledger()
    mutation(budget, ledger)
    with pytest.raises(DiscoveryContractError, match="ibe_corpus_campaign_budget_mismatch"):
        _validate_campaign_budget(budget, later_campaign_ledger=ledger)


def test_ibe_corpus_does_not_allow_unsealed_later_requests():
    with pytest.raises(DiscoveryContractError, match="ibe_corpus_campaign_budget_mismatch"):
        _validate_campaign_budget(
            _budget(horizons=5, attempts=263, response_bytes=12296609),
            later_campaign_ledger=None,
        )


def test_ibe_corpus_accepts_exact_sealed_source_and_product_suffix():
    ledger = {
        "sbdb_requests": 2,
        "most_requests": 128,
        "most_table_requests": 0,
        "ibe_requests": 128,
        "horizons_requests": 6,
        "total_logical_requests": 264,
        "attempts": 264,
        "response_bytes": 12311322,
        "active_seconds": 3400.064211458084,
        "archive_products": 1,
        "archive_product_bytes": 37872380,
    }
    budget = _budget(
        horizons=6,
        attempts=264,
        response_bytes=12311322,
        archive_product_bytes=37872380,
    )
    budget["active_seconds_charged"] = ledger["active_seconds"]
    _validate_campaign_budget(budget, later_campaign_ledger=ledger)
