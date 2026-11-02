from indoria.experiments.covariance import validate_centroid_covariance


def test_fixed_centroid_covariance_has_seeded_monte_carlo_evidence():
    result = validate_centroid_covariance(seed=77, repetitions=2, size=96)
    assert result["schema_name"] == "centroid_covariance_monte_carlo"
    assert len(result["cells"]) == 24
    assert all(cell["attempts"] == 2 for cell in result["cells"].values())
    assert all(
        cell["mean_model_covariance_pixel2"] is not None for cell in result["cells"].values()
    )
