from __future__ import annotations

import pytest

from indoria.phase04.native import NativeRosterError, _root_path, connected_to_exposed_case


def test_exposed_component_exclusion_uses_either_night_or_field_edge():
    exposed_nights = {"2018-07-25"}
    exposed_fields = {726}
    assert connected_to_exposed_case(
        "2018-07-25", 900, exposed_nights=exposed_nights, exposed_fields=exposed_fields
    )
    assert connected_to_exposed_case(
        "2018-07-26", 726, exposed_nights=exposed_nights, exposed_fields=exposed_fields
    )
    assert not connected_to_exposed_case(
        "2018-07-26", 900, exposed_nights=exposed_nights, exposed_fields=exposed_fields
    )


def test_retained_artifact_paths_cannot_escape_workspace(tmp_path):
    assert _root_path(tmp_path, "inside.json") == tmp_path / "inside.json"
    with pytest.raises(NativeRosterError, match="path_escape"):
        _root_path(tmp_path, "../outside.json")
