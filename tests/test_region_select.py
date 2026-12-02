import pytest

from region_select import validate_points, points_from_clicks


def test_validate_points_reports_missing_in_order():
    missing = validate_points(["a", "b", "c"], {"a": (1, 1), "c": (2, 2)})
    assert missing == ["b"]


def test_validate_points_all_present():
    assert validate_points(["a"], {"a": (1, 1)}) == []


def test_points_from_clicks_builds_dict_in_order():
    points = points_from_clicks(["chin", "neck_base"], [(10, 20), (10, 80)])
    assert points == {"chin": (10.0, 20.0), "neck_base": (10.0, 80.0)}


def test_points_from_clicks_rejects_too_few_clicks():
    with pytest.raises(ValueError):
        points_from_clicks(["chin", "neck_base"], [(10, 20)])
