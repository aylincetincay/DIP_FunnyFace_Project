FacePoints = dict[str, tuple[float, float]]


def validate_points(required_keys: list[str], points: FacePoints) -> list[str]:
    return [key for key in required_keys if key not in points]


def points_from_clicks(ordered_keys: list[str], clicks: list[tuple[float, float]]) -> FacePoints:
    if len(clicks) < len(ordered_keys):
        raise ValueError(f"expected {len(ordered_keys)} click(s), got {len(clicks)}")
    return {key: (float(x), float(y)) for key, (x, y) in zip(ordered_keys, clicks)}
