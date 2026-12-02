import numpy as np

from mask_blend import polygon_mask, circular_mask, feather_mask, blend


def test_circular_mask_is_binary_and_centered():
    mask = circular_mask(h=100, w=100, center=(50, 50), radius=10)
    assert set(np.unique(mask)).issubset({0.0, 1.0})
    assert mask[50, 50] == 1.0
    assert mask[0, 0] == 0.0


def test_polygon_mask_fills_interior():
    square = [(10, 10), (40, 10), (40, 40), (10, 40)]
    mask = polygon_mask(h=50, w=50, points=square)
    assert mask[25, 25] == 1.0
    assert mask[5, 5] == 0.0


def test_feather_mask_softens_edges_but_keeps_range():
    mask = circular_mask(h=100, w=100, center=(50, 50), radius=10)
    soft = feather_mask(mask, blur_ksize=15)
    assert soft.min() >= 0.0 and soft.max() <= 1.0
    assert soft[50, 50] > 0.9
    assert soft[50, 61] > 0.0


def test_blend_respects_mask_weights():
    original = np.zeros((10, 10, 3), dtype=np.uint8)
    modified = np.full((10, 10, 3), 255, dtype=np.uint8)
    mask = np.zeros((10, 10), dtype=np.float32)
    mask[:, 5:] = 1.0

    out = blend(original, modified, mask)
    assert np.array_equal(out[:, :5], original[:, :5])
    assert np.array_equal(out[:, 5:], modified[:, 5:])
