import numpy as np
import cv2

from warp_core import (
    apply_displacement, gaussian_falloff, horizontal_window, linear_remap_band, blend_vertical_bands,
    jacobian_determinant, limit_foldover,
)


def _ramp_image(h=100, w=100):
    row_values = np.arange(h, dtype=np.uint8).reshape(h, 1)
    return np.tile(row_values, (1, w))


def test_identity_displacement_is_a_noop():
    img = _ramp_image()
    h, w = img.shape
    zero = np.zeros((h, w), dtype=np.float32)
    out = apply_displacement(img, zero, zero)
    assert np.array_equal(out, img)


def test_constant_translation_shifts_content():
    img = _ramp_image(h=50, w=50)
    h, w = img.shape
    dy = np.full((h, w), -5.0, dtype=np.float32)
    dx = np.zeros((h, w), dtype=np.float32)
    out = apply_displacement(img, dx, dy, interpolation=cv2.INTER_NEAREST)
    assert np.array_equal(out[10, :], img[5, :])
    assert np.array_equal(out[40, :], img[35, :])


def test_gaussian_falloff_bounds_and_peak():
    weight = gaussian_falloff(h=61, w=61, center=(30, 30), radius=20)
    assert weight.shape == (61, 61)
    assert np.isclose(weight[30, 30], 1.0, atol=1e-6)
    assert weight.min() >= 0.0 and weight.max() <= 1.0 + 1e-6
    assert weight[30, 35] > weight[30, 50]


def test_horizontal_window_is_flat_on_top_and_tapers_outside():
    weight = horizontal_window(h=50, w=200, center_x=100, half_width=30, feather=20)
    assert weight.shape == (50, 200)
    assert np.allclose(weight[:, 100 - 30:100 + 30 + 1], 1.0, atol=1e-6)
    assert np.isclose(weight[0, 100], 1.0, atol=1e-6)
    assert np.isclose(weight[49, 100], 1.0, atol=1e-6)
    assert np.isclose(weight[0, 100 + 30 + 20], 0.0, atol=1e-6)
    assert weight[0, 100 + 40] < 1.0


def _find_line_centers(image, w):
    rows = sorted(np.where(image[:, w // 2] > 200)[0])
    clusters, current = [], [rows[0]]
    for r in rows[1:]:
        if r - current[-1] <= 1:
            current.append(r)
        else:
            clusters.append(current)
            current = [r]
    clusters.append(current)
    return [float(np.mean(c)) for c in clusters]


def test_linear_remap_band_stretches_a_shorter_source_into_a_longer_output():
    h, w = 200, 10
    img = np.zeros((h, w), dtype=np.uint8)
    img[60, :] = 255

    dy = linear_remap_band(h, w, src_start=50, src_end=70, dst_start=50, dst_end=90)
    dx = np.zeros_like(dy)
    out = apply_displacement(img, dx, dy, interpolation=cv2.INTER_NEAREST, border_mode=cv2.BORDER_CONSTANT)

    centers = _find_line_centers(out, w)
    assert len(centers) == 1
    assert abs(centers[0] - 70) <= 1


def test_linear_remap_band_pure_translation_when_lengths_match():
    h, w = 200, 10
    dy = linear_remap_band(h, w, src_start=100, src_end=150, dst_start=120, dst_end=170)
    assert np.allclose(dy, -20.0, atol=1e-5)


def test_linear_remap_band_compresses_when_dst_is_shorter():
    h, w = 200, 10
    dy = linear_remap_band(h, w, src_start=0, src_end=100, dst_start=0, dst_end=80)
    for y in (20, 40, 60, 80):
        assert dy[y, 0] > 0.0
    assert np.isclose(dy[0, 0], 0.0, atol=1e-3)


def test_jacobian_is_one_for_identity_and_matches_a_uniform_stretch():
    zero = np.zeros((50, 50), dtype=np.float32)
    assert np.allclose(jacobian_determinant(zero, zero), 1.0)
    _, ys = np.meshgrid(np.arange(50, dtype=np.float32), np.arange(50, dtype=np.float32))
    assert np.allclose(jacobian_determinant(zero, 0.5 * ys), 1.5, atol=1e-4)


def test_limit_foldover_rescues_a_folding_field_and_leaves_a_safe_one_alone():
    h, w = 120, 120
    folding_dy = gaussian_falloff(h, w, center=(60, 60), radius=10) * -40.0
    zero = np.zeros((h, w), dtype=np.float32)
    assert jacobian_determinant(zero, folding_dy).min() < 0

    _, safe_dy, scale = limit_foldover(zero, folding_dy, min_det=0.2)
    assert 0.0 < scale < 1.0
    assert jacobian_determinant(zero, safe_dy).min() >= 0.2

    gentle_dy = gaussian_falloff(h, w, center=(60, 60), radius=60) * -5.0
    _, same_dy, scale = limit_foldover(zero, gentle_dy)
    assert scale == 1.0
    assert np.array_equal(same_dy, gentle_dy)


def test_blend_vertical_bands_is_field_above_or_below_far_from_boundary_and_mixes_between():
    h, w = 100, 10
    above = np.full((h, w), 5.0, dtype=np.float32)
    below = np.full((h, w), -5.0, dtype=np.float32)
    blended = blend_vertical_bands(h, w, boundary_y=50, field_above=above, field_below=below, transition=10)

    assert np.isclose(blended[20, 0], 5.0, atol=1e-5)
    assert np.isclose(blended[80, 0], -5.0, atol=1e-5)
    assert np.isclose(blended[50, 0], 0.0, atol=1e-5)
