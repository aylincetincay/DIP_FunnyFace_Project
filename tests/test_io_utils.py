import numpy as np

from io_utils import resize_to_working_resolution


def test_resize_downscales_large_image_preserving_aspect():
    img = np.zeros((1000, 2000, 3), dtype=np.uint8)
    out = resize_to_working_resolution(img, max_side=800)
    h, w = out.shape[:2]
    assert max(h, w) == 800
    assert abs((w / h) - (2000 / 1000)) < 0.01


def test_resize_leaves_small_image_untouched():
    img = np.zeros((300, 400, 3), dtype=np.uint8)
    out = resize_to_working_resolution(img, max_side=800)
    assert out.shape == img.shape
