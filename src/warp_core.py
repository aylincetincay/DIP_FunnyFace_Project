import cv2
import numpy as np


def identity_grid(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return xs, ys


def apply_displacement(
    image: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    border_mode: int = cv2.BORDER_REPLICATE,
    interpolation: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    h, w = image.shape[:2]
    xs, ys = identity_grid(h, w)
    map_x = (xs + dx).astype(np.float32)
    map_y = (ys + dy).astype(np.float32)
    return cv2.remap(image, map_x, map_y, interpolation=interpolation, borderMode=border_mode)


def gaussian_falloff(h: int, w: int, center: tuple[float, float], radius: float) -> np.ndarray:
    xs, ys = identity_grid(h, w)
    cx, cy = center
    dist2 = (xs - cx) ** 2 + (ys - cy) ** 2
    sigma = max(radius / 2.0, 1e-6)
    weight = np.exp(-dist2 / (2 * sigma ** 2))
    return weight.astype(np.float32)


def horizontal_window(h: int, w: int, center_x: float, half_width: float, feather: float = 40.0) -> np.ndarray:
    xs, _ = identity_grid(h, w)
    dist = np.abs(xs - center_x)
    if feather <= 0:
        weight = (dist <= half_width).astype(np.float32)
    else:
        weight = 1.0 - np.clip((dist - half_width) / feather, 0.0, 1.0)
    return weight.astype(np.float32)


def linear_remap_band(h: int, w: int, src_start: float, src_end: float, dst_start: float, dst_end: float) -> np.ndarray:
    _, ys = identity_grid(h, w)
    src_len = src_end - src_start
    dst_len = dst_end - dst_start
    scale = src_len / dst_len
    source_y = src_start + (ys - dst_start) * scale
    return (source_y - ys).astype(np.float32)


def jacobian_determinant(dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    ddx_dy, ddx_dx = np.gradient(dx)
    ddy_dy, ddy_dx = np.gradient(dy)
    return ((1.0 + ddx_dx) * (1.0 + ddy_dy) - ddx_dy * ddy_dx).astype(np.float32)


def limit_foldover(
    dx: np.ndarray, dy: np.ndarray, min_det: float = 0.2, iterations: int = 12,
) -> tuple[np.ndarray, np.ndarray, float]:
    if jacobian_determinant(dx, dy).min() >= min_det:
        return dx, dy, 1.0
    lo, hi = 0.0, 1.0
    for _ in range(iterations):
        mid = (lo + hi) / 2.0
        if jacobian_determinant(dx * mid, dy * mid).min() >= min_det:
            lo = mid
        else:
            hi = mid
    return (dx * lo).astype(np.float32), (dy * lo).astype(np.float32), lo


def blend_vertical_bands(
    h: int, w: int, boundary_y: float, field_above: np.ndarray, field_below: np.ndarray, transition: float = 10.0,
) -> np.ndarray:
    _, ys = identity_grid(h, w)
    t = np.clip((ys - (boundary_y - transition / 2)) / max(transition, 1e-6), 0.0, 1.0)
    return (field_above * (1.0 - t) + field_below * t).astype(np.float32)
