import cv2
import numpy as np


def polygon_mask(h: int, w: int, points: list[tuple[float, float]]) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    pts = np.array(points, dtype=np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(mask, [pts], 1)
    return mask.astype(np.float32)


def circular_mask(h: int, w: int, center: tuple[float, float], radius: float) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (int(round(center[0])), int(round(center[1]))), int(round(radius)), 1, thickness=-1)
    return mask.astype(np.float32)


def feather_mask(mask: np.ndarray, blur_ksize: int = 21) -> np.ndarray:
    if blur_ksize % 2 == 0:
        blur_ksize += 1
    softened = cv2.GaussianBlur(mask.astype(np.float32), (blur_ksize, blur_ksize), 0)
    return np.clip(softened, 0.0, 1.0)


def blend(original: np.ndarray, modified: np.ndarray, mask: np.ndarray) -> np.ndarray:
    m = mask
    if original.ndim == 3 and m.ndim == 2:
        m = m[:, :, None]
    composite = modified.astype(np.float32) * m + original.astype(np.float32) * (1.0 - m)
    return np.clip(composite, 0, 255).astype(original.dtype)
