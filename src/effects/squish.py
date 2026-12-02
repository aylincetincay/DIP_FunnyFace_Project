import cv2
import numpy as np

from warp_core import apply_displacement, identity_grid, limit_foldover
from region_select import FacePoints, validate_points
from effects import EffectResult

REQUIRED_POINTS = ["face_top", "chin", "face_left", "face_right"]

_INNER_RADIUS = 0.5
_OUTER_RADIUS = 1.6


def _smooth_falloff(r: np.ndarray) -> np.ndarray:
    t = np.clip((r - _INNER_RADIUS) / (_OUTER_RADIUS - _INNER_RADIUS), 0.0, 1.0)
    return (1.0 - t * t * (3.0 - 2.0 * t)).astype(np.float32)


def apply_squish(
    image: np.ndarray,
    points: FacePoints,
    strength: float = 0.35,
    bulge: float = 1.0,
    anchor: float = -0.4,
) -> EffectResult:
    missing = validate_points(REQUIRED_POINTS, points)
    if missing:
        raise ValueError(f"Squished Face efekti için eksik nokta(lar): {missing}")

    top = np.array(points["face_top"], dtype=np.float32)
    chin = np.array(points["chin"], dtype=np.float32)
    axis = chin - top
    length = float(np.linalg.norm(axis))
    if length < 10:
        raise ValueError("face_top ile chin birbirine çok yakın")
    v_hat = axis / length
    u_hat = np.array([v_hat[1], -v_hat[0]], dtype=np.float32)
    center = (top + chin) / 2.0
    half_height = length / 2.0

    half_left = abs(float(np.dot(np.array(points["face_left"], dtype=np.float32) - center, u_hat)))
    half_right = abs(float(np.dot(np.array(points["face_right"], dtype=np.float32) - center, u_hat)))
    if min(half_left, half_right) < 5:
        raise ValueError("face_left / face_right yüzün orta hattına çok yakın")

    h, w = image.shape[:2]
    xs, ys = identity_grid(h, w)
    px, py = xs - center[0], ys - center[1]
    u = px * u_hat[0] + py * u_hat[1]
    v = px * v_hat[0] + py * v_hat[1]
    half_width = np.where(u >= 0, half_right, half_left).astype(np.float32)
    nu, nv = u / half_width, v / half_height

    weight = _smooth_falloff(np.sqrt(nu * nu + nv * nv))
    shrink = 1.0 + strength * weight
    swell = 1.0 - bulge * (strength / (1.0 + strength)) * weight
    nu_src = nu * shrink
    nv_src = anchor + (nv - anchor) * swell

    u_src, v_src = nu_src * half_width, nv_src * half_height
    src_x = center[0] + u_src * u_hat[0] + v_src * v_hat[0]
    src_y = center[1] + u_src * u_hat[1] + v_src * v_hat[1]
    dx, dy, safety_scale = limit_foldover((src_x - xs).astype(np.float32), (src_y - ys).astype(np.float32))

    return EffectResult(
        output=apply_displacement(image, dx, dy, border_mode=cv2.BORDER_REFLECT_101),
        dx=dx,
        dy=dy,
        mask=weight,
        techniques=[
            "geometric transform: yüze bağlı eliptik koordinatlarda anizotropik ölçekleme "
            "(yatay sıkıştırma + alanı koruyan dikey uzama)",
            "interpolation: bilinear (cv2.remap, ters eşleme)",
            "masking: smoothstep radyal geçiş (C1-sürekli, sert sınır yok)",
            f"Jacobian kontrolü: katlanma koruması (ölçek={safety_scale:.2f})",
        ],
    )
