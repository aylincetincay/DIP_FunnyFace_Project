import cv2
import numpy as np

from warp_core import apply_displacement, identity_grid, limit_foldover
from region_select import FacePoints, validate_points
from effects import EffectResult

REQUIRED_POINTS = ["chin", "face_left", "face_right"]
EYE_POINTS = ["left_eye", "right_eye"]

_EYE_DIST_PER_EYE_CHIN = 0.63
CHEEK_DOWN, CHEEK_BACK = 0.65, 0.2


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _radial_bulge(xs: np.ndarray, ys: np.ndarray, center: np.ndarray, radius: float, k: float):
    px, py = xs - center[0], ys - center[1]
    s2 = (px * px + py * py) / (radius * radius)
    inside = s2 < 1.0
    shrink = np.where(inside, k * (1.0 - s2) ** 2, 0.0)
    return -px * shrink, -py * shrink, np.where(inside, (1.0 - s2) ** 2, 0.0)


def _point(points: FacePoints, key: str) -> np.ndarray:
    return np.array(points[key], dtype=np.float32)


def _frontal_jaw(points: FacePoints, eyes, chin: np.ndarray, xs: np.ndarray, ys: np.ndarray, jaw_widen: float):
    eye_mid = (eyes[0] + eyes[1]) / 2.0
    axis = chin - eye_mid
    face_len = float(np.linalg.norm(axis))
    if face_len < 10:
        raise ValueError("chin göz hizasına çok yakın")
    v_hat = axis / face_len
    u_hat = np.array([v_hat[1], -v_hat[0]], dtype=np.float32)
    half_left = abs(float(np.dot(_point(points, "face_left") - eye_mid, u_hat)))
    half_right = abs(float(np.dot(_point(points, "face_right") - eye_mid, u_hat)))
    if min(half_left, half_right) < 5:
        raise ValueError("face_left / face_right yüzün orta hattına çok yakın")

    px, py = xs - eye_mid[0], ys - eye_mid[1]
    u = px * u_hat[0] + py * u_hat[1]
    nv = (px * v_hat[0] + py * v_hat[1]) / face_len
    side = np.where(u >= 0, 1.0, -1.0)
    half = np.where(u >= 0, half_right, half_left)
    nu = np.abs(u) / half

    vertical = _smoothstep(0.35, 0.8, nv) * (1.0 - _smoothstep(0.8, 1.25, nv))
    horizontal = _smoothstep(0.3, 0.85, nu) * (1.0 - _smoothstep(0.85, 1.8, nu))
    weight = (vertical * horizontal).astype(np.float32)
    push = -side * jaw_widen * half * weight
    return (push * u_hat[0]).astype(np.float32), (push * u_hat[1]).astype(np.float32), weight


def _profile_cheek_center(points: FacePoints, eye: np.ndarray, chin: np.ndarray, eye_chin: float) -> np.ndarray:
    down = (chin - eye) / eye_chin
    across = np.array([down[1], -down[0]], dtype=np.float32)
    proj_left = float(np.dot(_point(points, "face_left") - eye, across))
    proj_right = float(np.dot(_point(points, "face_right") - eye, across))
    back = across * (np.sign(proj_left) if abs(proj_left) > abs(proj_right) else np.sign(proj_right))
    return eye + down * CHEEK_DOWN * eye_chin + back * CHEEK_BACK * eye_chin


def apply_frog(
    image: np.ndarray,
    points: FacePoints,
    eye_scale: float = 0.45,
    eye_radius: float = 0.42,
    jaw_widen: float = 0.25,
    cheek_scale: float = 0.55,
    cheek_radius: float = 0.5,
) -> EffectResult:
    missing = validate_points(REQUIRED_POINTS, points)
    if missing:
        raise ValueError(f"Kurbağa efekti için eksik nokta(lar): {missing}")
    eyes = [_point(points, key) for key in EYE_POINTS if key in points]
    if not eyes:
        raise ValueError("Kurbağa efekti için en az bir göz noktası gerekli (left_eye / right_eye)")

    chin = _point(points, "chin")
    h, w = image.shape[:2]
    xs, ys = identity_grid(h, w)
    dx = np.zeros((h, w), dtype=np.float32)
    dy = np.zeros((h, w), dtype=np.float32)
    mask = np.zeros((h, w), dtype=np.float32)

    bulges = []
    if len(eyes) == 2:
        mode = "önden"
        eye_dist = float(np.linalg.norm(eyes[1] - eyes[0]))
        if eye_dist < 5:
            raise ValueError("left_eye ile right_eye birbirine çok yakın")
        bulges += [(eye, eye_radius * eye_dist, eye_scale) for eye in eyes]
        jaw_dx, jaw_dy, jaw_mask = _frontal_jaw(points, eyes, chin, xs, ys, jaw_widen)
        dx, dy, mask = dx + jaw_dx, dy + jaw_dy, np.maximum(mask, jaw_mask)
    else:
        mode = "profil"
        eye = eyes[0]
        eye_chin = float(np.linalg.norm(chin - eye))
        if eye_chin < 10:
            raise ValueError("chin göz noktasına çok yakın")
        bulges.append((eye, eye_radius * _EYE_DIST_PER_EYE_CHIN * eye_chin, eye_scale))
        bulges.append((_profile_cheek_center(points, eye, chin, eye_chin), cheek_radius * eye_chin, cheek_scale))

    for center, radius, k in bulges:
        bdx, bdy, bmask = _radial_bulge(xs, ys, center, radius, float(np.clip(k, 0.0, 0.9)))
        dx, dy, mask = dx + bdx, dy + bdy, np.maximum(mask, bmask)

    dx, dy, safety_scale = limit_foldover(dx.astype(np.float32), dy.astype(np.float32))

    second = "yatay itme (çene genişletme)" if mode == "önden" else "dairesel büyüteç (yanak)"
    return EffectResult(
        output=apply_displacement(image, dx, dy, border_mode=cv2.BORDER_REFLECT_101),
        dx=dx,
        dy=dy,
        mask=mask,
        techniques=[
            f"geometric transform ({mode} modu): dairesel radyal büyüteç (göz) + {second}",
            "interpolation: bilinear (cv2.remap, ters eşleme)",
            "masking: (1-r²)² radyal ağırlık ve smoothstep pencereler (C1-sürekli geçiş)",
            f"Jacobian kontrolü: katlanma koruması (ölçek={safety_scale:.2f})",
        ],
    )
