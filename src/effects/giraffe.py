import cv2
import numpy as np

from warp_core import apply_displacement, linear_remap_band, blend_vertical_bands, horizontal_window, identity_grid
from mask_blend import blend as blend_images
from region_select import FacePoints, validate_points
from effects import EffectResult

REQUIRED_POINTS = ["neck_top", "neck_bottom"]


def apply_giraffe(
    image: np.ndarray,
    points: FacePoints,
    stretch_factor: float = 3.0,
    head_lift: float = 80.0,
    chin_buffer: float = 20.0,
    half_width: float = 180.0,
    horizontal_feather: float = 60.0,
    head_neck_blend: float = 10.0,
    neck_torso_blend: float = 25.0,
    neck_blur: int = 15,
) -> EffectResult:
    missing = validate_points(REQUIRED_POINTS, points)
    if missing:
        raise ValueError(f"Zürafa efekti için eksik nokta(lar): {missing}")

    h, w = image.shape[:2]
    top_x, top_y = points["neck_top"]
    bottom_x, bottom_y = points["neck_bottom"]
    if bottom_y <= top_y:
        raise ValueError("neck_bottom, neck_top'tan daha aşağıda olmalı")

    anchor_y = top_y + chin_buffer
    new_anchor = anchor_y - head_lift
    band_length = bottom_y - anchor_y
    if band_length <= 0:
        raise ValueError("neck_bottom, neck_top + chin_buffer'dan daha aşağıda olmalı")
    handoff_y = new_anchor + band_length * stretch_factor

    head_dy = np.full((h, w), head_lift, dtype=np.float32)
    neck_dy = linear_remap_band(h, w, src_start=anchor_y, src_end=bottom_y, dst_start=new_anchor, dst_end=handoff_y)
    torso_dst_end = handoff_y + (h - bottom_y)
    torso_dy = linear_remap_band(h, w, src_start=bottom_y, src_end=h, dst_start=handoff_y, dst_end=torso_dst_end)

    dy = blend_vertical_bands(h, w, boundary_y=new_anchor, field_above=head_dy, field_below=neck_dy, transition=head_neck_blend)
    dy = blend_vertical_bands(h, w, boundary_y=handoff_y, field_above=dy, field_below=torso_dy, transition=neck_torso_blend)

    neck_center_x = (top_x + bottom_x) / 2.0
    window_center = neck_center_x
    blur_center, blur_half, blur_feather = neck_center_x, half_width + horizontal_feather, 1.0
    if "face_left" in points and "face_right" in points:
        head_left = min(points["face_left"][0], points["face_right"][0], neck_center_x)
        head_right = max(points["face_left"][0], points["face_right"][0], neck_center_x)
        head_w = head_right - head_left
        window_center = (head_left + head_right) / 2.0
        half_width = head_w / 2.0 + 0.25 * head_w
        horizontal_feather = 0.5 * head_w
        blur_half, blur_feather = 0.3 * head_w, 0.2 * head_w
    x_weight = horizontal_window(h, w, center_x=window_center, half_width=half_width, feather=horizontal_feather)

    _, ys = identity_grid(h, w)
    t = np.clip((new_anchor - ys) / (1.5 * half_width), 0.0, 1.0)
    above_neck = (t * t * (3.0 - 2.0 * t)).astype(np.float32)
    dy = dy * x_weight + head_lift * (1.0 - x_weight) * above_neck
    dx = np.zeros_like(dy)

    output = apply_displacement(image, dx, dy, border_mode=cv2.BORDER_REFLECT_101)

    if neck_blur > 0:
        k = int(neck_blur) | 1
        blurred = cv2.GaussianBlur(output, (k, k), 0)
        fade = 20.0
        neck_band_mask = np.clip((ys - new_anchor) / fade, 0.0, 1.0) * np.clip((handoff_y + 30 - ys) / fade, 0.0, 1.0)
        blur_window = horizontal_window(h, w, center_x=blur_center, half_width=blur_half, feather=blur_feather)
        neck_band_mask = (neck_band_mask * blur_window).astype(np.float32)
        output = blend_images(output, blurred, neck_band_mask)

    return EffectResult(
        output=output,
        dx=dx,
        dy=dy,
        mask=np.maximum(x_weight, above_neck),
        techniques=[
            "geometric transform: bağımsız band remap bileşenleri (yüz saf öteleme / boyun uzatma / gövde kaydırma)",
            "interpolation: bilinear (cv2.remap)",
            "masking: düz-tepeli pencere + kontrollü dikey harmanlama (shear'sız, dikişsiz geçiş)",
        ],
    )
