from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from region_select import FacePoints


@dataclass
class EffectResult:
    output: np.ndarray
    dx: np.ndarray
    dy: np.ndarray
    mask: np.ndarray | None
    techniques: list[str] = field(default_factory=list)


def run_effect_safely(
    effect_fn: Callable[..., EffectResult],
    image: np.ndarray,
    points: FacePoints,
    **params,
) -> tuple[EffectResult | None, str | None]:
    try:
        return effect_fn(image, points, **params), None
    except Exception as e:
        return None, str(e)
