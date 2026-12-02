"""L0 image quality control: blur, exposure, and empty-tray checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image


@dataclass
class QCResult:
    passed: bool
    blur_score: float
    overexposed_ratio: float
    underexposed_ratio: float
    std_luminance: float
    flags: List[str] = field(default_factory=list)


def _laplacian_variance(gray: np.ndarray) -> float:
    """Compute 4-neighbor Laplacian variance without requiring OpenCV."""
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return float(np.var(lap))


def evaluate_image_qc(
    image_path: Path,
    blur_min: float = 35.0,
    overexposed_max: float = 0.25,
    underexposed_max: float = 0.25,
    min_std_luminance: float = 12.0,
    max_side: int = 512,
) -> QCResult:
    """Run fast L0 quality checks on an input decoction piece photo."""
    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        scale = min(1.0, max_side / max(w, h))
        if scale < 1.0:
            rgb = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BILINEAR)
        gray = np.asarray(rgb.convert("L"), dtype=np.float32)

    blur = _laplacian_variance(gray)
    over = float(np.mean(gray >= 248.0))
    under = float(np.mean(gray <= 8.0))
    std_lum = float(np.std(gray))

    flags: List[str] = []
    if blur < blur_min:
        flags.append("BLURRY")
    if over > overexposed_max:
        flags.append("OVEREXPOSED")
    if under > underexposed_max:
        flags.append("UNDEREXPOSED")
    if std_lum < min_std_luminance:
        flags.append("LOW_CONTRAST_OR_EMPTY")

    return QCResult(
        passed=len(flags) == 0,
        blur_score=blur,
        overexposed_ratio=over,
        underexposed_ratio=under,
        std_luminance=std_lum,
        flags=flags,
    )
