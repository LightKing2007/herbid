"""L0 image quality control: center-foreground-aware blur, exposure, and empty-tray checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List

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


def _center_roi(gray: np.ndarray, crop_ratio: float = 0.60) -> np.ndarray:
    """Extract the central ROI where the decoction piece subject is located."""
    h, w = gray.shape
    ch = max(3, int(round(h * crop_ratio)))
    cw = max(3, int(round(w * crop_ratio)))
    y0 = max(0, (h - ch) // 2)
    x0 = max(0, (w - cw) // 2)
    return gray[y0 : y0 + ch, x0 : x0 + cw]


def evaluate_image_qc(
    image_path: Path,
    blur_min: float = 35.0,
    overexposed_max: float = 0.25,
    underexposed_max: float = 0.25,
    min_std_luminance: float = 12.0,
    max_side: int = 512,
    center_crop_ratio: float = 0.60,
) -> QCResult:
    """Run fast L0 quality checks on an input decoction piece photo.

    Uses center-foreground-aware metrics so sharp herbs photographed on uniform
    dark trays or bright white lightboxes are not falsely rejected, while
    genuinely blurry, crushed-dark, blown-out, or empty frames are still caught.
    """
    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        scale = min(1.0, max_side / max(w, h))
        if scale < 1.0:
            rgb = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BILINEAR)
        gray = np.asarray(rgb.convert("L"), dtype=np.float32)

    center = _center_roi(gray, crop_ratio=center_crop_ratio)

    # Sharpness & contrast: take max(full, center) so uniform backgrounds do not dilute subject texture
    blur = max(_laplacian_variance(gray), _laplacian_variance(center))
    std_lum = max(float(np.std(gray)), float(np.std(center)))

    # Exposure: evaluate on central ROI with percentile subject-visibility guards
    over = float(np.mean(center >= 248.0))
    under = float(np.mean(center <= 8.0))
    center_p10 = float(np.percentile(center, 10))
    center_p90 = float(np.percentile(center, 90))

    flags: List[str] = []
    if blur < blur_min:
        flags.append("BLURRY")
    if (over > overexposed_max and center_p10 > 200.0) or over > 0.70:
        flags.append("OVEREXPOSED")
    if (under > underexposed_max and center_p90 < 60.0) or under > 0.70:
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
