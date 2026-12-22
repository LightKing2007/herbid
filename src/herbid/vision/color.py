"""Illuminant normalization (Shades-of-Gray) and physical Kelvin color-temperature augmentation.

Designed specifically for TCM herbal decoction slices where intrinsic pigment (yellow huangqin,
red honghua, dark brown/black charred slices) is diagnostically critical, while real-world phone
and pharmacy cameras suffer from warm tungsten (~2800K) vs cool LED (~6500K) white-balance shifts.

- `apply_shades_of_gray`: gentle, gain-clamped Minkowski-norm illuminant correction (`blend=0.70`,
  `max_gain=1.65`) that suppresses ambient lighting casts without bleaching diagnostic herb colors.
- `RandomKelvinColorTemp`: physically grounded blackbody color-temperature shift (Tanner Helland
  approximation normalized at 6500K neutral daylight) for Stage-1 LoRA training robustness.
"""

from __future__ import annotations

import math
import random
from typing import Tuple

import numpy as np
from PIL import Image


def apply_shades_of_gray(
    img: Image.Image,
    power: int = 6,
    blend: float = 0.70,
    max_gain: float = 1.65,
) -> Image.Image:
    """Apply gain-clamped Shades-of-Gray color constancy to an RGB PIL image.

    Parameters
    ----------
    img:
        Input PIL image (converted to RGB if needed).
    power:
        Minkowski norm order (`p=1` is Gray-World, `p=6` is Shades-of-Gray, `p->inf` is Max-RGB).
    blend:
        Interpolation factor between identity (0.0) and full correction (1.0). Keeping `blend <= 0.75`
        preserves intrinsic medicinal pigments on tight macro crops.
    max_gain:
        Symmetric multiplicative clamp `[1/max_gain, max_gain]` preventing extreme channel amplification
        on monochromatic close-ups.
    """
    rgb = img.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32)
    if arr.size == 0:
        return rgb

    # Normalize to [0, 1] for numerically safe high-power Minkowski norm
    norm = np.clip(arr / 255.0, 0.0, 1.0)
    p = max(1, int(power))
    illum = np.power(np.mean(np.power(norm, p), axis=(0, 1)) + 1e-12, 1.0 / p)
    # Normalize illuminant vector so RMS brightness stays stable
    rms = float(np.sqrt(np.mean(illum * illum)))
    if rms <= 1e-6:
        return rgb
    illum_rel = illum / rms
    raw_gain = 1.0 / np.clip(illum_rel, 1e-4, None)
    clamped_gain = np.clip(raw_gain, 1.0 / max_gain, max_gain)
    gain = (1.0 - float(blend)) + float(blend) * clamped_gain

    corrected = np.clip(arr * gain[None, None, :], 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(corrected, mode="RGB")


def _kelvin_to_raw_rgb(kelvin: float) -> Tuple[float, float, float]:
    """Tanner Helland empirical blackbody Kelvin -> linear-ish RGB whitepoint [0, 1]."""
    temp = max(1000.0, min(40000.0, float(kelvin))) / 100.0
    if temp <= 66.0:
        r = 255.0
        g = 99.4708025861 * math.log(max(temp, 1.0)) - 161.1195681661
        if temp <= 19.0:
            b = 0.0
        else:
            b = 138.5177312231 * math.log(temp - 10.0) - 305.0447927307
    else:
        r = 329.698727446 * ((temp - 60.0) ** -0.1332047592)
        g = 288.1221695283 * ((temp - 60.0) ** -0.0755148492)
        b = 255.0
    return (
        max(1.0, min(255.0, r)) / 255.0,
        max(1.0, min(255.0, g)) / 255.0,
        max(1.0, min(255.0, b)) / 255.0,
    )


_REF_6500K = _kelvin_to_raw_rgb(6500.0)


def kelvin_to_rgb_gains(kelvin: float) -> Tuple[float, float, float]:
    """Return relative RGB gains normalized so 6500K daylight equals (1.0, 1.0, 1.0)."""
    r, g, b = _kelvin_to_raw_rgb(kelvin)
    gr = r / _REF_6500K[0]
    gg = g / _REF_6500K[1]
    gb = b / _REF_6500K[2]
    # Preserve average luma so temperature shift does not double-count brightness jitter
    luma = 0.299 * gr + 0.587 * gg + 0.114 * gb
    if luma > 1e-6:
        gr, gg, gb = gr / luma, gg / luma, gb / luma
    return (gr, gg, gb)


class ShadesOfGrayTransform:
    """Torchvision-compatible PIL transform applying Shades-of-Gray illuminant normalization."""

    def __init__(self, power: int = 6, blend: float = 0.70, max_gain: float = 1.65) -> None:
        self.power = int(power)
        self.blend = float(blend)
        self.max_gain = float(max_gain)

    def __call__(self, img: Image.Image) -> Image.Image:
        return apply_shades_of_gray(img, power=self.power, blend=self.blend, max_gain=self.max_gain)


class RandomKelvinColorTemp:
    """Torchvision-compatible transform simulating realistic camera/lighting color-temperature shifts."""

    def __init__(
        self,
        min_kelvin: float = 2800.0,
        max_kelvin: float = 7200.0,
        p: float = 0.60,
        strength: float = 0.85,
    ) -> None:
        self.min_kelvin = float(min_kelvin)
        self.max_kelvin = float(max_kelvin)
        self.p = float(p)
        self.strength = float(strength)

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        rgb = img.convert("RGB")
        kelvin = random.uniform(self.min_kelvin, self.max_kelvin)
        gr, gg, gb = kelvin_to_rgb_gains(kelvin)
        s = self.strength
        gains = np.array([(1.0 - s) + s * gr, (1.0 - s) + s * gg, (1.0 - s) + s * gb], dtype=np.float32)
        arr = np.asarray(rgb, dtype=np.float32)
        shifted = np.clip(arr * gains[None, None, :], 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(shifted, mode="RGB")
