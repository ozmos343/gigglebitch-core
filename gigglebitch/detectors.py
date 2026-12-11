"""detectors: per-pixel measurement fields in [0, 1].

a detector turns an image into one scalar field the ascii effect
(and palette modes) read to pick glyphs. measure(arr) takes
float32 RGB and returns an (h, w) field. fields are computed in
float64 where a reduction is involved, so palette picks at
boundaries don't flip with numpy's SIMD dispatch (see Lightness).
"""

import numpy as np
from gigglebitch.core import register, DETECTORS

@register(DETECTORS)
class Lightness:
    """mean channel value — the default glyph-driving field."""
    name = "lightness"
    def measure(self, arr):
        # mean in float64: the mean of 3 float32 values is exact in
        # float64, so the field is bit-identical whatever SIMD path
        # numpy dispatches (AVX512 vs AVX2 float32 reductions differ
        # in the last ulp, which flips palette picks at boundaries).
        return arr.mean(axis=2, dtype=np.float64)

@register(DETECTORS)
class Darkness:
    """1 - lightness: dense glyphs land on the dark parts instead."""
    name = "darkness"
    def measure(self, arr):
        return 1 - arr.mean(axis=2, dtype=np.float64)

@register(DETECTORS)
class Saturation:
    """max - min channel spread; grey is 0 however bright it is."""
    name = "saturation"
    def measure(self, arr):
        return arr.max(axis=2) - arr.min(axis=2)

@register(DETECTORS)
class Edges:
    """gradient magnitude of lightness, normalized by its own max
    (with a floor so a flat image yields zeros, not NaN).
    """
    name = "edges"
    def measure(self, arr):
        g = arr.mean(axis=2, dtype=np.float64)
        gx = np.abs(np.diff(g, axis=1, prepend=g[:, :1]))
        gy = np.abs(np.diff(g, axis=0, prepend=g[:1]))
        e = gx + gy
        return e / max(float(e.max()), 1e-6)
