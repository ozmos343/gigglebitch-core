"""the 20 blend modes — Photoshop's suite, defined by formula.

a blend decides HOW a layer combines with what's underneath;
its opacity decides HOW MUCH of the result shows. every formula
operates per channel on float32 values in [0, 1]: base `b` is
the accumulator, `n` is the layer's output. BLENDS maps the dsl
word to the class; gigglebitch.dsl and the rust core
(rust/gigglebitch-core/src/blend.rs) must agree on these names
and formulas — the known-vector tests pin the arithmetic.
"""

import numpy as np

class Blend:
    """base blend. subclasses implement apply(b, n) with the raw
    formula and no clipping; __call__ owns the contract around it:
    cast to float32 (never upcast the accumulator), clip the mixed
    value to [0, 1], then mix by opacity. opacity 0 returns base
    unchanged, 1 returns the full formula result.
    """
    name = "base"
    def __init__(self, opacity=1.0):
        self.opacity = opacity

    def apply(self, base, new):
        return base

    def __call__(self, base, new):
        # the pipeline runs float32 throughout: cast here so a blend
        # never silently upcasts the accumulator to float64. apply()
        # itself stays dtype-preserving (the known-vector tests call
        # it directly with float64 scalars and expect exact answers).
        base = np.asarray(base, dtype=np.float32)
        new = np.asarray(new, dtype=np.float32)
        mixed = np.asarray(np.clip(self.apply(base, new), 0, 1), dtype=np.float32)
        return base * (1 - self.opacity) + mixed * self.opacity

class Normal(Blend):
    """n — the layer replaces what's underneath (opacity still mixes)."""
    name = "normal"
    def apply(self, b, n):
        return n

class Multiply(Blend):
    """b * n — always darkens; white is neutral."""
    name = "multiply"
    def apply(self, b, n):
        return b * n

class Screen(Blend):
    """1 - (1-b)(1-n) — always lightens; black is neutral."""
    name = "screen"
    def apply(self, b, n):
        return 1 - (1 - b) * (1 - n)

class Overlay(Blend):
    """multiply below mid-grey base, screen above it; 0.5 base is neutral."""
    name = "overlay"
    def apply(self, b, n):
        return np.where(b < 0.5, 2 * b * n, 1 - 2 * (1 - b) * (1 - n))

class Difference(Blend):
    """|b - n| — identical pixels go black."""
    name = "difference"
    def apply(self, b, n):
        return np.abs(b - n)

class Add(Blend):
    """b + n, clipped by __call__ — linear dodge, blows out fast."""
    name = "add"
    def apply(self, b, n):
        return b + n

class HardLight(Blend):
    """overlay with the roles swapped: the layer's value picks multiply vs screen."""
    name = "hard_light"
    def apply(self, b, n):
        return np.where(n < 0.5, 2 * b * n, 1 - 2 * (1 - b) * (1 - n))

def _color_dodge(b, n):
    """b / (1 - n); n == 1 gives 1, n == 0 gives b."""
    return np.where(n >= 1.0, 1.0, b / np.where(n >= 1.0, 1.0, 1.0 - n))

def _color_burn(b, n):
    """1 - (1 - b) / n; n == 0 gives 0, n == 1 gives b."""
    return np.where(n <= 0.0, 0.0, 1.0 - (1.0 - b) / np.where(n <= 0.0, 1.0, n))

def _vivid_light(b, n):
    """color burn with 2n below 0.5, color dodge with 2n-1 at/above."""
    return np.where(n < 0.5, _color_burn(b, 2 * n), _color_dodge(b, 2 * n - 1))

class Darken(Blend):
    """min(b, n) per channel."""
    name = "darken"
    def apply(self, b, n):
        return np.minimum(b, n)

class Lighten(Blend):
    """max(b, n) per channel."""
    name = "lighten"
    def apply(self, b, n):
        return np.maximum(b, n)

class ColorDodge(Blend):
    """b / (1 - n); a white layer gives white, black is neutral."""
    name = "color_dodge"
    def apply(self, b, n):
        return _color_dodge(b, n)

class ColorBurn(Blend):
    """1 - (1 - b) / n; a black layer gives black, white is neutral."""
    name = "color_burn"
    def apply(self, b, n):
        return _color_burn(b, n)

class LinearBurn(Blend):
    """b + n - 1 — subtractive darkening, harsher than multiply."""
    name = "linear_burn"
    def apply(self, b, n):
        return b + n - 1.0

class SoftLight(Blend):
    """the W3C soft-light formula: a gentle overlay; mid-grey layer is neutral."""
    name = "soft_light"
    def apply(self, b, n):
        d = np.where(b <= 0.25, ((16 * b - 12) * b + 4) * b,
                     np.sqrt(np.clip(b, 0, None)))
        return np.where(n <= 0.5, b - (1 - 2 * n) * b * (1 - b),
                        b + (2 * n - 1) * (d - b))

class VividLight(Blend):
    """color burn (dark layer) / color dodge (bright layer), doubled."""
    name = "vivid_light"
    def apply(self, b, n):
        return _vivid_light(b, n)

class LinearLight(Blend):
    """b + 2n - 1 — linear burn/dodge split at mid-grey layer."""
    name = "linear_light"
    def apply(self, b, n):
        return b + 2 * n - 1.0

class PinLight(Blend):
    """darken/lighten split at mid-grey layer; mid-tones pass through."""
    name = "pin_light"
    def apply(self, b, n):
        return np.where(n < 0.5, np.minimum(b, 2 * n), np.maximum(b, 2 * n - 1))

class HardMix(Blend):
    """vivid light thresholded to pure 0 or 1 per channel — posterizes hard."""
    name = "hard_mix"
    def apply(self, b, n):
        # vivid light, then thresholded to 0 or 1. the threshold
        # values are float32 literals: np.where with two python
        # floats would return float64 and upcast the accumulator.
        return np.where(_vivid_light(b, n) < 0.5, np.float32(0.0), np.float32(1.0))

class Exclusion(Blend):
    """b + n - 2bn — a softer difference; mid-grey layer is neutral-ish."""
    name = "exclusion"
    def apply(self, b, n):
        return b + n - 2 * b * n

class Subtract(Blend):
    """b - n, clipped by __call__ — black layer is neutral."""
    name = "subtract"
    def apply(self, b, n):
        return b - n

class Divide(Blend):
    """b / n, with division by zero defined as 1 (Photoshop's rule)."""
    name = "divide"
    def apply(self, b, n):
        # b / n; dividing by zero gives 1 (photoshop's rule), so
        # 0/0 is 1 too — never NaN, never inf.
        return np.where(n == 0.0, 1.0, b / np.where(n == 0.0, 1.0, n))

BLENDS = {
    "normal": Normal,
    "multiply": Multiply,
    "screen": Screen,
    "overlay": Overlay,
    "difference": Difference,
    "add": Add,
    "hard_light": HardLight,
    "darken": Darken,
    "lighten": Lighten,
    "color_dodge": ColorDodge,
    "color_burn": ColorBurn,
    "linear_burn": LinearBurn,
    "soft_light": SoftLight,
    "vivid_light": VividLight,
    "linear_light": LinearLight,
    "pin_light": PinLight,
    "hard_mix": HardMix,
    "exclusion": Exclusion,
    "subtract": Subtract,
    "divide": Divide,
}
