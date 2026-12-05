"""verify gigglebitch ascii jitter (+ rotation) and set-palette modes.

self-contained: engine checks in-process, api checks against its own
api server on port 8004 with an isolated GIGGLE_DATA_DIR and a stub
harness (in-process), so nothing here touches the project's data-local
dir, the live box, or the real harness.

checks (test user 111111, guild 333333):
  engine:
  - jitter 0 renders byte-identical to no jitter; jitter 0.5 / 1.0 /
    2.0 differ; same seed deterministic; different seed differs
  - jitter_dist normal / triangular render; jitter=50% == jitter=0.5
  - rotation 0 == no rotation; rotation 15 differs, deterministic
  - ghost_ascii + jitter renders
  - stochastic glyph multiset identical with jitter 0 and 0.5 (the
    two axes are orthogonal — jitter moves glyphs, never picks them)
  - density ordering matches an independently measured ink order;
    'i' sorts before 'm' and 'w' in the alphabet; space stays first
  - bad values rejected: palette_mode, jitter_dist, second_detector,
    negative jitter / rotation
  (the api checks live in test_api_ascii_features.py in the
  gigglebitch api repo; the bot checks live in
  gigglebitch-bot/test_dsl.py.)

usage:  .venv/bin/python test_ascii_features.py
exit 0 on all pass, 1 on any failure.
"""

import io
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
DEMO = HERE / "assets" / "demo-tower.webp"

failures = []


def check(name, ok, detail=""):
    print(f"{'pass' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        failures.append(name)


def png_ok(data: bytes) -> str:
    if not data.startswith(b"\x89PNG"):
        return "not a png"
    img = Image.open(io.BytesIO(data))
    img.load()
    return f"{img.format} {img.width}x{img.height}"


# ---------- engine checks (in-process) ----------

def _engine_checks():
    sys.path.insert(0, str(HERE))
    from gigglebitch.dsl import compile_dsl
    from gigglebitch.filters.ascii import density_order, ink_coverage, Ascii

    img = Image.open(DEMO).convert("RGB")
    img.thumbnail((400, 400))

    def render(dsl, seed=343):
        out = compile_dsl(dsl, seed).run(img)
        buf = io.BytesIO()
        out.save(buf, format="PNG")
        return buf.getvalue()

    base = render('layer ascii palette dense cell 10')
    check("engine: jitter=0.0 byte-identical to no jitter",
          render('layer ascii palette dense cell 10 jitter 0.0') == base)
    j05 = render('layer ascii palette dense cell 10 jitter 0.5')
    check("engine: jitter=0.5 differs from the grid", j05 != base)
    check("engine: jitter=0.5 deterministic on repeat",
          render('layer ascii palette dense cell 10 jitter 0.5') == j05)
    check("engine: jitter=1.0 differs from 0.5",
          render('layer ascii palette dense cell 10 jitter 1.0') != j05)
    check("engine: jitter=2.0 accepted (no hard cap) and renders",
          render('layer ascii palette dense cell 10 jitter 2.0') != base)
    check("engine: jitter differs across seeds",
          render('layer ascii palette dense cell 10 jitter 0.5', seed=344) != j05)
    check("engine: jitter_dist=normal renders and differs",
          render('layer ascii palette dense cell 10 jitter 0.5 jitter_dist normal') != base)
    check("engine: jitter_dist=triangular renders and differs",
          render('layer ascii palette dense cell 10 jitter 0.5 jitter_dist triangular') != base)
    check("engine: jitter=50% == jitter=0.5",
          render('layer ascii palette dense cell 10 jitter 50%') == j05)
    check("engine: rotation=0.0 byte-identical to no rotation",
          render('layer ascii palette dense cell 10 rotation 0.0') == base)
    r15 = render('layer ascii palette dense cell 10 rotation 15')
    check("engine: rotation=15 differs from the grid", r15 != base)
    check("engine: rotation=15 deterministic on repeat",
          render('layer ascii palette dense cell 10 rotation 15') == r15)
    check("engine: jitter + rotation composes",
          render('layer ascii palette dense cell 10 jitter 0.5 rotation 15') != base
          and render('layer ascii palette dense cell 10 jitter 0.5 rotation 15') != j05)
    check("engine: ghost_ascii + jitter renders",
          render('layer ghost_ascii palette dense cell 10 jitter 0.5') !=
          render('layer ghost_ascii palette dense cell 10'))

    # orthogonality: the multiset of glyphs stochastic picks must not
    # change when jitter is turned on — jitter moves glyphs only.
    small = Image.new("RGB", (64, 64), (200, 100, 50))
    for _ in range(3):
        small.putpixel((10, 10), (30, 200, 90))
    drawn = []
    orig_text = ImageDraw.ImageDraw.text

    def spy(self, xy, text, **kw):
        drawn.append(text)
        return orig_text(self, xy, text, **kw)

    ImageDraw.ImageDraw.text = spy
    try:
        for jit in (0.0, 0.5):
            drawn.clear()
            fx = Ascii(palette="dense", cell=10, stochastic=True, jitter=jit)
            fx.render_glyphs(np.asarray(small, dtype=float) / 255, random.Random(343))
            counts = sorted(drawn)
            if jit == 0.0:
                baseline = counts
            else:
                check("engine: stochastic glyph multiset unchanged by jitter",
                      counts == baseline, f"{len(baseline)} vs {len(counts)} glyphs")
    finally:
        ImageDraw.ImageDraw.text = orig_text

    # density ordering, measured independently here (same 64px method,
    # separate code): render each glyph with the render font and count ink.
    try:
        mfont = ImageFont.truetype("Menlo", 64)
    except Exception:
        mfont = ImageFont.load_default()

    def my_ink(ch):
        im = Image.new("L", (64, 64), 255)
        ImageDraw.Draw(im).text((0, 0), ch, fill=0, font=mfont)
        return float((np.asarray(im) < 250).mean())

    def my_order(chars):
        seen = []
        for ch in chars:
            if ch not in seen:
                seen.append(ch)
        head = [" "] if " " in seen else []
        rest = [ch for ch in seen if ch != " "]
        scored = sorted(((my_ink(ch), i, ch) for i, ch in enumerate(rest)),
                        key=lambda t: (t[0], t[1]))
        return "".join(head + [ch for _c, _i, ch in scored
                              if my_ink(ch) > 0.0]), [ch for ch in rest if my_ink(ch) <= 0.0]

    alpha = "abcdefghijklmnopqrstuvwxyz"
    eng_order, eng_dropped = density_order(alpha)
    my_ord, my_drop = my_order(alpha)
    check("engine: density order matches independently measured ink order",
          eng_order == my_ord and eng_dropped == my_drop, f"{eng_order}")
    check("engine: density alphabet sorts 'i' before 'm' and 'w'",
          eng_order.index("i") < eng_order.index("m") < eng_order.index("w"),
          eng_order)
    check("engine: density keeps space first in a ramp palette",
          density_order(" .:-=+*#%@")[0].startswith(" "), density_order(" .:-=+*#%@")[0])

    # density drops a glyph the font cannot draw, and warns about it.
    # on this box the default font draws a tofu box for every missing
    # glyph (ink > 0), so the drop never fires in practice — prove the
    # logic by measuring one character as blank.
    import gigglebitch.filters.ascii as _ascii_mod
    real_ink = _ascii_mod.ink_coverage
    _ascii_mod.ink_coverage = lambda ch: 0.0 if ch == "Ω" else real_ink(ch)
    try:
        ordered, dropped = density_order("aΩ@")
        check("engine: density drops a zero-ink glyph",
              dropped == ["Ω"] and ordered == "a@", f"{ordered} dropped={dropped}")
        fx = Ascii(palette="dense", cell=10, palette_mode="density")
        fx.palette_chars = "aΩ@"
        fx.resolve_palette(random.Random(343))
        check("engine: density drop is reported as a warning naming the glyph",
              len(fx.last_palette_warnings) == 1 and "Ω" in fx.last_palette_warnings[0],
              f"{fx.last_palette_warnings}")
    finally:
        _ascii_mod.ink_coverage = real_ink

    for bad, label in (
            ('layer ascii palette dense palette_mode nope', "bad palette_mode"),
            ('layer ascii palette dense jitter_dist weird', "bad jitter_dist"),
            ('layer ascii palette dense second_detector hue', "bad second_detector"),
            ('layer ascii palette dense jitter -0.1', "negative jitter"),
            ('layer ascii palette dense rotation -5', "negative rotation")):
        try:
            render(bad)
            check(f"engine: {label} rejected", False, "rendered instead of raising")
        except Exception as e:
            check(f"engine: {label} rejected", True, str(e)[:80])



def main():
    _engine_checks()
    if failures:
        print(f"\n{len(failures)} FAILURES: {failures}")
        return 1
    print("\nall ascii jitter + set-palette checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
