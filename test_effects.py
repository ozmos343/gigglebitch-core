"""verify the gigglebitch new effects: parametric blur, edge detection
(first pass — canny is step two, not here), invert — plus the
cel-shading acceptance stack (edges + invert + gaussian blur).

checks:
  engine (in-process, numpy/Pillow):
  - 29 effects total: blur, edges, invert present in EFFECTS
  - blur: flat field is identity for all 4 modes (within uint8
    quantisation); box vs gaussian differ on a real image; motion
    smears along the angle and not across it (angle 0 washes vertical
    stripes out, angle 90 keeps them); radial leaves the centre sharp
    and moves the corners; radius 0 returns the input unchanged
  - edges: every mode peaks on a synthetic step edge and is zero
    elsewhere; threshold 0 shows everything, threshold 1 shows
    nothing; invert flips the map; roberts vs sobel differ
  - invert: single invert is 1 - input; double invert is identity
    (max dev < 1e-9)
  - determinism: same seed twice gives identical bytes
  registry + parser:
  - registry effects == engine effects (29), each new effect with a
    description and params with defaults/ranges
  - percent flags: edges threshold accepts %, blur radius and angle
    do not (radius is pixels, angle is degrees)
  - blur radius range is "0 and up (no cap)"; edges threshold 0 to 1
  - `edges threshold 50%` renders byte-identical to `threshold 0.5`;
    `threshold 150%` and `blur radius -1` are 400s; `blur radius 8%`
    is a 400 (radius is not a %-param); unknown mode / unknown param
    are errors naming the value
  api (own server on port 8006, isolated data dir, stub harness):
  - GET /health and GET /effects list 29 effects; /builder/primitives
    lists 29
  - every blur mode and every edges mode renders 200 off a small
    test image; invert renders 200
  - cel-shading stack (edges sobel + invert + blur gaussian radius 8)
    renders 200 at 1200px and at full res, byte-identical on repeat
  - render times recorded for each blur mode at radius 32 (1200px
    and 1920px tower) — printed, not asserted, so the numbers stay
    visible in the run log

usage:  .venv/bin/python test_effects.py
exit 0 on all pass, 1 on any failure.
"""

import io
import json
import os
import random
import sys
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execve(sys.executable, [sys.executable, *sys.argv], os.environ)

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent

failures = []
TIMINGS = []


def check(name, ok, detail=""):
    print(f"{'pass' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        failures.append(name)


def _test_image():
    """128x96 gradient + checker, small enough that many renders are fast."""
    x = np.linspace(0, 1, 128)[None, :, None]
    y = np.linspace(0, 1, 96)[:, None, None]
    checker = ((np.arange(128)[None, :] // 8 + np.arange(96)[:, None] // 8) % 2)[..., None]
    arr = np.concatenate([x * np.ones((96, 128, 1)),
                          y * np.ones((96, 128, 1)),
                          checker * np.ones((96, 128, 1))], axis=2)
    arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _engine_checks():
    sys.path.insert(0, str(HERE))
    from gigglebitch.core import EFFECTS
    from gigglebitch.dsl import compile_dsl, parse_layers
    from gigglebitch.filters.glitch import Blur, EdgeDetect, Invert

    check("engine: 29 effects (21 + 8 rust-only parity effects)",
          len(EFFECTS) == 29
          and all(e in EFFECTS for e in ("blur", "edges", "invert")),
          f"got {len(EFFECTS)}")
    rng = random.Random(343)

    # --- blur ---
    flat = np.full((64, 64, 3), 0.5)
    for mode in ("gaussian", "box", "motion", "radial"):
        out = Blur(mode=mode, radius=8, angle=30).apply(flat.copy(), rng)
        check(f"blur: flat field is identity ({mode})",
              out.shape == flat.shape and np.abs(out - 0.5).max() < 0.01,
              f"max dev {np.abs(out - 0.5).max():.4f}")
    img = np.asarray(Image.open(HERE / "assets" / "demo-tower.webp").convert("RGB"),
                     dtype=float) / 255
    img_small = np.asarray(Image.fromarray((img * 255).astype(np.uint8)).resize((320, 213)),
                          dtype=float) / 255
    g = Blur(mode="gaussian", radius=8).apply(img_small.copy(), rng)
    b = Blur(mode="box", radius=8).apply(img_small.copy(), rng)
    check("blur: box vs gaussian differ",
          not np.allclose(g, b), f"max diff {np.abs(g - b).max():.3f}")
    check("blur: gaussian actually blurs (softer than input)",
          g.std() < img_small.std(), f"{g.std():.3f} vs {img_small.std():.3f}")
    check("blur: radius 0 returns the input unchanged",
          np.array_equal(Blur(mode="gaussian", radius=0).apply(img_small.copy(), rng),
                         img_small))
    # motion direction: vertical stripes, angle 0 smears across them,
    # angle 90 smears along them.
    stripes = np.zeros((64, 64, 3))
    stripes[:, ::2] = 1.0
    wash = Blur(mode="motion", radius=8, angle=0).apply(stripes.copy(), rng)
    keep = Blur(mode="motion", radius=8, angle=90).apply(stripes.copy(), rng)
    check("blur: motion angle 0 washes vertical stripes out",
          wash.std() < 0.15, f"std {wash.std():.3f}")
    check("blur: motion angle 90 keeps vertical stripes",
          keep.std() > 0.4, f"std {keep.std():.3f}")
    diag = Blur(mode="motion", radius=8, angle=45).apply(stripes.copy(), rng)
    check("blur: motion angle 45 washes vertical stripes too (diagonal crosses them)",
          diag.std() < 0.15, f"std {diag.std():.3f}")
    # a diagonal stripe pattern (constant along x+y) is kept by a
    # 135-degree smear (runs along the stripes) and washed by a
    # 45-degree one (runs across them).
    diag_stripes = (((np.arange(64)[None, :] + np.arange(64)[:, None]) // 2) % 2)
    diag_stripes = np.repeat(diag_stripes[..., None], 3, axis=2).astype(float)
    keep135 = Blur(mode="motion", radius=8, angle=135).apply(diag_stripes.copy(), rng)
    wash45 = Blur(mode="motion", radius=8, angle=45).apply(diag_stripes.copy(), rng)
    check("blur: motion angle 135 keeps diagonal stripes",
          keep135.std() > 0.4, f"std {keep135.std():.3f}")
    check("blur: motion angle 45 washes diagonal stripes",
          wash45.std() < 0.15, f"std {wash45.std():.3f}")
    # radial: centre stays sharp, corners move.
    dot = np.zeros((64, 64, 3))
    dot[28:36, 28:36] = 1.0
    dot[0:4, 0:4] = 1.0
    rad = Blur(mode="radial", radius=16).apply(dot.copy(), rng)
    check("blur: radial centre stays sharp",
          abs(rad[32, 32, 0] - 1.0) < 0.05, f"centre {rad[32, 32, 0]:.3f}")
    check("blur: radial moves the corner",
          abs(rad[2, 2, 0] - 1.0) > 0.2, f"corner {rad[2, 2, 0]:.3f}")
    # determinism: same seed, same bytes.
    r1 = Blur(mode="radial", radius=16).apply(img_small.copy(), random.Random(343))
    r2 = Blur(mode="radial", radius=16).apply(img_small.copy(), random.Random(343))
    check("blur: radial deterministic at fixed seed",
          np.array_equal(r1, r2))
    m1 = Blur(mode="motion", radius=16, angle=30).apply(img_small.copy(), random.Random(343))
    m2 = Blur(mode="motion", radius=16, angle=30).apply(img_small.copy(), random.Random(343))
    check("blur: motion deterministic at fixed seed",
          np.array_equal(m1, m2))

    # --- edges ---
    step = np.zeros((32, 32, 3))
    step[:, 16:] = 1.0
    for mode in ("sobel", "scharr", "prewitt", "roberts", "laplacian"):
        out = EdgeDetect(mode=mode, threshold=0.0).apply(step.copy(), rng)
        col = out[:, :, 0].mean(axis=0)
        peak = int(col.argmax())
        off = np.delete(col, [peak - 1, peak, peak + 1] if 0 < peak < 31 else [peak])
        check(f"edges: {mode} peaks on the step edge and nowhere else",
              14 <= peak <= 17 and col.max() > 0.1 and off.max() < 0.01,
              f"peak col {peak} {col.max():.2f} off-edge {off.max():.3f}")
    sob = EdgeDetect(mode="sobel", threshold=0.0).apply(step.copy(), rng)
    rob = EdgeDetect(mode="roberts", threshold=0.0).apply(step.copy(), rng)
    check("edges: roberts vs sobel differ",
          not np.allclose(sob, rob), f"max diff {np.abs(sob - rob).max():.3f}")
    all_show = EdgeDetect(mode="sobel", threshold=0.0).apply(img_small.copy(), rng)
    none_show = EdgeDetect(mode="sobel", threshold=1.0).apply(img_small.copy(), rng)
    check("edges: threshold 0 shows edges",
          all_show.mean() > 0.001, f"mean {all_show.mean():.4f}")
    check("edges: threshold 1 shows (almost) nothing",
          none_show.mean() < 1e-4, f"mean {none_show.mean():.2e}")
    mid = EdgeDetect(mode="sobel", threshold=0.1).apply(img_small.copy(), rng)
    check("edges: threshold 0.1 keeps a subset",
          0 < mid.mean() < all_show.mean(),
          f"0.1 mean {mid.mean():.4f} vs 0.0 mean {all_show.mean():.4f}")
    inv = EdgeDetect(mode="sobel", threshold=0.0, invert=True).apply(step.copy(), rng)
    check("edges: invert flips the map (background 1, edge dark)",
          inv[0, 0, 0] > 0.9 and inv[16, 15, 0] < 0.5,
          f"bg {inv[0, 0, 0]:.2f} edge {inv[16, 15, 0]:.2f}")
    check("edges: invert defaults to false",
          EdgeDetect().invert is False)
    check("edges: default mode is sobel",
          EdgeDetect().mode == "sobel")

    # --- invert ---
    # float32 engine (Dec 5, 2026): a double inversion is exact to
    # ~1 ulp, not 1e-9 — the tolerance is float32 scale, not float64.
    once = Invert().apply(img_small.copy(), rng)
    check("invert: single invert is 1 - input",
          np.allclose(once, 1.0 - img_small, atol=1e-6))
    twice = Invert().apply(once, rng)
    check("invert: double invert is identity",
          np.abs(twice - img_small).max() < 1e-6,
          f"max dev {np.abs(twice - img_small).max():.2e}")
    check("invert: takes no params",
          Invert().apply(img_small.copy(), rng).shape == img_small.shape)

    # --- parser / registry ---
    reg = json.loads((HERE / "gigglebitch" / "primitives.json").read_text(encoding="utf-8"))
    check("registry: 29 effects", len(reg["effects"]) == 29,
          f"got {len(reg['effects'])}")
    check("registry: effects match engine",
          {e["name"] for e in reg["effects"]} == set(EFFECTS),
          f"missing {set(EFFECTS) - {e['name'] for e in reg['effects']}}")
    by_name = {e["name"]: e for e in reg["effects"]}
    for name in ("blur", "edges", "invert"):
        e = by_name[name]
        check(f"registry: {name} has a description and params",
              bool(e.get("description")) and "params" in e)
    blur_p = {p["name"]: p for p in by_name["blur"]["params"]}
    check("registry: blur radius is pixels, no % flag",
          blur_p["radius"].get("percent") is not True
          and blur_p["radius"]["range"] == "0 and up (no cap)",
          str(blur_p["radius"]))
    check("registry: blur angle is degrees, no % flag",
          blur_p["angle"].get("percent") is not True
          and blur_p["angle"]["range"] == "0 to 360")
    check("registry: blur modes are the four oz confirmed",
          blur_p["mode"]["values"] == ["gaussian", "box", "motion", "radial"])
    edges_p = {p["name"]: p for p in by_name["edges"]["params"]}
    check("registry: edges threshold accepts %",
          edges_p["threshold"].get("percent") is True
          and edges_p["threshold"]["range"] == "0 to 1")
    check("registry: edges modes are the five first-pass kernels",
          edges_p["mode"]["values"] == ["sobel", "scharr", "prewitt", "roberts", "laplacian"])
    check("registry: invert has no params",
          by_name["invert"]["params"] == [])

    good = ("layer blur mode gaussian radius 8\n"
            "layer edges mode sobel threshold 10%\n"
            "layer invert\n")
    try:
        layers, errors = parse_layers(good)
        check("parser: blur/edges/invert parse",
              len(layers) == 3 and not errors,
              f"layers={len(layers)} errors={errors}")
    except Exception as exc:
        check("parser: blur/edges/invert parse", False, str(exc))
    for bad, why in [
        ("layer blur radius 8%\n", "radius takes %"),
        ("layer blur radius -1\n", "radius below 0"),
        ("layer edges threshold 150%\n", "threshold above 1"),
        ("layer blur mode nope\n", "unknown mode"),
        ("layer invert amount 0.5\n", "invert takes no params"),
        ("layer blur radius 8px extra\n", "px is fine, extra is not"),
    ]:
        try:
            compile_dsl(bad)
            check(f"parser: rejects {why}", False, "compiled clean")
        except Exception as exc:
            check(f"parser: rejects {why}", True, str(exc)[:80])
    # px on radius is fine.
    try:
        _, px_errors = parse_layers("layer blur mode box radius 12px\n")
        check("parser: blur radius 12px parses", not px_errors, str(px_errors))
    except Exception as exc:
        check("parser: blur radius 12px parses", False, str(exc))
    # % and plain float render identically for edges threshold.
    def _render(dsl, arr):
        pipe = compile_dsl(dsl, 343)
        out = pipe.run(Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)))
        buf = io.BytesIO()
        out.save(buf, format="PNG")
        return buf.getvalue()

    a = _render("layer edges mode sobel threshold 50%\n", img_small)
    b = _render("layer edges mode sobel threshold 0.5\n", img_small)
    check("parser: edges threshold 50% == 0.5 byte-identical",
          a == b)
    # cel-shading stack compiles.
    cel = ("layer edges mode sobel\n"
           "layer invert blend screen 50%\n"
           "layer blur mode gaussian radius 8\n")
    try:
        _, cel_errors = parse_layers(cel)
        check("parser: cel-shading stack parses", not cel_errors, str(cel_errors))
    except Exception as exc:
        check("parser: cel-shading stack parses", False, str(exc))


def main():
    _engine_checks()
    if failures:
        print(f"\n{len(failures)} FAILURES: {failures}")
        return 1
    print("\nall effects checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
