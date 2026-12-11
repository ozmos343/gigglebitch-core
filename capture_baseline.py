"""capture a render baseline: sha256 + byte size for every shipped
preset (69 .glitch files + 8 builtins) at a given size, seed 343,
demo tower. mirrors test_dsl_v2.py's render path exactly
(thumbnail, compile_dsl, render_png) so the baseline and the test
agree by construction.

usage: PYTHONHASHSEED=0 .venv/bin/python capture_baseline.py <w> <h> <out.json> [preset,...]
an optional 4th argument limits the capture to the named presets.
re-exec itself with PYTHONHASHSEED=0 when unset, like test_dsl_v2.py.
"""
import hashlib
import io
import json
import os
import sys
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execvpe(sys.executable, [sys.executable, __file__, *sys.argv[1:]], os.environ)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from PIL import Image  # noqa: E402

from gigglebitch.dsl import compile_dsl  # noqa: E402
from gigglebitch.presets import PRESETS  # noqa: E402

HERE = Path(__file__).resolve().parent
DEMO = HERE / "assets" / "demo-tower.webp"


def main():
    """cli entry: capture every preset's render hash to a json file.
    argv is <w> <h> <out.json> [preset,...] — see module docstring.
    """
    w, h, out_path = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    src = Image.open(DEMO).convert("RGB")
    src.thumbnail((w, h))
    names = sorted(set(list(PRESETS.keys()) + [p.stem for p in (HERE / "gigglebitch" / "shipped_presets").glob("*.glitch")]))
    if len(sys.argv) > 4:
        only = set(sys.argv[4].split(","))
        names = [n for n in names if n in only]
    result = {}
    for name in names:
        text = PRESETS.get(name)
        if text is None:
            text = (HERE / "gigglebitch" / "shipped_presets" / f"{name}.glitch").read_text()
        png = render_png(compile_dsl(text, 343), src)
        result[name] = {"bytes": len(png), "sha256": hashlib.sha256(png).hexdigest()}
        print(f"{name}: {result[name]['sha256'][:16]} {len(png)} bytes")
    Path(out_path).write_text(json.dumps(result, indent=1, sort_keys=True))
    print(f"wrote {len(result)} hashes to {out_path}")


def render_png(pipeline, img):
    """render a pipeline on a copy of img and return PNG bytes — the
    exact bytes the baseline hashes, so test and capture agree.
    """
    out = pipeline.run(img.copy())
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    return buf.getvalue()


if __name__ == "__main__":
    main()
