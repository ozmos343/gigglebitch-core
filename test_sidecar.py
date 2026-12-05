"""standalone renderer (sidecar) checks.

starts the gigglebitch-renderer binary on a test port, renders
through it via run_pipeline with GIGGLE_RENDERER_URL set, and
checks the hashes match in-process rust exactly, and the transport
itself. (the api /health modes + render fallback over HTTP live in
test_api_sidecar.py in the gigglebitch api repo.)

also checks the transport itself, with raw HTTP: the multipart
request shape (negatives -> clean 400s), the oversized-body cap,
and the two response modes — buffered (Content-Length, the
default) vs streaming (?stream=1, chunked), same pixels.

run: .venv/bin/python test_sidecar.py
needs the release binary: cargo build --release --bin gigglebitch-renderer
from rust/gigglebitch-core (skips nothing — a missing binary fails
with instructions, like test_rust.py does for the extension).
"""

import base64
import hashlib
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
from PIL import Image

HERE = Path(__file__).parent
BIN = HERE / "rust" / "gigglebitch-core" / "target" / "release" / "gigglebitch-renderer"
SIDECAR_PORT = 18099
SIDECAR_URL = f"http://127.0.0.1:{SIDECAR_PORT}"

FAILURES = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f" — {detail}" if detail and not ok else ""))
    if not ok:
        FAILURES.append(name)


def _sha(img):
    return hashlib.sha256(img.tobytes()).hexdigest()


def _tower(w=1200, h=800):
    img = Image.open(HERE / "assets" / "demo-tower.webp").convert("RGB")
    return img.resize((w, h)) if (w, h) != img.size else img


def _render(dsl, img, seed=343):
    from gigglebitch._rust import run_pipeline
    from gigglebitch.dsl import compile_dsl

    return run_pipeline(compile_dsl(dsl, seed), img)


CEL = "layer edges mode sobel threshold 30%\nlayer invert\nlayer blur mode gaussian radius 8"
CASES = [
    ("cel stack 1200px", CEL, 1200, 800),
    ("cel stack full res", CEL, 1920, 1280),
    ("bureaucrat 1200px", "preset the_bureaucrat_of_broken_glass", 1200, 800),
    ("bureaucrat full res", "preset the_bureaucrat_of_broken_glass", 1920, 1280),
    ("vhs_ghost", "preset vhs_ghost", 1200, 800),
    ("wet_socks", "preset wet_socks", 1200, 800),
    ("apostle_static", "preset apostle_static", 1200, 800),
]


def _dsl_for(case):
    dsl = case[1]
    if dsl.startswith("preset "):
        from gigglebitch.presets import PRESETS

        name = dsl[len("preset "):]
        if name in PRESETS:
            return PRESETS[name]
        # the shipped .glitch files live in
        # gigglebitch/shipped_presets/ (the api seeds the global
        # layer from there); gigglebitch/presets/ holds only the
        # 8 builtins above.
        return (HERE / "gigglebitch" / "shipped_presets" / f"{name}.glitch").read_text(encoding="utf-8")
    return dsl


def _wait_health(url, timeout=10):
    for _ in range(int(timeout * 10)):
        try:
            r = httpx.get(url + "/health", timeout=2, trust_env=False)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(0.1)
    return False


def _start_sidecar():
    env = dict(os.environ, GIGGLE_RENDERER_PORT=str(SIDECAR_PORT))
    proc = subprocess.Popen(
        [str(BIN)], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    return proc


def main():
    from gigglebitch._rust import renderer_mode, sidecar_available

    if not BIN.exists():
        print("sidecar binary not built — run this first:")
        print("  cargo build --release --bin gigglebitch-renderer")
        print("  (from rust/gigglebitch-core)")
        raise SystemExit(1)

    # ---- sidecar up, hashes match in-process rust ----
    proc = _start_sidecar()
    try:
        check("sidecar starts + /health", _wait_health(SIDECAR_URL))
        r = httpx.get(SIDECAR_URL + "/health", timeout=5, trust_env=False)
        h = r.json()
        check("sidecar health shape", h.get("effects") == 29 and h.get("blends") == 20
              and h.get("service") == "gigglebitch-renderer", str(h))

        os.environ["GIGGLE_RENDERER_URL"] = SIDECAR_URL
        os.environ["GIGGLE_RUST_CORE"] = "0"  # the only rust path is the sidecar
        check("renderer_mode is rust-sidecar", renderer_mode() == "rust-sidecar",
              renderer_mode())
        check("sidecar_available true", sidecar_available())

        for name, dsl_text, w, hgt in CASES:
            dsl = _dsl_for((name, dsl_text, w, hgt))
            img = _tower(w, hgt)
            got = _render(dsl, img)
            os.environ.pop("GIGGLE_RENDERER_URL", None)
            os.environ["GIGGLE_RUST_CORE"] = "1"
            want = _render(dsl, img)
            os.environ["GIGGLE_RENDERER_URL"] = SIDECAR_URL
            os.environ["GIGGLE_RUST_CORE"] = "0"
            check(f"sidecar == in-process rust: {name}",
                  _sha(got) == _sha(want), f"{_sha(got)[:12]} vs {_sha(want)[:12]}")

        # ---- raw transport checks: multipart negatives, both modes ----
        def _mp(parts, boundary="testboundary123"):
            """build a multipart body by hand: parts is a list of
            (name, filename_or_None, content_type, body_bytes)."""
            out = bytearray()
            for name, filename, ctype, data in parts:
                out += f"--{boundary}\r\n".encode()
                disp = f'Content-Disposition: form-data; name="{name}"'
                if filename is not None:
                    disp += f'; filename="{filename}"'
                out += disp.encode() + b"\r\n"
                if ctype:
                    out += f"Content-Type: {ctype}\r\n".encode()
                out += b"\r\n" + data + b"\r\n"
            out += f"--{boundary}--\r\n".encode()
            return bytes(out), f"multipart/form-data; boundary={boundary}"

        def _parse_mixed(body, boundary):
            """parse a multipart/x-mixed-replace body into a list
            of (content_type, body_bytes), in order."""
            delim = ("--" + boundary).encode()
            parts = []
            idx = 0
            while True:
                i = body.find(delim, idx)
                if i == -1:
                    break
                after = i + len(delim)
                if body[after:after + 2] == b"--":
                    break
                assert body[after:after + 2] == b"\r\n", body[after:after + 10]
                h = body.find(b"\r\n\r\n", after)
                assert h != -1, "part headers never end"
                headers = body[after + 2:h].decode()
                ctype = [l.split(":", 1)[1].strip() for l in headers.split("\r\n")
                         if l.lower().startswith("content-type:")][0]
                start = h + 4
                j = body.find(b"\r\n" + delim, start)
                assert j != -1, "part never ends"
                parts.append((ctype, body[start:j]))
                idx = j + 2
            return parts

        def _post_render(body, ctype, url=SIDECAR_URL + "/render"):
            return httpx.post(url, content=body,
                              headers={"Content-Type": ctype},
                              timeout=10, trust_env=False)

        # a 2x2 invert: solid (10,20,30) -> (245,235,225) everywhere.
        tiny = Image.new("RGB", (2, 2), (10, 20, 30))
        meta = {"width": 2, "height": 2, "seed": 343,
                "steps": [{"op": "effect", "effect": "invert", "params": {},
                           "blend": "normal", "opacity": 1.0, "index": 0}]}
        img_bytes = tiny.tobytes()
        want_pixels = bytes([245, 235, 225]) * 4
        good_parts = [
            ("image", "image.rgb", "application/octet-stream", img_bytes),
            ("meta", None, "application/json", json.dumps(meta).encode()),
        ]
        body, ctype = _mp(good_parts)
        r = _post_render(body, ctype)
        check("multipart buffered 200 + Content-Length",
              r.status_code == 200
              and r.headers.get("content-length") is not None
              and r.headers.get("transfer-encoding") is None,
              f"{r.status_code} {dict(r.headers)}")
        check("multipart buffered pixels correct",
              r.status_code == 200 and r.content == want_pixels,
              f"{r.status_code} {len(r.content)} bytes")
        r = _post_render(body, ctype, SIDECAR_URL + "/render?stream=1")
        check("streaming 200 + chunked",
              r.status_code == 200
              and r.headers.get("transfer-encoding") == "chunked"
              and r.headers.get("content-length") is None,
              f"{r.status_code} {dict(r.headers)}")
        check("streaming pixels == buffered pixels",
              r.status_code == 200 and r.content == want_pixels,
              f"{r.status_code} {len(r.content)} bytes")
        r = _post_render(body, ctype, SIDECAR_URL + "/render?stream=0")
        check("stream=0 stays buffered",
              r.status_code == 200
              and r.headers.get("content-length") is not None
              and r.headers.get("transfer-encoding") is None,
              f"{r.status_code} {dict(r.headers)}")

        # ---- /preview: one JPEG per layer + final raw RGB ----
        body, ctype = _mp(good_parts)
        r = httpx.post(SIDECAR_URL + "/preview", content=body,
                       headers={"Content-Type": ctype},
                       timeout=10, trust_env=False)
        check("preview 200 + multipart/x-mixed-replace + chunked",
              r.status_code == 200
              and r.headers.get("content-type", "").startswith("multipart/x-mixed-replace")
              and r.headers.get("transfer-encoding") == "chunked",
              f"{r.status_code} {dict(r.headers)}")
        preview_ok = False
        preview_detail = f"{r.status_code}"
        if r.status_code == 200:
            boundary = r.headers["content-type"].split("boundary=")[1]
            parts = _parse_mixed(r.content, boundary)
            # one layer -> one JPEG (2x2 native, never upscaled)
            # + final raw RGB == the buffered render pixels.
            if len(parts) == 2:
                (ct0, jpeg), (ct1, raw) = parts
                im = Image.open(io.BytesIO(jpeg))
                preview_ok = (ct0 == "image/jpeg" and im.size == (2, 2)
                              and ct1 == "application/octet-stream"
                              and raw == want_pixels)
                preview_detail = (f"{len(parts)} parts, jpeg {im.size} "
                                  f"{len(jpeg)}B, final {len(raw)}B")
            else:
                preview_detail = f"{len(parts)} parts, want 2"
        check("preview 1 layer -> 1 jpeg + final raw RGB == buffered",
              preview_ok, preview_detail)
        r = _post_render(body, ctype, SIDECAR_URL + "/preview")
        # same request, re-sent: the boundary is random per
        # request, so the two responses differ — but the parts
        # must parse the same way.
        check("preview boundary is random per request",
              r.status_code == 200
              and r.headers.get("content-type", "").split("boundary=")[1]
              != boundary,
              f"{r.status_code} {r.headers.get('content-type')}")
        body, ctype = _mp([good_parts[1]])  # meta only, no image
        r = httpx.post(SIDECAR_URL + "/preview", content=body,
                       headers={"Content-Type": ctype},
                       timeout=10, trust_env=False)
        check("preview missing image part -> 400", r.status_code == 400,
              f"{r.status_code} {r.text[:120]}")

        # ---- preview final part == buffered render, all 7 hash cases ----
        # the hook only runs on the /preview path, so this is the
        # proof it moves no pixel: for each case the final raw RGB
        # part of the preview stream must hash-identically match
        # the buffered /render pixels, and the frame count must be
        # one per fx op plus one per block exit.
        for name, dsl_text, w, hgt in CASES:
            dsl = _dsl_for((name, dsl_text, w, hgt))
            img = _tower(w, hgt)
            ref = _render(dsl, img)
            ref_sha = _sha(ref)
            from gigglebitch._rust import pipeline_to_steps
            from gigglebitch.dsl import compile_dsl
            pipe = compile_dsl(dsl, 343)
            meta = {"width": w, "height": hgt, "seed": 343,
                    "steps": pipeline_to_steps(pipe)}
            rgb = img.convert("RGB").tobytes()
            body, ctype = _mp([
                ("image", "image.rgb", "application/octet-stream", rgb),
                ("meta", None, "application/json", json.dumps(meta).encode()),
            ])
            r = httpx.post(SIDECAR_URL + "/preview", content=body,
                           headers={"Content-Type": ctype},
                           timeout=60, trust_env=False)
            ok = False
            detail = f"{r.status_code}"
            if r.status_code == 200:
                boundary = r.headers["content-type"].split("boundary=")[1]
                parts = _parse_mixed(r.content, boundary)
                jpegs = [p for p in parts if p[0] == "image/jpeg"]
                raws = [p for p in parts if p[0] == "application/octet-stream"]
                n_fx = sum(1 for s in meta["steps"] if s["op"] == "effect")
                n_exit = sum(1 for s in meta["steps"] if s["op"] == "exit")
                ok = (len(jpegs) == n_fx + n_exit and len(raws) == 1
                      and hashlib.sha256(raws[0][1]).hexdigest() == ref_sha)
                detail = (f"{len(jpegs)} jpeg (want {n_fx + n_exit}), "
                          f"final {'== buffered' if raws and hashlib.sha256(raws[0][1]).hexdigest() == ref_sha else '!= buffered'}")
            check(f"preview final == buffered, frames per layer: {name}",
                  ok, detail)

        old_json = json.dumps({
            "image_b64": base64.b64encode(img_bytes).decode("ascii"),
            "width": 2, "height": 2, "seed": 343,
            "steps": meta["steps"],
        }).encode()
        r = _post_render(old_json, "application/json")
        check("old JSON body -> 400", r.status_code == 400,
              f"{r.status_code} {r.text[:120]}")
        body, ctype = _mp([good_parts[1]])  # meta only, no image
        r = _post_render(body, ctype)
        check("missing image part -> 400", r.status_code == 400,
              f"{r.status_code} {r.text[:120]}")
        body, ctype = _mp([good_parts[0]])  # image only, no meta
        r = _post_render(body, ctype)
        check("missing meta part -> 400", r.status_code == 400,
              f"{r.status_code} {r.text[:120]}")
        body, ctype = _mp([good_parts[0],
                           ("meta", None, "application/json", b"not json")])
        r = _post_render(body, ctype)
        check("bad meta JSON -> 400", r.status_code == 400,
              f"{r.status_code} {r.text[:120]}")
        trunc = (b"--testboundary123\r\n"
                 b'Content-Disposition: form-data; name="meta"\r\n\r\n'
                 + json.dumps(meta).encode())  # no closing boundary
        r = _post_render(trunc, "multipart/form-data; boundary=testboundary123")
        check("truncated multipart -> 400", r.status_code == 400,
              f"{r.status_code} {r.text[:120]}")
        bad_meta = dict(meta, width=4, height=4)
        body, ctype = _mp([
            ("image", "image.rgb", "application/octet-stream", img_bytes),
            ("meta", None, "application/json", json.dumps(bad_meta).encode()),
        ])
        r = _post_render(body, ctype)
        check("image size mismatch -> 400", r.status_code == 400,
              f"{r.status_code} {r.text[:120]}")
        body, ctype = _mp([good_parts[0], good_parts[0], good_parts[1]])
        r = _post_render(body, ctype)
        check("duplicate image part -> 400", r.status_code == 400,
              f"{r.status_code} {r.text[:120]}")
        big = b"x" * (80 * 1024 * 1024 + 1)
        r = _post_render(big, "multipart/form-data; boundary=testboundary123")
        check("oversized body -> 400", r.status_code == 400,
              f"{r.status_code} {r.text[:120]}")
        check("sidecar still healthy after transport abuse",
              _wait_health(SIDECAR_URL, timeout=5))

        # ---- fallback: sidecar down -> in-process rust, then python ----
        proc.terminate()
        proc.wait(timeout=10)
        check("sidecar_available false after stop", not sidecar_available())
        # the hash loop left the flag at "0" (sidecar-only); the
        # fallback mode needs the flag back on first.
        os.environ["GIGGLE_RUST_CORE"] = "1"
        check("renderer_mode falls to rust-in-process",
              renderer_mode() == "rust-in-process", renderer_mode())
        img = _tower()
        got = _render(CEL, img)
        os.environ.pop("GIGGLE_RENDERER_URL", None)
        want = _render(CEL, img)
        check("sidecar-down fallback renders via in-process rust",
              _sha(got) == _sha(want))
        os.environ["GIGGLE_RENDERER_URL"] = SIDECAR_URL
        os.environ["GIGGLE_RUST_CORE"] = "0"
        got = _render(CEL, img)
        os.environ.pop("GIGGLE_RENDERER_URL", None)
        want = _render(CEL, img)
        check("sidecar-down fallback renders via python",
              _sha(got) == _sha(want))
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=10)
        os.environ.pop("GIGGLE_RENDERER_URL", None)

    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILURES: {FAILURES}")
        raise SystemExit(1)
    print("all sidecar checks passed")


if __name__ == "__main__":
    main()
