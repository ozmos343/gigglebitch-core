# gigglebitch engine — canonical home

- this repo IS the engine now. it was copied from
  `~/workspace/glitch-engine/source/` on 2026-12-04 and renamed
  `glitche` -> `gigglebitch` at oz's direction; the split into this
  repo (Dec 5, 2026) made this copy canonical. the api consumes it
  as the installed `gigglebitch` package (see the root
  pyproject.toml), not as a vendored directory.
- provenance: that upstream source was the `glitche` engine — the
  ios app of the same lineage that inspired this project, not our
  product. the product is gigglebitch; glitche is the app that
  inspired it.
- api logic lives in the gigglebitch (api) repo's server.py, not
  here. engine changes land here; the api picks them up by
  reinstalling / re-pinning the package.
