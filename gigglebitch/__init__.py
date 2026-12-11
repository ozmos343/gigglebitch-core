"""gigglebitch — the glitch engine (giGLebITCH: GL + ITCH).

importing the package registers every effect and detector: the
filter modules register themselves into EFFECTS / DETECTORS as a
side effect of import, so consumers never import filters directly
just to make a name resolvable. the public surface is Pipeline,
the EFFECTS / DETECTORS / BLENDS registries, register, and
seed_from; the dsl lives in gigglebitch.dsl (compile_dsl) and is
deliberately not re-exported here, so importing the engine does
not drag in the parser for callers that only render.
"""

from gigglebitch.core import Pipeline, EFFECTS, DETECTORS, register, seed_from
from gigglebitch.blend import BLENDS
import gigglebitch.detectors
import gigglebitch.filters.glitch
import gigglebitch.filters.ascii
import gigglebitch.filters.parity  # rust-only effect stubs (names + params, apply raises)
