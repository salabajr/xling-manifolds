"""STUB — Phase 4 (H4): cross-lingual activation PATCHING.

Future responsibility (do NOT implement in Phase 0):
Causal localization via activation patching — copy residual-stream activations at the readout
position from a clean run in one language into a corrupted run in the other (denoising), and the
reverse (noising), to test whether the concept representation is causally shared across languages.
Uses the residual-stream hook interface in ``models.py`` (which Phase 4 will extend from read-only
to write/patch) and the logit-difference readouts in ``metrics.py``.
"""

from __future__ import annotations


def _not_phase0():
    raise NotImplementedError("patch.py is a Phase 4 (H4) stub; not implemented in Phase 0.")
