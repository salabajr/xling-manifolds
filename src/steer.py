"""STUB — Phase 2/3 (H2/H3): cross-lingual STEERING.

Future responsibility (do NOT implement in Phase 0):
Build concept-difference / direction vectors in one language and test whether adding them steers
behavior in the OTHER language (ActAdd-style activation addition). Phase 3 extends this to
geodesic / spherical steering along the manifold (see ``spherical.py``). Steering effects are read
out with the logit-difference metrics in ``metrics.py`` (normalized per language). Consumes cached
activations + the model handle from ``models.py``.
"""

from __future__ import annotations


def _not_phase0():
    raise NotImplementedError("steer.py is a Phase 2/3 (H2/H3) stub; not implemented in Phase 0.")
