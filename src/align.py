"""STUB — Phase 1 (H1): cross-lingual manifold ALIGNMENT.

Future responsibility (do NOT implement in Phase 0):
Quantify whether the EN and ZH concept manifolds extracted by ``extract.py`` are the *same shape*
up to a linear map. Planned contents: per-layer PCA of the per-concept activation matrices;
Procrustes / orthogonal alignment of EN<->ZH point sets (matched by the registry ``index`` field);
shape-intrinsic similarity (CKA, RSA / distance-matrix correlation) vs embedding-dependent measures;
a null model (shuffled value<->value correspondence) and concept controls. Consumes the fp32 cached
tensors keyed by ``run_id`` and the registries' EN<->ZH index alignment.
"""

from __future__ import annotations


def _not_phase0():
    raise NotImplementedError("align.py is a Phase 1 (H1) stub; not implemented in Phase 0.")
