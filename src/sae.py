"""STUB — Phase 5 (H5): SPARSE AUTOENCODER (SAE) analysis.

Future responsibility (do NOT implement in Phase 0):
Use Qwen-Scope residual-stream SAEs to test whether the SAME sparse features fire for a concept in
both languages (language-agnostic concept features) and to group co-firing features (Ising-style).
The dev-scale SAEs (``Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_{50,100}``, verified) are trained on the
BASE model — relevant to the base-vs-instruct dev-model choice flagged in the README. Consumes the
model handle from ``models.py`` and the cached activations from ``extract.py``.
"""

from __future__ import annotations


def _not_phase0():
    raise NotImplementedError("sae.py is a Phase 5 (H5) stub; not implemented in Phase 0.")
