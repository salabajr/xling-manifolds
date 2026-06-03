"""Phase 3 (H3): geometry-aware ON-MANIFOLD steering — the head-to-head against Phase-2 naive additive.

WHAT MOTIVATES THIS (honest, handoff §0): prior phases did NOT establish that geometry dictates the
intervention, and they do NOT predict an H3 win. Phase 2's in-H2 geodesic contrast was *underpowered*
(adjacent-day chord ≈ tangent). What is real: for the CIRCULAR concept (days), naive additive steering
was DESTRUCTIVE at moderate strength (moved the concept but blew up off-target KL), while the LINEAR
concept (years) steered cleanly across a broad range. H3 asks the properly-powered question: does a
genuinely on-manifold method steer days with LESS off-target degradation than the naive chord?

THE METHODS
-----------
* **Spherical rotation (primary; You et al., Spherical-Steering).** The verifiable CORE is
  NORM PRESERVATION: naive additive `h + c·d` changes ‖h‖ (their argued cause of degradation); spherical
  steering ROTATES `h` toward the target direction along the great circle on the sphere of radius ‖h‖,
  preserving ‖h‖. Rotation by angle θ in the plane spanned by {h, t}:
      u = h/‖h‖ ; t̂ = (t − (t·u)u)/‖t − (t·u)u‖ ; u' = cos θ · u + sin θ · t̂ ; h' = ‖h‖ · u'.
  Distinct from additive by construction (preserves norm) — this IS the power check (§3): the two methods
  are genuinely geometrically different, NOT the chord≈tangent near-degeneracy of Phase 2.
  ⚠️ VERIFICATION PENDING: the exact You et al. blend / hyperparameters (κ, α, β) and their layer-19
  defaults must be reconciled against arXiv 2602.08169 + `chili-lab/Spherical-Steering` before the result
  is treated as final (web was transiently unavailable at implementation time). The norm-preserving
  rotation below is the canonical operation; if the paper's form differs materially, update + re-run.

* **Large faithful geodesic step (secondary; fixes the Phase-2 power flaw).** A NON-adjacent on-ring step
  (e.g. Monday→Thursday) where the geodesic arc and the straight chord genuinely diverge, so the on/off-
  manifold contrast finally has power. Uses the Phase-1 ring fit, not a coarse adjacent tangent.

All fp32. Steering convention: rotate/step TOWARD the target value; source language recorded by caller.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-8


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > EPS else v


def spherical_rotate(h: np.ndarray, target_dir, t: float) -> np.ndarray:
    """Slerp the activation ``h`` a FRACTION ``t`` ∈ [0,1] of the way toward unit direction
    ``target_dir`` along the great circle, **preserving ‖h‖** (You et al., Spherical Steering, exact
    form): with û = h/‖h‖, μ = target/‖target‖, θ = arccos(û·μ),
        ĥ' = sin((1−t)θ)/sin θ · û + sin(tθ)/sin θ · μ ;  h' = ‖h‖ · ĥ'.
    t=0 → h unchanged; t=1 → rotated fully onto μ. Returns h unchanged if degenerate. fp32."""
    h = np.asarray(h, dtype=np.float32)
    norm = float(np.linalg.norm(h))
    if norm < EPS:
        return h.copy()
    u = h / norm
    mu = _unit(np.asarray(target_dir, dtype=np.float32))
    d = float(np.clip(u @ mu, -1.0, 1.0))
    theta = float(np.arccos(d))
    s = np.sin(theta)
    if s < EPS:                               # already (anti)parallel → no rotation
        return h.copy()
    u_rot = (np.sin((1 - t) * theta) / s) * u + (np.sin(t * theta) / s) * mu
    return (norm * u_rot).astype(np.float32)  # ‖h'‖ == ‖h‖ exactly


def spherical_steer_batch(H: np.ndarray, target_dir, t: float) -> np.ndarray:
    """Vectorized Slerp of each row of ``H`` ([n_pos, d]) a fraction ``t`` toward a shared target
    direction; preserves each row's norm. (Matches :func:`spherical_rotate` per row.)"""
    H = np.asarray(H, dtype=np.float32)
    mu = _unit(np.asarray(target_dir, dtype=np.float32))
    norms = np.linalg.norm(H, axis=1, keepdims=True)
    U = np.divide(H, norms, out=np.zeros_like(H), where=norms > EPS)
    d = np.clip(U @ mu, -1.0, 1.0)
    theta = np.arccos(d)[:, None]
    s = np.sin(theta)
    co = np.divide(np.sin((1 - t) * theta), s, out=np.zeros_like(theta), where=s > EPS)
    ct = np.divide(np.sin(t * theta), s, out=np.zeros_like(theta), where=s > EPS)
    out = norms * (co * U + ct * mu[None, :])
    bad = ((norms <= EPS) | (s <= EPS)).ravel()   # degenerate / aligned → unchanged
    out[bad] = H[bad]
    return out.astype(np.float32)


def large_geodesic_step(T, layer_idx: int, value_order, idx_from: int, idx_to: int) -> np.ndarray:
    """On-ring arc step from ``idx_from`` toward ``idx_to`` for a possibly NON-adjacent pair, computed on
    the fitted ring (top-2 PCs). At a large angular separation the arc tangent and the straight chord
    diverge materially, so the on/off-manifold contrast has power (unlike Phase 2's adjacent step). The
    returned vector is the arc's initial tangent at ``idx_from``, scaled to the chord length so it is
    norm-comparable to the naive chord for the same pair."""
    T = np.asarray(T, dtype=np.float32)
    P = T[:, layer_idx, :]                          # (n_values, d)
    mean = P.mean(axis=0, keepdims=True)
    Pc = P - mean
    _, _, Vt = np.linalg.svd(Pc, full_matrices=False)
    B = Vt[:2].T                                     # (d, 2)
    C = Pc @ B                                        # (n, 2) ring coords
    center = C.mean(axis=0)
    a = C[idx_from] - center
    b = C[idx_to] - center
    ra = np.linalg.norm(a) + EPS
    tangent2d = np.array([-a[1], a[0]], dtype=np.float32) / ra   # ⟂ radius at `from`
    if np.dot(tangent2d, (b - a)) < 0:               # orient toward `to` around the ring
        tangent2d = -tangent2d
    chord_len = float(np.linalg.norm(P[idx_to] - P[idx_from]))   # match naive-chord norm
    step = (tangent2d / (np.linalg.norm(tangent2d) + EPS)) * chord_len
    return (step @ B.T).astype(np.float32)           # back to d-space
