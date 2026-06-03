"""Phase 2 (H2): cross-lingual steering vectors (handoff §3).

Build a steering signal in a SOURCE language from the Phase-1 cached value-activations, to be injected
(by models.run_with_steering) during a TARGET-language forward pass. Two constructions:

* **contrast / successor (naive additive, ActAdd; Turner et al. 2308.10248):** the residual-stream
  difference between concept values — ``h[toward] − h[from]``. The "+1 successor direction" averages
  this over consecutive value pairs for a robust "+1 step" direction. This is the NAIVE vector that
  §0's prediction says steers a *linear* concept (years) cleanly but a *circular* one (days) poorly —
  a straight Thu−Wed chord cuts *through* the ring rather than moving along it.
* **geodesic step (on-manifold, circular concepts only):** a tangent step *along* the fitted day-ring
  from ``from`` toward the next value, mapped back to activation space. This is the in-H2 on-manifold
  contrast (NOT the full H3 spherical method) — predicted to beat the naive chord for days.

CONVENTIONS (documented, load-bearing): vectors steer **toward ``to``** (sign: +vector pushes the
model's prediction from ``from`` toward ``to``). The **source language** is recorded explicitly — the
vector is built in one language and applied in the other. All arithmetic is fp32.

These are PURE array functions over the Phase-1 activation tensor ``T`` of shape
``(n_values, n_layers, d_model)`` (row = value in registry index order); run_phase2 does the
extraction (via extract.py, reusing the cache) and hands the tensor in. Unit-testable with no model.
"""

from __future__ import annotations

import numpy as np


def _as_fp32(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float32)


def contrast_vector(T, layer_idx: int, idx_from: int, idx_to: int) -> np.ndarray:
    """Naive additive (ActAdd) steering vector ``h[idx_to] − h[idx_from]`` at ``layer_idx``. fp32."""
    T = _as_fp32(T)
    return (T[idx_to, layer_idx] - T[idx_from, layer_idx]).astype(np.float32)


def successor_direction(T, layer_idx: int, value_order, step: int = 1, circular: bool = False) -> np.ndarray:
    """Mean "+step" direction: average of ``h[v+step] − h[v]`` over consecutive values in
    ``value_order`` (a list of row indices in semantic order). ``circular`` wraps the last→first.
    More robust than a single pair; this is the primary steering vector for the dissociation test."""
    T = _as_fp32(T)
    order = list(value_order)
    n = len(order)
    diffs = []
    last = n if circular else n - step
    for i in range(last):
        a = order[i]
        b = order[(i + step) % n]
        diffs.append(T[b, layer_idx] - T[a, layer_idx])
    return np.mean(diffs, axis=0).astype(np.float32)


def _fit_ring_basis(P: np.ndarray):
    """Top-2 PCA basis + mean of a (n_values, d) cloud — the plane the ring lives in (matches the
    Phase-1 path/PCA machinery)."""
    mean = P.mean(axis=0, keepdims=True)
    Pc = P - mean
    _, _, Vt = np.linalg.svd(Pc, full_matrices=False)
    B = Vt[:2].T                      # (d, 2)
    return mean, B, Pc @ B            # mean, basis, 2-D coords


def geodesic_step(T, layer_idx: int, value_order, idx_from: int, idx_to: int) -> np.ndarray:
    """On-manifold tangent step along the fitted day-ring (circular concepts only). Fit the ring in
    the top-2 PCs, take the **tangent** at ``idx_from`` pointing around the circle toward ``idx_to``
    (perpendicular to the radius, i.e. the local "move along the ring" direction), scaled to one
    inter-value arc, and map back to d-space. Contrast with the straight chord of ``contrast_vector``.
    """
    T = _as_fp32(T)
    P = T[:, layer_idx, :]                      # (n_values, d)
    mean, B, C = _fit_ring_basis(P)             # C: (n_values, 2)
    center = C.mean(axis=0)
    va = C[idx_from] - center
    vb = C[idx_to] - center
    ra = np.linalg.norm(va) + 1e-8
    # tangent at `from` = radius rotated 90°, oriented toward `to` (sign by cross-product z)
    tangent2d = np.array([-va[1], va[0]], dtype=np.float32) / ra
    if np.dot(tangent2d, (vb - va)) < 0:
        tangent2d = -tangent2d
    # scale to one inter-value arc length (mean radius × angular step)
    n = P.shape[0]
    arc = ra * (2.0 * np.pi / n)
    step2d = tangent2d * arc
    return (step2d @ B.T).astype(np.float32)    # map the 2-D tangent back to d-space


def random_equal_norm(vector, seed: int = 0) -> np.ndarray:
    """A random Gaussian vector scaled to the SAME L2 norm as ``vector`` (the ActAdd random control,
    Turner App. F–H). The real steering effect must beat this, else it's a norm/perturbation effect."""
    v = _as_fp32(vector)
    rng = np.random.default_rng(seed)
    r = rng.standard_normal(v.shape).astype(np.float32)
    norm = np.linalg.norm(v)
    rn = np.linalg.norm(r) + 1e-8
    return (r * (norm / rn)).astype(np.float32)


def vector_norm(vector) -> float:
    return float(np.linalg.norm(_as_fp32(vector)))
