"""spherical.py — the defining properties of on-manifold steering (handoff §7.9).

The point of unit-testing here (vs trusting an unseen repo): the H3 claim is a CLEANLINESS comparison,
so the on-manifold method must (a) preserve norm exactly — its defining property and the stated mechanism
for avoiding degradation — and (b) be GENUINELY distinct from naive additive (the power check). If these
hold, a null result is a real null, not a re-implementation bug."""

import numpy as np

from src import spherical


def test_spherical_rotation_preserves_norm():
    rng = np.random.default_rng(0)
    h = rng.standard_normal(64).astype(np.float32) * 3.0
    t = rng.standard_normal(64).astype(np.float32)
    for ang in (0.05, 0.2, 0.5, 1.0):
        h2 = spherical.spherical_rotate(h, t, ang)
        assert np.isclose(np.linalg.norm(h2), np.linalg.norm(h), rtol=1e-5)  # NORM PRESERVED (defining)


def test_spherical_zero_angle_is_identity():
    rng = np.random.default_rng(1)
    h = rng.standard_normal(32).astype(np.float32)
    t = rng.standard_normal(32).astype(np.float32)
    assert np.allclose(spherical.spherical_rotate(h, t, 0.0), h, atol=1e-6)


def test_spherical_rotates_toward_target():
    # after rotation, cosine(h', t) should increase (we moved toward the target direction)
    rng = np.random.default_rng(2)
    h = rng.standard_normal(48).astype(np.float32)
    t = rng.standard_normal(48).astype(np.float32)
    cos0 = float(h @ t / (np.linalg.norm(h) * np.linalg.norm(t)))
    h2 = spherical.spherical_rotate(h, t, 0.3)
    cos1 = float(h2 @ t / (np.linalg.norm(h2) * np.linalg.norm(t)))
    assert cos1 > cos0


def test_spherical_distinct_from_additive_power_check():
    # THE POWER CHECK: additive changes norm; spherical does not -> the methods are genuinely distinct
    rng = np.random.default_rng(3)
    h = rng.standard_normal(64).astype(np.float32)
    t = spherical._unit(rng.standard_normal(64).astype(np.float32))
    additive = h + 2.0 * t                       # naive: changes norm
    spher = spherical.spherical_rotate(h, t, 0.5)  # spherical: preserves norm
    add_change = abs(np.linalg.norm(additive) - np.linalg.norm(h))
    sph_change = abs(np.linalg.norm(spher) - np.linalg.norm(h))
    assert sph_change < 1e-4                      # spherical preserves norm to float precision
    assert add_change > 100 * (sph_change + 1e-9)  # additive changes it by orders of magnitude more (seed-robust)


def test_spherical_batch_matches_rowwise():
    rng = np.random.default_rng(4)
    H = rng.standard_normal((5, 32)).astype(np.float32)
    t = rng.standard_normal(32).astype(np.float32)
    batch = spherical.spherical_steer_batch(H, t, 0.25)
    for i in range(5):
        assert np.allclose(batch[i], spherical.spherical_rotate(H[i], t, 0.25), atol=1e-5)


def _ring(n, d, seed=0):
    theta = 2 * np.pi * np.arange(n) / n
    coords = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((d, 2)))
    return (coords @ Q.T)[:, None, :].astype(np.float32)  # (n,1,d)


def test_apply_steer_torch_spherical_preserves_norm_additive_does_not():
    # the injection-hook helper (torch path the real model uses): spherical preserves per-row norm,
    # additive changes it — the power check, end-to-end through the code the GPU run executes
    import torch
    from src.models import ModelHandle
    h = torch.randn(3, 5, 16)
    vec = torch.randn(16).numpy()
    spher = ModelHandle._apply_steer(h, vec, 0.3, "spherical")
    add = ModelHandle._apply_steer(h, vec, 0.3, "additive")
    assert torch.allclose(spher.norm(dim=-1), h.norm(dim=-1), rtol=1e-4)        # spherical: norm preserved
    assert not torch.allclose(add.norm(dim=-1), h.norm(dim=-1), rtol=1e-3)      # additive: norm changes


def test_multivec_batched_matches_single():
    # the batching speedup must be EXACT: B vectors in one forward == B separate single-vector forwards
    import torch
    from src import models
    h = models.MockHandle(mock_n_layers=4, mock_d_model=16, seed=0)
    text = "the answer is"
    rng = np.random.default_rng(0)
    vecs = [rng.standard_normal(16).astype(np.float32) for _ in range(3)]
    for method in ("additive", "spherical"):
        batched = h.run_with_steering_multivec(text, vecs, layer=2, coefficient=0.3, method=method)  # [B,seq,vocab]
        for b, v in enumerate(vecs):
            single = h.run_with_steering(text, v, layer=2, coefficient=0.3, method=method,
                                         position_spec="all", all_positions=True)
            assert torch.allclose(batched[b], single, atol=1e-4), f"{method} batch row {b} mismatch"


def test_large_geodesic_diverges_from_chord_where_adjacent_does_not():
    # the Phase-2 power flaw fixed: adjacent arc≈chord (high cos), but a LARGE step's arc⟂s the chord more
    T = _ring(8, 32, seed=0)
    order = list(range(8))
    chord = lambda a, b: (T[b, 0] - T[a, 0])
    def cos(u, v):
        return abs(float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9)))
    adj_arc = spherical.large_geodesic_step(T, 0, order, 0, 1)
    far_arc = spherical.large_geodesic_step(T, 0, order, 0, 4)   # Monday->"Thursday"-ish, big arc
    assert cos(adj_arc, chord(0, 1)) > cos(far_arc, chord(0, 4))  # divergence grows with step size
