"""steer.py + steering hook + steering metric (handoff §9.8)."""

import numpy as np
import torch

from src import metrics, models, steer


# ----------------------------- steering-vector builders -----------------------------
def _toy_T(n=7, L=4, d=16, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, L, d)).astype(np.float32)


def test_contrast_vector():
    T = _toy_T()
    v = steer.contrast_vector(T, 2, 1, 3)
    assert np.allclose(v, T[3, 2] - T[1, 2], atol=1e-5)


def test_successor_direction_is_mean_of_consecutive():
    T = _toy_T(n=5, L=3, d=8)
    order = [0, 1, 2, 3, 4]
    got = steer.successor_direction(T, 1, order, step=1, circular=False)
    expect = np.mean([T[i + 1, 1] - T[i, 1] for i in range(4)], axis=0)
    assert np.allclose(got, expect, atol=1e-5)


def test_random_equal_norm_matches_norm_not_direction():
    T = _toy_T()
    v = steer.contrast_vector(T, 0, 1, 2)
    r = steer.random_equal_norm(v, seed=3)
    assert np.isclose(np.linalg.norm(r), np.linalg.norm(v), atol=1e-4)
    cos = float(v @ r / (np.linalg.norm(v) * np.linalg.norm(r) + 1e-9))
    assert abs(cos) < 0.7  # not aligned with the real vector


def test_geodesic_step_is_tangent_on_a_ring():
    # build a clean ring in 2 dims embedded in d
    n, d = 8, 16
    theta = 2 * np.pi * np.arange(n) / n
    coords = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    rng = np.random.default_rng(0)
    Q, _ = np.linalg.qr(rng.standard_normal((d, 2)))
    P = coords @ Q.T  # (n, d) ring
    T = P[:, None, :].astype(np.float32)  # (n, 1, d)
    g = steer.geodesic_step(T, 0, list(range(n)), 0, 1)
    # the geodesic (tangent) step should be ~orthogonal to the radius at point 0 (centered)
    center = P.mean(0)
    radius0 = P[0] - center
    cos_radial = float(g @ radius0 / (np.linalg.norm(g) * np.linalg.norm(radius0) + 1e-9))
    assert abs(cos_radial) < 0.25  # tangent ⟂ radius
    assert np.linalg.norm(g) > 1e-3


# ----------------------------- steering hook (mock) -----------------------------
def test_steering_hook_moves_intended_logit():
    h = models.MockHandle(mock_n_layers=4, mock_d_model=16, seed=0)
    tok = 123
    # a vector aligned with the unembed column for `tok` should raise logit(tok) when injected
    vec = h._Wu[:, tok].numpy().astype(np.float32)
    prompt = "the answer is"
    base = h.get_logits(prompt)[tok].item()
    steered = h.run_with_steering(prompt, vec, layer=2, coefficient=5.0, position_spec="all")[tok].item()
    assert steered > base + 1e-3  # injecting toward tok raised its logit


def test_steering_zero_coefficient_is_noop():
    h = models.MockHandle(seed=1)
    vec = np.ones(h.d_model, dtype=np.float32)
    prompt = "hello world today"
    base = h.get_logits(prompt)
    steered = h.run_with_steering(prompt, vec, layer=1, coefficient=0.0, position_spec="all")
    assert torch.allclose(base, steered, atol=1e-5)


# ----------------------------- steering metric -----------------------------
def test_steering_effect_zero_when_no_change():
    rng = np.random.default_rng(0)
    logits = torch.tensor(rng.standard_normal(50), dtype=torch.float32)
    out = metrics.steering_effect(logits, logits.clone(), vocab_ids=[1, 2, 3, 4], id_toward=2, id_from=1)
    assert abs(out["norm_shift"]) < 1e-6 and abs(out["raw_shift"]) < 1e-6


def test_steering_effect_positive_when_toward_boosted():
    logits = torch.zeros(50, dtype=torch.float32)
    steered = logits.clone(); steered[2] += 3.0  # boost the 'toward' token
    out = metrics.steering_effect(logits, steered, vocab_ids=[1, 2, 3, 4], id_toward=2, id_from=1)
    assert out["norm_shift"] > 0 and out["raw_shift"] > 0


def test_offtarget_preservation_identity():
    rng = np.random.default_rng(0)
    logits = torch.tensor(rng.standard_normal(40), dtype=torch.float32)
    out = metrics.offtarget_preservation(logits, logits.clone(), concept_ids=[0, 1, 2])
    assert out["kl_steered_vs_unsteered"] < 1e-6 and out["offtarget_top1_preserved"] is True


# ----------------------------- verdict classification (degradation ≠ resistance) -----------------------------
def test_concept_state_distinguishes_degradation_from_resistance():
    from src.run_phase2 import _concept_state
    # CLEAN: a direction with a control-gated passing claim
    clean = {("years", "en2zh"): {"claim_passed": True,
             "per_coef": [{"beats_random": True, "mean_effect": 0.5, "offtarget_top1_preserved": True}]}}
    assert _concept_state(clean, "years") == "clean"
    # DEGRADES: large effect that beats random but off-target broken at every coef (NOT resistance)
    degr = {("days", "en2zh"): {"claim_passed": False,
            "per_coef": [{"beats_random": True, "mean_effect": 1.2, "offtarget_top1_preserved": False}]}}
    assert _concept_state(degr, "days") == "degrades"
    # NULL: no effect beats the control (genuine resistance / no movement)
    null = {("days", "en2zh"): {"claim_passed": False,
            "per_coef": [{"beats_random": False, "mean_effect": 0.01, "offtarget_top1_preserved": True}]}}
    assert _concept_state(null, "days") == "null"
