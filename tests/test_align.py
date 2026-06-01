"""align.py — property-based correctness tests (handoff §8.2). These ARE the metric verification:
self-similarity, orthogonal/scale invariance of the shape-intrinsic family, hand-checkable toy
values, a null centred near chance, and a known circle passing / line failing the path check."""

import numpy as np
import pytest

from src import align


# ----------------------------- synthetic manifolds -----------------------------
def _orthonormal(d, k, seed):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((d, k)))
    return Q[:, :k]  # (d, k) orthonormal columns


def circle(n=7, d=2048, seed=0, radius=1.0):
    theta = 2 * np.pi * np.arange(n) / n
    coords = np.stack([np.cos(theta), np.sin(theta)], axis=1) * radius  # (n, 2)
    B = _orthonormal(d, 2, seed)                                        # (d, 2)
    return (coords @ B.T).astype(np.float32)                           # (n, d)


def line(n=30, d=2048, seed=1):
    coords = np.linspace(-1, 1, n).reshape(-1, 1)
    B = _orthonormal(d, 1, seed)
    return (coords @ B.T).astype(np.float32)


# ----------------------------- shape-intrinsic: self & invariance -----------------------------
def test_distance_matrix_correlation_self_is_one():
    X = circle(seed=0)
    assert align.distance_matrix_correlation(X, X)["r"] == pytest.approx(1.0, abs=1e-9)


def test_distance_matrix_correlation_invariant_to_rotation_and_scale():
    X = circle(seed=0)
    rng = np.random.default_rng(3)
    Q, _ = np.linalg.qr(rng.standard_normal((X.shape[1], X.shape[1])))
    Xr = (X @ Q) * 3.7  # rotate + isotropic scale
    assert align.distance_matrix_correlation(X, Xr, metric="cosine")["r"] == pytest.approx(1.0, abs=1e-6)


def test_linear_cka_self_one_and_orthogonal_invariant():
    X = circle(seed=0)
    assert align.linear_cka(X, X) == pytest.approx(1.0, abs=1e-9)
    rng = np.random.default_rng(5)
    Q, _ = np.linalg.qr(rng.standard_normal((X.shape[1], X.shape[1])))
    assert align.linear_cka(X, (X @ Q) * 2.0) == pytest.approx(1.0, abs=1e-6)


def test_linear_cka_unrelated_is_low():
    X = circle(seed=0)
    rng = np.random.default_rng(9)
    Y = rng.standard_normal(X.shape).astype(np.float32)
    assert align.linear_cka(X, Y) < 0.6


def test_rbf_cka_self_one():
    X = circle(seed=2)
    assert align.rbf_cka(X, X) == pytest.approx(1.0, abs=1e-6)


def test_linear_cka_toy_hand_value():
    # two identical 1-D features (n=3) -> CKA must be exactly 1
    X = np.array([[1.0], [2.0], [3.0]])
    assert align.linear_cka(X, X.copy()) == pytest.approx(1.0, abs=1e-12)
    # an exactly anti-correlated copy is still CKA=1 (sign-invariant via squared norms)
    assert align.linear_cka(X, -X) == pytest.approx(1.0, abs=1e-12)


def test_participation_ratio_line_vs_circle():
    assert align.participation_ratio(line()) == pytest.approx(1.0, abs=0.15)
    assert align.participation_ratio(circle()) == pytest.approx(2.0, abs=0.2)


def test_intrinsic_dimensionality_matches_per_language():
    # a shared circle in two different embeddings should have matching intrinsic dim (~2)
    a = align.intrinsic_dimensionality(circle(seed=0))
    b = align.intrinsic_dimensionality(circle(seed=1))
    assert abs(a - b) < 0.3


# ----------------------------- embedding-dependent -----------------------------
def test_procrustes_zero_for_rotation_large_for_random():
    X = circle(seed=0)
    rng = np.random.default_rng(7)
    Q, _ = np.linalg.qr(rng.standard_normal((X.shape[1], X.shape[1])))
    assert align.procrustes_disparity(X, X @ Q)["disparity"] == pytest.approx(0.0, abs=1e-6)
    Y = rng.standard_normal(X.shape).astype(np.float32)
    assert align.procrustes_disparity(X, Y)["disparity"] > 0.3


def test_principal_angles_same_vs_orthogonal_plane():
    X = circle(seed=0)
    same = align.principal_angles(X, X * 2.0, k=2)
    assert same["mean_cos"] == pytest.approx(1.0, abs=1e-6)
    # build a circle in a plane orthogonal to X's plane
    d = X.shape[1]
    rng = np.random.default_rng(11)
    Q, _ = np.linalg.qr(rng.standard_normal((d, 4)))
    theta = 2 * np.pi * np.arange(7) / 7
    coords = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    Xa = coords @ Q[:, :2].T
    Xb = coords @ Q[:, 2:4].T  # orthogonal 2-plane
    assert align.principal_angles(Xa, Xb, k=2)["mean_cos"] < 0.2


def test_svcca_flags_degenerate_for_full_rank_few_points():
    # random 7x2048 -> centred rank ~6, reduced_dim ~6 ~ n -> CCA trivially high -> flagged degenerate
    rng = np.random.default_rng(0)
    X = rng.standard_normal((7, 2048)).astype(np.float32)
    Y = rng.standard_normal((7, 2048)).astype(np.float32)
    assert align.svcca(X, Y)["degenerate"] is True


def test_svcca_not_degenerate_for_low_dim_manifold():
    # a clean 2-D circle reduces to ~2 dims, well below n=7 -> NOT degenerate (CCA is legitimate)
    assert align.svcca(circle(n=7), circle(n=7, seed=1))["degenerate"] is False


# ----------------------------- cross-lingual decode -----------------------------
def test_cross_lingual_decode_transfers_when_shared_embedding():
    X = circle(n=7, seed=0)
    idx = np.arange(7)
    rng = np.random.default_rng(0)
    Xz = X + 0.01 * rng.standard_normal(X.shape)  # same embedding + tiny noise
    out = align.run_cross_lingual_decode(X, Xz, idx, geometry="circle", n_period=7, center=False)
    assert out["en2zh"]["r"] > 0.9 and out["zh2en"]["r"] > 0.9


def test_cross_lingual_decode_line_recovers_order():
    X = line(n=30, seed=1)
    idx = np.arange(30)
    rng = np.random.default_rng(2)
    Xz = X + 0.01 * rng.standard_normal(X.shape)
    out = align.run_cross_lingual_decode(X, Xz, idx, geometry="line", n_period=30, center=False)
    assert out["en2zh"]["r"] > 0.9


# ----------------------------- path validation -----------------------------
def test_path_circle_is_simple_closed():
    X = circle(n=7, seed=0)
    out = align.path_is_simple_closed_curve(X, value_order=list(range(7)), closed=True)
    assert out["is_simple"] is True


def test_path_shuffled_order_self_intersects():
    X = circle(n=7, seed=0)
    bad_order = [0, 3, 1, 5, 2, 6, 4]  # scrambled traversal of the circle -> crossings
    out = align.path_is_simple_closed_curve(X, value_order=bad_order, closed=True)
    assert out["is_simple"] is False


def test_path_line_is_monotone_open():
    X = line(n=20, seed=1)
    out = align.path_is_simple_closed_curve(X, value_order=list(range(20)), closed=False)
    assert out["is_monotone"] is True


# ----------------------------- null -----------------------------
def test_reduce_pair_is_lossless():
    # reducing to the joint row-space must leave every metric numerically unchanged
    Xe = circle(7, d=2048, seed=0)
    Xz = circle(7, d=2048, seed=1) * 2.0 + 0.3
    Re, Rz = align.reduce_pair(Xe, Xz)
    assert Re.shape[1] <= 14 and Rz.shape[1] <= 14          # ≤ 2n dims
    assert align.distance_matrix_correlation(Xe, Xz, "cosine")["r"] == pytest.approx(
        align.distance_matrix_correlation(Re, Rz, "cosine")["r"], abs=1e-6)
    assert align.distance_matrix_correlation(Xe, Xz, "euclidean")["r"] == pytest.approx(
        align.distance_matrix_correlation(Re, Rz, "euclidean")["r"], abs=1e-6)
    assert align.linear_cka(Xe, Xz) == pytest.approx(align.linear_cka(Re, Rz), abs=1e-6)
    assert align.rbf_cka(Xe, Xz) == pytest.approx(align.rbf_cka(Re, Rz), abs=1e-5)
    assert align.procrustes_disparity(Xe, Xz)["disparity"] == pytest.approx(
        align.procrustes_disparity(Re, Rz)["disparity"], abs=1e-5)


def test_translation_invariance_of_rsa_distances():
    # A point-cloud translation (the language-offset analogue): Y = X + constant vector. The genuinely
    # translation-invariant RSA distances are EUCLIDEAN and CENTERED-COSINE; raw cosine is NOT; and
    # correlation distance is NOT either (it is invariant to a per-vector affine, not a cloud shift).
    X = circle(n=7, d=64, seed=0)
    rng = np.random.default_rng(1)
    shift = rng.standard_normal(64) * 5.0           # large constant offset added to every point
    Y = X + shift
    eucl = align.distance_matrix_correlation(X, Y, "euclidean")["r"]
    cos_cen = align.distance_matrix_correlation(X, Y, "cosine", center_cloud=True)["r"]
    cos_unc = align.distance_matrix_correlation(X, Y, "cosine")["r"]
    assert eucl == pytest.approx(1.0, abs=1e-6)      # euclidean: translation-invariant ✓
    assert cos_cen == pytest.approx(1.0, abs=1e-6)   # centered cosine: offset removed ✓
    assert cos_unc < 0.999                           # raw cosine: contaminated by the translation ✗
    # correlation distance is NOT cloud-translation-invariant (it is per-vector); confirm it moves:
    corr = align.distance_matrix_correlation(X, Y, "correlation")["r"]
    assert corr < 0.999


def test_order_aware_ring_test_circle_vs_random():
    # a clean ring: the semantic order is a special-short closed tour -> low p; a scrambled order isn't
    X = circle(n=8, d=64, seed=0)
    good = align.order_aware_ring_test(X, list(range(8)), n_perm=2000, seed=0)
    assert good["p_value"] < 0.05 and good["shorter_than_random"]
    rng = np.random.default_rng(3)
    scrambled = list(rng.permutation(8))
    bad = align.order_aware_ring_test(X, scrambled, n_perm=2000, seed=0)
    assert bad["p_value"] > good["p_value"]          # scrambled order is not specially short


def test_order_aware_ring_test_no_structure_high_p():
    # random points have no special order -> p should not be small
    rng = np.random.default_rng(5)
    X = rng.standard_normal((10, 64))
    out = align.order_aware_ring_test(X, list(range(10)), n_perm=2000, seed=0)
    assert out["p_value"] > 0.05


def test_offset_bootstrap_ci_brackets_mean():
    den, yen = circle(7, d=64, seed=1), line(20, d=64, seed=2)
    rng = np.random.default_rng(0)
    off = rng.standard_normal(64) * 0.5
    dzh = den + off + 0.01 * rng.standard_normal(den.shape)
    yzh = yen + off + 0.01 * rng.standard_normal(yen.shape)
    out = align.offset_direction_analysis(den, dzh, np.arange(7), 7, yen, yzh, np.arange(20), 20,
                                          n_null=300, n_boot=300)
    cb = out["cosine_bootstrap"]
    assert cb["ci2.5"] <= cb["mean"] <= cb["ci97.5"]
    assert out["conclusion"].startswith("evidence for a shared language-offset")  # downgraded wording
    assert "global" not in out["conclusion"]


def test_language_offset_convention():
    X = circle(n=7, d=32, seed=0)
    off = np.array([1.0, 2.0, 3.0] + [0.0] * 29)
    got = align.language_offset(X, X + off)
    assert np.allclose(got, off, atol=1e-5)  # mean(ZH) - mean(EN)


def test_offset_direction_shared_axis():
    rng = np.random.default_rng(0)
    d = 64
    den, yen = circle(7, d=d, seed=1), line(20, d=d, seed=2)
    off = rng.standard_normal(d) * 0.5                       # ONE global offset for both concepts
    dzh = den + off + 0.001 * rng.standard_normal(den.shape)
    yzh = yen + off + 0.001 * rng.standard_normal(yen.shape)
    out = align.offset_direction_analysis(den, dzh, np.arange(7), 7, yen, yzh, np.arange(20), 20,
                                          geom_days="circle", geom_years="line", n_null=500)
    assert out["cosine_days_years"] > 0.9
    assert out["cosine_beats_null"] is True
    assert out["transfer_years_to_days"] > 0.5               # subtracting years-offset fixes days
    assert out["conclusion"].startswith("evidence for a shared language-offset")  # downgraded (§4)
    assert "global" not in out["conclusion"]


def test_offset_direction_per_concept():
    rng = np.random.default_rng(3)
    d = 64
    den, yen = circle(7, d=d, seed=1), line(20, d=d, seed=2)
    dzh = den + rng.standard_normal(d)                       # independent per-concept offsets
    yzh = yen + rng.standard_normal(d)
    out = align.offset_direction_analysis(den, dzh, np.arange(7), 7, yen, yzh, np.arange(20), 20,
                                          geom_days="circle", geom_years="line", n_null=500)
    assert out["cosine_days_years"] < 0.5
    assert out["conclusion"] == "per-concept centering"


def test_label_shuffled_null_centered_near_chance():
    X = circle(n=7, seed=0)
    fn = align.primary_metric_fn()
    out = align.label_shuffled_null(fn, X, X.copy(), n_shuffles=300, seed=0)
    assert out["real"] == pytest.approx(1.0, abs=1e-6)      # identical manifolds
    assert abs(out["null_mean"]) < 0.5                       # shuffled labels -> low correlation
    assert out["percentile"] > 0.95                          # real clears the null
    assert out["p_value"] < 0.05
