"""Phase 1 (H1): shared-concept-geometry metrics — SHAPE vs EMBEDDING (plan §7-H1, handoff §3).

The central methodological commitment: **never collapse SHAPE and EMBEDDING into one number.** A
manifold can be the *same shape* in EN and ZH yet sit *differently* in the residual stream (rotated,
scaled, or shifted by a language-bias offset). So we report two metric families:

* **shape-intrinsic** (invariant to rotation/scale/translation): distance-matrix correlation
  [PRIMARY-ENDPOINT metric], linear & RBF CKA, intrinsic dimensionality.
* **embedding-dependent** (sensitive to where it sits): Procrustes disparity, SVCCA, principal angles.

Plus a **cross-lingual decoder** (train a probe in one language, test in the other) with a
language-mean-centering control, **path validation** (is the days manifold really a closed curve?),
and a mandatory **label-shuffled null** that every reported metric is scored against.

All public functions take index-MATCHED arrays ``X_en, X_zh`` of shape ``(n_values, d_model)`` (row i
is the same concept value in both languages, per the registry ``index``). Inputs are fp32; metric
internals promote to float64 for numerical stability and return Python floats / small dicts.

Correctness is guaranteed by property-based unit tests (``tests/test_align.py``): self-similarity
(metric of a manifold against itself), orthogonal/scale invariance of the shape-intrinsic family,
hand-computed toy values, a null centred near chance, and a known circle passing / line failing the
path check (handoff §8.2 / §10 "check CKA against a known reference on toy data").
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import procrustes as _scipy_procrustes
from scipy.spatial.distance import pdist, squareform
from scipy.linalg import orthogonal_procrustes
from scipy.stats import spearmanr

EPS = 1e-12


def _as2d(X) -> np.ndarray:
    A = np.asarray(X, dtype=np.float64)
    if A.ndim != 2:
        raise ValueError(f"expected (n_values, d_model), got shape {A.shape}")
    return A


def _col_center(X: np.ndarray) -> np.ndarray:
    return X - X.mean(axis=0, keepdims=True)


def reduce_pair(X_en, X_zh):
    """Project the index-matched pair onto an orthonormal basis of their (UNCENTERED) joint row-space
    (≤ 2n dims). This is an ISOMETRY on the points — it preserves every inner product, distance, and
    the mean — so EVERY metric here (cosine/euclidean RSA, linear & RBF CKA, Procrustes, principal
    angles, SVCCA, participation-ratio idim) is computed IDENTICALLY but on (≤2n)-dim vectors instead
    of d_model=2048. With n=126 (years) that's ~64× fewer flops, losslessly — the difference between a
    37-minute null and a ~30-second one. Apply once at a call site, then run all metrics on the result."""
    A = _as2d(X_en)
    B = _as2d(X_zh)
    nA = A.shape[0]
    M = np.vstack([A, B])
    _, s, Vt = np.linalg.svd(M, full_matrices=False)
    tol = (s[0] * 1e-9) if (s.size and s[0] > 0) else 0.0
    k = max(1, int((s > tol).sum()))
    R = M @ Vt[:k].T            # (2n, k); rows of M lie in span(Vt[:k]) so this loses nothing
    return R[:nA], R[nA:]


# =============================================================================================
# SHAPE-INTRINSIC metrics
# =============================================================================================
def distance_matrix(X: np.ndarray, metric: str = "cosine", center_cloud: bool = False) -> np.ndarray:
    """Value×value pairwise-distance matrix. metric ∈ {cosine, euclidean, correlation, geodesic}.

    TRANSLATION-INVARIANCE w.r.t. a POINT-CLOUD shift by a constant vector (= the EN↔ZH language-offset):
      * ``euclidean``   — **translation-invariant** (d(a+t,b+t)=d(a,b)); NOT scale-invariant.
      * ``cosine``      — angle from the ORIGIN: invariant to global isotropic scaling but **NOT
        translation**. A cloud shift (the language-offset) changes cosine distances, so raw-cosine RSA
        can be contaminated by that offset.
      * ``correlation`` — 1 − Pearson r between two activation vectors; invariant to a PER-VECTOR
        affine (adding a scalar·1 or scaling a vector's own components) but **NOT** to a cloud shift by
        an arbitrary vector t (corr(a+t,b+t) ≠ corr(a,b)). So correlation is **NOT** the fix for the
        language-offset — do not treat it as translation-invariant here.
    The genuinely cloud-translation-invariant RSA choices are **euclidean** or **cosine with
    ``center_cloud=True``** (subtracts the cloud mean over values, removing the offset)."""
    X = _as2d(X)
    if center_cloud:
        X = X - X.mean(axis=0, keepdims=True)
    if metric == "geodesic":
        return _geodesic_distance_matrix(X)
    if metric not in ("cosine", "euclidean", "correlation"):
        raise ValueError(f"unknown metric {metric!r}")
    return squareform(pdist(X, metric=metric))


def _geodesic_distance_matrix(X: np.ndarray, k: int = 3) -> np.ndarray:
    """k-NN graph shortest-path (geodesic) distances. UNRELIABLE at low point counts — exposed for
    completeness but cosine/euclidean is the default for the 7-12-point concepts (handoff §3.1)."""
    from scipy.sparse.csgraph import shortest_path

    n = X.shape[0]
    D = squareform(pdist(X, metric="euclidean"))
    k = min(k, n - 1)
    G = np.full((n, n), np.inf)
    for i in range(n):
        nn = np.argsort(D[i])[: k + 1]  # includes self
        for j in nn:
            G[i, j] = G[j, i] = D[i, j]
    np.fill_diagonal(G, 0.0)
    sp = shortest_path(G, method="D", directed=False)
    if not np.isfinite(sp).all():  # disconnected graph -> fall back, flag via inf->max
        sp[~np.isfinite(sp)] = np.nanmax(sp[np.isfinite(sp)]) * 2
    return sp


def _upper_offdiag(D: np.ndarray) -> np.ndarray:
    n = D.shape[0]
    iu = np.triu_indices(n, k=1)
    return D[iu]


def distance_matrix_correlation(X_en, X_zh, metric: str = "cosine", corr: str = "spearman",
                                center_cloud: bool = False) -> dict:
    """**PRIMARY-ENDPOINT metric.** Spearman (default) correlation between the within-EN and within-ZH
    pairwise-distance matrices (upper-triangular, off-diagonal). r≈1 ⇒ the two distance geometries
    agree. Higher is more shared.

    INVARIANCE CAVEAT: this inherits the chosen ``metric``'s invariances (see :func:`distance_matrix`).
    With ``metric='cosine'`` it is NOT translation-invariant, so the EN↔ZH language-offset can inflate
    or deflate it; use ``metric='correlation'`` or ``center_cloud=True`` for a translation-invariant
    reading. Report both and compare (the gap quantifies the offset's contribution to the RSA)."""
    Den = _upper_offdiag(distance_matrix(X_en, metric, center_cloud=center_cloud))
    Dzh = _upper_offdiag(distance_matrix(X_zh, metric, center_cloud=center_cloud))
    if corr == "spearman":
        r, p = spearmanr(Den, Dzh)
    elif corr == "pearson":
        r = float(np.corrcoef(Den, Dzh)[0, 1])
        p = float("nan")
    else:
        raise ValueError(f"unknown corr {corr!r}")
    return {"r": float(r), "p": float(p), "metric": metric, "corr": corr,
            "n_pairs": int(Den.size)}


def linear_cka(X_en, X_zh) -> float:
    """Linear CKA (Kornblith et al. 2019): ||Yᵀ X||_F² / (||XᵀX||_F · ||YᵀY||_F) on column-centred
    X, Y. Invariant to orthogonal transforms + isotropic scaling; CKA(X,X)=1."""
    X = _col_center(_as2d(X_en))
    Y = _col_center(_as2d(X_zh))
    num = np.linalg.norm(Y.T @ X, ord="fro") ** 2
    den = np.linalg.norm(X.T @ X, ord="fro") * np.linalg.norm(Y.T @ Y, ord="fro")
    return float(num / (den + EPS))


def _rbf_gram(X: np.ndarray, sigma: float) -> np.ndarray:
    sq = squareform(pdist(X, metric="sqeuclidean"))
    return np.exp(-sq / (2.0 * sigma ** 2 + EPS))


def _median_bandwidth(X: np.ndarray) -> float:
    d = pdist(X, metric="euclidean")
    med = np.median(d[d > 0]) if np.any(d > 0) else 1.0
    return float(med) if med > 0 else 1.0


def _hsic(K: np.ndarray, L: np.ndarray) -> float:
    n = K.shape[0]
    H = np.eye(n) - np.ones((n, n)) / n
    return float(np.trace(K @ H @ L @ H))  # the 1/(n-1)^2 constant cancels in the CKA ratio


def rbf_cka(X_en, X_zh, sigma_en: float | None = None, sigma_zh: float | None = None) -> float:
    """RBF (Gaussian) CKA via HSIC with double-centring; bandwidth = per-matrix median heuristic.
    Catches nonlinear shared structure linear CKA misses. CKA(X,X)=1."""
    X = _as2d(X_en)
    Y = _as2d(X_zh)
    sx = sigma_en or _median_bandwidth(X)
    sy = sigma_zh or _median_bandwidth(Y)
    K = _rbf_gram(X, sx)
    L = _rbf_gram(Y, sy)
    hkl = _hsic(K, L)
    hkk = _hsic(K, K)
    hll = _hsic(L, L)
    return float(hkl / (np.sqrt(hkk * hll) + EPS))


def cka(X_en, X_zh, kernel: str = "linear") -> float:
    return linear_cka(X_en, X_zh) if kernel == "linear" else rbf_cka(X_en, X_zh)


def participation_ratio(X) -> float:
    """PR = (Σλ)² / Σλ² of the PCA eigenvalues — a soft effective dimensionality. Reliable at low
    point counts (it's a ratio of eigenvalue moments). days≈2 (circle in a plane), years≈1 (line)."""
    Xc = _col_center(_as2d(X))
    # eigenvalues of the covariance = (singular values)^2 / (n-1)
    s = np.linalg.svd(Xc, compute_uv=False)
    lam = s ** 2
    if lam.sum() <= EPS:
        return 0.0
    return float((lam.sum() ** 2) / (np.sum(lam ** 2) + EPS))


def _twonn(X) -> float:
    """TwoNN intrinsic-dimension estimator (Facco et al. 2017). Needs more points than PR; exposed
    for the years concept (≥~30 points). Returns NaN if too few points."""
    X = _as2d(X)
    n = X.shape[0]
    if n < 10:
        return float("nan")
    D = squareform(pdist(X, metric="euclidean"))
    np.fill_diagonal(D, np.inf)
    r = np.sort(D, axis=1)
    mu = r[:, 1] / (r[:, 0] + EPS)
    mu = mu[np.isfinite(mu) & (mu > 1)]
    F = np.arange(1, len(mu) + 1) / len(mu)
    x = np.log(np.sort(mu))
    y = -np.log(1 - F + EPS)
    d = float(np.sum(x * y) / (np.sum(x * x) + EPS))  # slope through origin
    return d


def intrinsic_dimensionality(X, method: str = "participation_ratio") -> float:
    return participation_ratio(X) if method == "participation_ratio" else _twonn(X)


# =============================================================================================
# EMBEDDING-DEPENDENT metrics
# =============================================================================================
def _reduce_to_joint_span(A: np.ndarray, B: np.ndarray):
    """Project centred A, B (n×d) onto an orthonormal basis of their JOINT span (≤ 2n-1 dims).

    The points live entirely in this span, so rotation/scale/subspace metrics (Procrustes, principal
    angles, CCA) are EXACTLY preserved — but a d×d SVD (d_model=2048) becomes a (≤2n-1)² one. Without
    this, the Procrustes label-shuffled null is ~500 × a 2048² SVD ≈ 30+ minutes (it timed out)."""
    Ac = A - A.mean(0, keepdims=True)
    Bc = B - B.mean(0, keepdims=True)
    M = np.vstack([Ac, Bc])                       # 2n × d (thin)
    _, s, Vt = np.linalg.svd(M, full_matrices=False)
    tol = (s[0] * 1e-9) if (s.size and s[0] > 0) else 0.0
    k = max(1, int((s > tol).sum()))
    V = Vt[:k].T                                  # d × k orthonormal basis of the joint span
    return Ac @ V, Bc @ V                         # n × k each (centred, shared basis)


def procrustes_disparity(X_en, X_zh, disparity_only: bool = False) -> dict:
    """Orthogonal Procrustes alignment of index-matched points.

    Returns ``disparity`` ∈ [0,~1] (scipy.spatial.procrustes: both matrices standardised to zero
    mean + unit Frobenius norm, then optimal rotation+scale; 0 = perfectly alignable), plus the
    pure-rotation matrix ``R`` (scipy.linalg.orthogonal_procrustes) and its residual.

    ``disparity_only=True`` skips the R computation — the label-shuffled null needs ONLY the disparity
    scalar, and the R path (scipy.linalg.orthogonal_procrustes → scipy.linalg.svd) is ~10x more
    expensive than the disparity path (scipy.spatial.procrustes → numpy svd) and its result is
    discarded in the null. Profiled: full=352ms/call, disparity_only≈30ms/call at n=126 (the entire
    years-null bottleneck). The disparity value is identical either way.

    INTERPRETATION RULE (enforced in the report, handoff §3.2): high disparity *together with* high
    distance-matrix correlation = "same shape, differently embedded" — a real result, NOT a null.
    Never present Procrustes alone."""
    A = _as2d(X_en)
    B = _as2d(X_zh)
    # guard degenerate slices (≤1 unique point / zero variance) — scipy.procrustes would raise.
    if np.linalg.norm(_col_center(A)) < EPS or np.linalg.norm(_col_center(B)) < EPS:
        return {"disparity": float("nan"), "rotation": None, "scale": float("nan"),
                "rotation_residual": float("nan"), "degenerate": True}
    # Losslessly reduce to the joint span so the SVDs below are tiny (not d×d). Disparity unchanged.
    Ar, Br = _reduce_to_joint_span(A, B)
    _, _, disparity = _scipy_procrustes(Ar, Br)
    if disparity_only:
        return {"disparity": float(disparity), "rotation": None, "scale": float("nan"),
                "rotation_residual": float("nan"), "degenerate": False}
    # pure rotation on standardised (already-centred) matrices — R is in the reduced basis.
    An = Ar / (np.linalg.norm(Ar) + EPS)
    Bn = Br / (np.linalg.norm(Br) + EPS)
    R, scale = orthogonal_procrustes(An, Bn)
    rot_residual = float(np.linalg.norm(An @ R - Bn) ** 2)
    return {"disparity": float(disparity), "rotation": R, "scale": float(scale),
            "rotation_residual": rot_residual, "degenerate": False}


def _pca_basis(X: np.ndarray, k: int) -> np.ndarray:
    """Top-k principal directions (orthonormal columns in d_model space)."""
    Xc = _col_center(X)
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    k = min(k, Vt.shape[0])
    return Vt[:k].T  # (d_model, k)


def principal_angles(X_en, X_zh, k: int = 2) -> dict:
    """Principal angles between the top-k PCA subspaces of EN and ZH.

    CAVEAT (printed alongside, handoff §3.2): for small k (k=2 for a circle) high overlap proves only
    a shared *plane*, not a shared *circle* — pair with a shape-intrinsic metric and path validation."""
    Ua = _pca_basis(_as2d(X_en), k)
    Ub = _pca_basis(_as2d(X_zh), k)
    s = np.linalg.svd(Ua.T @ Ub, compute_uv=False)
    s = np.clip(s, -1.0, 1.0)
    angles = np.degrees(np.arccos(s))
    return {"k": int(min(k, Ua.shape[1], Ub.shape[1])), "angles_deg": angles.tolist(),
            "mean_cos": float(np.mean(s)), "min_cos": float(np.min(s))}


def _cca_correlations(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Canonical correlations between A (n×p) and B (n×q) via QR + SVD."""
    A = _col_center(A); B = _col_center(B)
    Qa, _ = np.linalg.qr(A)
    Qb, _ = np.linalg.qr(B)
    s = np.linalg.svd(Qa.T @ Qb, compute_uv=False)
    return np.clip(s, 0.0, 1.0)


def svcca(X_en, X_zh, var: float = 0.99) -> dict:
    """SVCCA (Raghu et al. 2017): SVD-reduce each matrix to ``var`` variance, then mean canonical
    correlation.

    DEGENERACY WARNING (handoff §3.3): with n_values ≪ d_model (e.g. 7 points in 2048-D), the
    centred matrices have rank ≤ n-1 and CCA between two such low-rank subspaces is near-1 trivially.
    The result is flagged ``degenerate=True`` when n_values ≤ reduced_dim+2; treat as uninformative
    there. SVCCA is meaningful mainly for the years concept (≥~30 points), still with caution."""
    A = _col_center(_as2d(X_en))
    B = _col_center(_as2d(X_zh))
    n = A.shape[0]

    def _reduce(M):
        U, s, Vt = np.linalg.svd(M, full_matrices=False)
        if s.sum() <= EPS:
            return M @ Vt.T[:, :1]
        cum = np.cumsum(s ** 2) / np.sum(s ** 2)
        kk = int(np.searchsorted(cum, var) + 1)
        kk = max(1, min(kk, len(s)))
        return U[:, :kk] * s[:kk]

    Ar, Br = _reduce(A), _reduce(B)
    corrs = _cca_correlations(Ar, Br)
    reduced_dim = max(Ar.shape[1], Br.shape[1])
    return {"mean_cca": float(np.mean(corrs)), "cca_corrs": corrs.tolist(),
            "reduced_dim_en": int(Ar.shape[1]), "reduced_dim_zh": int(Br.shape[1]),
            "degenerate": bool(n <= reduced_dim + 2)}


# =============================================================================================
# Cross-lingual decoding
# =============================================================================================
def _ridge_dual_predict(X_train: np.ndarray, Y_train: np.ndarray, X_test: np.ndarray,
                        alpha: float) -> np.ndarray:
    """Ridge prediction via the DUAL (kernel) form: solve an (n×n) system, not (d×d).

    Mathematically identical to primal ridge (``X_test (XᵀX+αI)⁻¹ Xᵀy == X_test Xᵀ(XXᵀ+αI)⁻¹ y``)
    but O(n³) instead of O(d³) — essential here since d_model=2048 ≫ n=7-126 points (primal would
    be ~45 min of 2048×2048 solves across the layer sweep; dual is milliseconds)."""
    K = X_train @ X_train.T                                  # [n, n]
    n = K.shape[0]
    C = np.linalg.solve(K + alpha * np.eye(n), Y_train)      # [n, t]
    return (X_test @ X_train.T) @ C                          # [m, t]


def _ridge_loo_alpha(X: np.ndarray, Y: np.ndarray, alphas) -> float:
    """Pick alpha by leave-one-out MSE on the TRAINING language, in the dual (n×n) form."""
    n = X.shape[0]
    K = X @ X.T
    best_alpha, best_mse = float(alphas[0]), np.inf
    for a in alphas:
        err = 0.0
        for i in range(n):
            idx = np.arange(n) != i
            Ki = K[np.ix_(idx, idx)]
            Ci = np.linalg.solve(Ki + a * np.eye(n - 1), Y[idx])   # [n-1, t]
            pred_i = K[i, idx] @ Ci                                 # [t]
            err += float(np.sum((pred_i - Y[i]) ** 2))
        if err < best_mse:
            best_mse, best_alpha = err, float(a)
    return best_alpha


def _targets(index: np.ndarray, geometry: str, n_period: int):
    """Map concept index -> regression target. circle -> (cos θ, sin θ); line -> z-scored index."""
    index = np.asarray(index, dtype=np.float64)
    if geometry == "circle":
        theta = 2.0 * np.pi * index / n_period
        return np.stack([np.cos(theta), np.sin(theta)], axis=1), theta
    z = (index - index.mean()) / (index.std() + EPS)
    return z.reshape(-1, 1), index


def _decode_quality(pred: np.ndarray, Y_true: np.ndarray, geometry: str, theta_true=None) -> dict:
    if geometry == "circle":
        norm = np.linalg.norm(pred, axis=1, keepdims=True)
        unit = pred / (norm + EPS)
        theta_hat = np.arctan2(unit[:, 1], unit[:, 0])
        err = np.arctan2(np.sin(theta_hat - theta_true), np.cos(theta_hat - theta_true))
        rmse = float(np.sqrt(np.mean(err ** 2)))                 # radians
        r = float(np.mean(np.cos(err)))                          # mean cos(angular error) ∈ [-1,1]
        return {"r": r, "rmse": rmse, "rmse_deg": float(np.degrees(rmse)), "unit": "radians"}
    yt = Y_true.ravel()
    yp = pred.ravel()
    r = float(np.corrcoef(yp, yt)[0, 1]) if np.std(yp) > EPS else 0.0
    rmse = float(np.sqrt(np.mean((yp - yt) ** 2)))
    return {"r": r, "rmse": rmse, "unit": "z-score"}


def cross_lingual_decode(X_src, idx_src, X_tgt, idx_tgt, geometry: str, n_period: int,
                         alphas=None) -> dict:
    """Train a CV-ridge probe on ``X_src`` (one language) to predict the concept value, test on
    ``X_tgt`` (the other). For circular concepts predicts (cos θ, sin θ) so the wrap is handled.
    Returns held-out ``r`` and ``rmse`` (+ the chosen alpha). Never fit unregularised on 7-12 points."""
    Xs, Xt = _as2d(X_src), _as2d(X_tgt)
    alphas = alphas if alphas is not None else np.logspace(-2, 4, 7)
    Ys, theta_s = _targets(np.asarray(idx_src), geometry, n_period)
    Yt, theta_t = _targets(np.asarray(idx_tgt), geometry, n_period)
    alpha = _ridge_loo_alpha(Xs, Ys, alphas)
    pred = _ridge_dual_predict(Xs, Ys, Xt, alpha)
    q = _decode_quality(pred, Yt, geometry, theta_true=theta_t)
    q["alpha"] = alpha
    return q


def run_cross_lingual_decode(X_en, X_zh, index, geometry: str, n_period: int, center: bool) -> dict:
    """Both directions (EN→ZH, ZH→EN). ``center`` = language-mean-center each language first.

    The centered vs uncentered GAP isolates a constant EN↔ZH **language-bias offset** (Wendler-style
    language-ID direction). The caller runs this BOTH ways and reports both (handoff §3.3)."""
    Xe, Xz = _as2d(X_en), _as2d(X_zh)
    if center:
        Xe = _col_center(Xe)
        Xz = _col_center(Xz)
    idx = np.asarray(index)
    en2zh = cross_lingual_decode(Xe, idx, Xz, idx, geometry, n_period)
    zh2en = cross_lingual_decode(Xz, idx, Xe, idx, geometry, n_period)
    return {"centered": center, "en2zh": en2zh, "zh2en": zh2en,
            "mean_r": float(np.mean([en2zh["r"], zh2en["r"]]))}


# =============================================================================================
# Offset-direction test — "one global language-ID axis" vs "per-concept centering" (handoff §3)
# =============================================================================================
def _cosine(a, b) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if (na > EPS and nb > EPS) else 0.0


def language_offset(X_en, X_zh) -> np.ndarray:
    """The per-concept EN→ZH offset vector, fixed convention: ``mean(ZH) − mean(EN)``."""
    return _as2d(X_zh).mean(0) - _as2d(X_en).mean(0)


def _bootstrap_offset_cosine(days_en, days_zh, years_en, years_zh, n_boot=1000, seed=0):
    """Value-resampling bootstrap CI for cos(offset_days, offset_years). Resamples the day-values and
    year-values with replacement, recomputes each mean-offset, takes the cosine. Captures how stable
    the cosine is to the specific values. (Value-level, not template-level — caches are template-
    averaged, so this is the feasible bootstrap; it is coarse for days at n=7. Stated as such.)"""
    De, Dz = _as2d(days_en), _as2d(days_zh)
    Ye, Yz = _as2d(years_en), _as2d(years_zh)
    nd, ny = De.shape[0], Ye.shape[0]
    rng = np.random.default_rng(seed)
    cs = np.empty(n_boot)
    for b in range(n_boot):
        di = rng.integers(0, nd, nd); yi = rng.integers(0, ny, ny)
        od = Dz[di].mean(0) - De[di].mean(0)
        oy = Yz[yi].mean(0) - Ye[yi].mean(0)
        cs[b] = _cosine(od, oy)
    return {"mean": float(cs.mean()), "ci2.5": float(np.percentile(cs, 2.5)),
            "ci97.5": float(np.percentile(cs, 97.5)), "n_boot": int(n_boot)}


def offset_direction_analysis(days_en, days_zh, idx_days, nper_days,
                              years_en, years_zh, idx_years, nper_years,
                              geom_days="circle", geom_years="line", seed=0, n_null=2000,
                              n_boot=1000) -> dict:
    """Is the EN↔ZH offset a direction SHARED across the two concepts tested, or per-concept centering?
    (We test only days+years, so the ceiling claim is "shared across the two concepts tested" — NOT
    "global"; two concepts cannot support a global-axis claim.)

    (1) cosine(offset_days, offset_years) vs a null of random vector pairs in the same d-dim space
        (raw high-dim cosine is meaningless alone) → z / two-sided p; PLUS a value-resampling bootstrap
        CI (stability).
    (2) Cross-application: does subtracting the OTHER concept's offset close the uncentered→centered
        decoding gap? **years→days is the POWERED direction** (days has headroom); **days→years is
        UNDERPOWERED** (years already co-located). NOTE the years→days transfer sits near the 0.50
        decision threshold — threshold-fragile; do not over-read it.
    (3) Conclusion = "shared language-offset direction (across the two concepts tested)" if cosine beats
        the null AND years→days transfers; otherwise "per-concept centering". Even when met, the wording
        ceiling is 'shared across the two tested', and the bootstrap CI says how stable that is."""
    off_days = language_offset(days_en, days_zh)
    off_years = language_offset(years_en, years_zh)
    d = off_days.shape[0]
    cos = _cosine(off_days, off_years)

    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n_null, d)); B = rng.standard_normal((n_null, d))
    cn = np.einsum("ij,ij->i", A, B) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1))
    cos_null = {"mean": float(cn.mean()), "std": float(cn.std()),
                "percentile": float((cos > cn).mean()), "z": float((cos - cn.mean()) / (cn.std() + EPS)),
                "p_two_sided": float((np.abs(cn) >= abs(cos)).mean())}
    cos_boot = _bootstrap_offset_cosine(days_en, days_zh, years_en, years_zh, n_boot=n_boot, seed=seed)

    def _mean_r(Xe, Xz, idx, geom, nper, center):
        return run_cross_lingual_decode(Xe, Xz, idx, geom, nper, center=center)["mean_r"]

    days_unc = _mean_r(days_en, days_zh, idx_days, geom_days, nper_days, False)
    days_cen = _mean_r(days_en, days_zh, idx_days, geom_days, nper_days, True)
    days_sub_yoff = _mean_r(days_en, _as2d(days_zh) - off_years, idx_days, geom_days, nper_days, False)
    years_unc = _mean_r(years_en, years_zh, idx_years, geom_years, nper_years, False)
    years_cen = _mean_r(years_en, years_zh, idx_years, geom_years, nper_years, True)
    years_sub_doff = _mean_r(years_en, _as2d(years_zh) - off_days, idx_years, geom_years, nper_years, False)

    def _frac(unc, cen, adj):
        gap = cen - unc
        return float((adj - unc) / gap) if abs(gap) > 1e-3 else float("nan")

    transfer_years_to_days = _frac(days_unc, days_cen, days_sub_yoff)   # POWERED
    transfer_days_to_years = _frac(years_unc, years_cen, years_sub_doff)  # underpowered
    cos_beats_null = cos_null["p_two_sided"] < 0.05
    powered_transfers = (transfer_years_to_days == transfer_years_to_days) and transfer_years_to_days >= 0.5
    shared_axis = bool(cos_beats_null and powered_transfers)
    return {
        "offset_convention": "mean(ZH) - mean(EN)",
        "cosine_days_years": cos, "cosine_null": cos_null, "cosine_bootstrap": cos_boot,
        "days": {"uncentered_r": days_unc, "centered_r": days_cen, "minus_years_offset_r": days_sub_yoff},
        "years": {"uncentered_r": years_unc, "centered_r": years_cen, "minus_days_offset_r": years_sub_doff},
        "transfer_years_to_days": transfer_years_to_days,   # powered (but near 0.50 threshold — fragile)
        "transfer_days_to_years": transfer_days_to_years,   # underpowered (caveat)
        "transfer_threshold_fragile": bool(abs(transfer_years_to_days - 0.5) < 0.1)
                                      if transfer_years_to_days == transfer_years_to_days else True,
        "cosine_beats_null": bool(cos_beats_null),
        "conclusion": ("evidence for a shared language-offset direction across the two concepts tested"
                       if shared_axis else "per-concept centering"),
        "note": ("Ceiling claim is 'shared across the two concepts tested' (days+years), NOT 'global' — "
                 "two concepts cannot support a global-axis claim. Weighted on the POWERED years→days "
                 "direction (days→years underpowered). years→days transfer is near the 0.50 threshold — "
                 "threshold-fragile; see bootstrap CI for stability."),
    }


# =============================================================================================
# Path validation
# =============================================================================================
def _pca_project(X: np.ndarray, dims: int) -> np.ndarray:
    Xc = _col_center(_as2d(X))
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    dims = min(dims, Vt.shape[0])
    return Xc @ Vt[:dims].T  # (n, dims)


def _seg_intersect(p1, p2, p3, p4) -> bool:
    """Do open segments p1p2 and p3p4 cross? (proper intersection, endpoints excluded.)"""
    def ccw(a, b, c):
        return (c[1] - a[1]) * (b[0] - a[0]) - (b[1] - a[1]) * (c[0] - a[0])
    d1, d2 = ccw(p3, p4, p1), ccw(p3, p4, p2)
    d3, d4 = ccw(p1, p2, p3), ccw(p1, p2, p4)
    return (d1 * d2 < 0) and (d3 * d4 < 0)


def path_is_simple_closed_curve(X, value_order, top_pcs: int = 2, closed: bool = True) -> dict:
    """Order the points by their semantic sequence (Mon→Sun), trace the polyline through the top-2
    PCs, and test whether it is a **simple** curve (no self-intersections) that **closes** (for a
    cyclic concept). Justifies the "circle" label beyond a shared distance matrix (handoff §3.4).

    For ``closed=False`` (years) the analogue is a **monotone open curve**: monotic ordering along
    PC1 and no self-intersection. If the test fails, the report must say "shared closed/open 2-D
    structure", not "circle"/"line"."""
    P2 = _pca_project(X, max(2, top_pcs))[:, :2]
    order = list(value_order)
    pts = P2[order]
    if closed:
        pts = np.vstack([pts, pts[0]])  # close the loop
    n_seg = len(pts) - 1
    crossings = []
    for i in range(n_seg):
        for j in range(i + 2, n_seg):
            if closed and i == 0 and j == n_seg - 1:
                continue  # first & last segment share the closing vertex — adjacent, skip
            if _seg_intersect(pts[i], pts[i + 1], pts[j], pts[j + 1]):
                crossings.append((i, j))
    is_simple = len(crossings) == 0
    out = {"closed_requested": closed, "is_simple": is_simple, "n_self_intersections": len(crossings),
           "top_pcs": int(top_pcs)}
    if closed:
        out["verdict"] = "simple closed curve (circle-like)" if is_simple else "self-intersecting (NOT a simple loop)"
    else:
        pc1 = _pca_project(X, 1).ravel()[order]
        mono = float(abs(spearmanr(np.arange(len(order)), pc1).correlation))
        out["pc1_monotonicity"] = mono
        out["is_monotone"] = mono > 0.95
        out["verdict"] = ("monotone open curve (line-like)" if (is_simple and out["is_monotone"])
                          else "not a clean monotone curve")
    return out


def order_aware_ring_test(X, semantic_order, n_perm: int = 5000, seed: int = 0, closed: bool = True):
    """ORDER-SENSITIVE ring test (a real discriminator RSA-saturation cannot produce).

    Does the SEMANTIC order trace an unusually SHORT closed tour through the point cloud, vs random
    orderings? If the values lie on a ring in semantic sequence, consecutive points are ring-adjacent
    so the closed-tour length is near-minimal; random orderings jump across the ring and are longer.

    Statistic: total closed-tour length L = Σ ||p_i − p_{i+1}|| (Euclidean, **translation-invariant**;
    no centering needed) around the ordering, plus the wrap edge if ``closed``. Null: ``n_perm`` random
    orderings (exact enumeration is 7!→5040 for days, so sampling 5000 covers it). One-sided lower-tail
    p = (#{L_perm ≤ L_sem} + 1)/(n_perm + 1): **low p ⇒ the semantic order is a special short tour ⇒
    ring structure in that order.** Unlike bare ring-closure, this is NOT order-privileged: it asks
    whether the *correct* order is special among all orders, which a control with no cyclic order fails.
    """
    P = _as2d(X)
    n = P.shape[0]
    order = list(semantic_order)

    def tour_len(idx):
        pts = P[idx]
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()
        if closed:
            seg += float(np.linalg.norm(pts[-1] - pts[0]))
        return float(seg)

    L_sem = tour_len(order)
    rng = np.random.default_rng(seed)
    L_null = np.empty(n_perm)
    base = np.array(order)
    for i in range(n_perm):
        L_null[i] = tour_len(base[rng.permutation(n)])
    p = (int((L_null <= L_sem + 1e-9).sum()) + 1) / (n_perm + 1)
    return {"L_semantic": L_sem, "L_null_mean": float(L_null.mean()), "L_null_std": float(L_null.std()),
            "p_value": float(p), "n_perm": int(n_perm), "closed": bool(closed),
            "shorter_than_random": bool(L_sem < L_null.mean())}


# =============================================================================================
# Null + controls
# =============================================================================================
def label_shuffled_null(metric_fn, X_en, X_zh, n_shuffles: int = 1000, seed: int = 0,
                        higher_is_better: bool = True) -> dict:
    """Recompute ``metric_fn(X_en, X_zh_shuffled)`` under shuffled value labels (break the index
    matching) to build the null. The real metric is reported as a percentile / z vs this null —
    **the primary endpoint is only meaningful relative to this null** (handoff §3.5).

    ``metric_fn`` must take ``(X_en, X_zh)`` and return a float (higher = more aligned, by default)."""
    real = float(metric_fn(_as2d(X_en), _as2d(X_zh)))
    rng = np.random.default_rng(seed)
    Xz = _as2d(X_zh)
    n = Xz.shape[0]
    nulls = np.empty(n_shuffles)
    for s in range(n_shuffles):
        nulls[s] = float(metric_fn(_as2d(X_en), Xz[rng.permutation(n)]))
    mean, std = float(nulls.mean()), float(nulls.std())
    if higher_is_better:
        pctl = float((real > nulls).mean())
        p_value = float((nulls >= real).mean())
    else:
        pctl = float((real < nulls).mean())
        p_value = float((nulls <= real).mean())
    z = float((real - mean) / (std + EPS))
    return {"real": real, "null_mean": mean, "null_std": std, "percentile": pctl,
            "z": z, "p_value": p_value, "n_shuffles": int(n_shuffles),
            "higher_is_better": higher_is_better}


# =============================================================================================
# Convenience: the primary-endpoint metric as a closure for the null
# =============================================================================================
def primary_metric_fn(metric: str = "cosine", corr: str = "spearman"):
    """A ``(X_en, X_zh) -> float`` closure for the days distance-matrix-correlation primary endpoint,
    suitable for :func:`label_shuffled_null`."""
    def _fn(Xe, Xz):
        return distance_matrix_correlation(Xe, Xz, metric=metric, corr=corr)["r"]
    return _fn
