"""Profile the Phase-1 analysis hot path to find the years-null bottleneck (#3).

The years (n=126) report-null took ~1571s while days (n=7) took 0.2s under the SAME shuffle count —
a ~7800x blow-up for an 18x point increase (≈ n^3), pointing at an O(n^3) per-call op. This cProfiles
`null_for_report_metrics` at n=126 / d=2048 so we fix the ACTUAL hot function rather than guessing.

  python scripts/profile_metrics.py            # synthetic 126x2048, 12 shuffles
"""
import cProfile
import io
import pstats
import sys
import time

import numpy as np

sys.path.insert(0, __file__.rsplit("/scripts/", 1)[0])
from src import run_phase1, align  # noqa: E402


def main():
    n, d, n_shuffles = 126, 2048, 12
    rng = np.random.default_rng(0)
    # low-rank-ish structure (like real activations) so SVD ranks are realistic
    base = rng.standard_normal((n, 8)) @ rng.standard_normal((8, d))
    Xe = (base + 0.1 * rng.standard_normal((n, d))).astype(np.float64)
    Xz = (base + 0.1 * rng.standard_normal((n, d)) + rng.standard_normal(d)).astype(np.float64)

    # whole-function profile
    pr = cProfile.Profile()
    pr.enable()
    run_phase1.null_for_report_metrics(Xe, Xz, n_shuffles=n_shuffles, seed=0)
    pr.disable()
    s = io.StringIO()
    pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(20)
    print(f"=== null_for_report_metrics  n={n} d={d} shuffles={n_shuffles} ===")
    print(s.getvalue())

    # per-metric wall-clock (1 reduce + n_shuffles calls each)
    Re, Rz = align.reduce_pair(Xe, Xz)
    print(f"reduce_pair: {Xe.shape} -> {Re.shape}")
    metrics = {
        "dist_corr": lambda a, b: align.distance_matrix_correlation(a, b, "cosine", "spearman")["r"],
        "cka_linear": align.linear_cka,
        "cka_rbf": align.rbf_cka,
        "procrustes": lambda a, b: align.procrustes_disparity(a, b)["disparity"],
        "principal_angles": lambda a, b: align.principal_angles(a, b, 2)["mean_cos"],
    }
    print("=== per-metric wall-clock (reduced dims), 1 call ===")
    for name, fn in metrics.items():
        t = time.time(); fn(Re, Rz); print(f"  {name:18s} {1000*(time.time()-t):8.1f} ms")


if __name__ == "__main__":
    main()
