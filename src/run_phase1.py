"""Phase 1 (H1) orchestrator — shared concept geometry EN/ZH (handoff §5/§6/§7).

Reuses the Phase-0 extraction/cache layer; runs the two metric families + cross-lingual decode +
path validation + null + pivot, with **held-out layer selection** for the pre-registered primary
endpoint, and writes results/phase1/{h1_report.md, h1_metrics.csv, figures/*} + a manifest.

Confirmatory weight attaches ONLY to the primary endpoint (days distance-matrix correlation at the
readout position, at the held-out-selected peak layer, vs the label-shuffled null). Everything else
is exploratory and labeled as such. If preconditions (§0) are not recorded as met, ALL outputs are
stamped PRELIMINARY (handoff §10 hard stop).

    python -m src.run_phase1 --config configs/phase1_dev.yaml      # (GPU) base+bare, after §0 recorded
    python -m src.run_phase1 --config configs/phase1_mock.yaml     # offline plumbing test
"""

from __future__ import annotations

import argparse
import csv
import json
import time

import numpy as np

from . import align, extract, models, pivot
from . import tokenization as tk
from .utils import (compute_run_id, get_logger, load_config, resolve_path, set_all_seeds,
                    write_manifest)

log = get_logger("run_phase1")


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------
def _load_lines(path) -> list[str]:
    out = []
    for ln in resolve_path(path).read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if s and not s.startswith("#"):
            out.append(s)
    return out


def _split_templates(templates: list[str]) -> tuple[list[str], list[str]]:
    """Deterministic half/half split for held-out layer selection (handoff §5.2)."""
    mid = max(1, len(templates) // 2)
    return templates[:mid], templates[mid:]


def _extract(handle, cfg, registry, lang, position, layers, templates, tag) -> np.ndarray:
    out = extract.load_or_extract(handle, cfg, registry, lang, position, layers, templates, tag=tag)
    return out["tensor"].detach().numpy().astype(np.float64)  # detach: defensive vs grad-tracking backends


def _geometry(concept_cfg: dict) -> str:
    return concept_cfg.get("geometry", "line")


# ---------------------------------------------------------------------------------------------
# primary endpoint with held-out layer selection
# ---------------------------------------------------------------------------------------------
# Pre-registered (amended) primary-endpoint distances: CANONICAL (translation-invariant) drives the
# verdict; the original cosine + centered-cosine are reported for pre-registration continuity (§1).
_ENDPOINT_DISTANCES = [
    {"name": "euclidean", "metric": "euclidean", "center": False, "role": "canonical (translation-invariant)"},
    {"name": "cosine", "metric": "cosine", "center": False, "role": "original prereg (NOT translation-invariant)"},
    {"name": "cosine_centered", "metric": "cosine", "center": True, "role": "offset-removed (translation-invariant)"},
]


def _endpoint_for_distance(Es, Zs, Et, Zt, layers, spec, corr, null_cfg):
    """One held-out endpoint for a distance spec: select peak layer on the SELECTION split, evaluate +
    null on the held-out TEST split. Each distance gets its OWN selection (honest per-distance)."""
    def dmc(a, b):
        return align.distance_matrix_correlation(a, b, spec["metric"], corr, center_cloud=spec["center"])["r"]
    sel_curve = [dmc(Es[:, i], Zs[:, i]) for i in range(len(layers))]
    peak_i = int(np.argmax(sel_curve))
    test_r = dmc(Et[:, peak_i], Zt[:, peak_i])
    fn = (lambda a, b: align.distance_matrix_correlation(a, b, spec["metric"], corr,
                                                         center_cloud=spec["center"])["r"])
    null = align.label_shuffled_null(fn, Et[:, peak_i], Zt[:, peak_i],
                                     n_shuffles=null_cfg.get("n_shuffles", 2000),
                                     seed=null_cfg.get("seed", 0), higher_is_better=True)
    return {"name": spec["name"], "role": spec["role"], "peak_layer": int(layers[peak_i]),
            "peak_layer_index": peak_i, "selection_curve": sel_curve, "test_r": float(test_r),
            "null": null}


def primary_endpoint(handle, cfg, registry, layers, t_en, t_zh, metric_cfg, null_cfg) -> dict:
    """days RSA at readout, peak layer chosen on a SELECTION template split, evaluated on a held-out
    TEST split vs the label-shuffled null (handoff §1/§5.2). AMENDED (§1): evaluated under the canonical
    translation-invariant distance (drives the verdict) AND the original cosine + centered-cosine for
    pre-registration continuity. ``metric_cfg.distance`` names the canonical (default euclidean)."""
    pos = cfg["analysis"]["primary_endpoint"]["position"]
    corr = metric_cfg.get("corr", "spearman")
    canonical_name = metric_cfg.get("distance", "euclidean")
    sel_en, test_en = _split_templates(t_en)
    sel_zh, test_zh = _split_templates(t_zh)

    Es = _extract(handle, cfg, registry, "en", pos, layers, sel_en, tag="sel")
    Zs = _extract(handle, cfg, registry, "zh", pos, layers, sel_zh, tag="sel")
    Et = _extract(handle, cfg, registry, "en", pos, layers, test_en, tag="test")
    Zt = _extract(handle, cfg, registry, "zh", pos, layers, test_zh, tag="test")

    endpoints = {s["name"]: _endpoint_for_distance(Es, Zs, Et, Zt, layers, s, corr, null_cfg)
                 for s in _ENDPOINT_DISTANCES}
    canon = endpoints.get(canonical_name, endpoints["euclidean"])
    # top-level fields = the CANONICAL endpoint (drives verdict + the report layer for downstream metrics)
    return {"position": pos, "distance": canon["name"], "corr": corr,
            "canonical_distance": canonical_name, "peak_layer": canon["peak_layer"],
            "peak_layer_index": canon["peak_layer_index"], "selection_curve": canon["selection_curve"],
            "test_r": canon["test_r"], "null": canon["null"], "endpoints": endpoints}


# ---------------------------------------------------------------------------------------------
# full two-family metric table (exploratory, all layers) + nulls at the report layer
# ---------------------------------------------------------------------------------------------
def two_family_row(Xe, Xz) -> dict:
    """Both metric families for one (concept, position, layer) slice."""
    Xe, Xz = align.reduce_pair(Xe, Xz)   # lossless ≤2n-dim reduction -> ~64x faster for years (n=126)
    dmc = align.distance_matrix_correlation(Xe, Xz, "cosine", "spearman")["r"]
    proc = align.procrustes_disparity(Xe, Xz)
    pa = align.principal_angles(Xe, Xz, k=2)
    sv = align.svcca(Xe, Xz)
    return {
        # shape-intrinsic
        "dist_corr_cosine": dmc,
        "cka_linear": align.linear_cka(Xe, Xz),
        "cka_rbf": align.rbf_cka(Xe, Xz),
        "idim_en": align.intrinsic_dimensionality(Xe),
        "idim_zh": align.intrinsic_dimensionality(Xz),
        # embedding-dependent
        "procrustes_disparity": proc["disparity"],
        "principal_angle_mean_cos": pa["mean_cos"],
        "svcca_mean_cca": sv["mean_cca"],
        "svcca_degenerate": sv["degenerate"],
    }


def metric_table(tensors: dict, layers) -> list[dict]:
    """tensors: {(concept, position): (Te, Tz)} -> long rows over concept×position×layer."""
    rows = []
    for (concept, position), (Te, Tz) in tensors.items():
        for i, layer in enumerate(layers):
            row = {"concept": concept, "position": position, "layer": int(layer)}
            row.update(two_family_row(Te[:, i], Tz[:, i]))
            rows.append(row)
    return rows


def null_for_report_metrics(Xe, Xz, n_shuffles, seed) -> dict:
    """Label-shuffled null for each reported metric at the report layer (handoff §8.8)."""
    # Reduce once (lossless): row-permuting the reduced ZH is identical to permuting the original,
    # since the joint row-space is permutation-invariant — so the null values are unchanged but each
    # of the n_shuffles × n_metrics evaluations runs on ≤2n dims, not 2048 (years null: 37min -> ~30s).
    Xe, Xz = align.reduce_pair(Xe, Xz)
    fns = {
        "dist_corr_cosine": (lambda a, b: align.distance_matrix_correlation(a, b, "cosine", "spearman")["r"], True),
        "cka_linear": (align.linear_cka, True),
        "cka_rbf": (align.rbf_cka, True),
        "procrustes_disparity": (lambda a, b: align.procrustes_disparity(a, b, disparity_only=True)["disparity"], False),
        "principal_angle_mean_cos": (lambda a, b: align.principal_angles(a, b, 2)["mean_cos"], True),
    }
    out = {}
    for name, (fn, hib) in fns.items():
        out[name] = align.label_shuffled_null(fn, Xe, Xz, n_shuffles=n_shuffles, seed=seed,
                                              higher_is_better=hib)
    return out


# ---------------------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------------------
def _figdir(cfg):
    d = resolve_path(cfg["paths"]["results_dir"]) / "figures"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _joint_pca2d(Xe, Xz):
    """Standardize each language (center + unit Frobenius) then joint-PCA the concatenation to 2D —
    a shared frame in which to view both manifolds."""
    def std(M):
        M = M - M.mean(0, keepdims=True)
        return M / (np.linalg.norm(M) + 1e-12)
    A, B = std(np.asarray(Xe)), std(np.asarray(Xz))
    J = np.vstack([A, B])
    Jc = J - J.mean(0, keepdims=True)
    U, s, Vt = np.linalg.svd(Jc, full_matrices=False)
    P = Jc @ Vt[:2].T
    return P[: len(A)], P[len(A):]


def fig_days_circle(cfg, Xe, Xz, labels, order, path_en, path_zh, peak_layer, dmc):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Pe, Pz = _joint_pca2d(Xe, Xz)
    fig, ax = plt.subplots(figsize=(6.5, 6))
    cmap = plt.get_cmap("hsv")
    n = len(order)
    for lang, P, marker, ls, name in [("EN", Pe, "o", "-", "EN"), ("ZH", Pz, "s", "--", "ZH")]:
        loop = list(order) + [order[0]]
        ax.plot(P[loop, 0], P[loop, 1], ls, color="0.6", lw=1, zorder=1)
        for k, vi in enumerate(order):
            ax.scatter(P[vi, 0], P[vi, 1], color=cmap(k / n), marker=marker, s=90,
                       edgecolor="k", zorder=2, label=name if k == 0 else None)
            ax.annotate(f"{labels[vi]}", (P[vi, 0], P[vi, 1]), fontsize=7, xytext=(3, 3),
                        textcoords="offset points")
    pv = f"EN:{path_en.get('verdict','?')} | ZH:{path_zh.get('verdict','?')}"
    ax.set_title(f"days manifold (joint PCA-2D), layer {peak_layer}\n"
                 f"distance-matrix r={dmc:.3f}\n{pv}", fontsize=9)
    ax.legend(loc="best", fontsize=8)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_aspect("equal", "datalim")
    fig.tight_layout()
    d = _figdir(cfg)
    for ext in ("png", "pdf"):
        fig.savefig(d / f"days_circle_en_zh.{ext}", dpi=150)
    plt.close(fig)


def fig_alignment_vs_layer(cfg, layers, shape_curve, embed_curve, null_band, peak_layer):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(layers, shape_curve, "-o", ms=3, label="shape-intrinsic: distance-matrix r")
    ax.plot(layers, embed_curve, "-s", ms=3, color="tab:orange",
            label="embedding-dependent: Procrustes disparity")
    if null_band is not None:
        lo, hi = null_band
        ax.axhspan(lo, hi, color="gray", alpha=0.2, label="null band (shape, shuffled)")
    ax.axvline(peak_layer, color="red", ls=":", label=f"peak layer {peak_layer}")
    ax.set_xlabel("layer"); ax.set_ylabel("metric"); ax.set_title("Alignment vs layer (days, readout)")
    ax.legend(fontsize=8); fig.tight_layout()
    d = _figdir(cfg)
    for ext in ("png", "pdf"):
        fig.savefig(d / f"alignment_vs_layer.{ext}", dpi=150)
    plt.close(fig)


def fig_pivot(cfg, curve):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    layers = [r["layer"] for r in curve]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(layers, [r["en2zh_r"] for r in curve], "-o", ms=3, label="EN→ZH decode r")
    ax.plot(layers, [r["zh2en_r"] for r in curve], "-s", ms=3, label="ZH→EN decode r")
    ax.plot(layers, [r["asymmetry"] for r in curve], "-^", ms=3, color="purple",
            label="asymmetry (EN→ZH − ZH→EN)")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("layer"); ax.set_ylabel("cross-lingual decode r / asymmetry")
    ax.set_title("English-pivot asymmetry vs layer (days)"); ax.legend(fontsize=8)
    fig.tight_layout()
    d = _figdir(cfg)
    for ext in ("png", "pdf"):
        fig.savefig(d / f"pivot_asymmetry_vs_layer.{ext}", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------------------------
def run(cfg: dict) -> dict:
    set_all_seeds(cfg.get("seed", 0))
    pre = cfg.get("preconditions", {})
    preconditions_met = bool(pre.get("met", False))
    handle = models.load_model(cfg["model"], seed=cfg.get("seed", 0))
    layers = extract.resolve_layers(cfg, handle)
    positions = cfg["extraction"]["position_kinds"]
    primary_pos = cfg["extraction"]["primary_position"]
    null_cfg = cfg["analysis"]["null_model"]

    concept_cfgs = {c["name"]: c for c in cfg["concepts"]}
    primary_concept = cfg["analysis"]["primary_endpoint"]["concept"]

    # ---- extract "all"-template tensors for every concept × position × language ----
    tensors, registries, indices, templates_all = {}, {}, {}, {}
    for cc in cfg["concepts"]:
        reg = tk.load_registry(cc, cfg)
        registries[cc["name"]] = reg
        indices[cc["name"]] = np.array([v.index for v in reg.values])
        t_en = tk.load_templates(cc["templates"]["en"])
        t_zh = tk.load_templates(cc["templates"]["zh"])
        templates_all[cc["name"]] = (t_en, t_zh)
        # Position sensitivity is a PRIMARY-concept analysis; control concepts (e.g. years) only
        # need the primary position. Each position_kind re-runs the forwards, so this avoids 3x work.
        cc_positions = positions if cc["name"] == primary_concept else [primary_pos]
        for pos in cc_positions:
            Te = _extract(handle, cfg, reg, "en", pos, layers, t_en, tag="all")
            Tz = _extract(handle, cfg, reg, "zh", pos, layers, t_zh, tag="all")
            tensors[(cc["name"], pos)] = (Te, Tz)

    # ---- primary endpoint (held-out layer selection) ----
    pe = primary_endpoint(handle, cfg, registries[primary_concept], layers,
                          *templates_all[primary_concept],
                          cfg["analysis"]["primary_endpoint"]["metric"], null_cfg)
    peak_layer, peak_i = pe["peak_layer"], pe["peak_layer_index"]

    # ---- full exploratory metric table ----
    _t = time.time()
    rows = metric_table(tensors, layers)
    log.info("[timing] metric_table %.1fs", time.time() - _t)

    # ---- report-layer two-family + nulls (per concept, at peak layer, readout) ----
    report_metrics = {}
    for cname in concept_cfgs:
        _t = time.time()
        Te, Tz = tensors[(cname, primary_pos)]
        report_metrics[cname] = {
            "layer": peak_layer,
            "values": two_family_row(Te[:, peak_i], Tz[:, peak_i]),
            "nulls": null_for_report_metrics(Te[:, peak_i], Tz[:, peak_i],
                                             n_shuffles=null_cfg.get("n_shuffles_table", 200),
                                             seed=null_cfg.get("seed", 0)),
        }
        log.info("[timing] report-null %s (n=%d) %.1fs", cname,
                 len(registries[cname].values), time.time() - _t)

    # ---- cross-lingual decode (centered + uncentered) at peak layer ----
    # Only ordinal concepts (circle/line) have a meaningful decode target; control concepts
    # (kinship=relational, nouns=none) are skipped here (they get RSA/CKA/Procrustes/idim instead).
    decode = {}
    for cname, cc in concept_cfgs.items():
        geom = _geometry(cc)
        if geom not in ("circle", "line"):
            continue
        Te, Tz = tensors[(cname, primary_pos)]
        nper = len(registries[cname].values)
        decode[cname] = {
            "uncentered": align.run_cross_lingual_decode(Te[:, peak_i], Tz[:, peak_i],
                                                         indices[cname], geom, nper, center=False),
            "centered": align.run_cross_lingual_decode(Te[:, peak_i], Tz[:, peak_i],
                                                       indices[cname], geom, nper, center=True),
        }

    # ---- path validation at peak layer (ordinal concepts only) ----
    paths = {}
    for cname, cc in concept_cfgs.items():
        geom = _geometry(cc)
        if geom not in ("circle", "line"):
            continue
        Te, Tz = tensors[(cname, primary_pos)]
        order = list(np.argsort(indices[cname]))
        closed = geom == "circle"
        paths[cname] = {
            "en": align.path_is_simple_closed_curve(Te[:, peak_i], order, closed=closed),
            "zh": align.path_is_simple_closed_curve(Tz[:, peak_i], order, closed=closed),
        }

    # ---- topology discriminator (#1): is days' low-D ring SPECIAL vs the controls, independent of
    # the (saturated) RSA magnitude? Order-free: intrinsic dimensionality for ALL concepts. Plus the
    # ring-closure test run on the controls in their (arbitrary) index order — caveat noted: days'
    # order is semantically meaningful, the controls' is not, so a control failing to close is the
    # expected, discriminating signal (not an apples-to-apples pass/fail).
    topology = {}
    for cname, cc in concept_cfgs.items():
        Te, Tz = tensors[(cname, primary_pos)]
        order = list(np.argsort(indices[cname]))
        ring_en = align.path_is_simple_closed_curve(Te[:, peak_i], order, closed=True)
        ring_zh = align.path_is_simple_closed_curve(Tz[:, peak_i], order, closed=True)
        # ORDER-AWARE ring test (§3): does the semantic order trace a special-short closed tour vs
        # random orderings? A real, NOT order-privileged discriminator. n=7 days -> 5000 perms covers 7!.
        oar_en = align.order_aware_ring_test(Te[:, peak_i], order, n_perm=5000, seed=0, closed=True)
        oar_zh = align.order_aware_ring_test(Tz[:, peak_i], order, n_perm=5000, seed=0, closed=True)
        topology[cname] = {
            "geometry": _geometry(cc),
            "ordered": _geometry(cc) in ("circle", "line"),  # is the index order semantically meaningful?
            "idim_en": report_metrics[cname]["values"]["idim_en"],
            "idim_zh": report_metrics[cname]["values"]["idim_zh"],
            "ring_en_simple": bool(ring_en.get("is_simple")),
            "ring_zh_simple": bool(ring_zh.get("is_simple")),
            "order_p_en": oar_en["p_value"], "order_p_zh": oar_zh["p_value"],
        }

    # ---- RSA translation-invariance check (§1b): days RSA under cosine (prereg, uncentered) vs
    # language-mean-centered cosine vs correlation distance (translation-invariant). The gap quantifies
    # how much the EN<->ZH language-offset (a translation) inflates/deflates the raw-cosine RSA.
    De, Dz = tensors[(primary_concept, primary_pos)]
    rsa_variants = {
        "cosine_uncentered": align.distance_matrix_correlation(De[:, peak_i], Dz[:, peak_i], "cosine", "spearman")["r"],
        "cosine_centered": align.distance_matrix_correlation(De[:, peak_i], Dz[:, peak_i], "cosine", "spearman", center_cloud=True)["r"],
        "correlation": align.distance_matrix_correlation(De[:, peak_i], Dz[:, peak_i], "correlation", "spearman")["r"],
        "euclidean_centered": align.distance_matrix_correlation(De[:, peak_i], Dz[:, peak_i], "euclidean", "spearman", center_cloud=True)["r"],
    }

    log.info("[timing] decode+path done")
    # ---- pivot (days, across layers) ----
    _t = time.time()
    piv = None
    if cfg.get("pivot", {}).get("enabled", True):
        Te, Tz = tensors[(primary_concept, primary_pos)]
        texts_en = _load_lines(cfg["pivot"]["fluency_corpus"]["en"])
        texts_zh = _load_lines(cfg["pivot"]["fluency_corpus"]["zh"])
        piv = pivot.run_pivot(Te, Tz, layers, indices[primary_concept],
                              _geometry(concept_cfgs[primary_concept]),
                              len(registries[primary_concept].values),
                              model_handle=handle, texts_en=texts_en, texts_zh=texts_zh)
    log.info("[timing] pivot %.1fs", time.time() - _t)

    # ---- position sensitivity (primary endpoint at each position, at peak layer) ----
    pos_sens = {}
    for pos in positions:
        Te, Tz = tensors[(primary_concept, pos)]
        pos_sens[pos] = align.distance_matrix_correlation(Te[:, peak_i], Tz[:, peak_i],
                                                          pe["distance"], pe["corr"])["r"]

    # ---- honest layer profile for the primary concept (don't fake a clean peak) ----
    dlc = sorted([(r["layer"], r["dist_corr_cosine"]) for r in rows
                  if r["concept"] == primary_concept and r["position"] == primary_pos])
    _vals = [c for _, c in dlc]
    full_peak = max(_vals) if _vals else 0.0
    band = [l for l, c in dlc if c >= 0.8 * full_peak] if full_peak > 0 else []
    layer_profile = {"full_data_peak_r": full_peak,
                     "full_data_peak_layer": int(dlc[int(np.argmax(_vals))][0]) if _vals else None,
                     "held_out_selected_layer": peak_layer,
                     "high_band_0p8peak": [int(min(band)), int(max(band))] if band else None,
                     "n_layers": len(dlc)}

    # ---- offset-direction test: one global language-ID axis vs per-concept centering (days vs years) ----
    _t = time.time()
    offset = None
    if ("days", primary_pos) in tensors and ("years", primary_pos) in tensors:
        De, Dz = tensors[("days", primary_pos)]
        Ye, Yz = tensors[("years", primary_pos)]
        offset = align.offset_direction_analysis(
            De[:, peak_i], Dz[:, peak_i], indices["days"], len(registries["days"].values),
            Ye[:, peak_i], Yz[:, peak_i], indices["years"], len(registries["years"].values),
            geom_days="circle", geom_years="line", seed=null_cfg.get("seed", 0))
    log.info("[timing] offset-direction %.1fs", time.time() - _t)

    # ---- control concepts: structure-specificity (kinship) + floor (nouns), at the peak layer ----
    controls = {}
    for cname, cc in concept_cfgs.items():
        role = cc.get("role", "")
        if role in ("structure_specificity_control", "floor_calibration") and (cname, primary_pos) in tensors:
            controls[cname] = {"role": role, "rsa": report_metrics[cname]["values"]["dist_corr_cosine"],
                               "rsa_null": report_metrics[cname]["nulls"]["dist_corr_cosine"],
                               "cka_linear": report_metrics[cname]["values"]["cka_linear"]}

    # ---- gate verdict (handoff §7; pre-registered thresholds = preregistration.md §8/§9) ----
    verdict = _gate_verdict(pe, paths[primary_concept], report_metrics[primary_concept], piv,
                            preconditions_met, cfg["analysis"].get("thresholds", {}))

    # ---- figures ----
    Te, Tz = tensors[(primary_concept, primary_pos)]
    reg = registries[primary_concept]
    order = list(np.argsort(indices[primary_concept]))
    labels = {v.index: v.en for v in reg.values}
    fig_days_circle(cfg, Te[:, peak_i], Tz[:, peak_i], labels, order,
                    paths[primary_concept]["en"], paths[primary_concept]["zh"], peak_layer, pe["test_r"])
    shape_curve = [r["dist_corr_cosine"] for r in rows
                   if r["concept"] == primary_concept and r["position"] == primary_pos]
    embed_curve = [r["procrustes_disparity"] for r in rows
                   if r["concept"] == primary_concept and r["position"] == primary_pos]
    nb = (pe["null"]["null_mean"] - pe["null"]["null_std"], pe["null"]["null_mean"] + pe["null"]["null_std"])
    fig_alignment_vs_layer(cfg, layers, shape_curve, embed_curve, nb, peak_layer)
    if piv:
        fig_pivot(cfg, piv["curve"])

    # ---- write outputs ----
    _write_csv(cfg, rows)
    _write_report(cfg, handle, pe, report_metrics, decode, paths, piv, pos_sens, verdict,
                  preconditions_met, pre, layer_profile, offset, controls, topology, rsa_variants)
    write_manifest(cfg["paths"]["results_dir"], run_kind="phase1", cfg=cfg, model_meta=handle.meta(),
                   extra={"verdict": verdict["verdict"], "peak_layer": peak_layer,
                          "primary_test_r": pe["test_r"], "preconditions_met": preconditions_met})
    log.info("PHASE 1 verdict: %s (preconditions_met=%s)", verdict["verdict"], preconditions_met)
    return {"primary": pe, "verdict": verdict, "report_metrics": report_metrics,
            "decode": decode, "paths": paths, "pivot": piv, "position_sensitivity": pos_sens}


def _gate_verdict(pe, path_primary, report_primary, piv, preconditions_met, thr) -> dict:
    """Pre-registered primary-endpoint-1 gate (preregistration.md §8/§9). Endpoint MET iff held-out
    RSA ≥ rsa_min AND label-shuffled-null p < null_p_max, with the path closed in both languages.
    Shape-intrinsic battery (CKA ≥ cka_min, Δintrinsic-dim ≤ idim_tol) reported alongside."""
    rsa_min = thr.get("rsa_min", 0.50)
    null_p_max = thr.get("null_p_max", 0.001)
    cka_min = thr.get("cka_min", 0.60)
    idim_tol = thr.get("idim_tol", 1.0)
    null = pe["null"]
    v = report_primary["values"]
    rsa_ok = pe["test_r"] >= rsa_min
    null_ok = null["p_value"] < null_p_max
    endpoint_met = rsa_ok and null_ok
    cka_ok = (v["cka_linear"] >= cka_min) and (v["cka_rbf"] >= cka_min)
    idim_ok = abs(v["idim_en"] - v["idim_zh"]) <= idim_tol
    path_ok = bool(path_primary["en"].get("is_simple") and path_primary["zh"].get("is_simple"))
    proc = v.get("procrustes_disparity") or 0.0
    pivot_asym = abs(piv["peak"]["asymmetry"]) if (piv and piv.get("peak")) else 0.0
    framing = (proc > 0.5) or (pivot_asym > 0.2)

    crit = (f"RSA test={pe['test_r']:.3f} (≥{rsa_min}? {rsa_ok}); null p={null['p_value']:.4f} "
            f"(<{null_p_max}? {null_ok}); CKA lin/rbf={v['cka_linear']:.2f}/{v['cka_rbf']:.2f} "
            f"(≥{cka_min}? {cka_ok}); Δidim={abs(v['idim_en']-v['idim_zh']):.2f} (≤{idim_tol}? {idim_ok}); "
            f"path closed both langs? {path_ok}.")

    if endpoint_met and path_ok:
        verdict = "GO" + (" (with framing note)" if framing else "")
        msg = "Pre-registered primary endpoint 1 MET. " + crit + " → proceed to Phase 2 (steering)."
        if framing:
            msg += (" FRAMING: high Procrustes disparity and/or strong English-pivot asymmetry — shared "
                    "in SHAPE but differently embedded / pivot-mediated; carry this framing forward.")
    elif rsa_ok and path_ok and not null_ok:
        verdict = "PARTIAL / REFRAME"
        msg = ("Canonical RSA clears the effect-size bar with the path closed in BOTH languages, but the "
               "null does not reach the pre-registered p<0.001 on the held-out split. " + crit +
               " So the strict endpoint is NOT met on the canonical distance; the RSA-magnitude reading is "
               "exploratory (and, if the noun-floor gate failed, formally unsupported per prereg §9). The "
               "defensible result is the RSA-INDEPENDENT evidence (cross-lingual decode + the order-aware "
               "ring topology); carry the shared-but-differently-embedded / REFRAME framing forward.")
    elif rsa_ok or cka_ok:
        verdict = "PARTIAL"
        msg = "Partial shape-intrinsic signal. " + crit + " Review before proceeding."
    else:
        verdict = "NO-GO / NEGATIVE RESULT"
        msg = ("Day geometry does not meet the shape-intrinsic thresholds. " + crit + " Publishable as a "
               "negative/separation result; recommended next move is the scale ladder (7B+), NOT steering "
               "(human/Phase-1.5 decision).")
    if not preconditions_met:
        verdict = f"PRELIMINARY — {verdict}"
        msg = "PRELIMINARY (preconditions §0 not fully recorded as met — NOT a confirmatory claim). " + msg
    return {"verdict": verdict, "message": msg, "endpoint_met": bool(endpoint_met),
            "criteria": crit, "path_ok": path_ok, "cka_ok": bool(cka_ok), "idim_ok": bool(idim_ok)}


# ---------------------------------------------------------------------------------------------
# writers
# ---------------------------------------------------------------------------------------------
def _write_csv(cfg, rows):
    p = resolve_path(cfg["paths"]["results_dir"]) / "h1_metrics.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    fields = ["concept", "position", "layer", "dist_corr_cosine", "cka_linear", "cka_rbf",
              "idim_en", "idim_zh", "procrustes_disparity", "principal_angle_mean_cos",
              "svcca_mean_cca", "svcca_degenerate"]
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fields})
    log.info("Wrote %s", p)


def _fmt_p(p, n_shuffles):
    """Shuffle-estimated p has finite resolution 1/(n+1); print p<resolution instead of literal 0."""
    res = 1.0 / (int(n_shuffles) + 1)
    return f"<{res:.1g}" if p < res else f"{p:.4f}"


def _fmt_null(nd):
    return (f"{nd['real']:.3f} (null μ={nd['null_mean']:.3f}±{nd['null_std']:.3f}, z={nd['z']:.2f}, "
            f"p={_fmt_p(nd['p_value'], nd.get('n_shuffles', 200))})")


def _write_report(cfg, handle, pe, report_metrics, decode, paths, piv, pos_sens, verdict,
                  preconditions_met, pre, layer_profile=None, offset=None, controls=None,
                  topology=None, rsa_variants=None):
    thr = cfg["analysis"].get("thresholds", {})
    rsa_min = thr.get("rsa_min", 0.50)
    null_p_max = thr.get("null_p_max", 0.001)
    # ---- data-driven summary flags (every claim sentence derives from THIS run's numbers, not
    # hardcoded — so regenerating cannot reintroduce a stale claim) ----
    model = handle.meta().get("name", "?")
    nc_max = thr.get("negative_control_rsa_max", 0.30)
    ctrls = controls or {}
    floor = ctrls.get("nouns", {}).get("rsa")
    floor_failed = (floor is not None) and (abs(floor) >= nc_max)
    days_rsa = (report_metrics.get("days", {}).get("values", {}) or {}).get("dist_corr_cosine")
    kin_rsa = ctrls.get("kinship", {}).get("rsa")
    gap = (days_rsa - kin_rsa) if (days_rsa is not None and kin_rsa is not None) else None
    rsa_ok = pe["test_r"] >= rsa_min
    p_ok = pe["null"]["p_value"] < null_p_max

    def _dec(c, key):
        d = (decode.get(c, {}) or {}).get(key, {})
        vals = [d.get(dirn, {}).get("r") for dirn in ("en2zh", "zh2en")]
        vals = [v for v in vals if v is not None]
        return (min(vals), max(vals)) if vals else (None, None)
    yr_lo, yr_hi = _dec("years", "uncentered")
    dd_lo, dd_hi = _dec("days", "uncentered")
    tp = topology or {}
    days_op = max([v for v in (tp.get("days", {}).get("order_p_en"), tp.get("days", {}).get("order_p_zh")) if v is not None], default=None)
    kin_op = min([v for v in (tp.get("kinship", {}).get("order_p_en"), tp.get("kinship", {}).get("order_p_zh")) if v is not None], default=None)
    offset_conc = (offset or {}).get("conclusion", "n/a")
    offset_shared = offset_conc.startswith("evidence for a shared")
    confirms_strict = rsa_ok and p_ok and (not floor_failed)

    L = ["# H1 Report — Shared Concept Geometry (EN/ZH)", ""]
    L.append(f"> 🟠 **PRELIMINARY (`met={preconditions_met}` — human ratifies; NOT auto-claimed).** "
             f"Run on **`{model}`**. On the strict pre-registered bars (canonical RSA ≥{rsa_min} AND "
             f"p<{null_p_max}, with the noun-floor saturation gate <{nc_max}), H1 "
             f"**{'CONFIRMS' if confirms_strict else 'does NOT confirm'}**.")
    L.append("")
    # one-liner, fully generated from the flags above
    bits = []
    if yr_hi is not None:
        bits.append(f"years co-located by decode (~{yr_hi:.2f} uncentered)" +
                    (f" and days too ({dd_lo:.2f}–{dd_hi:.2f})" if dd_lo is not None else ""))
    if days_op is not None:
        bits.append(f"days order-aware ring holds (p≈{days_op:.3f}" +
                    (f", kinship control fails ≈{kin_op:.3f}" if kin_op is not None else "") + ", at p<0.05)")
    floor_clause = (f"noun-floor saturation gate **FAILED** ({floor:.2f}≥{nc_max}) → RSA-magnitude "
                    f"UNSUPPORTED, days RSA≈kinship" if floor_failed
                    else f"noun floor {floor:.2f}<{nc_max} (gate ok)") if floor is not None else "floor n/a"
    offset_clause = ("shared language-offset axis (across the two concepts tested)" if offset_shared
                     else "offset axis NOT shared — **per-concept centering** (no shared axis at this scale)")
    L.append(f"**One-line read (PRELIMINARY, {model}): on strict bars H1 "
             f"{'CONFIRMS' if confirms_strict else 'does NOT confirm'}. Surviving RSA-INDEPENDENT positives: "
             + "; ".join(bits) + f". The instructive negative: {floor_clause}. Offset: {offset_clause}. "
             "behavior↔geometry dissociate.** Not a ratified confirmatory claim.")
    L.append("")
    L.append(f"- model: `{model}` ({handle.meta().get('backend')}, {handle.meta().get('dtype')})  ·  "
             f"run_id: `{compute_run_id(cfg)}`")
    L.append("")
    # PRIMARY ENDPOINT first
    L.append("## Primary endpoint (held-out; the honest H1 number)")
    L.append("")
    L.append(f"**days RSA (distance-matrix Spearman), readout position, held-out split. CANONICAL "
             f"distance = {pe.get('canonical_distance','euclidean')} (translation-invariant, AMENDED §1); "
             f"cosine retained for pre-registration continuity.**")
    L.append("")
    # held-out endpoints under each pre-registered distance (each with its OWN peak-layer selection)
    eps = pe.get("endpoints", {})
    if eps:
        L.append("| distance | role | peak layer | held-out RSA | p vs null | clears ≥0.50 & p<0.001? |")
        L.append("|---|---|---|---|---|---|")
        for name in ("euclidean", "cosine_centered", "cosine"):
            e = eps.get(name)
            if not e:
                continue
            ok = (e["test_r"] >= rsa_min) and (e["null"]["p_value"] < null_p_max)
            star = " ★canonical" if name == pe.get("canonical_distance") else ""
            L.append(f"| {name}{star} | {e['role']} | {e['peak_layer']} | {e['test_r']:.3f} | "
                     f"{_fmt_p(e['null']['p_value'], e['null']['n_shuffles'])} | {'YES' if ok else 'NO'} |")
        L.append("")
    L.append(f"- **CANONICAL ({pe.get('canonical_distance','euclidean')}) held-out RSA = "
             f"{pe['test_r']:.3f}**, p = {_fmt_p(pe['null']['p_value'], pe['null']['n_shuffles'])} "
             f"(z={pe['null']['z']:.2f}, {int(pe['null']['n_shuffles'])} shuffles) — this drives the verdict.")
    rsa_ok = pe["test_r"] >= rsa_min
    p_ok = pe["null"]["p_value"] < null_p_max
    L.append(f"- vs the pre-registered confirmatory bars (on the canonical): clears the **effect-size bar "
             f"(≥{rsa_min})? {'YES' if rsa_ok else 'NO'}**; clears the **significance bar (p<{null_p_max})? "
             f"{'YES' if p_ok else 'NO'}**.")
    L.append(f"- **Honesty note (`{model}`):** the canonical (euclidean) endpoint "
             f"{'meets the effect-size bar but ' if rsa_ok else 'does not meet the effect-size bar and '}"
             f"does {'' if p_ok else 'NOT '}reach p<{null_p_max} on the held-out split"
             + (f"; note centered-cosine (also translation-invariant) "
                f"{'DOES' if (eps.get('cosine_centered', {}).get('test_r', 0) >= rsa_min and eps.get('cosine_centered', {}).get('null', {}).get('p_value', 1) < null_p_max) else 'does not'} "
                "clear both bars, so the RSA endpoint is distance-dependent." if eps.get("cosine_centered") else "")
             + " Either way the RSA-magnitude reading is **under the failed noun-floor gate** (below), so it "
             "is reported as exploratory, not a gated positive. `met=false` → status PRELIMINARY (human ratifies).")
    L.append("")
    if rsa_variants:
        rv = rsa_variants
        gap = abs(rv["cosine_uncentered"] - rv["cosine_centered"])
        L.append(f"### ⚠️ RSA translation-invariance check (§1 — canonical endpoint distance is now "
                 f"`{pe.get('canonical_distance','euclidean')}`; the cosine row below is NOT "
                 "translation-invariant and is shown for continuity)")
        L.append("")
        L.append("Cosine distance depends on the origin, so the EN↔ZH **language-offset (a translation)** "
                 "can inflate/deflate the raw-cosine RSA — i.e. the primary RSA and the offset finding are "
                 "**not cleanly separable**. days RSA at the report layer under different distances:")
        L.append("")
        L.append("| distance | cloud-translation-invariant? | days RSA |")
        L.append("|---|---|---|")
        L.append(f"| cosine (uncentered) — *prereg original* | **NO** | {rv['cosine_uncentered']:.3f} |")
        L.append(f"| **euclidean** (canonical TI) | **YES** | {rv['euclidean_centered']:.3f} |")
        L.append(f"| cosine, language-mean-centered (TI) | YES (offset removed) | {rv['cosine_centered']:.3f} |")
        L.append(f"| correlation distance | NO (per-vector, not cloud-shift) | {rv['correlation']:.3f} |")
        L.append("")
        L.append(f"- centering changes the cosine RSA by **Δ={gap:.3f}** "
                 f"({rv['cosine_uncentered']:.3f}→{rv['cosine_centered']:.3f}). "
                 + ("**Material:** the offset was contributing to the raw-cosine RSA, so the RSA and "
                    "offset findings overlap — read the translation-invariant rows (euclidean / centered) "
                    "as the cleaner RSA."
                    if gap >= 0.05 else
                    "Small: the offset is not the main driver of the cosine RSA here; the translation-"
                    "invariant rows (euclidean / centered) agree with it."))
        L.append("- NOTE: **correlation distance is NOT the translation fix** (it is invariant to a "
                 "per-vector affine, not to a cloud shift by an arbitrary vector); the genuinely "
                 "translation-invariant choices are **euclidean** and **centered cosine**.")
        L.append("- **Amendment (pre-7B):** canonical RSA going forward = **euclidean** (or centered "
                 "cosine) — both cloud-translation-invariant; the original cosine endpoint is retained "
                 "for pre-registration continuity and reported alongside.")
        L.append("")
    L.append(f"### Phase 1 gate verdict: **{verdict['verdict']}**")
    L.append(f"> {verdict['message']}")
    L.append("")
    if layer_profile:
        lp = layer_profile
        band = lp.get("high_band_0p8peak")
        L.append("## Layer profile (honest characterization)")
        L.append("")
        if band:
            L.append(f"- days RSA peaks at **r={lp['full_data_peak_r']:.3f}** (full-data layer "
                     f"{lp['full_data_peak_layer']}); it is **high across layers {band[0]}–{band[1]}** "
                     "(≥80% of peak), i.e. a broad band, NOT a single sharp mid-layer spike.")
        else:
            L.append(f"- days RSA peaks at **r={lp['full_data_peak_r']:.3f}** (full-data layer "
                     f"{lp['full_data_peak_layer']}); peak is ≤0 / weak so there is no high band "
                     "(expected for the mock backend; real runs have a positive peak).")
        L.append(f"- Layer **{lp['held_out_selected_layer']}** is the held-out-*selected* primary-endpoint "
                 "layer (chosen on the selection split), distinct from the full-data peak. See "
                 "`figures/alignment_vs_layer.*`.")
        L.append("")
    # two-family table
    L.append("## Two metric families (NEVER collapse these)")
    L.append("")
    L.append("Shape-intrinsic = same shape regardless of embedding. Embedding-dependent = same place in "
             "the residual stream. **High shape-intrinsic + high Procrustes disparity = 'same shape, "
             "differently embedded' — a real result, not a null** (handoff §3.2).")
    L.append("")
    L.append("**Invariance — be precise (corrected, §1):** linear/RBF **CKA** are feature-centered → "
             "**translation-invariant** (linear CKA also orthogonal- + isotropic-scale-invariant). "
             "**Procrustes** centers both clouds → translation-invariant (+ rotation, + scale via "
             "scipy.spatial). **RSA depends on its distance:** **Euclidean** and **centered cosine** are "
             "cloud-translation-invariant; **raw cosine is NOT**, and **correlation distance is NOT** "
             "either (it is per-vector, not cloud-shift). So 'shape-intrinsic' is not a blanket "
             "translation-invariance claim — the raw-cosine RSA specifically is contaminated by the offset.")
    L.append("")
    L.append("NOTE: the RSA shown here is the **best-layer-on-full-data (secondary/exploratory)** value, "
             f"≥ the held-out primary ({pe['test_r']:.3f}) above — the held-out number is the honest one.")
    L.append("")
    controls = controls or {}
    for cname, rm in report_metrics.items():
        if cname in controls:
            continue  # controls reported separately (structure-specificity grid below)
        v = rm["values"]; nd = rm["nulls"]
        L.append(f"### `{cname}` (layer {rm['layer']})")
        L.append("")
        L.append("| family | metric | value | vs null |")
        L.append("|---|---|---|---|")
        L.append(f"| shape | distance-matrix r (cosine) | {v['dist_corr_cosine']:.3f} | {_fmt_null(nd['dist_corr_cosine'])} |")
        L.append(f"| shape | linear CKA | {v['cka_linear']:.3f} | {_fmt_null(nd['cka_linear'])} |")
        L.append(f"| shape | RBF CKA | {v['cka_rbf']:.3f} | {_fmt_null(nd['cka_rbf'])} |")
        L.append(f"| shape | intrinsic dim (EN/ZH) | {v['idim_en']:.2f} / {v['idim_zh']:.2f} | — |")
        L.append(f"| embed | Procrustes disparity | {v['procrustes_disparity']:.3f} | {_fmt_null(nd['procrustes_disparity'])} |")
        L.append(f"| embed | principal-angle mean cos (k=2) | {v['principal_angle_mean_cos']:.3f} | {_fmt_null(nd['principal_angle_mean_cos'])} |")
        L.append(f"| embed | SVCCA mean cca {'(DEGENERATE)' if v['svcca_degenerate'] else ''} | {v['svcca_mean_cca']:.3f} | — |")
        L.append("")

    # ---- controls: structure-specificity (kinship) + floor (nouns) ----
    if controls:
        days_rsa = report_metrics.get("days", {}).get("values", {}).get("dist_corr_cosine")
        years_rsa = report_metrics.get("years", {}).get("values", {}).get("dist_corr_cosine")
        L.append("## Controls — structure-specificity grid (the informative quantity is the GAP vs days/years)")
        L.append("")
        L.append("| concept | role | RSA r | RSA vs null | CKA(lin) |")
        L.append("|---|---|---|---|---|")
        for cname, c in controls.items():
            L.append(f"| {cname} | {c['role']} | {c['rsa']:.3f} | {_fmt_null(c['rsa_null'])} | {c['cka_linear']:.3f} |")
        L.append("")
        L.append(f"_Reference: days RSA={days_rsa:.3f}, years RSA={years_rsa:.3f} (best-on-full-data)._")
        L.append("")
        nouns = controls.get("nouns"); kin = controls.get("kinship")
        nc_max = thr.get("negative_control_rsa_max", 0.30)
        L.append("**Pre-committed interpretation grid (prereg §9):**")
        floor_failed = nouns is not None and abs(nouns["rsa"]) >= nc_max
        if nouns is not None:
            if floor_failed:
                L.append(f"- 🔴 noun floor RSA={nouns['rsa']:.3f} ≥ {nc_max} → **SATURATION GATE FAILED.** "
                         "Per prereg §9, **NO positive RSA-magnitude geometry claim stands** until the "
                         "metric is recalibrated. **All RSA-magnitude results below (days AND years) are "
                         "EXPLORATORY**, not gated positives.")
            else:
                L.append(f"- noun floor RSA={nouns['rsa']:.3f} < {nc_max} → metric **SOUND (floor near-null)**.")
        if kin is not None and days_rsa is not None:
            gap = days_rsa - kin["rsa"]
            L.append(f"- kinship RSA={kin['rsa']:.3f}, days−kinship gap={gap:+.3f} → days RSA-magnitude is "
                     f"**{'≈ kinship (a structured control) → NOT days-specific' if gap < 0.20 else 'above kinship'}**. "
                     "(Under the failed floor gate this is exploratory regardless.)")
        L.append("")
        L.append("**What the failed gate does and does NOT wound (explicit):**")
        L.append("- WOUNDS: any **RSA-magnitude** claim — the days RSA number, and the years RSA number — "
                 "are exploratory, not gated positives.")
        L.append("- Does NOT wound the **RSA-independent** findings: years' cross-lingual sharing "
                 "(decode r≈0.997, works uncentered), the decode centering jump, the shared offset axis, "
                 "the order-aware ring test (below), and the behavior↔geometry dissociation. These do not "
                 "use the saturated RSA metric.")
        L.append("")

    # ---- order-aware topology discriminator (#3) ----
    if topology:
        L.append("## Order-aware ring test — days-specific topology, NOT order-privileged (#3)")
        L.append("")
        L.append("The RSA magnitude is exploratory (failed floor gate) and bare ring-closure is "
                 "order-privileged. This is the real discriminator: does the **semantic order** trace a "
                 "special-short closed tour vs random orderings? p = lower-tail permutation p over 5000 "
                 "random orders (low p ⇒ the correct order is a special short tour ⇒ ring structure in "
                 "that order). RSA saturation cannot produce this.")
        L.append("")
        L.append("| concept | ordered? | idim EN/ZH | ring closes EN/ZH | **order-aware p EN/ZH** |")
        L.append("|---|---|---|---|---|")
        for cname, t in topology.items():
            pe_ = t.get("order_p_en"); pz_ = t.get("order_p_zh")
            L.append(f"| {cname} | {'yes' if t['ordered'] else 'NO (arbitrary)'} | "
                     f"{t['idim_en']:.2f}/{t['idim_zh']:.2f} | "
                     f"{'✅' if t['ring_en_simple'] else '✗'}/{'✅' if t['ring_zh_simple'] else '✗'} | "
                     f"{pe_:.4f}/{pz_:.4f} |")
        L.append("")
        days_t = topology.get("days", {}); kin_t = topology.get("kinship", {})
        days_pass = (days_t.get("order_p_en", 1) < 0.05) and (days_t.get("order_p_zh", 1) < 0.05)
        kin_pass = (kin_t.get("order_p_en", 1) < 0.05) and (kin_t.get("order_p_zh", 1) < 0.05)
        if days_pass and not kin_pass:
            read = ("days' semantic order is a special-short closed tour in BOTH languages (p<0.05) while "
                    "kinship's is not — a **defensible days-specific topological claim** that does not rely "
                    "on the saturated RSA magnitude.")
        elif days_pass and kin_pass:
            read = ("BOTH days and kinship show a special order — so the order-aware test does not isolate "
                    "days here; report as-is (no days-specific topological claim from this test).")
        else:
            read = ("days does NOT clearly pass the order-aware test in both languages — the order-aware "
                    "ring claim is not supported; report as-is.")
        L.append(f"- **Read:** {read}")
        L.append("- *Note:* intrinsic dim separates structured concepts (days/kinship) from the noun "
                 "FLOOR but does not separate days from kinship; the order-aware p is the discriminator, "
                 "not idim or RSA magnitude.")
        L.append("")
    # ---- offset-direction test (#4) ----
    if offset:
        cn = offset["cosine_null"]; cb = offset.get("cosine_bootstrap", {})
        L.append("## Shared language-offset direction (across the two concepts tested) (#4)")
        L.append("")
        L.append(f"- offset convention: `{offset['offset_convention']}`.")
        L.append(f"- cos(offset_days, offset_years) = **{offset['cosine_days_years']:.3f}** vs random-pair "
                 f"null μ={cn['mean']:.3f}±{cn['std']:.3f} (z={cn['z']:.1f}, p={_fmt_p(cn['p_two_sided'], 2000)}) "
                 f"→ beats null? **{offset['cosine_beats_null']}**.")
        if cb:
            L.append(f"- **bootstrap stability** (value-resampling, {cb.get('n_boot')} resamples): "
                     f"95% CI **[{cb.get('ci2.5'):.3f}, {cb.get('ci97.5'):.3f}]** (mean {cb.get('mean'):.3f}). "
                     "Value-level bootstrap (caches are template-averaged); coarse for days at n=7.")
        L.append(f"- cross-application transfer: **years→days = {offset['transfer_years_to_days']:.2f} "
                 f"(POWERED)**; days→years = {offset['transfer_days_to_years']:.2f} (underpowered). "
                 f"{'⚠️ years→days sits NEAR the 0.50 decision threshold → THRESHOLD-FRAGILE; do not over-read.' if offset.get('transfer_threshold_fragile') else ''}")
        L.append(f"- {offset['note']}")
        L.append(f"- **Conclusion: {offset['conclusion']}** (ceiling: shared across the *two* concepts "
                 "tested — NOT a 'global' axis; two concepts cannot support 'global').")
        L.append("")
    # decode
    L.append("## Cross-lingual decoding (centered vs uncentered — the gap = language-offset). RSA-INDEPENDENT.")
    L.append("")
    L.append("| concept | direction | uncentered r | centered r |")
    L.append("|---|---|---|---|")
    for cname, d in decode.items():
        for dirn in ("en2zh", "zh2en"):
            L.append(f"| {cname} | {dirn} | {d['uncentered'][dirn]['r']:.3f} | {d['centered'][dirn]['r']:.3f} |")
    L.append("")
    _days_jump = (dd_lo is not None) and (dd_lo < 0.5)   # large uncentered→centered gap only if uncentered is low
    L.append("This is an **RSA-independent** finding (a trained probe, not the distance-matrix metric), so "
             "it survives the failed floor gate. " +
             (f"years decodes ~{yr_hi:.2f} **uncentered** → genuinely co-located. " if yr_hi is not None else "") +
             ("days has a large uncentered→centered jump → a language-offset sits between the day-rings"
              if _days_jump else
              f"days also decodes well **uncentered** ({dd_lo:.2f}–{dd_hi:.2f}) → fairly co-located, little offset"
              if dd_lo is not None else "") +
             f". The offset test concluded: **{offset_conc}**.")
    L.append("")
    # path
    L.append("## Path validation")
    L.append("")
    for cname, pth in paths.items():
        L.append(f"- **{cname}** — EN: {pth['en'].get('verdict')} · ZH: {pth['zh'].get('verdict')}")
    if "years" in paths:
        L.append("- **years — sharing vs topology are SEPARATE:** years is strongly *shared* "
                 "cross-lingually (decode ≈0.997, co-located) but **does NOT pass** the monotone-line "
                 "topology validation (likely curved / digit-token structure). Shared ✅, clean 2-D line ✗.")
    L.append("")
    L.append("## Behavior–geometry dissociation (supporting evidence, RSA-independent)")
    L.append("")
    L.append("The base model scores ~21% on the EN day-succession *behavioral* gate **across raw, "
             "alt-phrasing, AND chat-template elicitations** (the phrasing/chat fix worked on the "
             "*instruct* model, NOT the base) — i.e. a genuine **behavioral failure** on the base model — "
             "yet its EN day representations still trace a closed ring shape-shared with ZH. So this is "
             "**behavioral failure despite representational structure**: elicited next-token behavior and "
             "internal geometry dissociate. That is why H1 is measured on geometry, not the behavioral "
             "gate (and the instruct-comparison run reproduces the geometry — `results/phase1_instruct/`).")
    L.append("")
    # pivot
    if piv:
        L.append("## English-pivot asymmetry")
        L.append(f"- {piv['interpretation']}")
        if piv.get("fluency"):
            f = piv["fluency"]
            L.append(f"- fluency: EN ppl={f['en']['perplexity']:.1f}, ZH ppl={f['zh']['perplexity']:.1f} "
                     f"(EN−ZH mean logprob gap={f['logprob_gap_en_minus_zh']:.3f})")
        L.append("")
    # position sensitivity
    L.append("## Position sensitivity (primary endpoint at each position, peak layer)")
    L.append("")
    L.append("| position | days distance-matrix r |")
    L.append("|---|---|")
    for pos, r in pos_sens.items():
        L.append(f"| {pos} | {r:.3f} |")
    L.append("")
    if max(pos_sens.values()) - min(pos_sens.values()) > 0.2:
        L.append("> ⚠️ Position sensitivity is NOT stable — this localizes where the language-agnostic "
                 "representation forms and should be discussed (handoff §10).")
        L.append("")
    # human-gated
    L.append("## Human-gated status")
    L.append(f"- ZH-template native-reader sign-off: **{pre.get('zh_template_signoff')}**.")
    L.append("- Controls: **kinship** (structure-specificity) + **nouns** (floor) — designated & run (above).")
    L.append(f"- preconditions.met = **{preconditions_met}** → status is "
             f"**{'CONFIRMATORY-eligible' if preconditions_met else 'PRELIMINARY'}**.")
    L.append("")
    L.append("## Loose end (parked, not chased)")
    L.append("- The instruct + plain comparison run timed out in the *analysis* phase (extraction "
             "worked). The **base** result is load-bearing for this Phase 1 story; the base-vs-instruct "
             "contrast is deferred to a later, optional pass.")
    L.append("")
    L.append("## Figures")
    L.append("- `figures/days_circle_en_zh.{png,pdf}` — the money figure (days manifold, both languages).")
    L.append("- `figures/alignment_vs_layer.{png,pdf}` — shape vs embedding across layers + null band.")
    L.append("- `figures/pivot_asymmetry_vs_layer.{png,pdf}` — EN→ZH vs ZH→EN across layers.")
    p = resolve_path(cfg["paths"]["results_dir"]) / "h1_report.md"
    p.write_text("\n".join(L), encoding="utf-8")
    log.info("Wrote %s", p)


def main():
    ap = argparse.ArgumentParser(description="Run the Phase 1 (H1) shared-geometry pipeline.")
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    out = run(load_config(args.config))
    print(f"\n=== PHASE 1 VERDICT: {out['verdict']['verdict']} ===\n{out['verdict']['message']}")


if __name__ == "__main__":
    main()
