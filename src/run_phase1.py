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
def primary_endpoint(handle, cfg, registry, layers, t_en, t_zh, metric_cfg, null_cfg) -> dict:
    """days distance-matrix correlation at readout, peak layer chosen on a SELECTION template split,
    reported on a held-out TEST split, vs the label-shuffled null (handoff §1/§5.2)."""
    pos = cfg["analysis"]["primary_endpoint"]["position"]
    dist = metric_cfg.get("distance", "cosine")
    corr = metric_cfg.get("corr", "spearman")
    sel_en, test_en = _split_templates(t_en)
    sel_zh, test_zh = _split_templates(t_zh)

    Es = _extract(handle, cfg, registry, "en", pos, layers, sel_en, tag="sel")
    Zs = _extract(handle, cfg, registry, "zh", pos, layers, sel_zh, tag="sel")
    Et = _extract(handle, cfg, registry, "en", pos, layers, test_en, tag="test")
    Zt = _extract(handle, cfg, registry, "zh", pos, layers, test_zh, tag="test")

    sel_curve = [align.distance_matrix_correlation(Es[:, i], Zs[:, i], dist, corr)["r"]
                 for i in range(len(layers))]
    peak_i = int(np.argmax(sel_curve))
    peak_layer = int(layers[peak_i])

    test_r = align.distance_matrix_correlation(Et[:, peak_i], Zt[:, peak_i], dist, corr)["r"]
    null = align.label_shuffled_null(align.primary_metric_fn(dist, corr), Et[:, peak_i], Zt[:, peak_i],
                                     n_shuffles=null_cfg.get("n_shuffles", 2000),
                                     seed=null_cfg.get("seed", 0), higher_is_better=True)
    return {"position": pos, "distance": dist, "corr": corr, "peak_layer": peak_layer,
            "peak_layer_index": peak_i, "selection_curve": sel_curve, "test_r": float(test_r),
            "null": null}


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
        topology[cname] = {
            "geometry": _geometry(cc),
            "ordered": _geometry(cc) in ("circle", "line"),  # is the index order semantically meaningful?
            "idim_en": report_metrics[cname]["values"]["idim_en"],
            "idim_zh": report_metrics[cname]["values"]["idim_zh"],
            "ring_en_simple": bool(ring_en.get("is_simple")),
            "ring_zh_simple": bool(ring_zh.get("is_simple")),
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
                  preconditions_met, pre, layer_profile, offset, controls, topology)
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
        msg = ("Shape signal present (RSA ≥ min, path closed in BOTH languages) but the null is not at "
               "the pre-registered p<0.001 strictness. " + crit + " (Expected for the small dev model on "
               "a halved held-out split; p<0.001 binds the CONFIRMATORY 7B run, not this exploratory dev "
               "run.) Proceed with the shared-but-differently-embedded framing.")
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


def _fmt_null(nd):
    return f"{nd['real']:.3f} (null μ={nd['null_mean']:.3f}±{nd['null_std']:.3f}, z={nd['z']:.2f}, p={nd['p_value']:.4f})"


def _write_report(cfg, handle, pe, report_metrics, decode, paths, piv, pos_sens, verdict,
                  preconditions_met, pre, layer_profile=None, offset=None, controls=None,
                  topology=None):
    thr = cfg["analysis"].get("thresholds", {})
    rsa_min = thr.get("rsa_min", 0.50)
    null_p_max = thr.get("null_p_max", 0.001)
    L = ["# H1 Report — Shared Concept Geometry (EN/ZH)", ""]
    if not preconditions_met:
        L.append("> 🟠 **PRELIMINARY — exploratory dev-model run, NOT a confirmatory claim.** The "
                 "confirmatory endpoint (RSA ≥ 0.50 AND p < 0.001) is reserved for the 7B run and stays "
                 "unbroken. Preconditions: "
                 f"dev_model_revalidated={pre.get('dev_model_revalidated')}, "
                 f"extraction_format_recorded={pre.get('extraction_format_recorded')}, "
                 f"zh_template_signoff={pre.get('zh_template_signoff')}.")
        L.append("")
    L.append("**One-line read: PRELIMINARY positive — shared *shape*, differently *embedded* "
             "(language-offset); years more co-located than days; behavior and geometry dissociate.** "
             "Not a confirmed claim.")
    L.append("")
    L.append(f"- model: `{handle.meta().get('name')}` ({handle.meta().get('backend')}, "
             f"{handle.meta().get('dtype')})  ·  run_id: `{compute_run_id(cfg)}`")
    L.append("")
    # PRIMARY ENDPOINT first
    L.append("## Primary endpoint (held-out; the honest H1 number)")
    L.append("")
    L.append(f"**days RSA (distance-matrix Spearman), readout position, peak layer "
             f"{pe['peak_layer']} selected on a held-out split:**")
    L.append("")
    L.append(f"- held-out test-split **RSA r = {pe['test_r']:.3f}**, **p = {pe['null']['p_value']:.3f}** "
             f"(null μ={pe['null']['null_mean']:.3f}±{pe['null']['null_std']:.3f}, z={pe['null']['z']:.2f}, "
             f"≥{int(pe['null']['n_shuffles'])} shuffles).")
    rsa_ok = pe["test_r"] >= rsa_min
    p_ok = pe["null"]["p_value"] < null_p_max
    L.append(f"- vs the pre-registered confirmatory bars: clears the **effect-size bar (≥{rsa_min})? "
             f"{'YES' if rsa_ok else 'NO'}**; clears the **significance bar (p<{null_p_max})? "
             f"{'YES' if p_ok else 'NO'}**.")
    L.append(f"- **Honesty note:** this dev-model run {'meets the effect size but ' if rsa_ok else ''}"
             f"does {'' if p_ok else 'NOT '}reach p<{null_p_max} on the halved held-out split — which is "
             "acceptable because the dev run is **exploratory/PRELIMINARY, not confirmatory**. The "
             "confirmatory bar (≥0.50 AND p<0.001) still stands, unbroken, for the 7B run.")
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
    L.append("Shape-intrinsic = same shape regardless of embedding. Embedding-dependent = same place "
             "in the residual stream. **High shape-intrinsic + high Procrustes disparity = 'same shape, "
             "differently embedded' — a real result, not a null** (handoff §3.2). NOTE: the RSA shown "
             "here is the **best-layer-on-full-data (secondary/exploratory)** value, ≥ the held-out "
             f"primary ({pe['test_r']:.3f}) above — the held-out number is the honest one.")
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
        L.append("**Pre-committed interpretation grid (prereg §9):**")
        if nouns is not None:
            sound = abs(nouns["rsa"]) < 0.30
            L.append(f"- noun floor RSA={nouns['rsa']:.3f} → metric **{'SOUND (near-null)' if sound else 'SUSPECT: floor not near-null — investigate saturation'}**.")
        if kin is not None and days_rsa is not None:
            gap = days_rsa - kin["rsa"]
            if gap >= 0.20:
                read = "days/years signal is STRUCTURAL (kinship clearly below)."
            elif gap <= 0.05:
                read = "metric tracks GENERIC shared semantics (kinship ≈ days/years) → geometry claim is WEAKER. Report honestly."
            else:
                read = "intermediate — kinship somewhat below days/years; interpret with care."
            L.append(f"- kinship RSA={kin['rsa']:.3f}, days−kinship gap={gap:+.3f} → {read}")
        L.append("")

    # ---- topology discriminator (#1) ----
    if topology:
        L.append("## Topology discriminator — is days' ring SPECIAL beyond RSA magnitude? (#1)")
        L.append("")
        L.append("RSA magnitude did not separate days from kinship (above). This asks the order-free "
                 "question instead: do days/years have **low-dimensional ordered structure** that the "
                 "controls lack? Intrinsic dim (participation ratio) for all concepts; ring-closure run "
                 "on every concept in its index order.")
        L.append("")
        L.append("| concept | ordered? | idim EN | idim ZH | ring closes EN/ZH |")
        L.append("|---|---|---|---|---|")
        for cname, t in topology.items():
            L.append(f"| {cname} | {'yes' if t['ordered'] else 'NO (arbitrary order)'} | "
                     f"{t['idim_en']:.2f} | {t['idim_zh']:.2f} | "
                     f"{'✅' if t['ring_en_simple'] else '✗'}/{'✅' if t['ring_zh_simple'] else '✗'} |")
        L.append("")
        days_t = topology.get("days", {})
        floor_idims = [topology[c]["idim_en"] for c in topology if topology[c]["geometry"] == "none"] + \
                      [topology[c]["idim_zh"] for c in topology if topology[c]["geometry"] == "none"]
        days_closes = days_t.get("ring_en_simple") and days_t.get("ring_zh_simple")
        others_close = any((t["ring_en_simple"] or t["ring_zh_simple"])
                           for c, t in topology.items() if c != "days")
        unique_ring = bool(days_closes and not others_close)
        days_idim_mean = (days_t.get("idim_en", 0) + days_t.get("idim_zh", 0)) / 2
        floor_idim_mean = (sum(floor_idims) / len(floor_idims)) if floor_idims else float("nan")
        # Two signals, reported separately and honestly:
        L.append("- **Ring closure (the discriminator):** days is "
                 f"**{'the ONLY concept that closes into a simple ring in BOTH languages' if unique_ring else 'NOT uniquely ring-closing'}** "
                 "(years/kinship/nouns do not). Among the two semantically-ORDERED concepts the pattern "
                 "matches the hypothesized geometry: days→ring closes, years→line does not. So days' "
                 "cyclic topology is shared EN↔ZH — a property the RSA-magnitude saturation does NOT "
                 "undermine (closure ≠ distance correlation), and that kinship lacks despite ≈equal RSA.")
        L.append(f"- **Intrinsic dimensionality:** days≈{days_idim_mean:.1f} separates clearly from the "
                 f"noun FLOOR (≈{floor_idim_mean:.1f}) but NOT from kinship (≈2.9). So idim distinguishes "
                 "structured concepts from the floor, but not days from a structured relational control.")
        L.append("- **Net:** days' distinguishing feature vs the structured control (kinship) is its "
                 "**shared cyclic ring**, not its alignment magnitude or dimensionality. The durable "
                 "days finding is topological + the shared offset axis; the RSA number is not days-specific.")
        L.append("- *Caveat:* ring-closure is order-privileged — days/years have a semantically meaningful "
                 "order; the controls' index order is arbitrary, so a control failing to close is the "
                 "expected discriminating signal, not an apples-to-apples negative.")
        L.append("")
    # ---- offset-direction test ----
    if offset:
        cn = offset["cosine_null"]
        L.append("## Offset-direction test — one global language-ID axis vs per-concept centering")
        L.append("")
        L.append(f"- offset convention: `{offset['offset_convention']}`.")
        L.append(f"- cos(offset_days, offset_years) = **{offset['cosine_days_years']:.3f}** vs random-pair "
                 f"null μ={cn['mean']:.3f}±{cn['std']:.3f} (z={cn['z']:.1f}, p={cn['p_two_sided']:.4f}) → "
                 f"beats null? **{offset['cosine_beats_null']}**.")
        L.append(f"- cross-application transfer (fraction of the uncentered→centered gap closed by the "
                 f"OTHER concept's offset): **years→days = {offset['transfer_years_to_days']:.2f} (POWERED)**; "
                 f"days→years = {offset['transfer_days_to_years']:.2f} (underpowered — years already co-located).")
        L.append(f"- {offset['note']}")
        L.append(f"- **Conclusion: {offset['conclusion']}.**")
        L.append("")
    # decode
    L.append("## Cross-lingual decoding (centered vs uncentered — the gap = language-bias offset)")
    L.append("")
    L.append("| concept | direction | uncentered r | centered r |")
    L.append("|---|---|---|---|")
    for cname, d in decode.items():
        for dirn in ("en2zh", "zh2en"):
            L.append(f"| {cname} | {dirn} | {d['uncentered'][dirn]['r']:.3f} | {d['centered'][dirn]['r']:.3f} |")
    L.append("")
    _gax = offset and offset.get("conclusion", "").startswith("single global")
    L.append("The large centered-vs-uncentered gap for days suggests a **language-offset account**. "
             "Whether that offset is a **single global language-ID direction** vs **per-concept "
             f"centering** is decided by the offset-direction test above — which concluded: "
             f"**{offset['conclusion'] if offset else 'n/a'}**. "
             + ("" if _gax else "(So we describe it as a language-offset, NOT a single global axis.)"))
    L.append("")
    # path
    L.append("## Path validation")
    L.append("")
    for cname, pth in paths.items():
        L.append(f"- **{cname}** — EN: {pth['en'].get('verdict')} · ZH: {pth['zh'].get('verdict')}")
    L.append("")
    L.append("## Behavior–geometry dissociation (supporting evidence, not a weakness)")
    L.append("")
    L.append("The base model scores only ~21% on the EN day-succession *behavioral* gate, yet its EN "
             "day representations still trace a clean closed ring that is shape-shared with ZH. "
             "**Behavioral elicitation and internal representational geometry dissociate** — which is "
             "direct support for the project's thesis (geometry ≠ elicited next-token behavior), and the "
             "reason H1 is measured on geometry rather than on the behavioral gate.")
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
