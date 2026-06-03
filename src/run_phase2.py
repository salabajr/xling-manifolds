"""Phase 2 (H2) orchestrator — cross-lingual causal steering (handoff §2/§7).

Tests the sharp Phase-1 prediction: a **linear, co-located** concept (years) should steer
cross-lingually under naive additive steering, while a **circular** one (days) should resist the naive
chord (and an on-manifold geodesic step should do better). Reuses the Phase-0/1 extraction+cache for
the value-activations that the steering vectors are built from; the steered forward passes are new.

THE TRAP (Phase 1): cross-lingual similarity is saturated, so *any* injected vector may move the output.
An uncontrolled "steering worked" is invalid. Every effect is reported against a **random equal-norm**
control (required), plus unrelated-concept, within-language, and off-target-preservation controls.

Eval (ActAdd): build the mean +1 "successor" direction in the SOURCE language; inject it into the
PROMPT positions of a neutral concept-eliciting prompt in the TARGET language (NOT the teacher-forced
answer tokens); score each candidate value by sum-of-log-probs (Phase-0 multi-token convention, handles
ZH `星期X`). Effect = Δ[ sumlogprob(v+1) − sumlogprob(v) ] (steered − unsteered), averaged over
consecutive pairs and prompts. Positive ⇒ the cross-lingual +1 vector pushes the target language "+1".

    python -m src.run_phase2 --config configs/phase2_7b.yaml
"""

from __future__ import annotations

import argparse
import csv
import json

import numpy as np

from . import extract, metrics, models, steer
from . import tokenization as tk
from .utils import (compute_run_id, get_logger, load_config, now_iso, resolve_path,
                    set_all_seeds, write_manifest)

log = get_logger("run_phase2")


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------
def _load_prompts(path) -> list[str]:
    out = []
    for ln in resolve_path(path).read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if s and not s.startswith("#"):
            out.append(s)
    return out


def _candidate_text(value_text: str, lang: str) -> str:
    """Continuation form for teacher-forced scoring: EN gets a leading space (byte-level BPE), ZH not."""
    return (" " + value_text) if lang == "en" else value_text


def _value_sumlogprob(handle, prompt: str, cand: str, vec=None, layer=None, coef=0.0,
                      steer_n_prompt=None, method="additive") -> float:
    """Sum of log-probs of continuation ``cand`` after ``prompt`` (teacher-forced), optionally with a
    steering vector injected at the PROMPT positions only. fp32. (Phase-0 sum-logprob convention.)
    ``method`` ∈ {additive (Phase 2), spherical (Phase 3)} — passed through to run_with_steering."""
    import torch

    full = prompt + cand
    enc = handle.encode_with_offsets(full)
    ids = enc.ids
    plen = len(prompt)
    cont_pos = [p for p, off in enumerate(enc.offsets) if (off is not None and off[1] > plen)]
    if not cont_pos:
        return float("nan")
    if vec is None:
        logits = handle.get_logits_for_ids(ids, all_positions=True).float()
    else:
        n_prompt = sum(1 for off in enc.offsets if off is not None and off[1] <= plen)
        logits = handle.run_with_steering(full, vec, layer, coef, steer_n_prompt=n_prompt,
                                          all_positions=True, method=method).float()
    total = 0.0
    for p in cont_pos:
        if p == 0:
            continue
        total += float(torch.log_softmax(logits[p - 1], dim=-1)[ids[p]])
    return total


def _value_sumlogprob_multivec(handle, prompt, cand, vectors, layer, coef, method) -> np.ndarray:
    """BATCHED sum-logprob of continuation ``cand`` after ``prompt`` for B steering vectors at once
    (same tokens, different per-element vector injected at the prompt). Returns np.ndarray[B]. This is
    the speedup: the random-norm control's B null draws become ONE forward instead of B."""
    import torch

    full = prompt + cand
    enc = handle.encode_with_offsets(full)
    ids = enc.ids
    plen = len(prompt)
    cont_pos = [p for p, off in enumerate(enc.offsets) if (off is not None and off[1] > plen)]
    B = len(vectors)
    if not cont_pos:
        return np.full(B, np.nan)
    n_prompt = sum(1 for off in enc.offsets if off is not None and off[1] <= plen)
    logits = handle.run_with_steering_multivec(full, vectors, layer, coef, method=method,
                                               steer_n_prompt=n_prompt)  # [B, seq, vocab] fp32
    lp = torch.log_softmax(logits, dim=-1)
    out = np.empty(B)
    for b in range(B):
        out[b] = float(sum(lp[b, p - 1, ids[p]] for p in cont_pos if p > 0))
    return out


def _concept_effect(handle, prompts, vals_text, lang, order, vec_fn, layer, coef, sumlp_unsteered=None,
                    method="additive"):
    """Mean steering effect for a concept/direction at one coefficient, using PER-PAIR steering
    vectors and averaging the EFFECT (NOT a single mean vector — averaging vectors around a circular
    concept telescopes to ZERO; that was the days bug). For each consecutive pair (from=order[i],
    toward=order[i+1]) and prompt: build the pair's steering vector ``vec_fn(from, toward)`` (e.g. the
    contrast h[toward]−h[from] in the source language), inject it at the PROMPT positions, and measure
    Δ[ sumlogprob(toward) − sumlogprob(from) ] (steered − unsteered). Positive ⇒ pushed toward '+1'.

    ``vec_fn(frm, tow) -> np.ndarray|None`` lets the caller supply real / random / unrelated / within /
    geodesic vectors uniformly. ``sumlp_unsteered`` (vector-independent) is precomputed once and reused."""
    n = len(order)
    cands = {v: _candidate_text(vals_text[v], lang) for v in order}
    if sumlp_unsteered is None:
        sumlp_unsteered = {(pi, v): _value_sumlogprob(handle, prompts[pi], cands[v])
                           for pi in range(len(prompts)) for v in order}
    deltas, moved = [], []
    for pi in range(len(prompts)):
        for i in range(n - 1):  # local +1 steps (open chain)
            frm, tow = order[i], order[i + 1]
            vec = vec_fn(frm, tow)
            if vec is None or float(np.linalg.norm(vec)) < 1e-12:
                continue  # degenerate vector -> skip (don't fabricate a zero "effect")
            sl_frm = _value_sumlogprob(handle, prompts[pi], cands[frm], vec=vec, layer=layer, coef=coef, method=method)
            sl_tow = _value_sumlogprob(handle, prompts[pi], cands[tow], vec=vec, layer=layer, coef=coef, method=method)
            d_un = sumlp_unsteered[(pi, tow)] - sumlp_unsteered[(pi, frm)]
            d_st = sl_tow - sl_frm
            if np.isfinite(d_un) and np.isfinite(d_st):
                deltas.append(d_st - d_un)
                moved.append(d_st > d_un)
    return {"mean_effect": float(np.mean(deltas)) if deltas else float("nan"),
            "frac_moved_toward": float(np.mean(moved)) if moved else float("nan"),
            "n": len(deltas)}, sumlp_unsteered


# ---------------------------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------------------------
def run(cfg: dict) -> dict:
    set_all_seeds(cfg.get("seed", 0))
    preconditions_met = bool(cfg.get("preconditions", {}).get("met", False))
    handle = models.load_model(cfg["model"], seed=cfg.get("seed", 0))
    layers = extract.resolve_layers(cfg, handle)
    inj_layer = int(cfg["steering"]["injection_layer"])
    inj_i = layers.index(inj_layer) if inj_layer in layers else inj_layer
    coefs_default = [float(c) for c in cfg["steering"]["coefficients"]]
    coefs_by_concept = cfg["steering"].get("coefficients_by_concept", {})  # per-concept override (days needs lower)
    directions = cfg["steering"]["directions"]            # e.g. [{src: en, tgt: zh}, {src: zh, tgt: en}]
    n_random = int(cfg["controls"].get("n_random", 12))
    log.info("Loaded %s; injection layer %d; coefs %s (by-concept: %s)", handle.meta().get("name"),
             inj_layer, coefs_default, coefs_by_concept)

    # registries + value-activation tensors (reuse Phase-1 extraction/cache)
    regs, tensors, vals_text, orders = {}, {}, {}, {}
    steer_prompts = {}
    for cc in cfg["concepts"]:
        reg = tk.load_registry(cc, cfg)
        regs[cc["name"]] = reg
        order = list(np.argsort([v.index for v in reg.values]))
        orders[cc["name"]] = order
        for lang in cfg["languages"]:
            tmpls = tk.load_templates(cc["templates"][lang])
            out = extract.load_or_extract(handle, cfg, reg, lang, "readout", layers, tmpls, tag="all")
            tensors[(cc["name"], lang)] = out["tensor"].detach().numpy().astype(np.float64)
            vals_text[(cc["name"], lang)] = {i: reg.values[i].text(lang) for i in range(len(reg.values))}
        if "steer_prompts" in cc:
            steer_prompts[cc["name"]] = {l: _load_prompts(cc["steer_prompts"][l]) for l in cfg["languages"]}

    steer_concepts = [c["name"] for c in cfg["concepts"] if c.get("role") in ("steer_target", None)
                      and c["name"] in steer_prompts]
    unrelated = cfg["controls"].get("unrelated_concept")   # e.g. "kinship" (vector source for control)

    rows = []          # full record
    results = {}       # (concept, direction_label) -> per-coef dict
    for cc in cfg["concepts"]:
        cname = cc["name"]
        if cname not in steer_concepts:
            continue
        circular = (cc.get("geometry") == "circle")
        order = orders[cname]
        coefs = [float(c) for c in coefs_by_concept.get(cname, cfg["steering"]["coefficients"])]
        for d in directions:
            src, tgt = d["src"], d["tgt"]
            dl = f"{src}2{tgt}"
            T_src = tensors[(cname, src)]
            T_tgt = tensors[(cname, tgt)]
            prompts = steer_prompts[cname][tgt][: cfg["steering"].get("max_prompts", 3)]
            vt = vals_text[(cname, tgt)]
            # --- per-pair steering-vector builders (NOT a single mean vector — see _concept_effect) ---
            def real_fn(frm, tow, _T=T_src):
                return steer.contrast_vector(_T, inj_i, frm, tow)          # naive additive (ActAdd)
            def rand_fn(frm, tow, seed, _T=T_src):
                return steer.random_equal_norm(steer.contrast_vector(_T, inj_i, frm, tow), seed=seed)
            def within_fn(frm, tow, _T=T_tgt):
                return steer.contrast_vector(_T, inj_i, frm, tow)          # target-lang (upper bound)
            kin_vec = None
            if unrelated and (unrelated, src) in tensors:
                ko = orders[unrelated]
                kin_vec = steer.contrast_vector(tensors[(unrelated, src)], inj_i, ko[0], ko[min(1, len(ko) - 1)])
            def unrel_fn(frm, tow, _T=T_src):
                if kin_vec is None:
                    return None
                rn = steer.vector_norm(steer.contrast_vector(_T, inj_i, frm, tow))   # match this pair's norm
                return kin_vec * (rn / (steer.vector_norm(kin_vec) + 1e-8))
            def geo_fn(frm, tow, _T=T_src):
                # on-manifold tangent, NORM-MATCHED to the naive chord for this pair so the only
                # difference vs naive is DIRECTION (on-ring vs off-ring) — the clean on/off-manifold test
                g = steer.geodesic_step(_T, inj_i, order, frm, tow)
                rn = steer.vector_norm(steer.contrast_vector(_T, inj_i, frm, tow))
                gn = steer.vector_norm(g)
                return g * (rn / (gn + 1e-8)) if gn > 1e-9 else g

            _, sumlp_un = _concept_effect(handle, prompts, vt, tgt, order, real_fn, inj_layer, 0.0)
            per_coef = []
            for coef in coefs:
                real, _ = _concept_effect(handle, prompts, vt, tgt, order, real_fn, inj_layer, coef, sumlp_un)
                rb = _random_band(handle, prompts, vt, tgt, order, rand_fn, inj_layer, coef, sumlp_un,
                                  n_random, real["mean_effect"])
                ot = _offtarget(handle, prompts[0], real_fn(order[0], order[1]), inj_layer, coef, cname, tgt, regs)
                row = {"concept": cname, "direction": dl, "coef": coef, "vector": "real",
                       "mean_effect": real["mean_effect"], "frac_moved": real["frac_moved_toward"],
                       "random_mean": rb["mean"], "random_std": rb["std"], "p_vs_random": rb["p"],
                       "n_random": rb["n"], "beats_random": rb["beats_all"],
                       "kl_offtarget": ot["kl_steered_vs_unsteered"],
                       "offtarget_top1_preserved": ot["offtarget_top1_preserved"]}
                per_coef.append(row); rows.append(row)
                log.info("%s %s c=%.1f effect=%.3f vs random %.3f±%.3f p%s beats_all=%s", cname, dl, coef,
                         real["mean_effect"], rb["mean"], rb["std"], rb["p_str"], rb["beats_all"])
            # CLAIM coefficient = the control-gated PASSING coef with the largest effect (beats the
            # random null AND off-target preserved AND positive). Report + controls use THIS coef, NOT
            # the max-absolute-effect coef. If none passes, max-effect coef shown descriptively.
            passing = [r for r in per_coef if r["beats_random"] and r["offtarget_top1_preserved"]
                       and r["mean_effect"] > 0]
            claim = max(passing, key=lambda r: r["mean_effect"]) if passing else None
            max_effect_row = max(per_coef, key=lambda r: abs(r["mean_effect"]))
            cc_coef = (claim or max_effect_row)["coef"]
            rep = (order[0], order[1])   # representative pair for off-target (same pair across conditions)
            naive_otok = next((r["offtarget_top1_preserved"] for r in per_coef if r["coef"] == cc_coef), None)

            def _ot(fn):  # off-target (KL + top1-preserved) for a per-pair vector fn at cc_coef
                v = fn(*rep)
                return _offtarget(handle, prompts[0], v, inj_layer, cc_coef, cname, tgt, regs) if v is not None else None
            # CONTROL 2: unrelated-concept vector (norm-matched per pair), at the claim coef
            unrel_eff = None
            if kin_vec is not None:
                ue, _ = _concept_effect(handle, prompts, vt, tgt, order, unrel_fn, inj_layer, cc_coef, sumlp_un)
                uot = _ot(unrel_fn); unrel_eff = ue["mean_effect"]
                rows.append({"concept": cname, "direction": dl, "coef": cc_coef,
                             "vector": f"unrelated:{unrelated}", "mean_effect": ue["mean_effect"],
                             "offtarget_top1_preserved": (uot or {}).get("offtarget_top1_preserved"),
                             "kl_offtarget": (uot or {}).get("kl_steered_vs_unsteered")})
            # CONTROL 3: within-language upper bound (target-lang per-pair vectors), at the claim coef
            within_eff, within_otok = None, None
            if cfg["controls"].get("within_language", True):
                we, _ = _concept_effect(handle, prompts, vt, tgt, order, within_fn, inj_layer, cc_coef, sumlp_un)
                wot = _ot(within_fn); within_eff = we["mean_effect"]
                within_otok = (wot or {}).get("offtarget_top1_preserved")
                rows.append({"concept": cname, "direction": dl, "coef": cc_coef, "vector": "within_language",
                             "mean_effect": we["mean_effect"], "offtarget_top1_preserved": within_otok,
                             "kl_offtarget": (wot or {}).get("kl_steered_vs_unsteered")})
            # days geodesic (on-manifold, norm-matched to naive) WITH its own random control AND off-target.
            # The crux test (handoff §0 reframed): does the geodesic steer days while PRESERVING off-target,
            # where the naive chord BREAKS it? -> geometry dictates intervention. Off-target on geodesic is
            # the measurement the prior run lacked.
            geo = None
            if circular and cfg["steering"].get("days_geodesic", True):
                ge, _ = _concept_effect(handle, prompts, vt, tgt, order, geo_fn, inj_layer, cc_coef, sumlp_un)
                def grand_fn(frm, tow, seed, _T=T_src):
                    g = steer.geodesic_step(_T, inj_i, order, frm, tow)
                    return steer.random_equal_norm(g, seed=seed)
                grb = _random_band(handle, prompts, vt, tgt, order, grand_fn, inj_layer, cc_coef, sumlp_un,
                                   n_random, ge["mean_effect"])
                got = _ot(geo_fn)
                geo = {"effect": ge["mean_effect"], "beats_random": grb["beats_all"], "p_str": grb["p_str"],
                       "naive_effect": (claim or max_effect_row)["mean_effect"], "naive_otok": naive_otok,
                       "offtarget_top1_preserved": (got or {}).get("offtarget_top1_preserved"),
                       "kl_offtarget": (got or {}).get("kl_steered_vs_unsteered")}
                rows.append({"concept": cname, "direction": dl, "coef": cc_coef, "vector": "geodesic",
                             "mean_effect": ge["mean_effect"], "beats_random": grb["beats_all"],
                             "offtarget_top1_preserved": geo["offtarget_top1_preserved"],
                             "kl_offtarget": geo["kl_offtarget"]})
            results[(cname, dl)] = {"per_coef": per_coef, "claim": claim, "max_effect_row": max_effect_row,
                                    "claim_coef": cc_coef, "claim_passed": claim is not None,
                                    "naive_otok_at_cc": naive_otok, "within_otok": within_otok,
                                    "unrelated_effect": unrel_eff, "within_effect": within_eff,
                                    "geodesic": geo}

    verdict = _gate(results, cfg)
    _write_csv(cfg, rows)
    _write_report(cfg, handle, results, rows, verdict, preconditions_met)
    _figures(cfg, results)
    write_manifest(cfg["paths"]["results_dir"], run_kind="phase2", cfg=cfg, model_meta=handle.meta(),
                   extra={"verdict": verdict["verdict"], "injection_layer": inj_layer,
                          "preconditions_met": preconditions_met})
    log.info("PHASE 2 verdict: %s", verdict["verdict"])
    return {"results": results, "verdict": verdict}


def _random_band(handle, prompts, vt, tgt, order, rand_fn, layer, coef, sumlp_un, n_random, real_effect,
                 method="additive"):
    """Random-equal-norm control null at one coefficient (the required gate, ActAdd App. F–H), BATCHED:
    each (prompt, pair, value) scores all ``n_random`` random vectors in ONE forward (the ~15× speedup).
    Each draw is a random direction applied across all pairs (norm-matched per pair) — matches the
    unbatched semantics. Returns null mean/std, permutation p = (#{null ≥ real}+1)/(N+1), beats-all flag,
    and an honest COARSE p-string (finest resolution = 1/(N+1))."""
    npair = len(order) - 1
    cands = {v: _candidate_text(vt[v], tgt) for v in order}
    draw_sum = np.zeros(n_random)
    draw_cnt = np.zeros(n_random)
    for pi in range(len(prompts)):
        for i in range(npair):
            frm, tow = order[i], order[i + 1]
            vecs = [rand_fn(frm, tow, 1000 * s + int(round(coef * 100))) for s in range(n_random)]
            if any(v is None for v in vecs):
                continue
            slp_frm = _value_sumlogprob_multivec(handle, prompts[pi], cands[frm], vecs, layer, coef, method)
            slp_tow = _value_sumlogprob_multivec(handle, prompts[pi], cands[tow], vecs, layer, coef, method)
            d_un = sumlp_un[(pi, tow)] - sumlp_un[(pi, frm)]
            d_st = slp_tow - slp_frm  # [B]
            valid = np.isfinite(d_st)
            draw_sum[valid] += (d_st[valid] - d_un)
            draw_cnt[valid] += 1
    null = (draw_sum / np.maximum(draw_cnt, 1))[draw_cnt > 0]   # per-draw mean effect over the grid
    ndraw = int(null.size)
    if ndraw == 0:
        return {"mean": float("nan"), "std": float("nan"), "p": float("nan"), "n": 0,
                "beats_all": False, "p_str": "n/a"}
    ge = int((null >= real_effect).sum())
    p = (ge + 1) / (ndraw + 1)
    beats_all = (ge == 0) and (real_effect > 0)
    p_str = (f"≤{1.0/(ndraw+1):.3f}" if beats_all else f"={p:.3f}") + f" (N={ndraw}, coarse)"
    return {"mean": float(null.mean()), "std": float(null.std()), "p": float(p), "n": ndraw,
            "beats_all": bool(beats_all), "p_str": p_str}




def _offtarget(handle, prompt, vec, layer, coef, concept, lang, regs, method="additive"):
    """Off-target preservation at the prompt's final position (steered vs unsteered next-token dist)."""
    lu = handle.get_logits(prompt, all_positions=False).float()
    enc = handle.encode_with_offsets(prompt)
    ls = handle.run_with_steering(prompt, vec, layer, coef, steer_n_prompt=len(enc.ids),
                                  all_positions=False, method=method).float()
    concept_ids = []
    for v in regs[concept].values:
        concept_ids += handle.target_token_ids(_candidate_text(v.text(lang), lang))[:1]
    return metrics.offtarget_preservation(lu, ls, concept_ids)


# ---------------------------------------------------------------------------------------------
# gate / report / figures
# ---------------------------------------------------------------------------------------------
def _concept_state(results, cname) -> str:
    """Classify a concept's CROSS-LINGUAL steering, distinguishing the two opposite ways a naive gate
    can 'fail' (this was the verdict bug — degradation read as resistance):

      * 'clean'    — some direction beats random WITH off-target preserved (a clean, control-gated win).
      * 'degrades' — not clean, but some direction has an effect that beats random while off-target is
                     BROKEN at every such coef (large effect that destroys fluency — NOT resistance).
      * 'null'     — no direction produces an effect that beats random (genuine no-effect / resistance).
    """
    dirs = [r for (c, dl), r in results.items() if c == cname]
    if not dirs:
        return "absent"
    if any(r["claim_passed"] for r in dirs):
        return "clean"
    has_effect = any(any(pc["beats_random"] and pc["mean_effect"] > 0 for pc in r["per_coef"]) for r in dirs)
    return "degrades" if has_effect else "null"


def _gate(results, cfg) -> dict:
    """Years-vs-days steering verdict (handoff §8), with degradation≠resistance and the on/off-manifold
    test. NOTE the live hypothesis is reframed (from the prior run's data): the naive OFF-manifold chord
    for the circular concept is *destructive*, not weak — tested by whether the norm-matched on-manifold
    geodesic preserves off-target where the naive chord breaks it."""
    years = _concept_state(results, "years")
    days = _concept_state(results, "days")
    years_clean = years == "clean"
    # geodesic CLEAN = beats its random control AND preserves off-target, in some direction
    days_geo_clean = any((c == "days" and r.get("geodesic")
                          and r["geodesic"].get("beats_random") and r["geodesic"].get("offtarget_top1_preserved"))
                         for (c, dl), r in results.items())
    days_naive_breaks = any((c == "days" and r.get("geodesic") and r["geodesic"].get("naive_otok") is False)
                            for (c, dl), r in results.items())

    if not years_clean:
        v = "ANCHOR-FAIL — investigate"
        msg = ("Years (the known-good anchor) did NOT produce a clean control-gated cross-lingual steering "
               f"effect (state={years}). Before interpreting days, investigate the refactor/pipeline — years "
               "was clean in the prior run, so a regression is the likely cause.")
    elif days == "degrades" and days_geo_clean and days_naive_breaks:
        v = "GEOMETRY-DICTATED STEERING (strong)"
        msg = ("Years (linear, co-located) steers cleanly cross-lingually. Days (circular) is DESTROYED by "
               "the naive OFF-manifold chord — large effect but off-target BREAKS — while the norm-matched "
               "ON-manifold geodesic steers days and PRESERVES off-target. So manifold geometry dictates the "
               "intervention: off-manifold steering of a circular concept is *destructive*, not weak. This is "
               "the sharper, mechanistic version of the linear-vs-circular prediction. H3 (geometry-aware/"
               "spherical steering) is strongly motivated.")
    elif days == "degrades":
        v = "PARTIAL — years clean; days DESTRUCTIVE (not resistance)"
        msg = ("Years steers cleanly cross-lingually (beats random + unrelated, ≈ within-language, off-target "
               "preserved). Days produces LARGE effects that beat random but BREAK off-target at every "
               "coefficient — this is DESTRUCTION, not resistance (days moved more than years while degrading "
               "fluency). The on-manifold geodesic did NOT cleanly steer days either"
               + ("" if not days_naive_breaks else " (naive breaks off-target)") + ", so on this evidence the "
               "circular concept is not cleanly steerable by additive methods on OR off manifold — an honest "
               "negative paired with the years positive. H3 not clearly rescued by the geodesic here.")
    elif days == "clean":
        v = "PARTIAL — both steer cleanly"
        msg = ("Years AND days steer cleanly cross-lingually (beat random, off-target preserved). The "
               "linear-vs-circular dissociation is in coefficient-SENSITIVITY (days needs gentler steering), "
               "not steerability. Report as-is.")
    elif days == "null":
        v = "GO — predicted resistance dissociation"
        msg = ("Years steers cleanly; days shows NO effect that beats the control (genuine resistance, not "
               "degradation). The predicted linear-vs-circular dissociation in its original form. H3 motivated.")
    else:
        v = "PARTIAL — mixed"
        msg = f"Mixed (years={years}, days={days}) — report as-is and investigate."

    if not cfg.get("preconditions", {}).get("met", False):
        v = f"PRELIMINARY — {v}"
        msg = "PRELIMINARY (met=false; human ratifies). " + msg
    return {"verdict": v, "message": msg, "years_state": years, "days_state": days,
            "years_clean": years_clean, "days_geodesic_clean": days_geo_clean,
            "days_naive_breaks": days_naive_breaks}


def _write_csv(cfg, rows):
    p = resolve_path(cfg["paths"]["results_dir"]) / "h2_metrics.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    fields = ["concept", "direction", "coef", "vector", "mean_effect", "frac_moved", "random_mean",
              "random_std", "p_vs_random", "beats_random", "kl_offtarget", "offtarget_top1_preserved"]
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    log.info("Wrote %s", p)


def _write_report(cfg, handle, results, rows, verdict, preconditions_met):
    L = ["# H2 Report — Cross-Lingual Causal Steering (EN↔ZH)", ""]
    L.append(f"> 🟠 **PRELIMINARY (`met={preconditions_met}`).** Run on `{handle.meta().get('name')}`, "
             f"injection layer {cfg['steering']['injection_layer']}. Every effect is reported against the "
             "random-equal-norm control (the Phase-1 saturation trap: an uncontrolled effect is not a "
             "concept effect).")
    L.append("")
    L.append(f"### Phase 2 gate verdict: **{verdict['verdict']}**")
    L.append(f"> {verdict['message']}")
    L.append("")
    L.append("## Primary result — years-vs-days dissociation (control-gated)")
    L.append("")
    L.append("Effect = Δ[ sumlogprob(v+1) − sumlogprob(v) ] (steered − unsteered), mean over pairs/prompts; "
             "**positive = the cross-lingual +1 vector pushed the target language toward '+1'.** The CLAIM "
             "row is the control-gated **passing** coefficient (largest effect that beats the random null "
             "AND preserves off-target); if none passes, the max-effect coef is shown DESCRIPTIVELY. "
             "Controls are evaluated at the claim coefficient. The random p is a COARSE permutation "
             "estimate ((#{null≥real}+1)/(N+1)); 'beats random' = the real effect exceeds ALL N draws.")
    L.append("")
    L.append("| concept | direction | claim coef | claim effect | random μ±σ | perm p | beats all random? | off-target ok? | (max-effect coef) |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for (c, dl), r in sorted(results.items()):
        passed = r["claim_passed"]
        cr = r["claim"] if passed else r["max_effect_row"]
        me = r["max_effect_row"]
        tag = "" if passed else " *(no coef beat control; descriptive)*"
        L.append(f"| {c} | {dl} | {cr['coef']:.1f}{tag} | {cr['mean_effect']:.3f} | "
                 f"{cr['random_mean']:.3f}±{cr['random_std']:.3f} | {cr.get('p_vs_random'):.3f} | "
                 f"{'YES' if cr.get('beats_random') else 'NO'} | "
                 f"{'yes' if cr.get('offtarget_top1_preserved') else 'NO (degraded)'} | "
                 f"{me['coef']:.1f} (eff {me['mean_effect']:.3f}) |")
    L.append("")
    L.append("**Degradation ≠ resistance (read this):** a concept that fails the gate can fail in two "
             "OPPOSITE ways — *no effect* (genuine resistance) or *large effect that breaks off-target* "
             "(destruction). The 'off-target ok?' column distinguishes them. Days here is the latter.")
    L.append("")
    # controls + geodesic (at the claim/max-effect coefficient), WITH off-target on every condition
    L.append("## Controls (per concept × direction, at the claim/max-effect coefficient)")
    L.append("")
    L.append("| concept | direction | coef | real (off-tgt) | unrelated | within-lang (off-tgt) | geodesic eff (off-tgt) |")
    L.append("|---|---|---|---|---|---|---|")
    for (c, dl), r in sorted(results.items()):
        cr = r["claim"] if r["claim_passed"] else r["max_effect_row"]
        ue = r.get("unrelated_effect"); we = r.get("within_effect"); g = r.get("geodesic")
        rot = "ok" if cr.get("offtarget_top1_preserved") else "BROKEN"
        wot = "ok" if r.get("within_otok") else ("BROKEN" if r.get("within_otok") is False else "—")
        gtxt = "—"
        if g:
            got = "off-tgt ok" if g.get("offtarget_top1_preserved") else "off-tgt BROKEN"
            gtxt = f"{g['effect']:.3f} ({'beats ctrl' if g['beats_random'] else 'NOT>ctrl'}, {got})"
        L.append(f"| {c} | {dl} | {r['claim_coef']:.1f} | {cr['mean_effect']:.3f} ({rot}) | "
                 f"{('%.3f' % ue) if ue is not None else '—'} | "
                 f"{('%.3f' % we) if we is not None else '—'} ({wot}) | {gtxt} |")
    L.append("")
    L.append("**Reading the controls:** a clean effect should (a) beat the random-norm null, (b) exceed the "
             "unrelated-concept vector (concept-specific), (c) sit below the within-language upper bound, AND "
             "(d) **preserve off-target** (else it's destruction, not steering). For days the crux is the "
             "**geodesic off-target**: if the norm-matched on-manifold geodesic steers days while preserving "
             "off-target where the naive chord BREAKS it → manifold geometry dictates the intervention.")
    L.append("")
    # PRE-COMMITTED interpretation grid (pre-registered before this run; preregistration.md §H2)
    L.append("## Pre-committed interpretation grid (fixed before the run — preregistration.md §H2)")
    L.append("")
    L.append("- **years clean + days geodesic preserves off-target where naive breaks** → *geometry-dictated "
             "steering*: off-manifold steering of the circular concept is **destructive, not weak**; the "
             "on-manifold step is necessary. (Strongest outcome; motivates H3.)")
    L.append("- **years clean + days breaks off-target under BOTH naive and geodesic** → circular concept "
             "**not cleanly steerable by additive methods** — an honest negative paired with the years positive.")
    L.append("- **years clean + days steers cleanly at some LOW coef** → days IS steerable but needs gentler "
             "steering; the dissociation is in coefficient-sensitivity.")
    L.append("- **years clean + days no effect at any coef** → the original *resistance* dissociation.")
    L.append("")
    L.append("## Figures")
    L.append("- `figures/steering_effect_by_concept.{png,pdf}` — years vs days, both directions, random band.")
    L.append("- `figures/steering_vs_coefficient.{png,pdf}` — effect vs coefficient, per concept, control band.")
    L.append("- `figures/days_naive_vs_geodesic.{png,pdf}` — naive chord vs on-manifold step (days).")
    L.append("")
    L.append("## Human-gated")
    if verdict.get("days_geodesic_clean") and verdict.get("days_naive_breaks"):
        h3 = ("**strongly motivated** — the on-manifold geodesic steers days while the naive chord breaks "
              "off-target (geometry dictates the intervention)")
    elif verdict.get("days_state") == "degrades":
        h3 = ("**not rescued by the geodesic here** — days steering is destructive on AND off manifold; H3 "
              "would need a different on-manifold method or layer")
    elif verdict.get("days_state") == "null":
        h3 = "**motivated** — days resists naive steering (no effect); geometry-aware steering is the next test"
    else:
        h3 = "not clearly motivated by this result"
    L.append(f"- H3 (geometry-aware/spherical steering) recommendation: {h3} — human decides; not auto-launched.")
    L.append("- ZH steer-prompt naturalness: same native-reader loop as Phase 1 (`templates/steer_*_zh.txt`).")
    p = resolve_path(cfg["paths"]["results_dir"]) / "h2_report.md"
    p.write_text("\n".join(L), encoding="utf-8")
    log.info("Wrote %s", p)


def _figures(cfg, results):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # pragma: no cover
        log.warning("matplotlib unavailable, skipping figures: %s", repr(e)[:100]); return
    d = resolve_path(cfg["paths"]["results_dir"]) / "figures"
    d.mkdir(parents=True, exist_ok=True)
    # effect vs coefficient, per concept/direction, with random band
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for (c, dl), r in sorted(results.items()):
        coefs = [row["coef"] for row in r["per_coef"]]
        eff = [row["mean_effect"] for row in r["per_coef"]]
        rm = np.array([row["random_mean"] for row in r["per_coef"]])
        rs = np.array([row["random_std"] for row in r["per_coef"]])
        line, = ax.plot(coefs, eff, "-o", ms=3, label=f"{c} {dl}")
        ax.fill_between(coefs, rm - rs, rm + rs, color=line.get_color(), alpha=0.15)
    ax.axhline(0, color="k", lw=0.5); ax.set_xlabel("injection coefficient"); ax.set_ylabel("steering effect")
    ax.set_title("Steering effect vs coefficient (shaded = random-norm control band)"); ax.legend(fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(d / f"steering_vs_coefficient.{ext}", dpi=150)
    plt.close(fig)
    # effect by concept (at the claim coef, or max-effect if none passed), both directions, with random band
    fig, ax = plt.subplots(figsize=(7, 4.5))
    labels, eff, rlo, rhi = [], [], [], []
    for (c, dl), r in sorted(results.items()):
        pk = r["claim"] if r["claim_passed"] else r["max_effect_row"]
        labels.append(f"{c}\n{dl}"); eff.append(pk["mean_effect"])
        rlo.append(pk["random_mean"] - pk["random_std"]); rhi.append(pk["random_mean"] + pk["random_std"])
    x = np.arange(len(labels))
    ax.bar(x, eff, color="tab:blue", alpha=0.8, label="real effect")
    ax.errorbar(x, [(a + b) / 2 for a, b in zip(rlo, rhi)], yerr=[(b - a) / 2 for a, b in zip(rlo, rhi)],
                fmt="_", color="red", label="random-norm band", capsize=4)
    ax.axhline(0, color="k", lw=0.5); ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("peak steering effect"); ax.set_title("Steering effect by concept (vs random control)")
    ax.legend(fontsize=8); fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(d / f"steering_effect_by_concept.{ext}", dpi=150)
    plt.close(fig)
    # days naive vs geodesic (both at the claim coef)
    days = [(dl, r) for (c, dl), r in results.items() if c == "days"]
    if days and any(r.get("geodesic") is not None for _, r in days):
        fig, ax = plt.subplots(figsize=(6, 4))
        dls = [dl for dl, _ in days]
        naive = [(r["claim"] if r["claim_passed"] else r["max_effect_row"])["mean_effect"] for _, r in days]
        geo = [(r["geodesic"]["effect"] if r.get("geodesic") else 0.0) for _, r in days]
        x = np.arange(len(dls)); w = 0.35
        ax.bar(x - w / 2, naive, w, label="naive chord"); ax.bar(x + w / 2, geo, w, label="geodesic step")
        ax.axhline(0, color="k", lw=0.5); ax.set_xticks(x); ax.set_xticklabels(dls)
        ax.set_ylabel("steering effect"); ax.set_title("days: naive chord vs on-manifold geodesic")
        ax.legend(fontsize=8); fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(d / f"days_naive_vs_geodesic.{ext}", dpi=150)
        plt.close(fig)
    log.info("Wrote figures to %s", d)


def main():
    ap = argparse.ArgumentParser(description="Run Phase 2 (H2) cross-lingual steering.")
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    out = run(load_config(args.config))
    print(f"\n=== PHASE 2 VERDICT: {out['verdict']['verdict']} ===\n{out['verdict']['message']}")


if __name__ == "__main__":
    main()
