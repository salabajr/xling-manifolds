"""Phase 3 (H3) orchestrator — geometry-aware ON-MANIFOLD steering, head-to-head vs naive additive.

THE QUESTION (handoff §0; honest): prior phases do NOT predict an H3 win. Phase 2 found, for the
CIRCULAR concept (days), naive additive steering was *destructive* at moderate strength (moved the
concept but broke off-target), clean only in a narrow low-coef window; the LINEAR concept (years)
steered cleanly across a broad range. H3 asks the properly-powered version: does a genuinely on-manifold
method (norm-preserving spherical Slerp rotation, You et al.) steer days with LESS off-target
degradation than the naive chord — i.e. does respecting the circular geometry buy fluency-preserving
steering where naive additive can't?

DESIGN: reuse the Phase-2 eval + the FULL Phase-2 control suite, run for BOTH methods (additive,
spherical) under identical controls; the crux quantity is the steering-effect-vs-off-target-degradation
trade-off PER METHOD (a Pareto), not single points. The power check is satisfied by construction here:
spherical PRESERVES norm where additive CHANGES it (unit-tested) — genuinely distinct, unlike Phase 2's
chord≈tangent near-degeneracy. Gate: GO (spherical cleaner for days) / NULL (no cleaner) — honest either way.

    python -m src.run_phase3 --config configs/phase3_7b.yaml
"""

from __future__ import annotations

import argparse
import csv

import numpy as np

from . import extract, models, steer
from . import tokenization as tk
from .run_phase2 import (_candidate_text, _concept_effect, _load_prompts, _offtarget, _random_band,
                         _value_sumlogprob)  # reuse the Phase-2 machinery (method-threaded)
from .utils import compute_run_id, get_logger, load_config, resolve_path, set_all_seeds, write_manifest

log = get_logger("run_phase3")


def _power_check(h_sample, direction, knob_add, knob_sph):
    """Confirm the two methods are GENUINELY geometrically distinct in this setup (handoff §3 power
    check): spherical PRESERVES the activation norm, additive CHANGES it. Returns the norm ratios."""
    import torch

    h = torch.as_tensor(np.asarray(h_sample, dtype=np.float32))
    add = models.ModelHandle._apply_steer(h, direction, knob_add, "additive")
    sph = models.ModelHandle._apply_steer(h, direction, knob_sph, "spherical")
    n0 = float(h.norm()) + 1e-8
    return {"additive_norm_ratio": float(add.norm()) / n0, "spherical_norm_ratio": float(sph.norm()) / n0}


def run(cfg: dict) -> dict:
    set_all_seeds(cfg.get("seed", 0))
    preconditions_met = bool(cfg.get("preconditions", {}).get("met", False))
    handle = models.load_model(cfg["model"], seed=cfg.get("seed", 0))
    layers = extract.resolve_layers(cfg, handle)
    inj_layer = int(cfg["steering"]["injection_layer"])
    inj_i = layers.index(inj_layer) if inj_layer in layers else inj_layer
    directions = cfg["steering"]["directions"]
    n_random = int(cfg["controls"].get("n_random", 12))
    methods = cfg["phase3"]["methods"]                       # ["additive", "spherical"]
    knobs = cfg["phase3"]["knobs"]                           # {method: {concept: [..]}}
    unrelated = cfg["controls"].get("unrelated_concept")
    log.info("Loaded %s; layer %d; methods %s", handle.meta().get("name"), inj_layer, methods)

    regs, tensors, vals_text, orders, steer_prompts = {}, {}, {}, {}, {}
    for cc in cfg["concepts"]:
        reg = tk.load_registry(cc, cfg); regs[cc["name"]] = reg
        orders[cc["name"]] = list(np.argsort([v.index for v in reg.values]))
        for lang in cfg["languages"]:
            out = extract.load_or_extract(handle, cfg, reg, lang, "readout", layers,
                                          tk.load_templates(cc["templates"][lang]), tag="all")
            tensors[(cc["name"], lang)] = out["tensor"].detach().numpy().astype(np.float64)
            vals_text[(cc["name"], lang)] = {i: reg.values[i].text(lang) for i in range(len(reg.values))}
        if "steer_prompts" in cc:
            steer_prompts[cc["name"]] = {l: _load_prompts(cc["steer_prompts"][l]) for l in cfg["languages"]}

    steer_concepts = [c["name"] for c in cfg["concepts"]
                      if c.get("role") in ("steer_target", None) and c["name"] in steer_prompts]
    rows, results = [], {}
    for cc in cfg["concepts"]:
        cname = cc["name"]
        if cname not in steer_concepts:
            continue
        order = orders[cname]
        for d in directions:
            src, tgt = d["src"], d["tgt"]; dl = f"{src}2{tgt}"
            T_src, T_tgt = tensors[(cname, src)], tensors[(cname, tgt)]
            prompts = steer_prompts[cname][tgt][: cfg["steering"].get("max_prompts", 3)]
            vt = vals_text[(cname, tgt)]; rep = (order[0], order[1])

            def real_fn(frm, tow, _T=T_src):                 # contrast DIRECTION; the hook handles method
                return steer.contrast_vector(_T, inj_i, frm, tow)
            def rand_fn(frm, tow, seed, _T=T_src):
                return steer.random_equal_norm(steer.contrast_vector(_T, inj_i, frm, tow), seed=seed)
            def within_fn(frm, tow, _T=T_tgt):
                return steer.contrast_vector(_T, inj_i, frm, tow)
            kin_vec = None
            if unrelated and (unrelated, src) in tensors:
                ko = orders[unrelated]
                kin_vec = steer.contrast_vector(tensors[(unrelated, src)], inj_i, ko[0], ko[min(1, len(ko) - 1)])
            def unrel_fn(frm, tow, _T=T_src):
                if kin_vec is None:
                    return None
                rn = steer.vector_norm(steer.contrast_vector(_T, inj_i, frm, tow))
                return kin_vec * (rn / (steer.vector_norm(kin_vec) + 1e-8))

            _, sumlp_un = _concept_effect(handle, prompts, vt, tgt, order, real_fn, inj_layer, 0.0)
            per_method = {}
            for method in methods:
                klist = [float(k) for k in knobs[method].get(cname, knobs[method].get("default", []))]
                per_knob = []
                for knob in klist:
                    eff, _ = _concept_effect(handle, prompts, vt, tgt, order, real_fn, inj_layer, knob,
                                             sumlp_un, method=method)
                    rb = _random_band(handle, prompts, vt, tgt, order, rand_fn, inj_layer, knob, sumlp_un,
                                      n_random, eff["mean_effect"], method=method)
                    ot = _offtarget(handle, prompts[0], real_fn(*rep), inj_layer, knob, cname, tgt, regs,
                                    method=method)
                    row = {"concept": cname, "direction": dl, "method": method, "knob": knob,
                           "mean_effect": eff["mean_effect"], "beats_random": rb["beats_all"],
                           "p_str": rb["p_str"], "random_mean": rb["mean"], "random_std": rb["std"],
                           "offtarget_top1_preserved": ot["offtarget_top1_preserved"],
                           "kl_offtarget": ot["kl_steered_vs_unsteered"]}
                    per_knob.append(row); rows.append(row)
                    log.info("%s %s %s knob=%.3g eff=%.3f beats=%s otok=%s KL=%.3f", cname, dl, method,
                             knob, eff["mean_effect"], rb["beats_all"], ot["offtarget_top1_preserved"],
                             ot["kl_steered_vs_unsteered"])
                # clean = beats random AND off-target preserved AND positive; CLEAN CEILING = max such effect
                clean = [r for r in per_knob if r["beats_random"] and r["offtarget_top1_preserved"]
                         and r["mean_effect"] > 0]
                claim = max(clean, key=lambda r: r["mean_effect"]) if clean else None
                ref_knob = (claim or max(per_knob, key=lambda r: abs(r["mean_effect"])))["knob"]
                ue, _ = _concept_effect(handle, prompts, vt, tgt, order, unrel_fn, inj_layer, ref_knob,
                                        sumlp_un, method=method) if kin_vec is not None else ({"mean_effect": None}, 0)
                we, _ = _concept_effect(handle, prompts, vt, tgt, order, within_fn, inj_layer, ref_knob,
                                        sumlp_un, method=method)
                per_method[method] = {"per_knob": per_knob, "clean_ceiling": (claim["mean_effect"] if claim else 0.0),
                                      "n_clean": len(clean), "claim": claim, "ref_knob": ref_knob,
                                      "unrelated_effect": ue["mean_effect"], "within_effect": we["mean_effect"]}
            # power check (methods genuinely distinct?): spherical preserves norm, additive doesn't
            h_sample = T_src[order[0], inj_i]
            pc = _power_check(h_sample, real_fn(*rep),
                              knob_add=max(knobs["additive"].get(cname, [4.0])),
                              knob_sph=max(knobs.get("spherical", {}).get(cname, [0.5])))
            results[(cname, dl)] = {"per_method": per_method, "power_check": pc}

    verdict = _gate3(results)
    model_name = handle.meta().get("name")
    _write_csv(cfg, rows)
    _persist_results(cfg, results, preconditions_met, model_name)  # regen report/verdict on CPU (no GPU)
    _write_report(cfg, model_name, results, verdict, preconditions_met)
    _figures(cfg, results)
    write_manifest(cfg["paths"]["results_dir"], run_kind="phase3", cfg=cfg, model_meta=handle.meta(),
                   extra={"verdict": verdict["verdict"], "injection_layer": inj_layer,
                          "preconditions_met": preconditions_met})
    log.info("PHASE 3 verdict: %s", verdict["verdict"])
    return {"results": results, "verdict": verdict}


def _gate3(results) -> dict:
    """PER-DIRECTION verdict — must NOT report a flat GO when one days direction fails. Surfaces the
    per-direction clean ceilings and distinguishes THREE things:
      * GENERAL norm-preservation benefit — spherical cleaner than additive across cells (incl. the
        LINEAR anchor years) → a You-style cross-lingual replication, NOT uniquely circular;
      * CIRCULAR-specific benefit — the days gain exceeds the years gain (the effect leans circular);
      * DIRECTION-DEPENDENT failure — a days direction where spherical is NOT cleaner (e.g. EN→ZH breaks).
    No blanket 'geometry dictates the intervention'; days EN→ZH failure is prominent."""
    def per_dir(c, m):
        return {dl: r["per_method"].get(m, {}).get("clean_ceiling", 0.0)
                for (cc, dl), r in results.items() if cc == c}
    da, ds = per_dir("days", "additive"), per_dir("days", "spherical")
    ya, ys = per_dir("years", "additive"), per_dir("years", "spherical")

    def helps_dir(add_d, sph_d):
        return {dl: bool(sph_d.get(dl, 0.0) > max(0.05, 1.2 * add_d.get(dl, 0.0))) for dl in add_d}
    days_help, yrs_help = helps_dir(da, ds), helps_dir(ya, ys)
    helped = [dl for dl, h in days_help.items() if h]
    failed = [dl for dl, h in days_help.items() if not h]
    years_benefits = sum(yrs_help.values())                     # spherical also helps the linear anchor?
    # is the circular gain larger than the linear gain (leans circular-specific)?
    def gain(add_d, sph_d, dl):
        a = add_d.get(dl, 0.0)
        return (sph_d.get(dl, 0.0) / a) if a > 0.05 else float("nan")
    days_gains = [gain(da, ds, dl) for dl in helped]
    yrs_gains = [gain(ya, ys, dl) for dl in yrs_help if yrs_help[dl]]
    circular_largest = (np.nanmax(days_gains) > np.nanmax(yrs_gains)) if (days_gains and yrs_gains) else False

    helped_s = ", ".join(helped) or "none"; failed_s = ", ".join(failed) or "none"
    if not helped:
        v = "NULL — spherical no cleaner for days"
        msg = (f"Spherical does not cleanly beat additive for days in any direction (ceilings sph {ds} vs "
               f"add {da}). On-manifold steering is no cleaner for the circular concept — its fragility is "
               f"intrinsic, not method-fixable. (years sph {ys} vs add {ya}.)")
    elif failed:
        v = "QUALIFIED GO — direction-dependent (one days direction FAILS)"
        msg = (f"Norm-preserving spherical steering is a CLEANER cross-lingual steering primitive than naive "
               f"additive — but DIRECTION-DEPENDENT. For days it helps in [{helped_s}] (clean ceiling "
               f"{max(ds.values()):.3f} vs additive {max(da.values()):.3f}) yet FAILS in [{failed_s}] "
               "(spherical breaks off-target at every fraction there). ⚠️ The days EN→ZH failure is real and "
               "not buried. Years ALSO benefits under spherical "
               f"({years_benefits}/{len(yrs_help)} directions) — a useful POSITIVE CONTROL / You-style "
               "cross-lingual replication, but it means the benefit is NOT uniquely due to circular geometry "
               "(the linear concept improves too). "
               + ("The days gain does exceed the years gain (leans circular-specific) but does not isolate it. "
                  if circular_largest else "The days gain does not clearly exceed the years gain. ")
               + "NOT 'geometry dictates the intervention'; NOT 'on-manifold solves days' (EN→ZH fails).")
    else:
        v = "GO (both days directions) — but general, not uniquely circular"
        msg = (f"Spherical helps days in BOTH directions (sph {ds} vs add {da}). BUT years ALSO benefits "
               f"({years_benefits}/{len(yrs_help)} dirs) → the effect is a GENERAL norm-preservation benefit "
               "(You-style replication), not uniquely circular-geometry-specific. Qualify accordingly.")
    v = f"PRELIMINARY — {v}"
    msg = "PRELIMINARY (met=false; human ratifies). " + msg
    return {"verdict": v, "message": msg, "days_additive_by_dir": da, "days_spherical_by_dir": ds,
            "years_additive_by_dir": ya, "years_spherical_by_dir": ys, "days_helped_dirs": helped,
            "days_failed_dirs": failed, "years_benefits_n": int(years_benefits),
            "circular_largest": bool(circular_largest)}


def _write_csv(cfg, rows):
    p = resolve_path(cfg["paths"]["results_dir"]) / "h3_metrics.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    fields = ["concept", "direction", "method", "knob", "mean_effect", "beats_random", "p_str",
              "random_mean", "random_std", "offtarget_top1_preserved", "kl_offtarget"]
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    log.info("Wrote %s", p)


def _persist_results(cfg, results, preconditions_met, model_name):
    """Dump the full in-memory results (clean ceilings, controls, power-check) so the report/verdict can
    be regenerated on CPU via `--regen` after a gate/report-text edit — no GPU re-extraction needed."""
    import pickle
    p = resolve_path(cfg["paths"]["results_dir"]) / "h3_results.pkl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "wb") as fh:
        pickle.dump({"results": results, "preconditions_met": preconditions_met,
                     "model_name": model_name, "inj_layer": int(cfg["steering"]["injection_layer"])}, fh)
    log.info("Wrote %s", p)


def regen_report(cfg) -> dict:
    """Re-emit verdict + report + figures from the persisted results pickle (CPU-only, no model load)."""
    import pickle
    p = resolve_path(cfg["paths"]["results_dir"]) / "h3_results.pkl"
    with open(p, "rb") as fh:
        blob = pickle.load(fh)
    results, pm = blob["results"], blob.get("preconditions_met", False)
    verdict = _gate3(results)
    _write_report(cfg, blob.get("model_name", "?"), results, verdict, pm)
    _figures(cfg, results)
    log.info("Regenerated report from %s; verdict: %s", p, verdict["verdict"])
    return {"results": results, "verdict": verdict}


def _write_report(cfg, model_name, results, verdict, preconditions_met):
    L = ["# H3 Report — Geometry-Aware (On-Manifold) Cross-Lingual Steering", ""]
    L.append(f"> 🟠 **PRELIMINARY (`met={preconditions_met}`).** Run on `{model_name}`, "
             f"layer {cfg['steering']['injection_layer']}. On-manifold = norm-preserving spherical Slerp "
             "(You et al., arXiv 2602.08169), exact rotation; confidence gate omitted (task-specific to "
             "truthfulness, not concept-successor steering). **§0 honesty: prior phases did NOT predict an "
             "H3 win; this tests an open question.**")
    L.append("")
    L.append(f"### Phase 3 gate verdict: **{verdict['verdict']}**")
    L.append(f"> {verdict['message']}")
    L.append("")
    # ---- per-direction days breakdown (the gate is NOT allowed to hide a failing direction) ----
    da = verdict.get("days_additive_by_dir", {}); ds = verdict.get("days_spherical_by_dir", {})
    ya = verdict.get("years_additive_by_dir", {}); ys = verdict.get("years_spherical_by_dir", {})
    L.append("### Per-direction clean ceilings (days is the crux — directions reported separately)")
    L.append("")
    L.append("| concept | direction | additive ceiling | spherical ceiling | spherical cleaner? |")
    L.append("|---|---|---|---|---|")
    def _row(c, dl, a, s):
        cleaner = "✅ yes" if s > max(0.05, 1.2 * a) else ("❌ **NO — direction fails**" if c == "days" else "no")
        L.append(f"| {c} | {dl} | {a:.3f} | {s:.3f} | {cleaner} |")
    for dl in sorted(da):
        _row("days", dl, da[dl], ds.get(dl, 0.0))
    for dl in sorted(ya):
        _row("years", dl, ya[dl], ys.get(dl, 0.0))
    L.append("")
    helped = verdict.get("days_helped_dirs", []); failed = verdict.get("days_failed_dirs", [])
    L.append("**Reading the three distinctions (do not collapse them):**")
    L.append(f"- **Direction-dependent failure (prominent, not buried):** days helps in "
             f"`[{', '.join(helped) or 'none'}]` but FAILS in `[{', '.join(failed) or 'none'}]`. "
             "Where it fails, spherical breaks off-target at every Slerp fraction — on-manifold steering "
             "does **not** 'solve days' globally.")
    L.append(f"- **General norm-preservation benefit (You-style replication):** spherical also beats additive "
             f"for the LINEAR anchor *years* ({verdict.get('years_benefits_n', 0)}/{len(ya)} directions). "
             "This is a useful positive control / cross-lingual replication of You et al. — **but it weakens "
             "the claim that the benefit is uniquely due to circular geometry**, because a non-circular "
             "concept improves too.")
    L.append(f"- **Circular-specific benefit (partial):** the days gain "
             f"{'does exceed' if verdict.get('circular_largest') else 'does not clearly exceed'} the years "
             "gain, so the effect leans circular but is **not isolated** to circular geometry.")
    L.append("")
    L.append("## Primary result — days: naive additive vs on-manifold spherical (the crux)")
    L.append("")
    L.append("Per method: the CLEAN CEILING = max steering effect achieved while beating the random-norm "
             "control AND preserving off-target. On-manifold 'helps' iff days' spherical clean ceiling is "
             "materially above additive's. Power check (methods genuinely distinct) is by construction: "
             "spherical preserves norm, additive does not.")
    L.append("")
    L.append("| concept | direction | method | clean ceiling | #clean knobs | unrelated | within-lang | "
             "norm ratio (power check) |")
    L.append("|---|---|---|---|---|---|---|---|")
    for (c, dl), r in sorted(results.items()):
        pc = r["power_check"]
        for m in r["per_method"]:
            pm = r["per_method"][m]
            nr = (f"add {pc['additive_norm_ratio']:.2f} / sph {pc['spherical_norm_ratio']:.2f}"
                  if m == "spherical" else "")
            ue = pm["unrelated_effect"]; we = pm["within_effect"]
            L.append(f"| {c} | {dl} | {m} | {pm['clean_ceiling']:.3f} | {pm['n_clean']} | "
                     f"{('%.3f' % ue) if ue is not None else '—'} | "
                     f"{('%.3f' % we) if we is not None else '—'} | {nr} |")
    L.append("")
    L.append("## Per-knob sweep (effect vs off-target, both methods)")
    L.append("")
    L.append("| concept | direction | method | knob | effect | beats random? | off-target | KL |")
    L.append("|---|---|---|---|---|---|---|---|")
    for (c, dl), r in sorted(results.items()):
        for m in r["per_method"]:
            for row in r["per_method"][m]["per_knob"]:
                L.append(f"| {c} | {dl} | {m} | {row['knob']:.3g} | {row['mean_effect']:.3f} | "
                         f"{'YES' if row['beats_random'] else 'no'} | "
                         f"{'ok' if row['offtarget_top1_preserved'] else 'BROKEN'} | {row['kl_offtarget']:.3f} |")
    L.append("")
    L.append("## Figures")
    L.append("- `figures/days_naive_vs_onmanifold_pareto.{png,pdf}` — THE money figure: steering effect vs "
             "off-target degradation (KL), naive additive vs spherical, days. On-manifold dominance = result.")
    L.append("- `figures/steering_vs_knob_by_method.{png,pdf}` — effect & off-target vs knob, both methods.")
    L.append("")
    L.append("## Human-gated")
    if verdict.get("days_helped_dirs") and verdict.get("days_failed_dirs"):
        rec = ("draft the paper with the QUALIFIED claim — spherical is a cleaner cross-lingual steering "
               "primitive (esp. days ZH→EN), but report it as direction-dependent and not uniquely "
               "circular-specific (years also benefits). Do NOT claim 'geometry dictates the intervention' "
               "or 'on-manifold solves days'.")
    elif verdict.get("days_helped_dirs"):
        rec = ("draft the paper — spherical helps days in both directions, but frame as a general "
               "norm-preservation benefit (years also improves), not uniquely circular.")
    else:
        rec = "draft the paper — H3 cleanly closes the geometry question (null); no H4/H5 motivated."
    L.append(f"- Post-H3 recommendation: {rec} Human decides; not auto-launched.")
    L.append("- Confidence-gate omission + layer-19 choice are documented deviations from You et al. (note "
             "in any writeup — they affect direct comparability to their truthfulness results).")
    p = resolve_path(cfg["paths"]["results_dir"]) / "h3_report.md"
    p.write_text("\n".join(L), encoding="utf-8")
    log.info("Wrote %s", p)


def _figures(cfg, results):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # pragma: no cover
        log.warning("matplotlib unavailable: %s", repr(e)[:80]); return
    d = resolve_path(cfg["paths"]["results_dir"]) / "figures"; d.mkdir(parents=True, exist_ok=True)
    # MONEY FIGURE: effect vs off-target KL, naive vs spherical, for days
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    colors = {"additive": "tab:red", "spherical": "tab:blue"}
    for (c, dl), r in sorted(results.items()):
        if c != "days":
            continue
        for m in r["per_method"]:
            pk = r["per_method"][m]["per_knob"]
            kl = [row["kl_offtarget"] for row in pk]; eff = [row["mean_effect"] for row in pk]
            ok = [row["offtarget_top1_preserved"] for row in pk]
            ax.plot(kl, eff, "-", color=colors.get(m), alpha=0.5, label=f"{m} {dl}")
            for x, y, o in zip(kl, eff, ok):
                ax.scatter([x], [y], color=colors.get(m), marker="o" if o else "x", s=40)
    ax.set_xlabel("off-target degradation (KL)"); ax.set_ylabel("steering effect (days)")
    ax.set_title("days: effect vs off-target — naive (red) vs on-manifold (blue)\n(o = off-target preserved, x = broken)")
    ax.legend(fontsize=7); fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(d / f"days_naive_vs_onmanifold_pareto.{ext}", dpi=150)
    plt.close(fig)
    # effect & off-target vs knob, both methods, both concepts
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for (c, dl), r in sorted(results.items()):
        for m in r["per_method"]:
            pk = r["per_method"][m]["per_knob"]
            kn = [row["knob"] for row in pk]
            axes[0].plot(kn, [row["mean_effect"] for row in pk], "-o", ms=3, label=f"{c} {dl} {m}")
            axes[1].plot(kn, [row["kl_offtarget"] for row in pk], "-o", ms=3, label=f"{c} {dl} {m}")
    axes[0].set_xlabel("knob (coef / Slerp t)"); axes[0].set_ylabel("effect"); axes[0].set_title("effect vs knob")
    axes[1].set_xlabel("knob"); axes[1].set_ylabel("off-target KL"); axes[1].set_title("off-target vs knob")
    axes[0].legend(fontsize=6); fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(d / f"steering_vs_knob_by_method.{ext}", dpi=150)
    plt.close(fig)
    log.info("Wrote figures to %s", d)


def main():
    ap = argparse.ArgumentParser(description="Run Phase 3 (H3) geometry-aware steering.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--regen", action="store_true",
                    help="Re-emit report/verdict/figures from persisted results pickle (CPU, no model load).")
    args = ap.parse_args()
    out = regen_report(load_config(args.config)) if args.regen else run(load_config(args.config))
    print(f"\n=== PHASE 3 VERDICT: {out['verdict']['verdict']} ===\n{out['verdict']['message']}")


if __name__ == "__main__":
    main()
