"""THE bilingual-competence gate (handoff §9) — the Phase 0 deliverable.

Question: *does the dev model answer day-of-week and year queries correctly in BOTH English and
Chinese?* We use the simplest unambiguous elicitation prompts (testing the **model**, not our
extraction templates) and a **closed-set ranking** over the concept vocabulary, scored by the
sum-of-log-probs convention (metrics.py) so multi-token Chinese targets are handled correctly.

* days  — cyclic successor / predecessor ("Today is Monday. Tomorrow is" -> Tuesday). Chance 1/7.
* years — successor ("This year is 1984. Next year is" -> 1985), closed set = a window of nearby
  years. Chance ~ 1/(2*window+1).

Outputs ``results/phase0/sanity_report.{md,csv}`` + a manifest, with a **PASS/FAIL verdict**:

* **PASS** if both concepts clear the provisional bar in BOTH languages.
* **FAIL / ESCALATE** if one language is fine and the other is poor (the cross-lingual question is
  ill-posed at this size) — recommend escalating to the configured larger model.

The provisional bar is just that — provisional. The report surfaces the numbers and recommends a
verdict; a HUMAN sets the final bar (handoff §9/§13).
"""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

from . import metrics
from . import tokenization as tk
from .utils import compute_run_id, get_logger, load_config, resolve_path, set_all_seeds, write_manifest

log = get_logger("sanity")

# Direct elicitation prompts (handoff §9 step 1). Parallel structure across languages/concepts.
DAY_PROMPTS = {
    "en": {"tomorrow": "Today is {v}. Tomorrow is", "yesterday": "Today is {v}. Yesterday was"},
    "zh": {"tomorrow": "今天是{v}。明天是", "yesterday": "今天是{v}。昨天是"},
}
YEAR_PROMPTS = {
    "en": {"successor": "This year is {v}. Next year is"},
    "zh": {"successor": "今年是{v}。明年是"},
}


def _fmt_candidate(text: str, lang: str) -> str:
    """Format a candidate continuation: EN gets a leading space (byte-level-BPE convention)."""
    return (" " + text) if lang == "en" else text


# ---------------------------------------------------------------------------------------------
# Day gate
# ---------------------------------------------------------------------------------------------
def _by_index(registry: tk.Registry) -> list[tk.ConceptValue]:
    return sorted(registry.values, key=lambda v: v.index)


def run_day_gate(model_handle, registry: tk.Registry, cfg: dict) -> list[dict]:
    vals = _by_index(registry)
    n = len(vals)
    tasks = cfg["sanity"]["days"]["tasks"]
    records = []
    for lang in cfg["languages"]:
        cand_texts = [v.text(lang) for v in vals]
        candidates = [_fmt_candidate(t, lang) for t in cand_texts]
        for task in tasks:
            shift = 1 if task == "tomorrow" else -1
            prompt_tmpl = DAY_PROMPTS[lang][task]
            for i, v in enumerate(vals):
                correct_val = vals[(i + shift) % n]
                correct = _fmt_candidate(correct_val.text(lang), lang)
                prompt = prompt_tmpl.format(v=v.text(lang))
                res = metrics.closed_set_accuracy(
                    model_handle, prompt, candidates, correct, k=1,
                    length_normalize=cfg["scoring"].get("length_normalize", False),
                )
                records.append(_record("days", lang, task, v, correct_val, prompt, candidates, res))
    return records


# ---------------------------------------------------------------------------------------------
# Year gate
# ---------------------------------------------------------------------------------------------
def run_year_gate(model_handle, registry: tk.Registry, cfg: dict) -> list[dict]:
    yc = cfg["sanity"]["years"]
    window = int(yc.get("candidate_window", 4))
    sample = [int(y) for y in yc["sample"]]
    en_fmt = cfg["years"].get("en_format", "{y}")
    zh_fmt = cfg["years"].get("zh_format", "{y}年")
    fmt = {"en": en_fmt, "zh": zh_fmt}
    records = []
    for lang in cfg["languages"]:
        prompt_tmpl = YEAR_PROMPTS[lang]["successor"]
        for y in sample:
            ans = y + 1
            cand_years = list(range(ans - window, ans + window + 1))
            candidates = [_fmt_candidate(fmt[lang].format(y=c), lang) for c in cand_years]
            correct = _fmt_candidate(fmt[lang].format(y=ans), lang)
            prompt = prompt_tmpl.format(v=fmt[lang].format(y=y))
            res = metrics.closed_set_accuracy(
                model_handle, prompt, candidates, correct, k=1,
                length_normalize=cfg["scoring"].get("length_normalize", False),
            )
            cv = tk.ConceptValue(id=str(y), index=y, en=str(y), zh=fmt["zh"].format(y=y))
            cav = tk.ConceptValue(id=str(ans), index=ans, en=str(ans), zh=fmt["zh"].format(y=ans))
            records.append(_record("years", lang, "successor", cv, cav, prompt, candidates, res))
    return records


# ---------------------------------------------------------------------------------------------
# Records + aggregation + verdict
# ---------------------------------------------------------------------------------------------
def _record(concept, lang, task, value, correct_val, prompt, candidates, res) -> dict:
    cand_scores = [s for _, s in res["ranking"]]
    std = statistics.pstdev(cand_scores) if len(cand_scores) > 1 else 0.0
    norm_margin = (res["margin"] / std) if std > 0 else 0.0
    top1 = res["ranking"][0][0]
    return {
        "concept": concept, "language": lang, "task": task,
        "value": value.text(lang), "correct": correct_val.text(lang),
        "prompt": prompt, "hit": bool(res["hit"]), "rank": res["rank"],
        "top1": top1.strip(),
        "score_correct": round(res["score_correct"], 4),
        "score_best_other": round(res["score_best_other"], 4),
        "margin": round(res["margin"], 4),
        "norm_margin": round(norm_margin, 4),
        "n_candidates": len(candidates),
    }


def aggregate(records: list[dict]) -> dict:
    """Aggregate to per-(concept,language,task) and per-(concept,language)."""
    def _agg(rs):
        return {
            "n": len(rs),
            "accuracy": round(sum(r["hit"] for r in rs) / len(rs), 4),
            "mean_margin": round(statistics.mean(r["margin"] for r in rs), 4),
            "mean_norm_margin": round(statistics.mean(r["norm_margin"] for r in rs), 4),
            "chance": round(1.0 / rs[0]["n_candidates"], 4),
        }

    by_task, by_cl = {}, {}
    keys_task = sorted({(r["concept"], r["language"], r["task"]) for r in records})
    for c, l, t in keys_task:
        by_task[(c, l, t)] = _agg([r for r in records if (r["concept"], r["language"], r["task"]) == (c, l, t)])
    keys_cl = sorted({(r["concept"], r["language"]) for r in records})
    for c, l in keys_cl:
        by_cl[(c, l)] = _agg([r for r in records if (r["concept"], r["language"]) == (c, l)])
    return {"by_task": by_task, "by_cl": by_cl}


def verdict(agg: dict, cfg: dict) -> dict:
    bars = {"days": cfg["sanity"]["days"]["provisional_bar"],
            "years": cfg["sanity"]["years"]["provisional_bar"]}
    by_cl = agg["by_cl"]
    concepts = sorted({c for (c, _l) in by_cl})
    langs = sorted({l for (_c, l) in by_cl})

    passes = {(c, l): by_cl[(c, l)]["accuracy"] >= bars[c] for (c, l) in by_cl}
    all_pass = all(passes.values())

    asymmetries = []
    both_fail = []  # concepts that miss the bar in EVERY language
    for c in concepts:
        ok = {l: passes.get((c, l), False) for l in langs}
        if any(ok.values()) and not all(ok.values()):
            good = [l for l in langs if ok[l]]
            bad = [l for l in langs if not ok[l]]
            asymmetries.append({"concept": c, "competent_in": good, "poor_in": bad})
        elif not any(ok.values()):
            both_fail.append(c)

    # Is a "poor" language actually competent on ANOTHER concept? Then the gap is concept-specific
    # — most likely an ELICITATION/FORMAT artifact, NOT a model-capacity limit. Escalating model
    # size won't fix a prompt-format problem, so we must distinguish this from a true asymmetry.
    elicitation_suspect = []
    for a in asymmetries:
        for lang in a["poor_in"]:
            others = [c for c in concepts if c != a["concept"] and passes.get((c, lang), False)]
            if others:
                elicitation_suspect.append({"concept": a["concept"], "language": lang,
                                            "but_competent_on": others})
    n_poor_cells = sum(len(a["poor_in"]) for a in asymmetries)
    all_suspect = bool(asymmetries) and len(elicitation_suspect) == n_poor_cells

    if all_pass:
        v = "PASS"
        rec = ("Both concepts clear the provisional bar in both languages. Recommend PROCEED to "
               "Phase 1 with this dev model (human confirms the final bar).")
    elif asymmetries and all_suspect:
        # Every weak cell's language is demonstrably competent on another concept.
        v = "FAIL — INVESTIGATE ELICITATION"
        sus = "; ".join(f"{e['concept']}/{e['language']} (but {e['language']} passes {e['but_competent_on']})"
                        for e in elicitation_suspect)
        rec = (f"Per-cell weakness ({sus}). The 'poor' language is competent on ANOTHER concept, so this "
               f"is most likely an ELICITATION/FORMAT artifact, NOT a capacity limit — escalating to "
               f"{cfg['sanity'].get('escalate_to')} probably will NOT help. Investigate the elicitation for "
               f"the weak cell first (apply the instruct chat template, try alternate phrasings, or use the "
               f"base model) BEFORE escalating model size. HUMAN decision required.")
    elif asymmetries:
        v = "FAIL — ESCALATE"
        details = "; ".join(f"{a['concept']}: competent in {a['competent_in']}, poor in {a['poor_in']}"
                            for a in asymmetries)
        extra = (f" Additionally weak in BOTH languages: {both_fail}." if both_fail else "")
        rec = (f"Language asymmetry detected ({details}).{extra} The cross-lingual premise is "
               f"ill-posed at this model size. Recommend ESCALATING to "
               f"{cfg['sanity'].get('escalate_to')} before Phase 1 (handoff §9). HUMAN decision required.")
    else:
        v = "FAIL — REVIEW"
        rec = ("Competence is weak in BOTH languages for at least one concept (not a clean language "
               "asymmetry). Before escalating, a human should check the elicitation prompts / "
               "base-vs-instruct choice; the model may also simply be too small. HUMAN decision required.")
    return {"verdict": v, "recommendation": rec, "passes": {f"{c}/{l}": p for (c, l), p in passes.items()},
            "bars": bars, "asymmetries": asymmetries, "elicitation_suspect": elicitation_suspect}


# ---------------------------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------------------------
def write_sanity_report(records, agg, vd, cfg, model_meta, tok_summaries, results_dir):
    results_dir = resolve_path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    md = results_dir / "sanity_report.md"
    csvp = results_dir / "sanity_report.csv"

    with open(csvp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)

    L = []
    L.append("# Phase 0 — Bilingual-Competence Sanity Gate")
    L.append("")
    L.append(f"**VERDICT: {vd['verdict']}**")
    L.append("")
    L.append(f"> {vd['recommendation']}")
    L.append("")
    L.append("> ⚠️ The PASS/FAIL bar here is **provisional**. A human sets the final threshold "
             "(handoff §9/§13). This report surfaces the numbers and recommends a verdict.")
    L.append("")
    L.append(f"- model: `{model_meta.get('name')}`  ·  revision: `{model_meta.get('revision')}`  "
             f"·  backend: `{model_meta.get('backend')}`  ·  dtype: `{model_meta.get('dtype')}`  "
             f"·  device: `{model_meta.get('device')}`")
    L.append(f"- run_id: `{compute_run_id(cfg)}`")
    L.append(f"- scoring convention: **{cfg['scoring']['convention']}** "
             "(sum of log-probs over the target's tokens; first-token scoring would fail for "
             "Chinese `星期X` days that share their first token).")
    L.append("")

    L.append("## Gate criterion")
    L.append("")
    L.append(f"- days bar: ≥ {vd['bars']['days']:.0%} closed-set top-1 (chance = 1/7 ≈ 14%).")
    L.append(f"- years bar: ≥ {vd['bars']['years']:.0%} closed-set top-1 on the successor task.")
    L.append("- **PASS** iff both concepts clear the bar in BOTH languages; **FAIL/ESCALATE** on a "
             "one-language-only competence gap.")
    L.append("")

    L.append("## Results — per (concept × language)")
    L.append("")
    L.append("| concept | lang | accuracy | chance | mean margin | mean norm. margin | n | clears bar? |")
    L.append("|---|---|---|---|---|---|---|---|")
    for (c, l), a in sorted(agg["by_cl"].items()):
        ok = "✅" if vd["passes"].get(f"{c}/{l}") else "❌"
        L.append(f"| {c} | {l} | {a['accuracy']:.1%} | {a['chance']:.1%} | {a['mean_margin']} "
                 f"| {a['mean_norm_margin']} | {a['n']} | {ok} |")
    L.append("")

    L.append("## Results — per (concept × language × task)")
    L.append("")
    L.append("| concept | lang | task | accuracy | mean margin | n |")
    L.append("|---|---|---|---|---|---|")
    for (c, l, t), a in sorted(agg["by_task"].items()):
        L.append(f"| {c} | {l} | {t} | {a['accuracy']:.1%} | {a['mean_margin']} | {a['n']} |")
    L.append("")

    # token-count summary from the tokenization report (handoff §9 step 4)
    L.append("## Per-language token-count summary (from the tokenization report)")
    L.append("")
    L.append("| concept | lang | values | n_min | n_max | n_mean | n_median |")
    L.append("|---|---|---|---|---|---|---|")
    for s in tok_summaries:
        for lang in ("en", "zh", "zh_variant"):
            d = (s.get("per_language") or {}).get(lang) or {}
            if d:
                L.append(f"| {s['concept']} | {lang} | {d['n_values']} | {d['n_min']} | {d['n_max']} "
                         f"| {d['n_mean']} | {d['n_median']} |")
    L.append("")
    L.append("_See `tokenization_report.md` for per-value detail and resolved positions._")
    L.append("")

    if vd["asymmetries"]:
        L.append("## ⚠️ Language asymmetries (human decision)")
        L.append("")
        for a in vd["asymmetries"]:
            L.append(f"- **{a['concept']}**: competent in {a['competent_in']}, poor in {a['poor_in']}.")
        L.append("")

    L.append("## Human-gated checkpoints")
    L.append("")
    L.append("- Final PASS/FAIL bar (provisional above).")
    L.append("- Any one-language-only competence gap → escalate decision.")
    L.append(f"- If escalating: target model = `{cfg['sanity'].get('escalate_to')}`.")
    L.append("- Chinese template naturalness review (`templates/*_zh.txt` back-translations).")
    L.append("")

    md.write_text("\n".join(L), encoding="utf-8")
    log.info("Wrote sanity report: %s , %s", md, csvp)
    return md, csvp


# ---------------------------------------------------------------------------------------------
# wandb (optional, off by default)
# ---------------------------------------------------------------------------------------------
def _maybe_wandb(cfg, agg, vd):
    mode = cfg.get("wandb", {}).get("mode", "disabled")
    if mode == "disabled":
        return
    try:  # pragma: no cover - optional
        import wandb

        wandb.init(project=cfg["wandb"].get("project", "xling-manifolds"),
                   entity=cfg["wandb"].get("entity"), mode=mode,
                   config=cfg, name=f"phase0_sanity_{compute_run_id(cfg)}")
        flat = {f"acc/{c}/{l}": a["accuracy"] for (c, l), a in agg["by_cl"].items()}
        flat["verdict_pass"] = 1 if vd["verdict"] == "PASS" else 0
        wandb.log(flat)
        wandb.finish()
    except Exception as e:
        log.warning("wandb logging skipped: %s", repr(e)[:120])


# ---------------------------------------------------------------------------------------------
# Orchestration / CLI
# ---------------------------------------------------------------------------------------------
def run_sanity(cfg: dict, model_handle=None) -> dict:
    from . import models

    if model_handle is None:
        model_handle = models.load_model(cfg["model"], seed=cfg.get("seed", 0))

    # Ensure tokenizations + the tokenization report exist (and grab per-language summaries).
    tok_summaries = list(tk.run_tokenization(cfg, model_handle=model_handle).values())

    records = []
    for cc in cfg["concepts"]:
        registry = tk.load_registry(cc, cfg)
        if registry.concept == "days":
            records += run_day_gate(model_handle, registry, cfg)
        elif registry.concept == "years":
            records += run_year_gate(model_handle, registry, cfg)
        else:
            log.warning("No sanity gate defined for concept %s; skipping.", registry.concept)

    agg = aggregate(records)
    vd = verdict(agg, cfg)
    md, csvp = write_sanity_report(records, agg, vd, cfg, model_handle.meta(), tok_summaries,
                                   cfg["paths"]["results_dir"])
    write_manifest(cfg["paths"]["results_dir"], run_kind="sanity", cfg=cfg,
                   model_meta=model_handle.meta(),
                   extra={"verdict": vd["verdict"], "passes": vd["passes"],
                          "by_cl": {f"{c}/{l}": a for (c, l), a in agg["by_cl"].items()}})
    _maybe_wandb(cfg, agg, vd)
    log.info("SANITY VERDICT: %s", vd["verdict"])
    return {"records": records, "aggregate": agg, "verdict": vd, "report_md": str(md)}


def main():
    ap = argparse.ArgumentParser(description="Phase 0: bilingual-competence sanity gate.")
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_all_seeds(cfg.get("seed", 0))
    out = run_sanity(cfg)
    print(f"\nVERDICT: {out['verdict']['verdict']}\n{out['verdict']['recommendation']}\n"
          f"Report: {out['report_md']}")


if __name__ == "__main__":
    main()
