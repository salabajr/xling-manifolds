"""Confirmatory diagnostic: is the Phase-0 EN-days gate failure an ELICITATION artifact?

Phase 0's gate found EN-days weak (~36%, collapsing onto a near-constant "Wednesday") while
ZH-days, EN-years, and ZH-years were strong. That cross-evidence says the model knows both English
and day-succession, so the weak cell is almost certainly a *prompt-format* artifact of feeding
raw-completion prompts to an INSTRUCT model — not a capacity limit (PHASE0_HANDOFF.md §0 amendment).

This module PROVES that with one variable moved at a time: it re-tests EN-day succession on the
SAME model under three elicitation modes and reports closed-set top-1 accuracy + the model's
open-vocabulary top-1 prediction per mode.

  raw_baseline  : the gate prompt              "Today is {X}. Tomorrow is" / "... Yesterday was"
  alt_phrasing  : deterministic completion     "The day after {X} is"      / "The day before {X} is"
  chat_template : the instruct chat format     apply_chat_template(user="...what day is tomorrow?...")

Interpretation: if alt_phrasing and/or chat_template recover to ~100% while raw_baseline stays ~36%,
the EN-days weakness is a DEMONSTRATED elicitation artifact and escalation is unwarranted. The
result is written for the methods writeup, with the per-day open-vocab predictions as the evidence.

  python -m src.diagnose --config configs/phase0_dev.yaml      # (GPU) or _cpu for a slow local run
"""

from __future__ import annotations

import argparse
import statistics

from . import metrics
from . import models
from . import tokenization as tk
from .utils import compute_run_id, get_logger, load_config, resolve_path, set_all_seeds, write_manifest

log = get_logger("diagnose")

# language under test = the weak cell; modes parametrize the elicitation only.
LANG = "en"
MODES = {
    "raw_baseline": {
        "chat": False, "space": True,
        "tomorrow": "Today is {v}. Tomorrow is",
        "yesterday": "Today is {v}. Yesterday was",
    },
    "alt_phrasing": {
        "chat": False, "space": True,
        "tomorrow": "The day after {v} is",
        "yesterday": "The day before {v} is",
    },
    "chat_template": {
        "chat": True, "space": False,
        "tomorrow": "Today is {v}. What day is tomorrow? Reply with only the day name.",
        "yesterday": "Today is {v}. What day was yesterday? Reply with only the day name.",
    },
}


def _chat_prompt(handle, user_content: str) -> str:
    tok = handle._hf_tok
    msgs = [{"role": "user", "content": user_content}]
    # Qwen3 defaults to "thinking" mode, which would emit reasoning before the answer and break the
    # immediate day-name continuation — disable it so the assistant answers directly.
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _build_prompt(handle, spec: dict, task: str, value: str) -> str:
    if spec["chat"]:
        return _chat_prompt(handle, spec[task].format(v=value))
    return spec[task].format(v=value)


def _open_top1(handle, prompt: str) -> str:
    import torch

    logits = handle.get_logits(prompt, all_positions=False).float()
    return handle.decode([int(torch.argmax(logits))]).strip()


def run_diagnostic(cfg: dict, model_handle=None) -> dict:
    handle = model_handle or models.load_model(cfg["model"], seed=cfg.get("seed", 0))
    days_cc = next(c for c in cfg["concepts"] if c["name"] == "days")
    reg = tk.load_registry(days_cc, cfg)
    vals = sorted(reg.values, key=lambda v: v.index)
    n = len(vals)
    hf_tok = getattr(handle, "_hf_tok", None)
    has_chat = bool(hf_tok is not None
                    and hasattr(hf_tok, "apply_chat_template")
                    and getattr(hf_tok, "chat_template", None))

    acc = {}            # (mode, task) -> accuracy
    open_preds = {}     # (mode, task) -> [(day, correct, open_top1, hit)]
    for mode, spec in MODES.items():
        if spec["chat"] and not has_chat:
            log.warning("model has no chat template; skipping chat_template mode")
            continue
        for task in ("tomorrow", "yesterday"):
            shift = 1 if task == "tomorrow" else -1
            hits, rows = [], []
            cands = [(" " + d.en) if spec["space"] else d.en for d in vals]
            for i, v in enumerate(vals):
                correct_day = vals[(i + shift) % n].en
                correct = (" " + correct_day) if spec["space"] else correct_day
                prompt = _build_prompt(handle, spec, task, v.en)
                res = metrics.closed_set_accuracy(handle, prompt, cands, correct, k=1)
                hits.append(res["hit"])
                rows.append((v.en, correct_day, _open_top1(handle, prompt), res["hit"]))
            acc[(mode, task)] = sum(hits) / len(hits)
            open_preds[(mode, task)] = rows
            log.info("%-13s %-9s acc=%.1f%%", mode, task, 100 * acc[(mode, task)])

    out = _write_report(cfg, handle, acc, open_preds)
    write_manifest(cfg["paths"]["results_dir"], run_kind="diagnose", cfg=cfg,
                   model_meta=handle.meta(),
                   extra={"accuracy": {f"{m}/{t}": a for (m, t), a in acc.items()}})
    return {"accuracy": acc, "report": str(out)}


def _verdict(acc: dict) -> str:
    def mean(mode):
        xs = [a for (m, t), a in acc.items() if m == mode]
        return statistics.mean(xs) if xs else None
    raw, alt, chat = mean("raw_baseline"), mean("alt_phrasing"), mean("chat_template")
    best_fixed = max([x for x in (alt, chat) if x is not None], default=None)
    if best_fixed is not None and raw is not None and best_fixed - raw >= 0.40 and best_fixed >= 0.80:
        return (f"ELICITATION CONFIRMED — raw-completion {raw:.0%} vs best-elicitation {best_fixed:.0%} "
                f"(Δ≥40pp). The EN-days weakness is a prompt-format artifact; do NOT escalate to 7B.")
    if best_fixed is not None and raw is not None and best_fixed > raw + 0.15:
        return (f"PARTIAL — elicitation helps ({raw:.0%} -> {best_fixed:.0%}) but stays below 80%. "
                f"Investigate further (base model / phrasing) before deciding.")
    return (f"NOT EXPLAINED BY ELICITATION — raw {raw} vs best {best_fixed}; the gap persists across "
            f"formats. A genuine competence gap is more likely; reconsider escalation.")


def _write_report(cfg, handle, acc, open_preds):
    results_dir = resolve_path(cfg["paths"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    md = results_dir / "elicitation_diagnostic.md"
    L = ["# EN-days Elicitation Diagnostic", ""]
    L.append(f"- model: `{handle.meta().get('name')}`  ·  dtype: `{handle.meta().get('dtype')}`  "
             f"·  backend: `{handle.meta().get('backend')}`")
    L.append(f"- run_id: `{compute_run_id(cfg)}`")
    L.append("")
    L.append(f"**{_verdict(acc)}**")
    L.append("")
    L.append("Closed-set top-1 accuracy over the 7 EN day names (chance 1/7 ≈ 14%):")
    L.append("")
    L.append("| mode | tomorrow | yesterday |")
    L.append("|---|---|---|")
    for mode in MODES:
        t = acc.get((mode, "tomorrow")); y = acc.get((mode, "yesterday"))
        if t is None and y is None:
            continue
        L.append(f"| {mode} | {t:.1%} | {y:.1%} |" if t is not None and y is not None
                 else f"| {mode} | {'n/a' if t is None else f'{t:.1%}'} | {'n/a' if y is None else f'{y:.1%}'} |")
    L.append("")
    L.append("### Open-vocabulary top-1 prediction per day (tomorrow task)")
    L.append("The evidence: raw-completion collapses onto a constant default; better elicitation tracks the true successor.")
    L.append("")
    for mode in MODES:
        rows = open_preds.get((mode, "tomorrow"))
        if not rows:
            continue
        L.append(f"**{mode}**  ")
        L.append("| today | correct (tomorrow) | model top-1 | hit |")
        L.append("|---|---|---|---|")
        for day, correct, top1, hit in rows:
            L.append(f"| {day} | {correct} | {top1} | {'✅' if hit else '❌'} |")
        L.append("")
    L.append("_Record the outcome in `preregistration.md` §1 (extraction format / base-vs-instruct) "
             "and reference it in `results/phase0/sanity_report.md` before Phase 1._")
    md.write_text("\n".join(L), encoding="utf-8")
    log.info("Wrote elicitation diagnostic: %s", md)
    return md


def main():
    ap = argparse.ArgumentParser(description="Confirmatory EN-days elicitation diagnostic.")
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_all_seeds(cfg.get("seed", 0))
    out = run_diagnostic(cfg)
    print(f"\nReport: {out['report']}")
    for (m, t), a in sorted(out["accuracy"].items()):
        print(f"  {m:13} {t:9} {a:.1%}")


if __name__ == "__main__":
    main()
