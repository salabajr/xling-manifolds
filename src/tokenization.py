"""Verify tokenizations & resolve token positions (handoff §5). The correctness heart of Phase 0.

Two jobs:

1. :func:`verify_concept_tokenizations` — for every concept value, in EN, ZH, and the ZH variant,
   record the **actual** token ids / surface strings / token count, both standalone and in the
   context of a template (the leading-space / byte-level-BPE asymmetry means these can differ).
   Results are written back into the concept registries and into a human-readable report.

2. :func:`resolve_positions` — for a rendered prompt + the ``{value}`` slot, return the token
   indices of:
     * ``readout``      — first token of the suffix, immediately AFTER the concept span [PRIMARY],
     * ``last_concept`` — last token of the concept span [comparison],
     * ``span_start/span_end/span_indices`` — the full concept span (for the span-mean comparison).

   Why ``readout`` is primary (handoff §5): at the token *after* the concept the model has finished
   composing it and must hold it to predict what comes next — the most likely site of a
   language-agnostic representation before vocabulary routing. Reading *inside* a multi-token
   Chinese span (e.g. ``三`` in ``星期三``) risks capturing "three", not "Wednesday".

Spans are located by **character offset** (from the tokenizer's offset mapping), which is robust to
byte-level-BPE merges — we never assume a token count.
"""

from __future__ import annotations

import argparse
import csv
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

from .utils import get_logger, load_config, repo_root, resolve_path, write_manifest

log = get_logger("tokenization")

POSITION_KINDS = ("readout", "last_concept", "span_mean")


# =============================================================================================
# Registry model
# =============================================================================================
@dataclass
class ConceptValue:
    id: str
    index: int
    en: str
    zh: str
    zh_variant: Optional[str] = None
    tok: dict = field(default_factory=dict)  # {lang: {n, ids, strs, standalone_*}}

    def text(self, lang: str) -> str:
        return {"en": self.en, "zh": self.zh, "zh_variant": self.zh_variant}[lang]


@dataclass
class Registry:
    concept: str
    geometry: str
    values: list[ConceptValue]
    readout_tokens: Optional[dict]
    source_path: Path
    expanded_from_config: bool = False


def load_registry(concept_cfg: dict, full_cfg: dict) -> Registry:
    """Load a concept registry. ``days`` has explicit ``values``; ``years`` is expanded from the
    ``years:`` range block in the run config (handoff §6.1)."""
    path = resolve_path(concept_cfg["registry"])
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    concept = raw.get("concept", concept_cfg["name"])
    geometry = raw.get("geometry", "unknown")
    readout = raw.get("readout_tokens")

    if raw.get("expand_from_config") or raw.get("values") in (None, []):
        # Expand years (or any range concept) from config.
        yc = full_cfg["years"]
        start, end = int(yc["start"]), int(yc["end"])
        en_fmt, zh_fmt = yc.get("en_format", "{y}"), yc.get("zh_format", "{y}年")
        values = [
            ConceptValue(id=str(y), index=y - start, en=en_fmt.format(y=y), zh=zh_fmt.format(y=y))
            for y in range(start, end + 1)
        ]
        return Registry(concept, geometry, values, readout, path, expanded_from_config=True)

    values = [
        ConceptValue(
            id=v["id"], index=int(v["index"]), en=v["en"], zh=v["zh"],
            zh_variant=v.get("zh_variant"),
        )
        for v in raw["values"]
    ]
    return Registry(concept, geometry, values, readout, path)


# =============================================================================================
# Templates
# =============================================================================================
def load_templates(path) -> list[str]:
    """Parse a templates file: one template per non-blank, non-comment (``#``) line; each must
    contain exactly one ``{value}`` slot. ZH back-translation comments (``# BT: ...``) are skipped."""
    path = resolve_path(path)
    out = []
    with open(path, "r", encoding="utf-8") as fh:
        for ln in fh:
            s = ln.rstrip("\n")
            if not s.strip() or s.lstrip().startswith("#"):
                continue
            if s.count("{value}") != 1:
                raise ValueError(f"Template in {path} must contain exactly one '{{value}}': {s!r}")
            out.append(s)
    if not out:
        raise ValueError(f"No templates found in {path}")
    return out


def render_prompt(template: str, value_text: str) -> tuple[str, int, int]:
    """Return ``(prompt, char_start, char_end)`` for the ``{value}`` slot after substitution."""
    prefix, suffix = template.split("{value}")
    prompt = prefix + value_text + suffix
    return prompt, len(prefix), len(prefix) + len(value_text)


# =============================================================================================
# Position resolution
# =============================================================================================
def resolve_positions_from_span(model_handle, prompt: str, char_start: int, char_end: int) -> dict:
    """Core: resolve token positions for a known character span ``[char_start, char_end)``."""
    enc = model_handle.encode_with_offsets(prompt)
    span_idx = [
        i for i, off in enumerate(enc.offsets)
        if off is not None and not (off[1] <= char_start or off[0] >= char_end)
    ]
    if not span_idx:
        raise ValueError(
            f"Could not map char span [{char_start},{char_end}) to tokens in prompt {prompt!r}"
        )
    span_start, span_end = span_idx[0], span_idx[-1] + 1
    after = [i for i, off in enumerate(enc.offsets) if off is not None and off[0] >= char_end]
    readout = after[0] if after else None
    # A span-end straddle = the last span token also covers suffix chars (no clean separator / a
    # BPE merge across the value boundary). Then `last_concept` is contaminated and `readout` may
    # skip a token. Surface it rather than silently returning a contaminated position. Phase 0's
    # templates all have a clean separator after {value}, so this should stay False.
    last_off = enc.offsets[span_end - 1]
    span_end_straddle = bool(last_off is not None and last_off[1] > char_end)
    if span_end_straddle:
        log.warning("span-end straddle in prompt=%r (value chars [%d,%d) last token ends at %d) — "
                    "last_concept/readout may be contaminated", prompt, char_start, char_end,
                    last_off[1])
    return {
        "readout": readout,
        "last_concept": span_end - 1,
        "span_start": span_start,
        "span_end": span_end,
        "span_indices": span_idx,
        "value_n_tokens": len(span_idx),
        "span_end_straddle": span_end_straddle,
        "seq_len": len(enc),
        "ids": enc.ids,
        "strs": enc.strs,
    }


def resolve_positions(model_handle, template: str, value_text: str) -> dict:
    """Convenience: render ``template`` with ``value_text`` and resolve positions for the slot."""
    prompt, c0, c1 = render_prompt(template, value_text)
    pos = resolve_positions_from_span(model_handle, prompt, c0, c1)
    pos["prompt"] = prompt
    return pos


def position_index(positions: dict, kind: str):
    """Return the single token index for a ``position_kind`` (``span_mean`` -> span indices list)."""
    if kind == "readout":
        return positions["readout"]
    if kind == "last_concept":
        return positions["last_concept"]
    if kind == "span_mean":
        return positions["span_indices"]
    raise ValueError(f"Unknown position_kind {kind!r}; expected one of {POSITION_KINDS}")


# =============================================================================================
# Tokenization verification
# =============================================================================================
def _tok_record(model_handle, value_text: str, templates: list[str]) -> dict:
    """Standalone + in-context tokenization stats for one value/language."""
    standalone = model_handle.target_token_ids(value_text)
    # in-context: use templates to get the value's token span; collect counts across templates
    counts, rep = [], None
    for t in templates:
        try:
            pos = resolve_positions(model_handle, t, value_text)
        except ValueError:
            continue
        counts.append(pos["value_n_tokens"])
        if rep is None:
            ids = [pos["ids"][i] for i in pos["span_indices"]]
            strs = [pos["strs"][i] for i in pos["span_indices"]]
            rep = {"ids": ids, "strs": strs, "n": len(ids), "template": t}
    if rep is None:  # no template resolved (shouldn't happen) -> fall back to standalone
        rep = {"ids": standalone, "strs": model_handle.to_str_tokens(value_text), "n": len(standalone)}
    return {
        "n": rep["n"],
        "ids": rep["ids"],
        "strs": rep["strs"],
        "n_range": [min(counts), max(counts)] if counts else [rep["n"], rep["n"]],
        "standalone_n": len(standalone),
        "standalone_ids": standalone,
    }


def verify_concept_tokenizations(model_handle, registry: Registry, templates_by_lang: dict) -> Registry:
    """Fill ``value.tok[lang]`` for ``en``, ``zh``, and ``zh_variant`` (when present). In-place + returns."""
    for v in registry.values:
        for lang in ("en", "zh", "zh_variant"):
            text = v.text(lang)
            if not text:
                continue
            tmpls = templates_by_lang.get("zh" if lang == "zh_variant" else lang, [])
            v.tok[lang] = _tok_record(model_handle, text, tmpls)
    return registry


# =============================================================================================
# Persistence (write real tokenizations back into the registries)
# =============================================================================================
def _compact_tok(rec: dict, with_strs: bool) -> dict:
    out = {"n": rec["n"], "ids": rec["ids"]}
    if with_strs:
        out["strs"] = rec["strs"]
    if rec.get("n") != rec.get("standalone_n"):
        out["standalone_n"] = rec["standalone_n"]
    return out


def write_filled_registry(registry: Registry) -> None:
    """Write the real tokenizations back into the source registry YAML (handoff §11.3).

    * explicit-values registries (days): fill ``en_tok``/``zh_tok``/``zh_variant_tok`` inline.
    * expanded registries (years): write a ``resolved_values`` block with ids/counts for every value.
    Best-effort: logs and continues on failure (the report is the primary artifact)."""
    path = registry.source_path
    try:
        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)

        if registry.expanded_from_config:
            raw["resolved_values"] = [
                {
                    "id": v.id, "index": v.index, "en": v.en, "zh": v.zh,
                    "en_tok": _compact_tok(v.tok["en"], with_strs=False),
                    "zh_tok": _compact_tok(v.tok["zh"], with_strs=False),
                }
                for v in registry.values
            ]
            raw["resolved_note"] = (
                "resolved_values auto-filled by src/tokenization.py (real Qwen tokenizations). "
                "Source of truth for values is the years: range in the run config."
            )
        else:
            by_id = {v.id: v for v in registry.values}
            for entry in raw.get("values", []):
                v = by_id.get(entry["id"])
                if not v:
                    continue
                entry["en_tok"] = _compact_tok(v.tok["en"], with_strs=True)
                entry["zh_tok"] = _compact_tok(v.tok["zh"], with_strs=True)
                if v.zh_variant and "zh_variant" in v.tok:
                    entry["zh_variant_tok"] = _compact_tok(v.tok["zh_variant"], with_strs=True)

        header = (
            f"# {registry.concept} concept registry.\n"
            f"# *_tok / resolved_values fields are AUTO-FILLED by src/tokenization.py with the REAL\n"
            f"# tokenizer output — do not hand-edit them. The 'index' field is the ground-truth\n"
            f"# EN<->ZH value alignment relied on by all later phases.\n"
        )
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(header)
            yaml.safe_dump(raw, fh, allow_unicode=True, sort_keys=False, width=1000)
        log.info("Wrote real tokenizations back into %s", path.name)
    except Exception as e:  # pragma: no cover
        log.warning("Could not write filled registry %s: %s", path, repr(e)[:160])


# =============================================================================================
# Report
# =============================================================================================
def _lang_summary(registry: Registry, lang: str) -> dict:
    ns = [v.tok[lang]["n"] for v in registry.values if lang in v.tok]
    if not ns:
        return {}
    return {
        "n_values": len(ns),
        "n_min": min(ns), "n_max": max(ns),
        "n_mean": round(statistics.mean(ns), 3),
        "n_median": statistics.median(ns),
    }


def build_summary(registry: Registry, model_handle, templates_by_lang: dict) -> dict:
    """Per-value rows (with resolved positions from the first template) + per-language summaries."""
    rows = []
    t_en = templates_by_lang["en"][0]
    t_zh = templates_by_lang["zh"][0]
    for v in registry.values:
        pen = resolve_positions(model_handle, t_en, v.en)
        pzh = resolve_positions(model_handle, t_zh, v.zh)
        rows.append({
            "id": v.id, "index": v.index,
            "en": v.en, "en_n": v.tok["en"]["n"],
            "zh": v.zh, "zh_n": v.tok["zh"]["n"],
            "zh_variant": v.zh_variant or "",
            "zhv_n": v.tok.get("zh_variant", {}).get("n", ""),
            "readout_en": pen["readout"], "last_en": pen["last_concept"],
            "span_en": f"[{pen['span_start']},{pen['span_end']})",
            "readout_zh": pzh["readout"], "last_zh": pzh["last_concept"],
            "span_zh": f"[{pzh['span_start']},{pzh['span_end']})",
        })
    return {
        "concept": registry.concept,
        "geometry": registry.geometry,
        "per_language": {
            "en": _lang_summary(registry, "en"),
            "zh": _lang_summary(registry, "zh"),
            "zh_variant": _lang_summary(registry, "zh_variant"),
        },
        "rows": rows,
        "template_en": t_en, "template_zh": t_zh,
    }


def write_tokenization_report(summaries: list[dict], results_dir, sample_ids: dict | None = None):
    """Write ``tokenization_report.md`` + ``.csv`` (handoff §11.4). ``sample_ids`` optionally limits
    the MD rows per concept (CSV always has all rows) — used to keep the years table readable."""
    results_dir = resolve_path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    md_path = results_dir / "tokenization_report.md"
    csv_path = results_dir / "tokenization_report.csv"
    sample_ids = sample_ids or {}

    # CSV (all rows)
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["concept", "id", "index", "en", "en_n_tokens", "zh", "zh_n_tokens",
                    "zh_variant", "zh_variant_n_tokens", "readout_en", "last_en", "span_en",
                    "readout_zh", "last_zh", "span_zh"])
        for s in summaries:
            for r in s["rows"]:
                w.writerow([s["concept"], r["id"], r["index"], r["en"], r["en_n"], r["zh"],
                            r["zh_n"], r["zh_variant"], r["zhv_n"], r["readout_en"], r["last_en"],
                            r["span_en"], r["readout_zh"], r["last_zh"], r["span_zh"]])

    # MD (sampled for readability)
    lines = ["# Tokenization Report (Phase 0)", ""]
    lines.append("Per-value EN vs ZH token counts and resolved token positions "
                 "(`readout` = first token AFTER the concept span = PRIMARY; "
                 "`last` = last concept token; `span` = `[start,end)`). "
                 "Positions use the first template per language.")
    lines.append("")
    for s in summaries:
        lines.append(f"## `{s['concept']}`  (geometry: {s['geometry']})")
        lines.append("")
        pl = s["per_language"]
        lines.append("**Per-language token-count summary**\n")
        lines.append("| lang | values | n_min | n_max | n_mean | n_median |")
        lines.append("|---|---|---|---|---|---|")
        for lang in ("en", "zh", "zh_variant"):
            d = pl.get(lang) or {}
            if d:
                lines.append(f"| {lang} | {d['n_values']} | {d['n_min']} | {d['n_max']} "
                             f"| {d['n_mean']} | {d['n_median']} |")
        lines.append("")
        lines.append(f"_EN template:_ `{s['template_en']}`  ·  _ZH template:_ `{s['template_zh']}`")
        lines.append("")
        lines.append("| id | idx | EN | EN n | ZH | ZH n | ZH variant | var n | readout(EN/ZH) | last(EN/ZH) | span(EN/ZH) |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        keep = sample_ids.get(s["concept"])
        for r in s["rows"]:
            if keep is not None and r["id"] not in keep:
                continue
            lines.append(
                f"| {r['id']} | {r['index']} | {r['en']} | {r['en_n']} | {r['zh']} | {r['zh_n']} "
                f"| {r['zh_variant']} | {r['zhv_n']} | {r['readout_en']}/{r['readout_zh']} "
                f"| {r['last_en']}/{r['last_zh']} | {r['span_en']}/{r['span_zh']} |"
            )
        if keep is not None:
            lines.append(f"\n_(MD shows a sample of {len(keep)} of {len(s['rows'])} `{s['concept']}` "
                         f"values; full table in `tokenization_report.csv`.)_")
        lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    log.info("Wrote tokenization report: %s , %s", md_path, csv_path)
    return md_path, csv_path


# =============================================================================================
# Orchestration / CLI
# =============================================================================================
def run_tokenization(cfg: dict, model_handle=None) -> dict:
    """Verify tokenizations for every concept, write filled registries + the report.

    Returns ``{concept: summary}``. If ``model_handle`` is None, loads a cheap tokenizer-only handle.
    """
    from . import models  # local import to avoid hard dep when unused

    own_handle = model_handle is None
    if own_handle:
        model_handle = models.load_tokenizer_handle(cfg["model"], seed=cfg.get("seed", 0))

    summaries = []
    sample_ids = {}
    for cc in cfg["concepts"]:
        registry = load_registry(cc, cfg)
        tmpls = {
            "en": load_templates(cc["templates"]["en"]),
            "zh": load_templates(cc["templates"]["zh"]),
        }
        verify_concept_tokenizations(model_handle, registry, tmpls)
        # The mock backend's tokenizations are not meaningful for the real source registries —
        # never let an offline test pollute concepts/*.yaml. (The report still gets written.)
        if getattr(model_handle, "backend", "") != "mock":
            write_filled_registry(registry)
        else:
            log.info("mock backend: skipping registry writeback for %s", registry.concept)
        summaries.append(build_summary(registry, model_handle, tmpls))
        # For big concepts (years), sample the MD table: endpoints + the sanity sample.
        if registry.expanded_from_config:
            samp = set()
            yc = cfg.get("sanity", {}).get("years", {}).get("sample", [])
            samp.update(str(y) for y in yc)
            samp.update({str(registry.values[0].id), str(registry.values[-1].id)})
            sample_ids[registry.concept] = samp

    write_tokenization_report(summaries, cfg["paths"]["results_dir"], sample_ids=sample_ids)
    write_manifest(cfg["paths"]["results_dir"], run_kind="tokenization", cfg=cfg,
                   model_meta=model_handle.meta())
    return {s["concept"]: s for s in summaries}


def main():
    ap = argparse.ArgumentParser(description="Phase 0: verify tokenizations + resolve positions.")
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    from .utils import set_all_seeds

    set_all_seeds(cfg.get("seed", 0))
    run_tokenization(cfg)


if __name__ == "__main__":
    main()
