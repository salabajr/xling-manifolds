"""Activation extraction + fp32 on-disk cache keyed by ``run_id`` (handoff §7).

For each concept value we run its N templates through the model, read the residual stream at the
resolved position (``readout`` / ``last_concept`` / ``span_mean``), average over templates, and get
one fp32 vector per (value, layer). The result is a tensor of shape ``(n_values, n_layers, d_model)``
cached at ``cache/<run_id>/<concept>_<language>_<position_kind>.pt`` with a sidecar ``.meta.json``.

Cache discipline (the cache-poisoning guard): the filename embeds ``run_id = <code_rev>_<config_hash>``
and the sidecar records the run_id. A valid cache is reused (logged as a hit); a run_id mismatch or
missing sidecar forces recompute (logged as a miss). Changing code/data or config changes the run_id.

Phase 0 only *extracts* — it does not analyze (no PCA/alignment; that's Phase 1+). This proves the
extraction + caching layer is correct and the shapes/dtypes are right (handoff §11.5).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Optional, Sequence

import torch

from . import tokenization as tk
from .utils import (
    compute_run_id,
    get_logger,
    load_config,
    now_iso,
    resolve_path,
    set_all_seeds,
    write_manifest,
)

log = get_logger("extract")


# ---------------------------------------------------------------------------------------------
# Layer / position config resolution
# ---------------------------------------------------------------------------------------------
def resolve_layers(cfg: dict, model_handle) -> list[int]:
    spec = cfg["extraction"]["layers"]
    if spec == "all":
        return model_handle.all_layer_indices()
    return [int(x) for x in spec]


def _positions_for_concept(cfg: dict, registry: tk.Registry) -> list[str]:
    """All position_kinds for small concepts (days) to prove the position machinery; the primary
    position only for large concepts (years), to keep extraction bounded."""
    primary = cfg["extraction"]["primary_position"]
    all_kinds = list(cfg["extraction"]["position_kinds"])
    return all_kinds if len(registry.values) <= 50 else [primary]


def _subsample(templates: list[str], cfg: dict) -> list[str]:
    k = cfg["extraction"].get("max_templates_per_value")
    return templates if not k else templates[: int(k)]


# ---------------------------------------------------------------------------------------------
# Core extraction
# ---------------------------------------------------------------------------------------------
def extract_concept_activations(
    model_handle,
    registry: tk.Registry,
    language: str,
    layers: Sequence[int],
    position_kind: str,
    templates: list[str],
) -> dict:
    """Extract one ``(concept, language, position_kind)`` tensor. Returns
    ``{"tensor": Tensor[n_values, n_layers, d_model] fp32, "value_ids": [...], "value_index": [...],
    "readout_fallbacks": int}``."""
    layers = [int(l) for l in layers]
    n_layers = len(layers)
    d_model = model_handle.d_model
    value_vecs = []  # per value: [n_layers, d_model]
    fallbacks = 0

    for v in registry.values:
        text = v.text(language)
        per_layer_acc = {l: torch.zeros(d_model, dtype=torch.float32) for l in layers}
        n_used = 0
        for t in templates:
            try:
                pos = tk.resolve_positions(model_handle, t, text)
            except ValueError as e:
                log.warning("skip template for value=%s: %s", v.id, repr(e)[:120])
                continue
            cache = model_handle.run_with_resid_cache([pos["prompt"]], layers)[0]  # {l: [seq, d]}
            if position_kind == "span_mean":
                idx = pos["span_indices"]
            else:
                idx = tk.position_index(pos, position_kind)
                if idx is None:  # no readout token after the span -> fall back to last_concept
                    idx = pos["last_concept"]
                    fallbacks += 1
            for l in layers:
                a = cache[l]  # [seq, d] fp32
                vec = a[idx].mean(0) if position_kind == "span_mean" else a[idx]
                per_layer_acc[l] += vec.float()
            n_used += 1
        if n_used == 0:
            raise RuntimeError(f"No usable template for value {v.id} ({language}).")
        stacked = torch.stack([per_layer_acc[l] / n_used for l in layers], dim=0)  # [n_layers, d]
        value_vecs.append(stacked)

    tensor = torch.stack(value_vecs, dim=0).float()  # [n_values, n_layers, d_model]
    # ---- sanity assertions (handoff §7) ----
    assert tensor.shape == (len(registry.values), n_layers, d_model), tensor.shape
    assert tensor.dtype == torch.float32, tensor.dtype
    assert torch.isfinite(tensor).all(), "non-finite activations"
    return {
        "tensor": tensor,
        "value_ids": [v.id for v in registry.values],
        "value_index": [v.index for v in registry.values],
        "readout_fallbacks": fallbacks,
    }


# ---------------------------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------------------------
def cache_paths(cfg: dict, concept: str, language: str, position_kind: str,
                run_id: str | None = None, tag: str | None = None) -> tuple[Path, Path]:
    run_id = run_id or compute_run_id(cfg)  # compute once in the caller and thread it in
    cdir = resolve_path(cfg["paths"]["cache_dir"]) / run_id
    cdir.mkdir(parents=True, exist_ok=True)
    name = f"{concept}_{language}_{position_kind}" + (f"_{tag}" if tag else "")
    base = cdir / name
    return base.with_suffix(".pt"), base.with_suffix(".meta.json")


def _atomic_save_tensor(tensor, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(tensor, tmp)
    os.replace(tmp, path)


def _atomic_write_text(text: str, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def load_or_extract(
    model_handle, cfg: dict, registry: tk.Registry, language: str, position_kind: str,
    layers: Sequence[int], templates: list[str], tag: str | None = None,
) -> dict:
    run_id = compute_run_id(cfg)
    tpath, mpath = cache_paths(cfg, registry.concept, language, position_kind, run_id=run_id, tag=tag)
    expected_shape = (len(registry.values), len(list(layers)), model_handle.d_model)

    if tpath.exists() and mpath.exists():
        meta = json.loads(mpath.read_text())
        if meta.get("run_id") == run_id:
            tensor = torch.load(tpath).float()  # re-cast on read: enforce the fp32 invariant
            # Validate the loaded tensor against BOTH the sidecar and the live request, so a
            # stale / torn / foreign cache that happens to match run_id cannot poison downstream.
            ok = (tuple(tensor.shape) == tuple(meta.get("shape", []))
                  and tuple(tensor.shape) == expected_shape
                  and tensor.dtype == torch.float32
                  and bool(torch.isfinite(tensor).all()))
            if ok:
                log.info("CACHE HIT  %s/%s/%s  shape=%s", registry.concept, language,
                         position_kind, tuple(tensor.shape))
                return {"tensor": tensor, "meta": meta, "cache_hit": True, "path": str(tpath)}
            log.warning("CACHE INVALID (shape/dtype/finite mismatch; got %s expected %s) -> recompute "
                        "%s/%s/%s", tuple(tensor.shape), expected_shape, registry.concept,
                        language, position_kind)
        else:
            log.info("CACHE MISS (run_id changed) %s/%s/%s", registry.concept, language, position_kind)
    else:
        log.info("CACHE MISS (absent) %s/%s/%s", registry.concept, language, position_kind)

    res = extract_concept_activations(model_handle, registry, language, layers, position_kind, templates)
    tensor = res["tensor"]
    meta = {
        "run_id": run_id,
        "config_hash": run_id.split("_", 1)[-1],
        "concept": registry.concept,
        "language": language,
        "position_kind": position_kind,
        "tag": tag,
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "layers": [int(l) for l in layers],
        "value_ids": res["value_ids"],
        "value_index": res["value_index"],
        "n_templates": len(templates),
        "readout_fallbacks": res["readout_fallbacks"],
        "model": model_handle.meta(),
        "timestamp_utc": now_iso(),
    }
    # Atomic two-step commit: write the .pt first, then the sidecar last. A kill mid-write leaves
    # at most an orphan tensor with no sidecar -> next run sees "absent" and recomputes (self-heals).
    _atomic_save_tensor(tensor, tpath)
    _atomic_write_text(json.dumps(meta, indent=2, ensure_ascii=False), mpath)
    log.info("EXTRACTED  %s/%s/%s  shape=%s -> %s", registry.concept, language, position_kind,
             tuple(tensor.shape), tpath.name)
    return {"tensor": tensor, "meta": meta, "cache_hit": False, "path": str(tpath)}


# ---------------------------------------------------------------------------------------------
# Orchestration / CLI
# ---------------------------------------------------------------------------------------------
def run_extraction(cfg: dict, model_handle=None) -> dict:
    from . import models

    if model_handle is None:
        model_handle = models.load_model(cfg["model"], seed=cfg.get("seed", 0))
    layers = resolve_layers(cfg, model_handle)
    only = cfg["extraction"].get("concepts")  # optional list to limit which concepts are extracted
    results = {}
    for cc in cfg["concepts"]:
        if only is not None and cc["name"] not in only:
            log.info("skipping extraction for concept %s (not in extraction.concepts)", cc["name"])
            continue
        registry = tk.load_registry(cc, cfg)
        kinds = _positions_for_concept(cfg, registry)
        for language in cfg["languages"]:
            templates = _subsample(tk.load_templates(cc["templates"][language]), cfg)
            for pk in kinds:
                out = load_or_extract(model_handle, cfg, registry, language, pk, layers, templates)
                results[(registry.concept, language, pk)] = {
                    "shape": list(out["tensor"].shape),
                    "cache_hit": out["cache_hit"],
                    "path": out["path"],
                }
    write_manifest(cfg["paths"]["results_dir"], run_kind="extract", cfg=cfg,
                   model_meta=model_handle.meta(),
                   extra={"extracted": {f"{c}/{l}/{p}": v for (c, l, p), v in results.items()}})
    return results


def main():
    ap = argparse.ArgumentParser(description="Phase 0: extract residual-stream activations + cache.")
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_all_seeds(cfg.get("seed", 0))
    res = run_extraction(cfg)
    for key, v in res.items():
        log.info("%s -> shape=%s cache_hit=%s", key, v["shape"], v["cache_hit"])


if __name__ == "__main__":
    main()
