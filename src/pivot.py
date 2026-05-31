"""Phase 1 (H1): English-pivot asymmetry (handoff §4 / plan §7-H1, review Concern #1).

If Qwen routes meaning through English, a "shared manifold" may really be "Chinese projected onto an
English-native manifold" — which predicts EN→ZH cross-lingual transfer is *easier* than ZH→EN. We
quantify that as an **asymmetry-vs-layer curve** and contextualize it with the per-language fluency
(perplexity) gap.

Interpretation (BOTH outcomes are publishable, handoff §4):
* near-zero asymmetry ⇒ "shared by symmetry" (Karkada / Platonic-representation reading);
* large EN-favoring asymmetry ⇒ "shared via an English pivot" (Wendler reading).

This is the genuine nuance over Dumas/Wendler — a headline, not a footnote. Builds on
:func:`src.align.cross_lingual_decode`; fluency uses the Phase-0 model handle's fp32 logits.
"""

from __future__ import annotations

import numpy as np

from . import align
from .utils import get_logger

log = get_logger("pivot")


def layer_asymmetry(X_en_layer, X_zh_layer, index, geometry: str, n_period: int) -> dict:
    """asymmetry = (EN→ZH decode quality) − (ZH→EN decode quality) at one layer.

    Positive ⇒ a probe learned in English transfers to Chinese better than vice-versa (English-pivot
    signature). Uses CV-ridge cross-lingual decoding (no centering — we want the raw transfer)."""
    out = align.run_cross_lingual_decode(X_en_layer, X_zh_layer, index, geometry, n_period, center=False)
    en2zh, zh2en = out["en2zh"]["r"], out["zh2en"]["r"]
    return {"en2zh_r": en2zh, "zh2en_r": zh2en, "asymmetry": float(en2zh - zh2en),
            "mean_r": out["mean_r"]}


def asymmetry_curve(tensor_en, tensor_zh, layers, index, geometry: str, n_period: int) -> list[dict]:
    """Per-layer asymmetry across the layer sweep. ``tensor_*`` are ``(n_values, n_layers, d_model)``
    fp32 arrays from the Phase-0 cache; ``layers`` is the list of layer indices (column order)."""
    te = np.asarray(tensor_en, dtype=np.float64)
    tz = np.asarray(tensor_zh, dtype=np.float64)
    rows = []
    for col, layer in enumerate(layers):
        a = layer_asymmetry(te[:, col, :], tz[:, col, :], index, geometry, n_period)
        a["layer"] = int(layer)
        rows.append(a)
    return rows


def _mean_token_logprob(model_handle, text: str) -> tuple[float, int]:
    """Teacher-forced mean per-token log-prob of ``text`` under the model (fp32). Returns
    (mean_logprob, n_scored_tokens)."""
    import torch

    enc = model_handle.encode_with_offsets(text)
    ids = enc.ids
    if len(ids) < 2:
        return float("nan"), 0
    logits = model_handle.get_logits_for_ids(ids, all_positions=True).float()  # [seq, vocab]
    total, n = 0.0, 0
    for p in range(1, len(ids)):
        lp = torch.log_softmax(logits[p - 1], dim=-1)[ids[p]]
        total += float(lp)
        n += 1
    return total / n, n


def fluency_per_language(model_handle, texts_en: list[str], texts_zh: list[str]) -> dict:
    """Per-language mean token log-prob + perplexity over a small held-out corpus, to contextualize
    the asymmetry. A large EN-favoring fluency gap that tracks peak asymmetry supports the pivot read."""
    def _agg(texts):
        lps, ntok = [], 0
        for t in texts:
            lp, n = _mean_token_logprob(model_handle, t)
            if n > 0 and np.isfinite(lp):
                lps.append(lp * n)
                ntok += n
        if ntok == 0:
            return {"mean_logprob": float("nan"), "perplexity": float("nan"), "n_tokens": 0}
        mean_lp = sum(lps) / ntok
        return {"mean_logprob": float(mean_lp), "perplexity": float(np.exp(-mean_lp)),
                "n_tokens": int(ntok)}

    en, zh = _agg(texts_en), _agg(texts_zh)
    return {"en": en, "zh": zh,
            "logprob_gap_en_minus_zh": float(en["mean_logprob"] - zh["mean_logprob"])}


def run_pivot(tensor_en, tensor_zh, layers, index, geometry: str, n_period: int,
              model_handle=None, texts_en=None, texts_zh=None) -> dict:
    """The full §4 output: asymmetry-vs-layer curve + (optional) fluency contextualization +
    a one-line interpretation note."""
    curve = asymmetry_curve(tensor_en, tensor_zh, layers, index, geometry, n_period)
    peak = max(curve, key=lambda r: abs(r["asymmetry"])) if curve else None
    fluency = None
    if model_handle is not None and texts_en and texts_zh:
        fluency = fluency_per_language(model_handle, texts_en, texts_zh)

    note = "insufficient data"
    if peak is not None:
        if abs(peak["asymmetry"]) < 0.1:
            note = ("near-zero asymmetry — 'shared by symmetry' (Karkada/Platonic); EN→ZH and ZH→EN "
                    "transfer comparably.")
        else:
            direction = "EN-favoring (English-pivot signature, Wendler)" if peak["asymmetry"] > 0 \
                else "ZH-favoring (unexpected; investigate)"
            note = (f"peak |asymmetry|={abs(peak['asymmetry']):.3f} at layer {peak['layer']}, "
                    f"{direction}.")
            if fluency is not None and np.isfinite(fluency["logprob_gap_en_minus_zh"]):
                note += (f" Per-language fluency gap (EN−ZH mean logprob)="
                         f"{fluency['logprob_gap_en_minus_zh']:.3f}.")
    return {"curve": curve, "peak": peak, "fluency": fluency, "interpretation": note}
