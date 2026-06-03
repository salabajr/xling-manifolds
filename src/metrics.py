"""Logit / log-prob utilities (handoff §8). **fp32 throughout.**

SCORING CONVENTION (used everywhere; pre-registered in preregistration.md)
-------------------------------------------------------------------------
Multi-token targets are scored by the **sum of log-probs over the target's tokens**
(teacher-forced continuation), NOT by the first token.

*Why not first-token?* The Qwen tokenizer splits the Chinese day words ``星期一/星期二/…`` into
``['星期', '一']`` etc. — they **all share their first token ``星期``** and differ only at the 2nd
token. First-token scoring would rank them identically. Years are per-digit (``1985`` → ``1,9,8,5``)
and also multi-token. Sum-of-log-probs handles both and is language-symmetric. (Verified on the real
tokenizer; see docs/verified_dependencies.md.)

The continuation is located by **character offset** (robust to byte-level-BPE boundary merges): the
continuation occupies characters ``[len(prompt):]`` of ``prompt+continuation``; a target token at
sequence index ``p`` is scored from the logits at position ``p-1`` (next-token prediction).

Two families of functions:

* **pure-tensor cores** (``*_from_vec``) operate on a logits vector and are unit-testable with no
  model (e.g. logit-diff of a token with itself is exactly 0);
* **model-handle functions** take a :class:`~src.models.ModelHandle` + prompt and run forwards.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import torch


# =============================================================================================
# Pure-tensor cores (no model needed; fp32)
# =============================================================================================
def to_fp32(logits: torch.Tensor) -> torch.Tensor:
    return logits.float()


def log_softmax_fp32(logits: torch.Tensor) -> torch.Tensor:
    """log-softmax computed in fp32 (cast first — Qwen's head is bf16)."""
    return torch.log_softmax(logits.float(), dim=-1)


def logit_diff_from_vec(logits_vec: torch.Tensor, id_a: int, id_b: int) -> float:
    """``logit[a] - logit[b]`` from a 1-D logits vector, fp32. Diff with itself is 0."""
    v = logits_vec.float()
    return float(v[id_a] - v[id_b])


def normalized_logit_diff_from_vec(
    logits_vec: torch.Tensor, vocab_ids: Sequence[int], id_a: int, id_b: int
) -> float:
    """``(logit[a]-logit[b]) / std(logits over the concept vocab)`` (handoff §8 / plan Concern #5).

    Normalizing by the per-language spread of logits over the *concept vocabulary* removes the
    per-language token-entropy artifact (different languages have different baseline logit scales).
    """
    v = logits_vec.float()
    sub = v[list(vocab_ids)]
    std = float(sub.std(unbiased=False))
    raw = float(v[id_a] - v[id_b])
    if std == 0.0:
        return 0.0
    return raw / std


# =============================================================================================
# Model-handle functions
# =============================================================================================
def target_logits(model_handle, prompt: str, target_tokens: Sequence[str]) -> dict[str, float]:
    """Final-position logit of the **first token** of each target string (fp32 dict).

    NOTE: this is a first-token view, useful for the §8 logit-diff tool and unit tests. The sanity
    gate ranks full targets with :func:`score_targets` (sum-of-log-probs) instead.
    """
    logits = model_handle.get_logits(prompt, all_positions=False).float()  # [vocab]
    out = {}
    for t in target_tokens:
        ids = model_handle.target_token_ids(t)
        out[t] = float(logits[ids[0]]) if ids else float("nan")
    return out


def logit_difference(model_handle, prompt: str, token_a: str, token_b: str) -> float:
    """First-token logit difference ``logit(a) - logit(b)`` at the final position, fp32.

    ``logit_difference(h, p, x, x) == 0`` for any ``x`` (used in unit tests)."""
    logits = model_handle.get_logits(prompt, all_positions=False).float()
    ia = model_handle.target_token_ids(token_a)[0]
    ib = model_handle.target_token_ids(token_b)[0]
    return logit_diff_from_vec(logits, ia, ib)


def normalized_logit_difference(
    model_handle, prompt: str, target_vocab: Sequence[str], token_a: str, token_b: str
) -> float:
    """First-token normalized logit difference over a concept vocabulary (handoff §8)."""
    logits = model_handle.get_logits(prompt, all_positions=False).float()
    vocab_ids = [model_handle.target_token_ids(t)[0] for t in target_vocab]
    ia = model_handle.target_token_ids(token_a)[0]
    ib = model_handle.target_token_ids(token_b)[0]
    return normalized_logit_diff_from_vec(logits, vocab_ids, ia, ib)


def sequence_logprob(model_handle, prompt: str, continuation: str) -> dict:
    """Teacher-forced log-prob of ``continuation`` following ``prompt`` (the primary convention).

    Returns ``{"sum": float, "mean": float, "n_tokens": int, "token_ids": [...], "per_token": [...]}``.
    fp32 throughout. The continuation tokens are located by char offset, so this is correct even
    when BPE merges across the prompt/continuation boundary.
    """
    full = prompt + continuation
    enc = model_handle.encode_with_offsets(full)
    ids = enc.ids
    plen = len(prompt)
    # Continuation token positions: any token whose char span EXTENDS PAST the prompt boundary
    # (off[1] > plen), not merely starts at/after it. This correctly includes a first token that
    # absorbs the boundary char — the common byte-level-BPE case when the prompt ends in a space
    # (e.g. prompt "... is " + " Tuesday" -> the " Tuesday" token spans (plen-1, ...)). A token
    # fully inside the prompt has off[1] <= plen and is excluded.
    cont_pos = [
        p for p, off in enumerate(enc.offsets) if (off is not None and off[1] > plen)
    ]
    if not cont_pos:
        raise ValueError(
            f"No continuation tokens found for prompt={prompt!r} continuation={continuation!r}"
        )
    logits = model_handle.get_logits_for_ids(ids, all_positions=True).float()  # [seq, vocab]
    logprobs = []
    for p in cont_pos:
        if p == 0:  # would have no preceding context to predict from
            raise ValueError("Continuation token at position 0 has no predicting logits.")
        lp = torch.log_softmax(logits[p - 1], dim=-1)[ids[p]]
        logprobs.append(float(lp))
    total = float(sum(logprobs))
    return {
        "sum": total,
        "mean": total / len(logprobs),
        "n_tokens": len(logprobs),
        "token_ids": [ids[p] for p in cont_pos],
        "per_token": logprobs,
    }


def score_targets(
    model_handle, prompt: str, targets: Sequence[str], length_normalize: bool = False
) -> dict[str, dict]:
    """Score each target's continuation (sum-of-log-probs). Returns ``{target: sequence_logprob(...)}``.

    ``length_normalize`` only affects which field downstream ranking reads (``mean`` vs ``sum``);
    both are always returned.
    """
    return {t: sequence_logprob(model_handle, prompt, t) for t in targets}


def rank_targets(
    model_handle, prompt: str, targets: Sequence[str], length_normalize: bool = False
) -> list[tuple[str, float]]:
    """Targets ranked best-first by continuation score (``sum`` by default, ``mean`` if normalized)."""
    scores = score_targets(model_handle, prompt, targets)
    key = "mean" if length_normalize else "sum"
    return sorted(((t, s[key]) for t, s in scores.items()), key=lambda kv: kv[1], reverse=True)


def closed_set_accuracy(
    model_handle,
    prompt: str,
    targets: Sequence[str],
    correct: str,
    k: int = 1,
    length_normalize: bool = False,
) -> dict:
    """Rank ``targets`` by continuation score; is ``correct`` in the top-``k``?

    Returns ``{"hit": bool, "rank": int, "ranking": [(target, score), ...],
    "score_correct": float, "score_best_other": float, "margin": float}``. ``margin`` is the
    correct-vs-best-distractor gap (the "logit diff" analogue for multi-token targets)."""
    ranking = rank_targets(model_handle, prompt, targets, length_normalize=length_normalize)
    order = [t for t, _ in ranking]
    rank = order.index(correct)
    score_map = dict(ranking)
    others = [s for t, s in ranking if t != correct]
    best_other = max(others) if others else float("-inf")
    return {
        "hit": rank < k,
        "rank": rank,
        "ranking": ranking,
        "score_correct": score_map[correct],
        "score_best_other": best_other,
        "margin": score_map[correct] - best_other,
    }


def steering_effect(logits_unsteered, logits_steered, vocab_ids, id_toward, id_from) -> dict:
    """Phase-2 steering metric (pure-tensor, fp32). Did injecting the steering vector shift the
    target-language prediction TOWARD ``id_toward`` (and away from ``id_from``)?

    Returns the **normalized** logit-diff shift (primary), the raw shift (transparency), and an
    accuracy-shift flag (did argmax over the concept vocab move toward ``id_toward``). Normalized by the
    std of logits over the concept ``vocab_ids`` (per-language calibration), so EN/ZH effects compare."""
    lu = to_fp32(logits_unsteered)
    ls = to_fp32(logits_steered)
    nd_u = normalized_logit_diff_from_vec(lu, vocab_ids, id_toward, id_from)
    nd_s = normalized_logit_diff_from_vec(ls, vocab_ids, id_toward, id_from)
    raw_u = logit_diff_from_vec(lu, id_toward, id_from)
    raw_s = logit_diff_from_vec(ls, id_toward, id_from)
    vocab = list(vocab_ids)
    arg_u = vocab[int(torch.argmax(lu[vocab]))]
    arg_s = vocab[int(torch.argmax(ls[vocab]))]
    return {
        "norm_shift": float(nd_s - nd_u),        # PRIMARY: positive = steered toward `toward`
        "raw_shift": float(raw_s - raw_u),
        "norm_unsteered": float(nd_u), "norm_steered": float(nd_s),
        "argmax_unsteered": arg_u, "argmax_steered": arg_s,
        "moved_to_toward": bool(arg_s == id_toward and arg_u != id_toward),
    }


def offtarget_preservation(logits_unsteered, logits_steered, concept_ids) -> dict:
    """Lightweight 'did steering break the model?' check (handoff §6.4). Returns the next-token-
    distribution KL(steered ‖ unsteered) over the FULL vocab (large ⇒ big disruption) and whether the
    top NON-concept token is preserved (a steering 'effect' that flips/destroys off-target tokens or
    collapses the distribution is degradation, not steering success)."""
    lu = to_fp32(logits_unsteered)
    ls = to_fp32(logits_steered)
    pu = torch.softmax(lu, dim=-1)
    ps = torch.softmax(ls, dim=-1)
    kl = float((ps * (torch.log(ps + 1e-12) - torch.log(pu + 1e-12))).sum())
    mask = torch.ones_like(lu, dtype=torch.bool)
    for i in concept_ids:
        mask[i] = False
    nz = torch.nonzero(mask).squeeze(-1)
    top_u = int(nz[torch.argmax(lu[mask])])
    top_s = int(nz[torch.argmax(ls[mask])])
    return {"kl_steered_vs_unsteered": kl, "offtarget_top1_preserved": bool(top_u == top_s)}


def top_k_accuracy(model_handle, prompt: str, correct_token: str, k: int = 1) -> bool:
    """Secondary sanity metric (handoff §8): is the first token of ``correct_token`` in the global
    top-``k`` of the final-position distribution? (Open-vocabulary, unlike :func:`closed_set_accuracy`.)
    """
    logits = model_handle.get_logits(prompt, all_positions=False).float()
    correct_id = model_handle.target_token_ids(correct_token)[0]
    topk = torch.topk(logits, k).indices.tolist()
    return correct_id in topk
