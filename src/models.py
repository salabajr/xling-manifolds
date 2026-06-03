"""Backend-agnostic model + hooks (handoff §4).

The rest of the codebase NEVER imports ``transformer_lens`` or ``nnsight`` directly — it asks
:func:`load_model` for a :class:`ModelHandle` and uses the uniform interface below. This keeps call
sites decoupled from the backend so later phases can switch models (Qwen2.5-7B, Qwen3-8B/14B) with
a config edit, not a code edit.

Three backends, same interface:

* ``transformer_lens`` — primary path for TL-supported Qwen dense models (Qwen3-1.7B, Qwen2.5-1.5B/3B).
* ``nnsight`` — fallback for models TL doesn't support (e.g. ``Qwen/Qwen3-1.7B-Base``). Implemented
  against the verified 0.6/0.7 API; not exercised in the Phase 0 dev run (TL covers Qwen3-1.7B).
* ``mock`` — a tiny deterministic in-memory model + tokenizer for offline tests (no downloads/GPU).
  Predictions are meaningless; it exists to exercise the plumbing (shapes/dtypes/positions/cache).

NUMERICS (handoff §1, non-negotiable): weights load in the configured ``dtype`` (bf16 on GPU), but
**every residual activation and logit tensor this module returns is cast to fp32 on CPU** before it
leaves the handle. The LM head is small/bf16 on Qwen and tiny differences vanish otherwise.

Tokenization is owned here so that position resolution (tokenization.py) and the forward pass use
the *exact same* token ids. ``encode_with_offsets`` returns ids + per-token char offsets; special
tokens (an optional prepended BOS) carry ``None`` offsets.
"""

from __future__ import annotations

import dataclasses
from typing import Optional, Sequence

from .utils import get_logger

log = get_logger("models")


# ---------------------------------------------------------------------------------------------
# dtype handling
# ---------------------------------------------------------------------------------------------
def _torch_dtype(name: str):
    import torch

    table = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "half": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
        "float": torch.float32,
    }
    key = str(name).lower()
    if key not in table:
        raise ValueError(f"Unknown dtype {name!r}; expected one of {sorted(table)}")
    return table[key]


@dataclasses.dataclass
class Encoding:
    """A tokenization of one string, aligned to the original characters.

    ``offsets[i]`` is ``(char_start, char_end)`` for token ``i`` in the *original text*, or ``None``
    for a special token (e.g. a prepended BOS). These offsets are what tokenization.py uses to map
    the ``{value}`` slot to a token span — robust to byte-level-BPE boundary merges.
    """

    ids: list[int]
    strs: list[str]
    offsets: list[Optional[tuple[int, int]]]

    def __len__(self) -> int:
        return len(self.ids)


# ---------------------------------------------------------------------------------------------
# Abstract interface
# ---------------------------------------------------------------------------------------------
class ModelHandle:
    """Uniform interface over a runnable, hookable language model.

    Subclasses implement :meth:`_build`, :meth:`_forward_ids`, :meth:`encode_with_offsets`,
    :meth:`target_token_ids`, :meth:`decode`, and set ``_n_layers``/``_d_model``/``_d_vocab``.
    """

    def __init__(self, name: str, revision: str | None, dtype: str, device: str,
                 prepend_bos: bool = False, **kwargs):
        self.name = name
        self.revision = revision
        self.dtype = dtype
        self.device = device
        self.prepend_bos = bool(prepend_bos)
        self.backend = "abstract"
        self._n_layers: int = 0
        self._d_model: int = 0
        self._d_vocab: int = 0
        self._extra = kwargs

    # -- introspection ------------------------------------------------------------------------
    @property
    def n_layers(self) -> int:
        return self._n_layers

    @property
    def d_model(self) -> int:
        return self._d_model

    @property
    def d_vocab(self) -> int:
        return self._d_vocab

    def all_layer_indices(self) -> list[int]:
        return list(range(self._n_layers))

    def resid_hook_name(self, layer: int) -> str:
        """Residual-stream hook-point name (TransformerLens convention: post-block residual)."""
        return f"blocks.{layer}.hook_resid_post"

    def meta(self) -> dict:
        return {
            "name": self.name,
            "revision": self.revision,
            "backend": self.backend,
            "dtype": self.dtype,
            "device": self.device,
            "prepend_bos": self.prepend_bos,
            "n_layers": self.n_layers,
            "d_model": self.d_model,
            "d_vocab": self.d_vocab,
        }

    # -- tokenization (subclass-provided) -----------------------------------------------------
    def encode_with_offsets(self, text: str) -> Encoding:  # pragma: no cover - abstract
        raise NotImplementedError

    def target_token_ids(self, text: str) -> list[int]:  # pragma: no cover - abstract
        """Token ids for a *target string*, with NO special tokens / NO prepended BOS."""
        raise NotImplementedError

    def decode(self, ids: Sequence[int]) -> str:  # pragma: no cover - abstract
        raise NotImplementedError

    def tokenize(self, text: str) -> list[int]:
        return self.encode_with_offsets(text).ids

    def to_str_tokens(self, text: str) -> list[str]:
        return self.encode_with_offsets(text).strs

    # -- forward (subclass-provided) ----------------------------------------------------------
    def _forward_ids(self, ids: Sequence[int], layers: Sequence[int], want_logits: bool) -> dict:
        """Run one sequence. Return ``{"resid": {layer: Tensor[seq, d] fp32 cpu}, "logits":
        Tensor[seq, vocab] fp32 cpu | None}``."""
        raise NotImplementedError  # pragma: no cover - abstract

    # -- public forward helpers (shared) ------------------------------------------------------
    def run_with_resid_cache(self, prompts: Sequence[str], layers: Optional[Sequence[int]] = None):
        """Residual-stream activations per prompt at the requested layers.

        Returns a list (one per prompt) of ``{layer: Tensor[seq, d_model]}`` in fp32 on CPU.
        Position selection (readout / last-concept / span-mean) is done by the caller
        (extract.py) using tokenization.py's resolved positions, so this stays minimal.
        """
        import torch

        layers = list(self.all_layer_indices() if layers is None else layers)
        out = []
        for p in prompts:
            ids = self.encode_with_offsets(p).ids
            fwd = self._forward_ids(ids, layers=layers, want_logits=False)
            # Enforce the fp32-output contract at the adapter boundary (handoff §1) so any
            # future backend that violates it fails loudly here, not silently in metrics/extract.
            for l, t in fwd["resid"].items():
                assert t.dtype == torch.float32, f"backend {self.backend} returned {t.dtype} resid"
            out.append(fwd["resid"])
        return out

    def get_logits(self, prompt: str, all_positions: bool = False):
        """Final-position (or all-position) logits, fp32. ``all_positions`` -> ``[seq, vocab]``."""
        ids = self.encode_with_offsets(prompt).ids
        return self.get_logits_for_ids(ids, all_positions=all_positions)

    def get_logits_for_ids(self, ids: Sequence[int], all_positions: bool = False):
        import torch

        fwd = self._forward_ids(ids, layers=[], want_logits=True)
        logits = fwd["logits"]  # [seq, vocab] fp32 cpu
        assert logits is not None and logits.dtype == torch.float32, (
            f"backend {self.backend} returned non-fp32 logits"
        )
        return logits if all_positions else logits[-1]

    # -- steering (Phase 2 additive + Phase 3 spherical; backend-specific _forward_ids_steered) -------
    def run_with_steering(self, prompt: str, steering_vector, layer: int, coefficient: float,
                          position_spec: str = "all", steer_n_prompt: int | None = None,
                          all_positions: bool = False, method: str = "additive"):
        """Steer the residual stream at block ``layer`` during the forward pass on ``prompt``; return
        fp32 logits (final position, or all).

        ``method``: ``"additive"`` (Phase 2 / ActAdd) adds ``coefficient * steering_vector``;
        ``"spherical"`` (Phase 3) ROTATES the activation toward ``steering_vector`` by angle
        ``coefficient`` radians, PRESERVING norm (src/spherical.py). For spherical, ``steering_vector``
        is the target DIRECTION and ``coefficient`` is the rotation ANGLE.

        Position control: ``steer_n_prompt`` (if given) injects ONLY at the first N token positions —
        steer a prompt while scoring a teacher-forced continuation WITHOUT contaminating the answer
        tokens. Otherwise ``position_spec`` ∈ {"all", "last"}. **Logits cast to fp32** before return."""
        import torch

        ids = self.encode_with_offsets(prompt).ids
        positions = (slice(0, int(steer_n_prompt)) if steer_n_prompt is not None
                     else self._steer_positions(len(ids), position_spec))
        logits = self._forward_ids_steered(ids, steering_vector, int(layer), float(coefficient),
                                            positions, method)
        assert logits.dtype == torch.float32, f"backend {self.backend} steered logits not fp32"
        return logits if all_positions else logits[-1]

    @staticmethod
    def _apply_steer(act, vec, coefficient, method):
        """Steering transform on an activation slice ``act`` ([..., d], model dtype). additive: ``act +
        c·vec``; spherical: norm-preserving **Slerp** of each row a FRACTION ``c`` ∈ [0,1] toward ``vec``
        (You et al. exact form — see src/spherical.py). c=0 → unchanged; c=1 → onto the target direction.

        ``vec`` may be ``[d]`` (one direction, broadcast over all rows) OR shaped to broadcast against
        ``act`` (e.g. ``[B,1,d]`` for a per-batch-element vector — the batched/multivec path). Norm is
        taken over the LAST dim so both cases work."""
        import torch

        v = torch.as_tensor(vec, dtype=act.dtype, device=act.device)
        if method == "additive":
            return act + coefficient * v
        if method == "spherical":
            eps = 1e-6
            mu = v / (v.norm(dim=-1, keepdim=True) + eps)   # per-(row/batch) unit direction
            norms = act.norm(dim=-1, keepdim=True)
            U = act / norms.clamp_min(eps)
            d = (U * mu).sum(-1, keepdim=True).clamp(-1.0 + eps, 1.0 - eps)
            theta = torch.arccos(d)
            s = torch.sin(theta).clamp_min(eps)
            co = torch.sin((1.0 - coefficient) * theta) / s
            ct = torch.sin(coefficient * theta) / s
            out = norms * (co * U + ct * mu)                       # ‖out‖ == ‖act‖ (norm preserved)
            return torch.where((norms <= eps) | (torch.sin(theta) <= eps), act, out)
        raise ValueError(f"unknown steering method {method!r}")

    def _forward_ids_steered(self, ids, steering_vector, layer, coefficient, positions, method="additive"):
        raise NotImplementedError(f"{self.backend} backend does not implement steering")  # pragma: no cover

    def run_with_steering_multivec(self, text: str, vectors, layer: int, coefficient: float,
                                   method: str = "additive", steer_n_prompt: int | None = None):
        """BATCHED steering: run B copies of the SAME ``text`` (same tokens → no padding) each steered
        with a DIFFERENT vector ``vectors[b]`` at the first ``steer_n_prompt`` positions. Returns fp32
        logits ``[B, seq, vocab]``. This collapses the random-norm control's B null draws (the ~94%
        cost) into ONE forward — the main Phase-3 speedup."""
        import torch

        ids = self.encode_with_offsets(text).ids
        n_prompt = int(steer_n_prompt) if steer_n_prompt is not None else len(ids)
        logits = self._forward_ids_steered_multivec(ids, vectors, int(layer), float(coefficient),
                                                    n_prompt, method)
        assert logits.dtype == torch.float32
        return logits  # [B, seq, vocab]

    def _forward_ids_steered_multivec(self, ids, vectors, layer, coefficient, n_prompt, method):
        raise NotImplementedError(f"{self.backend} backend: no batched steering")  # pragma: no cover

    @staticmethod
    def _steer_positions(seq_len: int, position_spec: str):
        if position_spec == "all":
            return slice(0, seq_len)
        if position_spec == "last":
            return slice(seq_len - 1, seq_len)
        raise ValueError(f"unknown position_spec {position_spec!r}")


# ---------------------------------------------------------------------------------------------
# Shared HF-tokenizer behavior (TransformerLens + nnsight both wrap a HF fast tokenizer)
# ---------------------------------------------------------------------------------------------
class _HFTokenizerMixin:
    _hf_tok = None  # set by subclass

    def encode_with_offsets(self, text: str) -> Encoding:
        enc = self._hf_tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = list(enc["input_ids"])
        offs: list[Optional[tuple[int, int]]] = [
            (int(a), int(b)) for (a, b) in enc["offset_mapping"]
        ]
        if self.prepend_bos and self._hf_tok.bos_token_id is not None:
            ids = [self._hf_tok.bos_token_id] + ids
            offs = [None] + offs
        strs = self._hf_tok.convert_ids_to_tokens(ids)
        return Encoding(ids=ids, strs=strs, offsets=offs)

    def target_token_ids(self, text: str) -> list[int]:
        return list(self._hf_tok(text, add_special_tokens=False)["input_ids"])

    def decode(self, ids: Sequence[int]) -> str:
        return self._hf_tok.decode(list(ids))


# ---------------------------------------------------------------------------------------------
# TransformerLens backend (primary)
# ---------------------------------------------------------------------------------------------
class TransformerLensHandle(_HFTokenizerMixin, ModelHandle):
    def __init__(self, name, revision, dtype, device, prepend_bos=False,
                 tl_process_weights: bool = False, n_ctx: int | None = None, **kwargs):
        super().__init__(name, revision, dtype, device, prepend_bos=prepend_bos, **kwargs)
        self.backend = "transformer_lens"
        self.tl_process_weights = tl_process_weights
        self.n_ctx = n_ctx
        self._build()

    def _build(self):
        import torch
        from transformer_lens import HookedTransformer

        td = _torch_dtype(self.dtype)
        extra = {}
        if self.n_ctx:
            extra["n_ctx"] = int(self.n_ctx)

        hf_model, hf_tok = None, None
        # Pin the revision by loading the HF model+tokenizer ourselves, then hand them to TL.
        # (TL's default loader would fetch `main`; explicit hf_model guarantees the pinned SHA.)
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            hf_tok = AutoTokenizer.from_pretrained(self.name, revision=self.revision, use_fast=True)
            hf_model = AutoModelForCausalLM.from_pretrained(
                self.name, revision=self.revision, torch_dtype=td
            )
        except Exception as e:  # pragma: no cover - network/version dependent
            log.warning("Could not pre-load pinned HF model (%s); TL will load `main`.", repr(e)[:160])
            hf_model, hf_tok = None, None

        loader = (
            HookedTransformer.from_pretrained
            if self.tl_process_weights
            else HookedTransformer.from_pretrained_no_processing
        )
        kw = dict(dtype=td, device=self.device, **extra)
        if hf_model is not None:
            kw.update(hf_model=hf_model, tokenizer=hf_tok)
        log.info("Loading %s via TransformerLens (%s, dtype=%s, device=%s)",
                 self.name, "processed" if self.tl_process_weights else "no_processing",
                 self.dtype, self.device)
        self.model = loader(self.name, **kw)
        self.model.eval()
        self._hf_tok = self.model.tokenizer
        self._n_layers = int(self.model.cfg.n_layers)
        self._d_model = int(self.model.cfg.d_model)
        self._d_vocab = int(self.model.cfg.d_vocab)

    def _forward_ids(self, ids, layers, want_logits):
        import torch

        tokens = torch.tensor([list(ids)], device=self.device)
        names = {self.resid_hook_name(int(l)) for l in layers}
        filt = (lambda n: n in names) if names else (lambda n: False)
        with torch.no_grad():
            logits, cache = self.model.run_with_cache(
                tokens, return_cache_object=True, names_filter=filt
            )
        resid = {}
        for l in layers:
            t = cache[self.resid_hook_name(int(l))]  # [1, seq, d]
            resid[int(l)] = t[0].float().cpu()
        logits_out = logits[0].float().cpu() if want_logits else None
        return {"resid": resid, "logits": logits_out}

    def _forward_ids_steered(self, ids, steering_vector, layer, coefficient, positions, method="additive"):
        import torch

        tokens = torch.tensor([list(ids)], device=self.device)
        name = self.resid_hook_name(int(layer))

        def _hook(act, hook):  # act: [batch, pos, d_model] in the model's compute dtype
            act[:, positions, :] = self._apply_steer(act[:, positions, :], steering_vector, coefficient, method)
            return act

        with torch.no_grad():
            logits = self.model.run_with_hooks(tokens, return_type="logits", fwd_hooks=[(name, _hook)])
        return logits[0].float().cpu()  # [seq, vocab] fp32

    def _forward_ids_steered_multivec(self, ids, vectors, layer, coefficient, n_prompt, method):
        import numpy as np
        import torch

        B = len(vectors)
        tokens = torch.tensor([list(ids)] * B, device=self.device)        # [B, seq] (identical rows)
        V = torch.as_tensor(np.stack([np.asarray(v, np.float32) for v in vectors]),
                            device=self.device).unsqueeze(1)              # [B, 1, d] per-element vector
        name = self.resid_hook_name(int(layer))
        sl = slice(0, int(n_prompt))

        def _hook(act, hook):  # act: [B, pos, d_model]
            act[:, sl, :] = self._apply_steer(act[:, sl, :], V, coefficient, method)
            return act

        with torch.no_grad():
            logits = self.model.run_with_hooks(tokens, return_type="logits", fwd_hooks=[(name, _hook)])
        return logits.float().cpu()  # [B, seq, vocab] fp32


# ---------------------------------------------------------------------------------------------
# nnsight backend (fallback)
# ---------------------------------------------------------------------------------------------
class NNsightHandle(_HFTokenizerMixin, ModelHandle):
    """Fallback for models TransformerLens does not support.

    Implemented against the verified nnsight 0.6/0.7 API (see docs/verified_dependencies.md):
    residual stream = ``model.model.layers[i].output[0]`` (the [0] de-tuples a HF decoder layer),
    logits = ``model.lm_head.output``. NOT run in the Phase 0 dev pipeline (TL covers Qwen3-1.7B);
    provided so ``Qwen/Qwen3-1.7B-Base`` and future models work by a config swap.
    """

    def __init__(self, name, revision, dtype, device, prepend_bos=False, n_ctx=None, **kwargs):
        super().__init__(name, revision, dtype, device, prepend_bos=prepend_bos, **kwargs)
        self.backend = "nnsight"
        self.n_ctx = n_ctx
        self._build()

    def _build(self):
        import torch
        from nnsight import LanguageModel

        if self.n_ctx:  # nnsight derives context length from the HF config; n_ctx is a no-op here
            log.warning("nnsight backend ignores n_ctx=%s (context length comes from the HF config).",
                        self.n_ctx)
        td = _torch_dtype(self.dtype)
        device_map = {"": self.device}
        log.info("Loading %s via nnsight (dtype=%s, device=%s)", self.name, self.dtype, self.device)
        self.model = LanguageModel(
            self.name, revision=self.revision, torch_dtype=td, device_map=device_map, dispatch=True
        )
        self._hf_tok = self.model.tokenizer
        cfg = self.model.config
        self._n_layers = int(cfg.num_hidden_layers)
        self._d_model = int(cfg.hidden_size)
        self._d_vocab = int(getattr(cfg, "vocab_size", self._hf_tok.vocab_size))

    def _layer_module(self, i: int):
        # Qwen/Llama HF tree mirrored by nnsight's Envoy: <lm>.model.layers[i]
        return self.model.model.layers[i]

    @staticmethod
    def _to_seq_d(obj):
        """Normalize a saved nnsight layer/lm_head output to ``[seq, feat]`` (drop batch).

        Robust to nnsight version differences: a HF decoder layer's ``.output`` may be a tuple
        ``(hidden_states, ...)`` OR (nnsight ≥0.7) the bare hidden-states tensor; and it carries a
        leading batch dim. We de-tuple if needed, cast fp32→cpu, then drop the (size-1) batch dim."""
        t = obj[0] if isinstance(obj, (tuple, list)) else obj
        t = t.detach().float().cpu()  # detach: nnsight traces keep grad, which breaks .numpy() downstream
        return t[0] if t.dim() == 3 else t  # [batch, seq, feat] -> [seq, feat]

    def _forward_ids(self, ids, layers, want_logits):
        import torch

        ids_t = torch.tensor([list(ids)], device=self.device)
        attn = torch.ones_like(ids_t)
        saved = {}
        with self.model.trace({"input_ids": ids_t, "attention_mask": attn}):
            for l in layers:
                saved[int(l)] = self._layer_module(int(l)).output.save()  # save WHOLE output
            logits_proxy = self.model.lm_head.output.save() if want_logits else None
        resid = {int(l): self._to_seq_d(saved[int(l)]) for l in layers}  # each -> [seq, d]
        logits_out = self._to_seq_d(logits_proxy) if want_logits else None  # -> [seq, vocab]
        return {"resid": resid, "logits": logits_out}

    def _forward_ids_steered(self, ids, steering_vector, layer, coefficient, positions, method="additive"):
        import torch

        ids_t = torch.tensor([list(ids)], device=self.device)
        attn = torch.ones_like(ids_t)
        with self.model.trace({"input_ids": ids_t, "attention_mask": attn}):
            h = self._layer_module(int(layer)).output[0]   # [batch, pos, d] (de-tupled)
            h[:, positions, :] = self._apply_steer(h[:, positions, :], steering_vector, coefficient, method)
            logits_proxy = self.model.lm_head.output.save()
        return self._to_seq_d(logits_proxy)  # [seq, vocab] fp32


# ---------------------------------------------------------------------------------------------
# Mock backend (offline tests; deterministic; no downloads/GPU)
# ---------------------------------------------------------------------------------------------
class _MockTokenizer:
    """Deterministic regex tokenizer mimicking the *structural* facts that matter for Phase 0:

    * Latin word runs are single tokens, absorbing a leading space (GPT-2-like) -> ``Monday`` is 1 token.
    * CJK characters are one token each -> ``星期一`` is 3 tokens (a real multi-token span to resolve).
    * Digits are one token each -> ``1985`` is 4 tokens (like Qwen's per-digit split).
    * Other non-space chars are single tokens.

    Token ids are a stable hash of the surface string. ``encode`` returns ids + char offsets.
    """

    import re as _re

    # CJK Unified Ideographs block U+3400..U+9FFF (covers 星/期/一 etc). \u escapes resolve
    # to literal chars before the regex sees them, giving a normal character-class range.
    _CJK = "㐀-鿿"
    _PATTERN = _re.compile(
        "\\s*[A-Za-z]+"               # latin word run (leading ws absorbed)
        "|\\s*[0-9]"                  # single digit
        "|\\s*[" + _CJK + "]"         # single CJK char
        "|\\s*[^\\sA-Za-z0-9" + _CJK + "]"  # single other char (e.g. CJK punctuation)
    )
    _VOCAB = 4096

    def __init__(self):
        self.bos_token_id = None

    def _id(self, surface: str) -> int:
        import zlib

        return 16 + (zlib.crc32(surface.encode("utf-8")) % (self._VOCAB - 16))

    def encode(self, text: str):
        ids, strs, offs = [], [], []
        for m in self._PATTERN.finditer(text):
            s = m.group(0)
            ids.append(self._id(s))
            strs.append(s)
            offs.append((m.start(), m.end()))
        return ids, strs, offs

    def decode(self, ids):
        # Not invertible (hashed); return a placeholder. Mock decode is only used in logs/reports.
        return "<mock:%d toks>" % len(list(ids))


class MockHandle(ModelHandle):
    def __init__(self, name="mock", revision="mock-v1", dtype="fp32", device="cpu",
                 prepend_bos=False, mock_n_layers=4, mock_d_model=32, seed=0, **kwargs):
        super().__init__(name, revision, dtype, device, prepend_bos=prepend_bos, **kwargs)
        self.backend = "mock"
        self._tok = _MockTokenizer()
        self._n_layers = int(mock_n_layers)
        self._d_model = int(mock_d_model)
        self._d_vocab = _MockTokenizer._VOCAB
        self._seed = int(seed)
        self._build()

    def _build(self):
        import torch

        g = torch.Generator().manual_seed(self._seed)
        self._E = torch.randn(self._d_vocab, self._d_model, generator=g) * 0.1  # token embeddings
        self._Wu = torch.randn(self._d_model, self._d_vocab, generator=g) * 0.1  # unembed

    def encode_with_offsets(self, text: str) -> Encoding:
        ids, strs, offs = self._tok.encode(text)
        offsets: list[Optional[tuple[int, int]]] = list(offs)
        if self.prepend_bos:  # mock has no real BOS, but honor the flag for symmetry
            ids = [0] + ids
            strs = ["<bos>"] + strs
            offsets = [None] + offsets
        return Encoding(ids=ids, strs=strs, offsets=offsets)

    def target_token_ids(self, text: str) -> list[int]:
        ids, _, _ = self._tok.encode(text)
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        return self._tok.decode(ids)

    def _forward_ids(self, ids, layers, want_logits):
        import torch

        ids_t = torch.tensor(list(ids), dtype=torch.long).clamp(0, self._d_vocab - 1)
        emb = self._E[ids_t]  # [seq, d]
        seq = emb.shape[0]
        pos = torch.arange(seq, dtype=torch.float32).unsqueeze(1) * 0.01
        # Causal prefix mixing (a cheap stand-in for attention): each position's activation depends
        # on the running mean of the prefix, so a readout token reflects the PRECEDING concept value
        # (otherwise every value sharing the same readout token, e.g. ".", would collapse to one point).
        ctx = torch.cumsum(emb, dim=0) / torch.arange(1, seq + 1, dtype=torch.float32).unsqueeze(1)
        resid = {}
        for l in layers:
            resid[int(l)] = (emb + 0.5 * ctx + pos + 0.05 * (int(l) + 1)).float().cpu()
        logits_out = None
        if want_logits:
            top = emb + 0.5 * ctx + pos + 0.05 * self._n_layers
            logits_out = (top @ self._Wu).float().cpu()  # [seq, vocab]
        return {"resid": resid, "logits": logits_out}

    def _forward_ids_steered(self, ids, steering_vector, layer, coefficient, positions, method="additive"):
        import torch

        ids_t = torch.tensor(list(ids), dtype=torch.long).clamp(0, self._d_vocab - 1)
        emb = self._E[ids_t]
        seq = emb.shape[0]
        pos = torch.arange(seq, dtype=torch.float32).unsqueeze(1) * 0.01
        ctx = torch.cumsum(emb, dim=0) / torch.arange(1, seq + 1, dtype=torch.float32).unsqueeze(1)
        top = emb + 0.5 * ctx + pos + 0.05 * self._n_layers  # [seq, d]
        top[positions, :] = self._apply_steer(top[positions, :], steering_vector, coefficient, method)
        return (top @ self._Wu).float().cpu()

    def _forward_ids_steered_multivec(self, ids, vectors, layer, coefficient, n_prompt, method):
        import numpy as np
        import torch

        ids_t = torch.tensor(list(ids), dtype=torch.long).clamp(0, self._d_vocab - 1)
        emb = self._E[ids_t]
        seq = emb.shape[0]
        pos = torch.arange(seq, dtype=torch.float32).unsqueeze(1) * 0.01
        ctx = torch.cumsum(emb, dim=0) / torch.arange(1, seq + 1, dtype=torch.float32).unsqueeze(1)
        top = emb + 0.5 * ctx + pos + 0.05 * self._n_layers  # [seq, d]
        B = len(vectors)
        topB = top.unsqueeze(0).repeat(B, 1, 1)              # [B, seq, d]
        V = torch.as_tensor(np.stack([np.asarray(v, np.float32) for v in vectors])).unsqueeze(1)  # [B,1,d]
        sl = slice(0, int(n_prompt))
        topB[:, sl, :] = self._apply_steer(topB[:, sl, :], V, coefficient, method)
        return (topB @ self._Wu).float().cpu()              # [B, seq, vocab]


# ---------------------------------------------------------------------------------------------
# Backend selection + loader
# ---------------------------------------------------------------------------------------------
def transformer_lens_supports(name: str) -> bool:
    """True if ``name`` is in TransformerLens's official model list / aliases."""
    try:
        from transformer_lens.loading_from_pretrained import (
            OFFICIAL_MODEL_NAMES,
            MODEL_ALIASES,
        )
    except Exception as e:  # pragma: no cover
        log.warning("Could not import TransformerLens model list (%s).", repr(e)[:120])
        return False
    if name in OFFICIAL_MODEL_NAMES:
        return True
    for aliases in MODEL_ALIASES.values():
        if name in aliases:
            return True
    return False


def resolve_backend(name: str, backend: str = "auto") -> str:
    backend = (backend or "auto").lower()
    if backend != "auto":
        return backend
    if name == "mock" or name.startswith("mock"):
        return "mock"
    return "transformer_lens" if transformer_lens_supports(name) else "nnsight"


class TokenizerOnlyHandle(_HFTokenizerMixin, ModelHandle):
    """Tokenizer + config only — NO weights loaded. For tokenization.py / the tokenization report,
    which need ``encode_with_offsets`` + token ids but never a forward pass. Loads in seconds and
    needs only the ~15 MB tokenizer files. ``_forward_ids`` raises (use a full handle to run)."""

    def __init__(self, name, revision, dtype="fp32", device="cpu", prepend_bos=False, **kwargs):
        super().__init__(name, revision, dtype, device, prepend_bos=prepend_bos, **kwargs)
        self.backend = "tokenizer_only"
        from transformers import AutoTokenizer, AutoConfig

        self._hf_tok = AutoTokenizer.from_pretrained(name, revision=revision, use_fast=True)
        try:
            cfg = AutoConfig.from_pretrained(name, revision=revision)
            self._n_layers = int(getattr(cfg, "num_hidden_layers", 0))
            self._d_model = int(getattr(cfg, "hidden_size", 0))
            self._d_vocab = int(getattr(cfg, "vocab_size", self._hf_tok.vocab_size))
        except Exception:  # pragma: no cover
            self._d_vocab = self._hf_tok.vocab_size

    def _forward_ids(self, ids, layers, want_logits):  # pragma: no cover
        raise RuntimeError("TokenizerOnlyHandle has no weights; load a full handle to run forwards.")


def load_tokenizer_handle(model_cfg: dict, seed: int = 0) -> ModelHandle:
    """A handle that can tokenize but not run forwards (cheap). ``mock`` returns a full MockHandle."""
    name = model_cfg["name"]
    backend = resolve_backend(name, model_cfg.get("backend", "auto"))
    if backend == "mock":
        return load_model(model_cfg, seed=seed)
    return TokenizerOnlyHandle(
        name=name,
        revision=model_cfg.get("revision"),
        dtype=model_cfg.get("dtype", "fp32"),
        device="cpu",
        prepend_bos=model_cfg.get("prepend_bos", False),
    )


def load_model(model_cfg: dict, seed: int = 0) -> ModelHandle:
    """Load a :class:`ModelHandle` from a config ``model`` block.

    Expected keys: ``name``, ``revision``, ``backend`` (auto|transformer_lens|nnsight|mock),
    ``dtype``, ``device``, ``prepend_bos``; optional ``tl_process_weights``, ``n_ctx``,
    ``mock_n_layers``, ``mock_d_model``.
    """
    name = model_cfg["name"]
    backend = resolve_backend(name, model_cfg.get("backend", "auto"))
    common = dict(
        name=name,
        revision=model_cfg.get("revision"),
        dtype=model_cfg.get("dtype", "bf16"),
        device=model_cfg.get("device", "cuda"),
        prepend_bos=model_cfg.get("prepend_bos", False),
        n_ctx=model_cfg.get("n_ctx"),
    )
    log.info("Resolved backend=%s for model=%s", backend, name)
    if backend == "mock":
        return MockHandle(
            name=name, revision=model_cfg.get("revision", "mock-v1"),
            dtype=model_cfg.get("dtype", "fp32"), device=model_cfg.get("device", "cpu"),
            prepend_bos=model_cfg.get("prepend_bos", False),
            mock_n_layers=model_cfg.get("mock_n_layers", 4),
            mock_d_model=model_cfg.get("mock_d_model", 32), seed=seed,
        )
    if backend == "transformer_lens":
        return TransformerLensHandle(tl_process_weights=model_cfg.get("tl_process_weights", False), **common)
    if backend == "nnsight":
        common.pop("n_ctx", None)
        return NNsightHandle(n_ctx=model_cfg.get("n_ctx"), **common)
    raise ValueError(f"Unknown backend {backend!r}")
