"""models.py + extract.py — backend adapter, fp32 discipline, cache hit/miss (handoff §11.2/5/6)."""

import torch

from src import extract
from src import models
from src import tokenization as tk


def test_backend_resolution():
    assert models.resolve_backend("mock") == "mock"
    assert models.resolve_backend("Qwen/Qwen3-1.7B") == "transformer_lens"
    # explicit override wins
    assert models.resolve_backend("Qwen/Qwen3-1.7B", "nnsight") == "nnsight"


def test_mock_handle_shapes_and_fp32(mock_handle):
    caches = mock_handle.run_with_resid_cache(["Today is Monday."], layers=[0, 1, 2])
    assert len(caches) == 1
    cache = caches[0]
    assert set(cache.keys()) == {0, 1, 2}
    for t in cache.values():
        assert t.dtype == torch.float32
        assert t.shape[1] == mock_handle.d_model
    logits = mock_handle.get_logits("Today is Monday.")
    assert logits.dtype == torch.float32
    assert logits.shape == (mock_handle.d_vocab,)
    allpos = mock_handle.get_logits("Today is Monday.", all_positions=True)
    assert allpos.ndim == 2 and allpos.shape[1] == mock_handle.d_vocab


def test_encode_offsets_align_to_text(mock_handle):
    enc = mock_handle.encode_with_offsets("今天是星期一。")
    for tok_str, off in zip(enc.strs, enc.offsets):
        if off is not None:
            assert "今天是星期一。"[off[0]:off[1]] == tok_str


def _mock_cfg(tmp_path):
    return {
        "seed": 0,
        "model": {"name": "mock", "backend": "mock", "dtype": "fp32", "device": "cpu",
                  "mock_n_layers": 4, "mock_d_model": 16},
        "paths": {"cache_dir": str(tmp_path / "cache"), "results_dir": str(tmp_path / "results")},
        "extraction": {"layers": "all", "position_kinds": ["readout"],
                       "primary_position": "readout", "max_templates_per_value": 2},
    }


def test_extract_shape_fp32_finite(mock_handle, tiny_registry, templates_en):
    res = extract.extract_concept_activations(
        mock_handle, tiny_registry, "en", layers=[0, 1, 2, 3],
        position_kind="readout", templates=templates_en,
    )
    t = res["tensor"]
    assert t.shape == (2, 4, mock_handle.d_model)  # (n_values, n_layers, d_model)
    assert t.dtype == torch.float32
    assert torch.isfinite(t).all()


def test_cache_hit_then_miss(tmp_path, mock_handle, tiny_registry, templates_en):
    cfg = _mock_cfg(tmp_path)
    layers = mock_handle.all_layer_indices()
    first = extract.load_or_extract(mock_handle, cfg, tiny_registry, "en", "readout", layers, templates_en)
    assert first["cache_hit"] is False
    second = extract.load_or_extract(mock_handle, cfg, tiny_registry, "en", "readout", layers, templates_en)
    assert second["cache_hit"] is True
    # changing the config changes the run_id -> cache miss again
    cfg2 = dict(cfg); cfg2["seed"] = 999
    third = extract.load_or_extract(mock_handle, cfg2, tiny_registry, "en", "readout", layers, templates_en)
    assert third["cache_hit"] is False
