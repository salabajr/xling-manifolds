"""tokenization.py — position resolution + multi-token span handling (handoff §11.4)."""

import pytest

from src import tokenization as tk


def test_render_prompt_span():
    prompt, c0, c1 = tk.render_prompt("Today is {value}.", "Monday")
    assert prompt == "Today is Monday."
    assert prompt[c0:c1] == "Monday"


def test_resolve_positions_english_single_token(mock_handle):
    pos = tk.resolve_positions(mock_handle, "Today is {value}.", "Monday")
    # mock: ["Today"," is"," Monday","."] -> value span is the " Monday" token; readout = "."
    assert pos["value_n_tokens"] == 1
    assert pos["last_concept"] == pos["span_end"] - 1
    assert pos["readout"] == pos["span_end"]  # first token after the span
    assert pos["readout"] is not None


def test_resolve_positions_chinese_multitoken_span(mock_handle):
    # mock tokenizes CJK per char -> 星期一 is a 3-token span; readout = the token after it (。)
    pos = tk.resolve_positions(mock_handle, "今天是{value}。", "星期一")
    assert pos["value_n_tokens"] == 3
    assert pos["span_end"] - pos["span_start"] == 3
    assert pos["readout"] == pos["span_end"]
    # the readout token must be OUTSIDE the concept span (the whole point of §5)
    assert pos["readout"] not in pos["span_indices"]


def test_position_index_kinds(mock_handle):
    pos = tk.resolve_positions(mock_handle, "今天是{value}。", "星期三")
    assert tk.position_index(pos, "readout") == pos["readout"]
    assert tk.position_index(pos, "last_concept") == pos["last_concept"]
    assert tk.position_index(pos, "span_mean") == pos["span_indices"]
    with pytest.raises(ValueError):
        tk.position_index(pos, "bogus")


def test_verify_concept_tokenizations_fills_tok(mock_handle, tiny_registry, templates_en, templates_zh):
    reg = tk.verify_concept_tokenizations(
        mock_handle, tiny_registry, {"en": templates_en, "zh": templates_zh}
    )
    for v in reg.values:
        assert v.tok["en"]["n"] >= 1
        assert v.tok["zh"]["n"] == 3  # 星期X is 3 mock tokens
        assert "ids" in v.tok["en"] and "strs" in v.tok["zh"]


def test_load_templates_skips_comments(tmp_path):
    p = tmp_path / "t.txt"
    p.write_text("# header\nToday is {value}.\n# BT: comment\n\n{value} is nice.\n", encoding="utf-8")
    tmpls = tk.load_templates(p)
    assert tmpls == ["Today is {value}.", "{value} is nice."]


def test_load_templates_rejects_multi_slot(tmp_path):
    p = tmp_path / "bad.txt"
    p.write_text("{value} and {value}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        tk.load_templates(p)
