"""metrics.py — fp32 logit/log-prob utilities (handoff §11.7)."""

import torch

from src import metrics


def test_logit_diff_of_token_with_itself_is_zero():
    v = torch.tensor([0.3, -1.0, 2.5, 0.0])
    assert metrics.logit_diff_from_vec(v, 2, 2) == 0.0


def test_logit_diff_sign_and_value():
    v = torch.tensor([1.0, 4.0, -2.0])
    assert metrics.logit_diff_from_vec(v, 1, 0) == 3.0
    assert metrics.logit_diff_from_vec(v, 0, 1) == -3.0


def test_normalized_logit_diff_runs_and_scales():
    v = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    out = metrics.normalized_logit_diff_from_vec(v, [0, 1, 2, 3, 4], 4, 0)
    assert out > 0 and abs(out) < float("inf")


def test_normalized_logit_diff_zero_std_is_zero():
    v = torch.tensor([2.0, 2.0, 2.0])
    assert metrics.normalized_logit_diff_from_vec(v, [0, 1, 2], 0, 1) == 0.0


def test_log_softmax_is_fp32_and_normalized():
    logits = torch.tensor([0.1, 0.2, 0.3], dtype=torch.bfloat16)
    lp = metrics.log_softmax_fp32(logits)
    assert lp.dtype == torch.float32
    assert torch.isclose(lp.exp().sum(), torch.tensor(1.0), atol=1e-5)


def test_handle_logit_difference_self_zero(mock_handle):
    assert metrics.logit_difference(mock_handle, "Today is", "Monday", "Monday") == 0.0


def test_sequence_logprob_counts_multitoken_chinese(mock_handle):
    # mock tokenizes CJK per char -> 星期一 is 3 continuation tokens
    out = metrics.sequence_logprob(mock_handle, "今天是", "星期一")
    assert out["n_tokens"] == 3
    assert out["sum"] <= 0.0  # sum of log-probs is non-positive
    assert len(out["per_token"]) == 3


def test_closed_set_accuracy_structure(mock_handle):
    cands = [" Monday", " Tuesday", " Wednesday"]
    res = metrics.closed_set_accuracy(mock_handle, "Today is", cands, " Monday", k=1)
    assert set(t for t, _ in res["ranking"]) == set(cands)
    assert isinstance(res["hit"], bool)
    assert 0 <= res["rank"] < len(cands)
    # margin is correct-minus-best-other in the same (log-prob) units
    assert abs(res["margin"]) < float("inf")
