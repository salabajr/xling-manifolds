"""Pytest fixtures. All tests use the offline `mock` backend or pure functions — no GPU/network."""

import pathlib
import sys

import pytest

# Ensure the repo root is importable as `src` regardless of pytest's cwd.
ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import models  # noqa: E402
from src import tokenization as tk  # noqa: E402


@pytest.fixture
def mock_handle():
    return models.MockHandle(mock_n_layers=4, mock_d_model=16, seed=0)


@pytest.fixture
def tiny_registry():
    return tk.Registry(
        concept="days",
        geometry="circle",
        values=[
            tk.ConceptValue(id="mon", index=0, en="Monday", zh="星期一", zh_variant="周一"),
            tk.ConceptValue(id="tue", index=1, en="Tuesday", zh="星期二", zh_variant="周二"),
        ],
        readout_tokens={"en": ["Monday", "Tuesday"], "zh": ["星期一", "星期二"]},
        source_path=ROOT / "concepts" / "days.yaml",
    )


@pytest.fixture
def templates_en():
    return ["Today is {value}.", "The meeting is on {value} this week."]


@pytest.fixture
def templates_zh():
    return ["今天是{value}。", "会议在{value}举行。"]
