"""diagnose._verdict — elicitation-confirmation threshold logic."""

from src import diagnose


def _acc(raw=None, alt=None, chat=None):
    out = {}
    for mode, val in (("raw_baseline", raw), ("alt_phrasing", alt), ("chat_template", chat)):
        if val is not None:
            out[(mode, "tomorrow")] = val
            out[(mode, "yesterday")] = val
    return out


def test_confirmed_when_chat_recovers():
    v = diagnose._verdict(_acc(raw=0.36, alt=0.57, chat=1.0))
    assert v.startswith("ELICITATION CONFIRMED")


def test_partial_when_helps_but_below_bar():
    v = diagnose._verdict(_acc(raw=0.30, alt=0.55))  # +0.25 but <0.80, no chat
    assert v.startswith("PARTIAL")


def test_not_explained_when_no_improvement():
    v = diagnose._verdict(_acc(raw=0.36, alt=0.38, chat=0.40))
    assert v.startswith("NOT EXPLAINED")
