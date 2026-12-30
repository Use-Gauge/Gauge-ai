"""The committed history gives the figures the README quotes."""

from pathlib import Path

import pytest

from gauge_ai.backtest import backtest
from gauge_ai.outcomes import load

ROOT = Path(__file__).resolve().parents[1]


def test_the_published_backtest():
    history = load(ROOT / "data" / "history")
    assert len(history.outcomes) == 1319
    tested = backtest(history.outcomes)
    baseline = tested.reports["pooled"]
    assert (baseline.outcomes, baseline.weeks) == (721, 31)
    # The same outcomes were scored by separately written code, 2026-12-25.
    assert baseline.coverage == pytest.approx(0.86546, abs=1e-5)
    assert baseline.score == pytest.approx(0.034554, abs=1e-6)
    assert tested.leads["own_history"].size == pytest.approx(0.00089, abs=1e-5)
    assert tested.leads["own_history"].standard_error == pytest.approx(
        0.00338, abs=1e-5
    )
    assert tested.chosen == "pooled"
