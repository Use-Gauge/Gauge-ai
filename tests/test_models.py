import math
import random

import pytest
from hypothesis import given
from hypothesis import strategies as st

from gauge_ai import backtest
from gauge_ai.models import central_range, enough, own_history, pooled
from gauge_ai.outcomes import Outcome


def outcome(week, value=0.0, pool="a"):
    return Outcome(pool, week, value, idle=False)


def history(weeks, pools, value=lambda week, pool: 0.0):
    return [outcome(w, value(w, p), str(p)) for w in range(weeks) for p in range(pools)]


def test_the_ends_leave_a_twentieth_of_the_chances_outside_each():
    # 19 values make 20 gaps: one gap is a twentieth, so the ends are the extremes.
    assert central_range([float(n) for n in range(19)]) == (0.0, 18.0)
    # 39 make 40: two gaps each side, so the second value from each end.
    assert central_range([float(n) for n in range(39)]) == (1.0, 37.0)


def test_eighteen_values_cannot_have_a_ninety_percent_range():
    assert central_range([float(n) for n in range(18)]) is None
    assert central_range([]) is None


@given(st.lists(st.floats(-1, 10), min_size=19, max_size=200))
def test_a_range_is_ordered_made_of_past_values_and_ignores_their_order(values):
    low, high = central_range(values)
    assert low <= high
    assert {low, high} <= set(values)
    shuffled = random.Random(1).sample(values, len(values))
    assert central_range(shuffled) == (low, high)


def test_ranges_contain_what_they_claim_when_the_future_is_like_the_past():
    rng = random.Random(7)
    hits = 0
    for _ in range(4000):
        *past, new = (rng.gauss(0, 1) for _ in range(40))
        low, high = central_range(past)
        hits += low <= new <= high
    assert hits / 4000 == pytest.approx(0.90, abs=0.015)


def test_history_must_be_long_wide_and_plenty():
    assert enough(history(26, 20))
    assert not enough(history(25, 40))
    assert not enough(history(40, 19))
    assert not enough([outcome(w % 26, pool=str(w % 20)) for w in range(99)])


def test_a_pool_uses_its_own_past_once_it_has_enough():
    past = history(19, 2, lambda week, pool: week / 100 + pool)
    assert own_history(past, "0") == (0.0, 0.18)
    assert own_history(past, "1") == (1.0, 1.18)
    assert own_history(past, "new") == pooled(past, "new")


def test_a_prediction_never_sees_the_week_it_predicts_or_later():
    seen = []

    def spy(training, pool_id):
        seen.append(max(o.week for o in training))
        return (0.0, 0.0)

    trials = backtest.run(history(30, 20), spy)
    assert [t.outcome.week for t in trials] == [
        w for w in range(26, 30) for _ in range(20)
    ]
    assert seen == [w - 1 for w in range(26, 30) for _ in range(20)]


def trial(week, value, low=0.0, high=1.0):
    return backtest.Trial(outcome(week, value), (low, high))


def test_the_ends_of_a_range_are_inside_it():
    assert trial(0, 0.0).inside and trial(0, 1.0).inside
    assert not trial(0, 1.0001).inside and not trial(0, -0.0001).inside


def test_the_score_charges_for_width_and_for_the_size_of_a_miss():
    assert trial(0, 0.5).score == pytest.approx(1)
    assert trial(0, 1.1).score == pytest.approx(1 + 20 * 0.1)
    assert trial(0, -0.1).score == pytest.approx(1 + 20 * 0.1)


def test_the_error_counts_weeks_not_outcomes():
    # Two weeks of 50: every outcome in one was inside, and none in the other.
    trials = [trial(0, 0.5)] * 50 + [trial(1, 2.0)] * 50
    report = backtest.summarise(trials)
    assert report.coverage == 0.5
    # By hand: residuals are +25 and -25; sqrt(2/1 * 1250) / 100 = 0.5.
    assert report.standard_error == pytest.approx(0.5)
    # Treating the 100 as independent would have claimed a tenth of that.
    assert math.sqrt(0.25 / 100) == pytest.approx(0.05)


def test_one_week_is_not_a_backtest():
    assert backtest.summarise([trial(0, 0.5)] * 50) is None
    assert backtest.summarise([]) is None


def scored(*widths_by_week):
    """Trials that contain their outcome, so that each scores its own width."""
    return [
        trial(week, 0.0, 0.0, width)
        for week, widths in enumerate(widths_by_week)
        for width in widths
    ]


def test_a_lead_is_measured_by_week():
    found = backtest.lead(scored([3, 3], [3, 3]), scored([1, 1], [2, 2]))
    # By hand: gains 2, 2, 1, 1. Mean 1.5; weekly residuals +1 and -1;
    # sqrt(2/1 * 2) / 4 = 0.5.
    assert found.size == pytest.approx(1.5)
    assert found.standard_error == pytest.approx(0.5)
    assert found.clear


@pytest.mark.parametrize(("size", "clear"), [(2.1, True), (2.0, False), (-5, False)])
def test_a_lead_is_clear_above_two_standard_errors(size, clear):
    assert backtest.Lead(size, 1.0).clear is clear


def test_models_are_only_compared_on_the_same_outcomes():
    with pytest.raises(ValueError, match="same outcomes"):
        backtest.lead(scored([1], [1]), scored([1, 1]))


def test_the_baseline_stays_when_the_challenger_is_no_different():
    # Every pool is alike, so its own history adds nothing.
    alike = history(40, 20, lambda week, pool: ((week * 7 + pool * 3) % 23) / 1000)
    assert backtest.backtest(alike).chosen == "pooled"


def test_a_clearly_better_challenger_is_used():
    # Each pool sits at its own level, which only its own history shows.
    apart = history(60, 20, lambda week, pool: pool + (week * 7 % 23) / 1000)
    assert backtest.backtest(apart).chosen == "own_history"


def test_too_little_history_means_the_baseline_and_no_report():
    found = backtest.backtest(history(5, 20))
    assert found.chosen == "pooled"
    assert set(found.reports.values()) == {None}
