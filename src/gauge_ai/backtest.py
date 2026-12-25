"""How ranges made in the past would have done.

Each week is predicted from outcomes that were already known when that week
began. Pools move together, so outcomes in one week are not independent; the
standard error treats a week, not an outcome, as one observation.
"""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from gauge_ai.models import BASELINE, COVERAGE, MODELS, Model, Range, enough
from gauge_ai.outcomes import Outcome


@dataclass(frozen=True)
class Trial:
    outcome: Outcome
    range: Range

    @property
    def inside(self) -> bool:
        return self.range[0] <= self.outcome.net_pnl <= self.range[1]

    @property
    def score(self) -> float:
        """The interval score: the width, plus a penalty for missing that grows
        with the distance. Lower is better, and neither a uselessly wide range
        nor an overconfident one can win it."""
        low, high = self.range
        value = self.outcome.net_pnl
        miss = max(low - value, value - high, 0.0)
        return (high - low) + 2 / (1 - COVERAGE) * miss


@dataclass(frozen=True)
class Report:
    outcomes: int
    weeks: int
    coverage: float
    standard_error: float
    median_width: float
    score: float


def known_at(outcomes: Sequence[Outcome], week: int) -> list[Outcome]:
    """Outcomes already observed when ``week`` begins."""
    return [o for o in outcomes if o.week + 1 <= week]


def run(outcomes: Sequence[Outcome], model: Model) -> list[Trial]:
    trials = []
    for week in sorted({o.week for o in outcomes}):
        training = known_at(outcomes, week)
        if not enough(training):
            continue
        for outcome in outcomes:
            if outcome.week == week:
                predicted = model(training, outcome.pool_id)
                if predicted is not None:
                    trials.append(Trial(outcome, predicted))
    return trials


def error_by_week(weeks: Sequence[int], values: Sequence[float]) -> float:
    """The standard error of the mean of ``values``, counting weeks.

    Ratio estimator: each week contributes how far its total is from what the
    overall mean would give a week of its size.
    """
    mean = statistics.fmean(values)
    residuals: dict[int, float] = defaultdict(float)
    for week, value in zip(weeks, values, strict=True):
        residuals[week] += value - mean
    k = len(residuals)
    return math.sqrt(k / (k - 1) * sum(r * r for r in residuals.values())) / len(values)


def summarise(trials: Sequence[Trial]) -> Report | None:
    """None with fewer than two weeks, when no error can be put on the result."""
    weeks = [t.outcome.week for t in trials]
    if len(set(weeks)) < 2:
        return None
    inside = [float(t.inside) for t in trials]
    return Report(
        outcomes=len(trials),
        weeks=len(set(weeks)),
        coverage=statistics.fmean(inside),
        standard_error=error_by_week(weeks, inside),
        median_width=statistics.median(t.range[1] - t.range[0] for t in trials),
        score=statistics.fmean(t.score for t in trials),
    )


@dataclass(frozen=True)
class Lead:
    """How much lower a challenger's score is than the baseline's."""

    size: float
    standard_error: float

    @property
    def clear(self) -> bool:
        return self.size > 2 * self.standard_error


def lead(baseline: Sequence[Trial], challenger: Sequence[Trial]) -> Lead | None:
    """Both must have predicted the same outcomes."""
    if [t.outcome for t in baseline] != [t.outcome for t in challenger]:
        raise ValueError("the models were not tested on the same outcomes")
    weeks = [t.outcome.week for t in baseline]
    if len(set(weeks)) < 2:
        return None
    gains = [b.score - c.score for b, c in zip(baseline, challenger, strict=True)]
    return Lead(statistics.fmean(gains), error_by_week(weeks, gains))


@dataclass(frozen=True)
class Backtest:
    reports: dict[str, Report | None]
    leads: dict[str, Lead | None]  # each challenger's, over the baseline
    chosen: str


def backtest(outcomes: Sequence[Outcome]) -> Backtest:
    """The baseline is used unless a challenger is clearly better."""
    trials = {name: run(outcomes, model) for name, model in MODELS.items()}
    leads = {
        name: lead(trials[BASELINE], found)
        for name, found in trials.items()
        if name != BASELINE
    }
    clear = {name: found.size for name, found in leads.items() if found and found.clear}
    return Backtest(
        reports={name: summarise(found) for name, found in trials.items()},
        leads=leads,
        chosen=max(clear, key=lambda name: clear[name], default=BASELINE),
    )
