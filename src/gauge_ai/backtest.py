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


def summarise(trials: Sequence[Trial]) -> Report | None:
    """None with fewer than two weeks, when no error can be put on the result."""
    by_week: dict[int, list[bool]] = defaultdict(list)
    for trial in trials:
        by_week[trial.outcome.week].append(trial.inside)
    if len(by_week) < 2:
        return None
    coverage = sum(t.inside for t in trials) / len(trials)
    # Ratio estimator: each week contributes how far its hits were from what the
    # overall coverage would give a week of its size.
    residuals = [sum(hits) - coverage * len(hits) for hits in by_week.values()]
    k = len(residuals)
    error = math.sqrt(k / (k - 1) * sum(r * r for r in residuals)) / len(trials)
    return Report(
        outcomes=len(trials),
        weeks=k,
        coverage=coverage,
        standard_error=error,
        median_width=statistics.median(t.range[1] - t.range[0] for t in trials),
        score=statistics.fmean(t.score for t in trials),
    )


def compare(outcomes: Sequence[Outcome]) -> dict[str, Report | None]:
    return {name: summarise(run(outcomes, model)) for name, model in MODELS.items()}


def choose(reports: dict[str, Report | None]) -> str:
    """The best score, and the baseline unless something beats it."""
    best = BASELINE
    for name, report in reports.items():
        champion = reports[best]
        if report and champion and report.score < champion.score:
            best = name
    return best
