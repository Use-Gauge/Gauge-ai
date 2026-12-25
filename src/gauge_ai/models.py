"""Two ways to turn past outcomes into a range for the next one.

Both use only the outcomes themselves, in order of size. Neither assumes a
distribution, and neither looks at prices or fees.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from gauge_ai.outcomes import Outcome

COVERAGE = 0.90  # the share of outcomes a range is meant to contain

# Below this much history there is no range, only a reason
# (gauge-core docs/spikes/spike-min-history.md).
MIN_OUTCOMES, MIN_POOLS, MIN_WEEKS = 100, 20, 26

Range = tuple[float, float]
Model = Callable[[Sequence[Outcome], str], Range | None]


def enough(training: Sequence[Outcome]) -> bool:
    return (
        len(training) >= MIN_OUTCOMES
        and len({o.pool_id for o in training}) >= MIN_POOLS
        and len({o.week for o in training}) >= MIN_WEEKS
    )


def central_range(values: Sequence[float], coverage: float = COVERAGE) -> Range | None:
    """The range that leaves (1 - coverage) / 2 of a new value's chances on each
    side, if it behaves like the old ones.

    A new value is equally likely to land in any of the n + 1 gaps around n
    sorted old ones, so the ends are the values with that many gaps outside
    them. None when there are too few values to have an end that far out.
    """
    n = len(values)
    # Rounded first: (n + 1) * 0.05 must be 1 when n is 19, not 0.99999.
    outside = math.floor(round((n + 1) * (1 - coverage) / 2, 9))
    if outside < 1:
        return None
    ordered = sorted(values)
    return ordered[outside - 1], ordered[n - outside]


def pooled(training: Sequence[Outcome], pool_id: str) -> Range | None:
    """The baseline: one range for every pool, from every pool's past."""
    return central_range([o.net_pnl for o in training])


def own_history(training: Sequence[Outcome], pool_id: str) -> Range | None:
    """A range from the pool's own past, or the pooled one if that is too short."""
    own = central_range([o.net_pnl for o in training if o.pool_id == pool_id])
    return own if own is not None else pooled(training, pool_id)


MODELS: dict[str, Model] = {"pooled": pooled, "own_history": own_history}
BASELINE = "pooled"
