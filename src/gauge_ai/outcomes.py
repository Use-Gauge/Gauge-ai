"""What a deposit made each week had earned or lost a week later.

Input is the weekly history that gauge-core writes
(``python -m gauge.ingest.history``). The outcome is the core's ``net_pnl``: the
value of a pool share against the value of the assets deposited for it, both at
the later price. It is computed exactly here and becomes a float only at the
end, because everything after this is statistics.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Outcome:
    pool_id: str
    week: int  # index of the moment the deposit was made
    net_pnl: float
    # True when nothing happened in the pool all week, so the outcome is a
    # certain zero and an easy one to predict.
    idle: bool


@dataclass(frozen=True)
class History:
    sha256: str
    moments: list[dict[str, Any]]
    pool_ids: list[str]
    outcomes: list[Outcome]
    # Pool-weeks with no outcome, by reason. Never filled in.
    excluded: dict[str, int]
    # Pools whose newest state is known, so an estimate would mean something.
    current: frozenset[str]


def net_pnl(before: dict[str, Any], after: dict[str, Any]) -> Fraction | None:
    """The outcome for one share, or None when a drained pool has no price."""
    a0, b0, s0 = (
        Fraction(before[k]) for k in ("reserve_a", "reserve_b", "total_shares")
    )
    a1, b1, s1 = (
        Fraction(after[k]) for k in ("reserve_a", "reserve_b", "total_shares")
    )
    if 0 in (a0, b0, s0, a1, b1, s1):
        return None
    price = b1 / a1
    held = (a0 * price + b0) / s0
    in_pool = (a1 * price + b1) / s1
    return in_pool / held - 1


def load(directory: Path) -> History:
    manifest = json.loads((directory / "manifest.json").read_text())
    content = (directory / "states.jsonl").read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if digest != manifest["files"]["states.jsonl"]["sha256"]:
        raise ValueError("states.jsonl does not match its manifest")

    moments = manifest["moments"]
    series: dict[str, list[dict[str, Any]]] = {}
    for line in content.decode().splitlines():
        state = json.loads(line)
        series.setdefault(state["pool_id"], []).append(state)

    outcomes: list[Outcome] = []
    excluded: Counter[str] = Counter()
    for pool_id, states in series.items():
        if [s["at"] for s in states] != [m["at"] for m in moments]:
            raise ValueError(f"{pool_id} does not have one state per moment")
        for week, (before, after) in enumerate(zip(states, states[1:], strict=False)):
            unknown = next((s for s in (before, after) if s["status"] != "OK"), None)
            if unknown is not None:
                excluded[unknown["reason"]] += 1
                continue
            value = net_pnl(before, after)
            if value is None:
                excluded["pool_drained"] += 1
                continue
            idle = before["effect"] == after["effect"]
            outcomes.append(Outcome(pool_id, week, float(value), idle))
    return History(
        sha256=digest,
        moments=moments,
        pool_ids=list(series),
        outcomes=outcomes,
        excluded=dict(excluded),
        current=frozenset(p for p, s in series.items() if s[-1]["status"] == "OK"),
    )
