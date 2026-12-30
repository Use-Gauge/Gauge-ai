"""``python -m gauge_ai backtest HISTORY`` or
``python -m gauge_ai estimate HISTORY --out FILE``."""

from __future__ import annotations

import argparse
import json
import sys
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN, Decimal
from pathlib import Path
from typing import Any

from gauge_ai.backtest import Report, backtest, run, summarise
from gauge_ai.models import COVERAGE, MODELS, enough
from gauge_ai.outcomes import History, load

HORIZON_DAYS = 7


def text(value: float, rounding: str = ROUND_HALF_EVEN) -> str:
    places = Decimal(value).quantize(Decimal("0.000001"), rounding=rounding)
    return format(places + Decimal(0), "f")


def estimates(history: History) -> dict[str, Any]:
    """The document gauge-contracts calls ``estimates``."""
    tested = backtest(history.outcomes)
    name = tested.chosen
    report = tested.reports[name]
    ready = enough(history.outcomes) and report is not None
    entries = []
    for pool_id in history.pool_ids:
        entry: dict[str, Any] = {
            "pool_id": pool_id,
            "metric": "net_pnl",
            "layer": 3,
            "from": history.moments[-1],
            "horizon_days": HORIZON_DAYS,
        }
        found = MODELS[name](history.outcomes, pool_id) if ready else None
        if pool_id not in history.current:
            entry |= {"status": "UNKNOWN", "reason": "input_not_recorded"}
        elif found is None:
            entry |= {"status": "UNKNOWN", "reason": "insufficient_history"}
        else:
            # Rounded outwards, so that rounding never narrows a range.
            low, high = text(found[0], ROUND_FLOOR), text(found[1], ROUND_CEILING)
            entry |= {"status": "OK", "lower": low, "upper": high}
        entries.append(entry)
    return {
        "model": name,
        "input_sha256": history.sha256,
        "stated_coverage": str(COVERAGE),
        "trained_on": {
            "outcomes": len(history.outcomes),
            "pools": len({o.pool_id for o in history.outcomes}),
            "weeks": len({o.week for o in history.outcomes}),
        },
        "backtest": report
        and {
            "observed_coverage": text(report.coverage),
            "standard_error": text(report.standard_error),
            "outcomes": report.outcomes,
            "weeks": report.weeks,
        },
        "estimates": entries,
    }


def describe(history: History) -> str:
    moved = [o for o in history.outcomes if not o.idle]
    lines = [
        f"input {history.sha256[:12]}, {history.moments[0]['at'][:10]} to "
        f"{history.moments[-1]['at'][:10]}",
        f"{len(history.outcomes)} outcomes, {len(history.outcomes) - len(moved)} of "
        "them from weeks when nothing happened in the pool",
        *(f"{n} pool-weeks left out: {why}" for why, n in history.excluded.items()),
        "",
        f"ranges meant to contain {COVERAGE:.0%} of outcomes",
        "",
        "| model | outcomes | weeks | contained | median width | score |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    def add(name: str, report: Report | None) -> None:
        if report is None:
            lines.append(f"| {name} | not enough history | | | | |")
            return
        lines.append(
            f"| {name} | {report.outcomes} | {report.weeks} | "
            f"{report.coverage:.1%} ± {report.standard_error:.1%} | "
            f"{report.median_width:.3%} | {report.score:.4f} |"
        )

    tested = backtest(history.outcomes)
    for name, report in tested.reports.items():
        add(name, report)
    for name, model in MODELS.items():
        trials = [t for t in run(history.outcomes, model) if not t.outcome.idle]
        add(f"{name}, active weeks only", summarise(trials))
    lines.append("")
    for name, found in tested.leads.items():
        if found is not None:
            verdict = "clear" if found.clear else "not clear"
            lines.append(
                f"{name} beats the baseline's score by {found.size:.4f} ± "
                f"{found.standard_error:.4f}: {verdict}"
            )
    return "\n".join([*lines, f"used for estimates: {tested.chosen}"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gauge_ai")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("backtest").add_argument("history", type=Path)
    estimate = commands.add_parser("estimate")
    estimate.add_argument("history", type=Path)
    estimate.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        history = load(args.history)
    except (OSError, KeyError, ValueError) as error:
        print(f"cannot use {args.history}: {error}", file=sys.stderr)
        return 1
    if args.command == "backtest":
        print(describe(history))
    else:
        document = estimates(history)
        args.out.write_text(json.dumps(document, indent=1) + "\n")
        known = sum(e["status"] == "OK" for e in document["estimates"])
        print(f"{known} ranges, {len(document['estimates']) - known} unknown")
    return 0


if __name__ == "__main__":
    sys.exit(main())
