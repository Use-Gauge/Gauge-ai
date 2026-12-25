"""Histories here are invented. The one real history is in data/."""

import hashlib
import json
from datetime import UTC, datetime, timedelta
from fractions import Fraction

import pytest
from gauge_contract import check

from gauge_ai.__main__ import estimates, main
from gauge_ai.outcomes import load, net_pnl

T0 = datetime(2026, 1, 1, tzinfo=UTC)


def state(a, b, shares, effect="1"):
    return {
        "status": "OK",
        "reserve_a": str(a),
        "reserve_b": str(b),
        "total_shares": str(shares),
        "effect": effect,
    }


UNKNOWN = {"status": "UNKNOWN", "reason": "unchanged_since_before_history"}


def test_no_change_is_exactly_zero():
    assert net_pnl(state("3", "0.1", "7"), state("3", "0.1", "7")) == 0


def test_a_price_move_without_fees_is_the_impermanent_loss():
    # 100 and 100 become 50 and 200: the product holds and the price is 4.
    # IL = 2 * sqrt(4) / (1 + 4) - 1 = -1/5.
    assert net_pnl(state(100, 100, 100), state(50, 200, 100)) == Fraction(-1, 5)


def test_fees_are_the_growth_of_a_share():
    # The same price, and 1% more of both assets behind each share.
    assert net_pnl(state(100, 100, 100), state(101, 101, 100)) == Fraction(1, 100)


def test_a_deposit_by_someone_else_changes_nothing():
    assert net_pnl(state(100, 100, 100), state(300, 300, 300)) == 0


@pytest.mark.parametrize("empty", [state(0, 1, 1), state(1, 0, 1), state(1, 1, 0)])
def test_a_drained_pool_has_no_outcome(empty):
    assert net_pnl(state(1, 1, 1), empty) is None
    assert net_pnl(empty, state(1, 1, 1)) is None


@pytest.fixture
def write(tmp_path):
    def write(pools):
        weeks = len(next(iter(pools.values())))
        moments = [
            {"at": (T0 + timedelta(weeks=w)).isoformat(), "ledger": 100 + w}
            for w in range(weeks)
        ]
        lines = [
            json.dumps({"pool_id": pool, **moment, **s})
            for pool, states in pools.items()
            for moment, s in zip(moments, states, strict=True)
        ]
        content = ("\n".join(lines) + "\n").encode()
        (tmp_path / "states.jsonl").write_bytes(content)
        digest = hashlib.sha256(content).hexdigest()
        files = {"states.jsonl": {"sha256": digest}}
        manifest = {"moments": moments, "files": files}
        (tmp_path / "manifest.json").write_text(json.dumps(manifest))
        return tmp_path

    return write


def test_what_is_unknown_is_left_out_and_counted(write):
    pools = {
        "a": [state(1, 1, 1, "1"), state(1, 1, 1, "1"), UNKNOWN, state(1, 1, 1, "2")],
        "b": [state(1, 1, 1, "1"), state(1, 1, 1, "2"), state(0, 0, 0, "3"), UNKNOWN],
    }
    history = load(write(pools))
    assert [(o.pool_id, o.week, o.idle) for o in history.outcomes] == [
        ("a", 0, True),
        ("b", 0, False),
    ]
    assert history.excluded == {"unchanged_since_before_history": 3, "pool_drained": 1}
    assert history.current == {"a"}


def test_an_edited_history_is_refused(write, capsys):
    directory = write({"a": [state(1, 1, 1)] * 2})
    path = directory / "states.jsonl"
    path.write_text(path.read_text().replace('"1"', '"2"'))
    with pytest.raises(ValueError, match="does not match"):
        load(directory)
    assert main(["backtest", str(directory)]) == 1
    assert "cannot use" in capsys.readouterr().err


def many(weeks, pools):
    """Pools that earn or lose a little, differently each week."""
    return {
        f"{p:064x}": [
            state(1000 + (w * 7 + p * 3) % 11, 1000 + (w * 5 + p) % 13, 1000, f"{w}")
            for w in range(weeks)
        ]
        for p in range(pools)
    }


def test_enough_history_gives_ranges_that_keep_the_contract(write):
    pools = many(40, 21)
    pools[f"{99:064x}"] = [state(1, 1, 1)] * 39 + [UNKNOWN]
    document = estimates(load(write(pools)))
    assert check("estimates", document) == []
    *known, gone = document["estimates"]
    assert {e["status"] for e in known} == {"OK"}
    assert all(e["layer"] == 3 for e in known)
    assert gone["reason"] == "input_not_recorded"
    assert document["trained_on"]["weeks"] == 39
    assert document["backtest"]["weeks"] == 13


def test_too_little_history_gives_reasons_and_no_range(write):
    document = estimates(load(write(many(26, 21))))
    assert check("estimates", document) == []
    assert document["backtest"] is None
    assert {e["reason"] for e in document["estimates"]} == {"insufficient_history"}


def test_rounding_never_narrows_a_range(write):
    history = load(write(many(40, 21)))
    document = estimates(history)
    from gauge_ai.models import MODELS

    for entry in document["estimates"]:
        low, high = MODELS[document["model"]](history.outcomes, entry["pool_id"])
        assert float(entry["lower"]) <= low
        assert float(entry["upper"]) >= high
