# gauge-ai

Gives a range for what a Stellar liquidity-pool deposit may earn or lose over the next week,
compared with just holding the two assets, and shows how such ranges did in the past.

**Status: pre-alpha.** It has one working model, and that is a plain baseline. Nothing here is
advice.

## How well it does

On 721 past results over 31 weeks, ranges meant to contain 90% of results contained
**86.5% ± 2.5%**. They are a little too narrow.

| Model | Contained | Median width | Score (lower is better) |
|---|---:|---:|---:|
| `pooled`: one range for every pool, from all pools' past | 86.5% ± 2.5% | 0.674% | 0.0346 |
| `own_history`: a range from each pool's own past | 88.8% ± 2.7% | 0.643% | 0.0337 |

`own_history` looks better, but its lead is 0.0009 ± 0.0034, which is indistinguishable from
chance. So the simpler model is used, and **every pool gets the same range** for now.

Reproduce the table from the data in this repository:

```sh
uv sync
uv run python -m gauge_ai backtest data/history
```

## How it is tested

- Each week is predicted using only results already known when that week began.
- There is no range until there are at least 100 results, from 20 pools, over 26 weeks.
  [gauge-core](https://github.com/Use-Gauge/Gauge-core/blob/main/docs/spikes/spike-min-history.md)
  set that limit before this repository existed.
- Pools move together, so the ± figures count weeks, not results. Counting results would
  make them look more certain than they are.
- The score adds a range's width to a penalty for missing, so a uselessly wide range cannot
  win.

The two models and the minimum history were committed before the long history was collected.
**One rule changed after the results were seen:** at first the better score won, however small
the lead. Now a challenger must lead by more than two standard errors. The change favours the
simpler model.

## The data

[`data/history`](data/history) holds the exact state of 29 pools at the start of each of 58
weeks, read from Stellar's public ledger history by `gauge.ingest.history` in
[gauge-core](https://github.com/Use-Gauge/Gauge-core). A random 60 of its 1,343 states were
checked by reading the next event after each one and undoing it. All 60 matched.

A result is exact: what one pool share was worth a week later, against the assets it was
bought with. Fees are included, because they stay in the pool.

## Limits

- **The pools were picked in December 2026.** Pools that closed before then are missing, so the
  past may look calmer than it was.
- **It is 29 pools, not a sample of all of them.** Five had no usable history and get no range.
- **It is one year.** A kind of week that did not happen in it is not in any range.
- It does not predict prices, and it says nothing about gains or losses in dollars.

## Output

```sh
uv run python -m gauge_ai estimate data/history --out data/estimates.json
```

The file follows the [Gauge data contract](https://github.com/Use-Gauge/Gauge-contracts). A
pool without a range has a reason instead.

## Development

```sh
uv run ruff check . && uv run pytest
```

Apache-2.0. See [LICENSE](LICENSE).
