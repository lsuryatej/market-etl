# Does the MACD result generalize, or was it AAPL?

## The question

The original walk-forward backtest ran MACD on AAPL, 2015-2024, and found an
out-of-sample Sharpe of 1.28 against a buy-and-hold Sharpe of 0.96, 17%
annualized alpha, and a Deflated Sharpe Ratio of 0.856. That looks like a
strategy worth running.

It also looks like exactly the kind of result you get by accident. AAPL was
the best-performing US mega-cap of the 2015-2024 decade. A strategy does not
need genuine timing skill to look good on a stock that went up 5x on its
own; it just needs to be invested more often than not during the rally. One
ticker, hand-picked because it happened to be a famous winner, is not
evidence. It is an anecdote with a Sharpe ratio attached.

This document reports what happens when the identical pipeline runs, with no
changes and no re-tuning, on a basket that was chosen specifically to include
the decade's losers alongside its winners.

## Method

- **Basket**: AAPL, MSFT, JNJ, XOM, KO, INTC, T, WBA, GE, F, PFE, CSCO, IBM,
  VZ, DIS, MMM, MRK. WBA (Walgreens Boots Alliance) failed to download,
  Yahoo Finance returns "Quote not found" for it, consistent with WBA going
  private and delisting in 2025. It was dropped rather than silently
  ignored. **16 tickers** were used.
- **Window**: 2015-01-01 to 2025-01-01, daily bars, `auto_adjust=True`.
- **Strategies**: `macd` (the original claim), plus `sma_ema` and
  `rsi_reversion` as independent checks, so the conclusion is not about one
  indicator.
- **Pipeline**: `backtest.walk_forward_optimize` with 5 folds, unchanged
  from the single-stock study. Parameters are chosen in-sample per fold and
  scored out-of-sample on the next unseen slice; the out-of-sample slices
  are stitched into one track record per ticker.
- **Comparison basis**: each ticker's strategy result is compared against
  that *same ticker's own buy-and-hold*, evaluated over the *same
  out-of-sample dates* the strategy actually traded, not the full ten-year
  history. Alpha and beta are computed against SPY over those same dates.
  This is a stricter comparison than the original AAPL writeup used (which
  compared against AAPL buy-and-hold over the full period); it is the fairer
  one, and it is why the AAPL MACD edge reported here (+0.17 Sharpe) is
  smaller than the original headline gap (1.28 vs 0.96 uses whole-period
  buy-and-hold, this uses OOS-window buy-and-hold). The Deflated Sharpe for
  AAPL/MACD, 0.856, matches the original study exactly, since DSR does not
  depend on the comparison benchmark.
- **Costs**: `costs.USEquityCostModel()` defaults throughout, no
  favorable treatment for any ticker or strategy.

Full per-ticker output is in `data/generalization_macd.csv`,
`data/generalization_sma_ema.csv`, `data/generalization_rsi_reversion.csv`,
and `data/generalization_summary.csv` (gitignored, regenerate with
`python scripts/generalization_study.py`).

## Results: MACD, full basket

| Ticker | OOS Sharpe | B&H Sharpe | Edge | OOS Ann. Return | B&H Ann. Return | Alpha | Beta | DSR | Max DD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AAPL | 1.283 | 1.111 | **+0.172** | 23.96% | 32.21% | 17.30% | 0.380 | 0.856 | -27.9% |
| MSFT | 0.497 | 1.063 | -0.567 | 7.23% | 28.67% | 1.99% | 0.420 | 0.114 | -34.8% |
| JNJ | 0.178 | 0.365 | -0.187 | 1.42% | 5.18% | -0.26% | 0.157 | 0.017 | -26.0% |
| XOM | 0.515 | 0.390 | +0.125 | 8.79% | 7.36% | 5.91% | 0.298 | 0.129 | -29.1% |
| KO | 0.406 | 0.505 | -0.099 | 4.08% | 7.90% | 1.70% | 0.194 | 0.070 | -21.3% |
| INTC | -0.059 | 0.071 | -0.130 | -4.82% | -4.42% | -9.04% | 0.490 | 0.003 | -69.6% |
| T | 0.080 | 0.277 | -0.197 | 0.05% | 3.82% | -2.41% | 0.237 | 0.008 | -37.6% |
| GE | 0.027 | 0.255 | -0.227 | -2.60% | 2.58% | -5.83% | 0.427 | 0.005 | -51.4% |
| F | 0.455 | 0.250 | +0.205 | 8.98% | 2.36% | 5.65% | 0.430 | 0.092 | -45.1% |
| PFE | 0.331 | 0.179 | +0.152 | 4.21% | 1.44% | 2.27% | 0.211 | 0.047 | -35.0% |
| CSCO | 0.285 | 0.548 | -0.263 | 3.51% | 11.24% | -1.09% | 0.399 | 0.034 | -39.1% |
| IBM | 0.658 | 0.487 | +0.171 | 9.97% | 9.26% | 6.37% | 0.294 | 0.225 | -27.3% |
| VZ | 0.302 | 0.190 | +0.113 | 3.28% | 1.81% | 1.78% | 0.156 | 0.040 | -32.6% |
| DIS | -0.013 | 0.240 | -0.253 | -2.45% | 2.80% | -5.68% | 0.353 | 0.004 | -52.8% |
| MMM | 0.300 | 0.194 | +0.107 | 3.99% | 1.67% | 0.22% | 0.355 | 0.040 | -43.8% |
| MRK | 0.294 | 0.532 | -0.237 | 3.31% | 9.58% | 0.82% | 0.232 | 0.037 | -25.6% |

Winners on Sharpe: 7 of 16 (AAPL, XOM, F, PFE, IBM, VZ, MMM). Losers: 9 of 16.
Not a coin flip in AAPL's favor, and not one in the strategy's favor either.

## Aggregate results, all three strategies

| Strategy | Win rate | Mean edge (all 16) | Mean edge (ex-AAPL) | t-stat | p-value | Tickers with DSR > 0.95 | Mean beta |
|---|---:|---:|---:|---:|---:|---:|---:|
| macd | 7/16 (44%) | -0.070 | -0.086 | -1.250 | 0.2306 | 0/16 | 0.315 |
| sma_ema | 7/16 (44%) | -0.076 | -0.075 | -0.793 | 0.4401 | 0/16 | 0.438 |
| rsi_reversion | 3/16 (19%) | -0.127 | -0.105 | -1.661 | 0.1175 | 0/16 | 0.499 |

Pooled across all three strategies and all 16 tickers (n=48 edge
observations): mean edge -0.091, t = -2.064, **p = 0.0445**. That crosses the
conventional p < 0.05 line, but in the wrong direction: it is evidence the
average strategy-vs-buy-and-hold edge in this basket is reliably *negative*,
not reliably positive. Dropping AAPL from the pooled set (n=45): mean edge
-0.088, t = -1.928, p = 0.0603, no longer significant either way, though
still negative.

Zero of the 48 (ticker, strategy) combinations reached Deflated Sharpe above
0.95. The single best result in the entire study is AAPL/MACD at 0.856,
which is the same number the original single-stock study reported, and it
was already below the 0.95 bar the codebase itself sets for "distinguishable
from luck."

## What survived

- **AAPL's MACD result is reproducible and internally consistent.** Sharpe
  1.28 vs OOS-window buy-and-hold 1.11, DSR 0.856, matches the original
  study to three decimal places on DSR. Nothing about the original number
  was a bug or a fluke of the code.
- **MACD and sma_ema tie on win rate** (7/16 each), and both beat
  rsi_reversion (3/16). If there is a "least bad" long/flat strategy here,
  it is a toss-up between the trend-following pair, not the mean-reversion
  one.
- A handful of individual tickers show a real, positive, non-trivial edge
  under more than one strategy: VZ (+0.11 to +0.44 across all three
  strategies), F, and MMM all show a positive edge under at least two of the
  three. That is a thinner thread than "the strategy works," but it is not
  nothing, and it is worth a closer look on its own rather than folded into
  a basket average.

## What did not survive

- **The basket-level edge is not distinguishable from zero for any single
  strategy.** All three t-tests land well above p = 0.05 (0.23, 0.44, 0.12).
  Removing AAPL does not flip this from "not significant" to "significant"
  in either direction; the basket result was never being carried by AAPL in
  the way you might expect, because AAPL was not the top edge for two of the
  three strategies in the first place (sma_ema and rsi_reversion actually
  show AAPL underperforming its own buy-and-hold).
- **Pooling all three strategies together, the average edge is significantly
  negative, not positive.** p = 0.0445 for "mean edge below zero." Whatever
  each individual test lacked in power on its own, the combined evidence
  points the opposite direction from the AAPL headline, not toward it.
- **No combination anywhere in the study clears the Deflated Sharpe bar of
  0.95** that the codebase itself defines as the line between "survived
  correction for the search performed" and "indistinguishable from the
  luckiest of N coin flips." AAPL/MACD, the best case, sits at 0.856.
- **rsi_reversion loses outright on win rate** (3/16, 19%), and its mean
  edge (-0.127) is the worst of the three strategies tested.

## On beta

Every strategy tested here is long/flat: it holds either 0% or 100% of
capital, never negative, never leveraged. A strategy that is flat during
even a modest fraction of the ten-year window will show materially lower
beta against SPY than the stock's own buy-and-hold beta almost by
construction, since being out of the market during any stretch (calm or
turbulent) proportionally shrinks measured co-movement. That shows up
directly in the numbers: mean strategy beta ranges 0.32-0.50 across the
three strategies, against a mean buy-and-hold beta of 0.87 on the same
tickers over the same windows.

Lower beta by itself inflates Sharpe somewhat, because Sharpe is a function
of total volatility, and being out of the market during volatile stretches
lowers total volatility whether or not the strategy timed anything
correctly. This is a real mechanical effect, not just a caveat to mention
and move past: it means part of AAPL/MACD's Sharpe advantage over
buy-and-hold could come from being flat during AAPL's worst drawdowns rather
than from correctly predicting direction. The alpha and beta figures above
are the attempt to separate the two, and on the full basket, mean annualized
alpha is small (macd: +1.23%, sma_ema: -0.50%, rsi_reversion: -2.80%),
consistent with "mostly beta reduction, not stock-picking skill."

## Honest conclusion

The AAPL/MACD result is real in the narrow sense that it reproduces exactly
and there is no bug behind it. It does not generalize. Across a 16-stock
basket built specifically to include names that lost or went nowhere for a
decade (INTC, T, GE, DIS, MRK, CSCO), MACD beats its own buy-and-hold on
Sharpe less than half the time, the average edge is negative, and that
negative average is not attributable to AAPL, since AAPL was never carrying
it in the first place for two of the three strategies tested. Pooling all
three strategies, the mean edge is statistically distinguishable from zero,
in the direction of the strategies underperforming buy-and-hold, not
outperforming it. Nothing in this basket clears the Deflated Sharpe bar the
codebase already uses to separate real edge from search-driven luck.

The honest reading is: this was selection bias. AAPL was picked because it
was a famous decade-long winner, the strategy happened to stay invested
through most of that run and dodge some of its worst drawdowns, and that
produced a Sharpe and a Deflated Sharpe that looked like a discovery. Run
the same process on stocks that were not selected for having already won,
and the discovery does not show up. A handful of individual tickers (VZ
especially) show a genuine, repeated positive edge and would be worth
investigating on their own terms, but "MACD (or sma_ema, or rsi_reversion)
has edge on US large caps" is not a conclusion this data supports.
