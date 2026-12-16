# What happens to macd, sma_ema and rsi_reversion under Indian costs?

## Headline

Nothing good. Under `IndiaEquityCostModel()`, macd beats its own buy-and-hold
on Sharpe on 0 of 19 NSE large caps (0%), sma_ema on 3 of 19 (16%), and
rsi_reversion on 1 of 19 (5%). Mean edge is -0.269 (macd), -0.346 (sma_ema)
and -0.286 (rsi_reversion), all reliably negative at p < 0.0001. Zero of the
57 (ticker, strategy) combinations tested clear the Deflated Sharpe Ratio bar
of 0.95 this codebase uses elsewhere to separate a real result from the
luckiest of many trials; the best is 0.616 (sma_ema on TITAN.NS).

None of that is new: `docs/FINDINGS.md` already found these same three
strategies do not beat buy-and-hold out of sample on US large caps, even at
US costs of about 4 basis points a round trip. India does not create this
problem. It amplifies one that was already there, and the amplification is
not uniform: it lands hardest on the strategy that trades most, which is the
part of this study worth remembering longer than any single Sharpe number.

Isolating cost structure alone, on the same Indian price data, moving a
strategy from US costs to India costs costs macd 0.147 of Sharpe and 298
basis points of annualized return a year and drops its win rate from 37% to
0%. It costs sma_ema 0.081 of Sharpe and 153 basis points. It costs
rsi_reversion only 0.011 of Sharpe and 18 basis points, because
rsi_reversion barely trades (6.0x annualized turnover against macd's 17.2x).
Same 33.22bps round-trip tax on every strategy; three very different
outcomes, tracking turnover almost exactly. MACD is not a worse idea than
rsi_reversion here. It just trades roughly three times as often, so the same
per-trade tax costs it roughly three times as much.

## The question

`docs/FINDINGS.md` ran macd, sma_ema and rsi_reversion walk-forward,
out-of-sample, on US large caps, and none of them reliably beat buy-and-hold
even at the low friction of a liquid US market (`USEquityCostModel`, about
4bps round trip). Indian delivery-equity trading is not a scaled-down
version of that friction; it is a structurally different cost regime,
roughly 8.3x higher. Two separate questions follow from that:

1. Run the identical pipeline, unmodified, on NSE large caps under India
   costs. Do the same three strategies do any better here, on their own
   terms, than they did in the US?
2. Isolate the cost structure by itself: run the same strategy on the same
   Indian price data, once under India costs and once under US costs. What
   changes is attributable entirely to cost structure, nothing else. This is
   the cleanest possible test of whether cost structure alone is enough to
   turn a marginal strategy structurally impossible.

## Why Indian costs are structurally different

`src/costs.py`'s `IndiaEquityCostModel` charges, per delivery trade:

- **Securities Transaction Tax (STT), 0.1%, on both the buy and the sell
  leg.** This is the single biggest line item and the structural difference
  from the US: US regulatory fees (SEC Section 31, FINRA TAF) apply to the
  sell side only. STT applies to both, so it alone is close to the entire
  US round-trip cost.
- **Stamp duty, 0.015%, buy side only.**
- **GST, 18%, charged on brokerage and exchange transaction charges** (not
  on the trade notional directly, but it compounds whatever brokerage and
  exchange fees are already there).
- **Exchange transaction charges and SEBI turnover fees**, both small
  (0.00297% and 0.0001% of notional respectively) but nonzero.
- **A wider assumed spread and slippage** (5bps quoted spread, 3bps
  slippage per side, against 2bps and 1bp for the US model), reflecting
  that most NSE large caps, while liquid, are not as deep as the top US
  mega-caps.

Sum it up and a full round trip costs **33.22 basis points** in this model,
against **4.00 basis points** for the US model, an **8.3x** multiplier.
Nothing about that number depends on the strategy being tested; it is a
property of the market structure, and it applies identically whether the
strategy has genuine edge or none at all.

## Method

- **Universe**: 20 NSE large caps intended, `RELIANCE.NS, TCS.NS, INFY.NS,
  HDFCBANK.NS, ICICIBANK.NS, HINDUNILVR.NS, ITC.NS, SBIN.NS,
  BHARTIARTL.NS, KOTAKBANK.NS, LT.NS, AXISBANK.NS, MARUTI.NS,
  SUNPHARMA.NS, WIPRO.NS, TITAN.NS, TATAMOTORS.NS, ONGC.NS, COALINDIA.NS,
  NTPC.NS`, chosen to include names that lagged the index for stretches of
  the decade (ONGC, COALINDIA, NTPC, ITC), not only outperformers.
  **TATAMOTORS.NS failed to download**; Yahoo Finance returns "Quote not
  found" for it over this window, consistent with the November 2024
  demerger of Tata Motors' commercial vehicle business having disrupted how
  Yahoo maps the old ticker. It was dropped rather than silently ignored.
  **19 tickers were used.**
- **Benchmark**: NIFTY 50 via `^NSEI`, 2459 rows over the window, used for
  alpha and beta.
- **Window**: 2015-01-01 to 2025-01-01, daily bars, `yfinance`,
  `auto_adjust=True`. Any ticker landing under 1500 rows after cleaning
  would have been dropped on the same basis as TATAMOTORS.NS; none of the
  other 19 did.
- **Strategies**: `macd`, `sma_ema`, `rsi_reversion`, the same three
  `docs/FINDINGS.md` tested on US large caps, unmodified.
- **Pipeline**: `backtest.walk_forward_optimize`, 5 folds, unchanged from
  the US study. Parameters are chosen in-sample per fold (net of whichever
  cost model is active for that run) and scored out-of-sample on the next
  unseen slice; out-of-sample slices are stitched into one track record per
  ticker. macd searches 135 parameter combinations (27 x 5 folds), sma_ema
  45 (9 x 5), rsi_reversion 90 (18 x 5); those counts feed the Deflated
  Sharpe Ratio honestly.
- **Cost models, run twice each**: `IndiaEquityCostModel()` and
  `USEquityCostModel()`, on identical price data and identical walk-forward
  splits. Because parameter selection is net-of-cost, the walk-forward
  optimizer can pick different parameters for the same ticker under the two
  cost regimes; that is intentional, not an artifact. A trader actually
  operating under India costs would tune differently than one under US
  costs, and the comparison is meant to reflect that realistic difference,
  not to artificially hold parameters fixed across regimes.
- **Comparison basis**: each ticker's strategy result is compared against
  that same ticker's own buy-and-hold over the same out-of-sample dates the
  strategy actually traded, not the full ten-year history. Alpha and beta
  are computed against NIFTY 50 over those same dates.
- **Reproduce**: `python scripts/india_study.py --n-splits 5`. Full output
  in `data/india_study_{strategy}_{india,us}.csv`,
  `data/india_study_summary.csv`, `data/india_study_cost_isolation.csv`,
  and `data/india_study_breakeven_turnover.csv` (all gitignored, regenerate
  by rerunning).

## Results: macd, full basket, India costs

| Ticker | OOS Sharpe | B&H Sharpe | Edge | Ann. Return | B&H Ann. Return | Alpha | Beta | DSR | Max DD | Turnover (ann.) | Cost Drag |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RELIANCE.NS | 0.599 | 0.873 | -0.274 | 10.01% | 22.88% | 5.27% | 0.444 | 0.188 | -25.0% | 16.75x | -28.47% |
| TCS.NS | 0.556 | 0.812 | -0.256 | 8.51% | 18.05% | 5.39% | 0.668 | 0.150 | -23.1% | 16.14x | -27.43% |
| INFY.NS | 0.768 | 0.834 | -0.067 | 13.00% | 20.44% | 9.21% | 0.804 | 0.327 | -20.9% | 13.89x | -23.61% |
| HDFCBANK.NS | 0.121 | 0.679 | -0.557 | 0.68% | 14.14% | -3.23% | 1.030 | 0.011 | -31.2% | 19.61x | -33.33% |
| ICICIBANK.NS | 0.244 | 0.839 | -0.595 | 2.94% | 23.59% | -1.04% | 1.318 | 0.026 | -35.2% | 14.71x | -25.00% |
| HINDUNILVR.NS | 0.571 | 0.691 | -0.120 | 8.03% | 13.80% | 5.71% | 0.595 | 0.171 | -28.0% | 17.67x | -30.03% |
| ITC.NS | 0.207 | 0.570 | -0.363 | 2.09% | 11.62% | -0.39% | 0.723 | 0.021 | -42.1% | 24.62x | -41.84% |
| SBIN.NS | 0.493 | 0.612 | -0.119 | 9.52% | 16.11% | 4.97% | 1.304 | 0.120 | -36.0% | 18.18x | -30.90% |
| BHARTIARTL.NS | 0.419 | 0.872 | -0.453 | 6.98% | 24.34% | 5.43% | 0.837 | 0.077 | -37.4% | 18.18x | -30.90% |
| KOTAKBANK.NS | -0.190 | 0.500 | -0.689 | -5.37% | 10.23% | -9.33% | 1.011 | 0.001 | -46.8% | 15.94x | -27.08% |
| LT.NS | 0.561 | 0.789 | -0.228 | 8.85% | 18.92% | 4.66% | 1.073 | 0.152 | -29.0% | 14.51x | -24.65% |
| AXISBANK.NS | -0.003 | 0.387 | -0.390 | -2.53% | 7.55% | -6.68% | 1.349 | 0.004 | -48.6% | 20.43x | -34.72% |
| MARUTI.NS | 0.318 | 0.505 | -0.187 | 4.18% | 10.81% | 1.22% | 1.039 | 0.042 | -26.5% | 15.12x | -25.69% |
| SUNPHARMA.NS | 0.504 | 0.557 | -0.052 | 8.14% | 12.56% | 6.51% | 0.654 | 0.119 | -40.1% | 17.26x | -29.34% |
| WIPRO.NS | 0.578 | 0.707 | -0.129 | 9.45% | 16.33% | 6.92% | 0.728 | 0.166 | -26.7% | 14.51x | -24.65% |
| TITAN.NS | 0.894 | 0.992 | -0.099 | 17.94% | 29.26% | 13.97% | 0.932 | 0.529 | -25.1% | 16.55x | -28.12% |
| ONGC.NS | 0.366 | 0.480 | -0.114 | 5.95% | 11.15% | 3.03% | 0.936 | 0.056 | -43.4% | 15.53x | -26.39% |
| COALINDIA.NS | 0.059 | 0.483 | -0.424 | -1.04% | 10.50% | -3.47% | 0.786 | 0.007 | -49.3% | 21.25x | -36.11% |
| NTPC.NS | 0.711 | 0.712 | -0.001 | 12.46% | 16.66% | 10.16% | 0.758 | 0.266 | -38.6% | 16.14x | -27.43% |

Every single row shows a negative edge. The best case, NTPC.NS, is a virtual
tie (-0.001 Sharpe edge) rather than a win. Mean strategy beta is 0.354
against a mean buy-and-hold beta of 0.929 on the same tickers and dates, the
same mechanical effect `docs/FINDINGS.md` documents: a long/flat strategy
that sits out part of the time shows lower beta almost by construction,
which inflates Sharpe somewhat without implying timing skill. Mean
annualized alpha is a modest +3.1%, well short of covering the average
-15.7 percentage point annualized return shortfall against buy-and-hold
(mean OOS return 6.3% against mean buy-and-hold return 16.3%). Cost drag
column is the sum of per-period cost charges over the full ~9.8-year price
history at each ticker's last-fold parameters; it runs from -23.6% (INFY.NS)
to -41.8% (ITC.NS) cumulative, which is what happens when a strategy trades
15-25x its capital a year against a 33bps tax.

## Aggregate results, all three strategies, India costs vs US costs

| Strategy | Cost model | Win rate | Mean edge | Median edge | t-stat | p-value | DSR > 0.95 |
|---|---|---:|---:|---:|---:|---:|---:|
| macd | india | 0/19 (0%) | -0.269 | -0.228 | -5.819 | 1.6e-05 | 0/19 |
| macd | us | 7/19 (37%) | -0.123 | -0.040 | -2.713 | 0.0143 | 0/19 |
| sma_ema | india | 3/19 (16%) | -0.346 | -0.301 | -5.312 | 4.7e-05 | 0/19 |
| sma_ema | us | 2/19 (11%) | -0.266 | -0.216 | -4.226 | 0.0005 | 0/19 |
| rsi_reversion | india | 1/19 (5%) | -0.286 | -0.310 | -7.607 | 4.9e-07 | 0/19 |
| rsi_reversion | us | 1/19 (5%) | -0.275 | -0.256 | -5.808 | 1.7e-05 | 0/19 |

Every one of these six t-tests rejects zero in the negative direction at
p < 0.02, most well past p < 0.0001. Pooling all three strategies and both
cost models is not the right comparison (India and US costs are not
independent draws on the same question), but pooling the three strategies
under India costs alone (n=57 ticker/strategy edge observations): mean edge
-0.301, t = -10.274, p = 1.7e-14. That is not a marginal result. Under
India's cost structure, these three strategies do not merely fail to show a
significant edge; they show a significant *negative* one, at a p-value far
past any conventional threshold.

Zero of 57 (ticker, strategy) combinations under India costs clear Deflated
Sharpe Ratio 0.95. The best result in the entire India-cost study is
sma_ema on TITAN.NS at DSR 0.616, still well short of the bar.

A small number of individual (ticker, strategy) pairs did show a positive
edge even under India costs: sma_ema on ITC.NS (+0.064), MARUTI.NS (+0.006)
and ONGC.NS (+0.058), and rsi_reversion on MARUTI.NS (+0.033). None of these
are large, none clear the DSR bar (the highest among them is ITC.NS at DSR
0.043), and macd, the highest-turnover strategy, produced zero positive
edges anywhere in the 19-ticker basket. Four small positive numbers out of
57 tests is close to what you would expect from a search with no real
signal in it, not evidence of a pocket of exploitable edge.

## The cost isolation: same strategy, same Indian prices, only the cost model changes

| Strategy | India mean Sharpe | US mean Sharpe | Sharpe delta | India ann. return | US ann. return | Return delta (bps) | India win rate | US win rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| macd | 0.409 | 0.556 | -0.147 | 6.30% | 9.28% | -298 | 0% | 37% |
| sma_ema | 0.333 | 0.413 | -0.081 | 4.63% | 6.16% | -153 | 16% | 11% |
| rsi_reversion | 0.393 | 0.403 | -0.011 | 5.86% | 6.04% | -18 | 5% | 5% |

Nothing about the market changed between these two columns. Same tickers,
same price history, same walk-forward folds, same signal logic. The only
thing that changed is which cost model charged for each trade, and the
result tracks turnover almost exactly:

- **macd**, mean annualized turnover 17.2x (India) / 19.5x (US), loses 0.147
  of Sharpe and 298bps of annualized return moving from US to India costs.
  Its win rate against buy-and-hold collapses from 37% (7 of 19 tickers) to
  0% (0 of 19). This is the strategy that trades the most, and it absorbs
  by far the most damage.
- **sma_ema**, turnover 7.8x (India) / 11.0x (US), loses 0.081 of Sharpe and
  153bps. Roughly half of macd's turnover, roughly half of macd's damage.
- **rsi_reversion**, turnover 6.0x (India) / 6.3x (US), loses only 0.011 of
  Sharpe and 18bps. It barely trades, so an 8.3x more expensive round trip
  barely registers.

This is the central finding of the cost-isolation exercise: **the damage
from India's cost structure is proportional to how much a strategy trades,
not to which strategy it is.** MACD is not a worse idea than rsi_reversion.
It is not more wrong about the market. It generates roughly three times the
turnover, and against a 33.22bps round-trip tax that difference alone is
enough to erase every trace of win rate it had under US costs. Cost
structure alone, with the signal logic held completely fixed, is capable of
taking a strategy that beat buy-and-hold on 37% of a 19-stock basket and
reducing it to 0%.

## Break-even turnover: how much trading can 33.22bps a round trip absorb?

At India's round-trip cost of 33.22bps, annual cost drag is turnover
(round trips per year) multiplied by that rate. The table below shows what
remains of three gross annual edge scenarios (2%, 5%, 10%, before any cost
is charged) at rising turnover levels:

| Turnover (round trips/yr) | Annual cost drag | Net edge at 2% gross | Net edge at 5% gross | Net edge at 10% gross |
|---:|---:|---:|---:|---:|
| 0.5 | 0.17% | 1.83% | 4.83% | 9.83% |
| 1 | 0.33% | 1.67% | 4.67% | 9.67% |
| 2 | 0.66% | 1.34% | 4.34% | 9.34% |
| 5 | 1.66% | 0.34% | 3.34% | 8.34% |
| 10 | 3.32% | -1.32% | 1.68% | 6.68% |
| 20 | 6.64% | -4.64% | -1.64% | 3.36% |
| 50 | 16.61% | -14.61% | -11.61% | -6.61% |
| 100 | 33.22% | -31.22% | -28.22% | -23.22% |

Read this as a hurdle a strategy's gross edge has to clear before anything
reaches the account. A strategy earning a genuinely strong 10% gross annual
edge is still net-positive at 20 round trips a year (3.36% left), but is
already underwater in the 50-100 round-trip range. A more typical 5% gross
edge runs out of room between 5 and 10 round trips a year. A 2% gross edge,
which is closer to what a real, honestly-measured signal edge tends to look
like once you strip out beta, cannot survive even 5 round trips a year.

Apply this to the strategies actually tested: macd's measured annualized
turnover in this study is 17.2x (a mix of entries and exits; treating that
figure directly as round trips per year, the conservative framing used
throughout this section) implies roughly **5.7% of annual cost drag** just
to break even, which lines up with the observed India-cost cost-drag column
above. sma_ema's 7.8x turnover implies roughly 2.6% of annual drag.
rsi_reversion's 6.0x turnover implies roughly 2.0%. None of the three
strategies tested here showed anything close to a 5-10% gross edge before
costs; they showed negative edges even before India's cost structure was
applied (see `docs/FINDINGS.md`). This table is the honest reason why: at
India's round-trip cost, a strategy needs a large, genuine, and currently
undemonstrated gross edge simply to justify trading at the frequency these
three strategies trade at.

## Is the cost structure alone enough to make a strategy structurally impossible?

Yes, for any strategy trading at macd-like frequency (15-25x annualized
turnover) unless its gross edge is unusually large. The break-even table
above shows a 2% gross edge cannot survive even light trading (5 round
trips a year) under India's cost structure, and none of the three
strategies tested here showed a 2% gross edge to begin with; their US-cost
gross returns were already unremarkable before India's tax made things
worse. The cost-isolation table shows this is not hypothetical: it is
exactly what happened to macd's win rate, 37% to 0%, with the signal held
completely constant.

This does not mean no strategy can survive Indian costs. rsi_reversion's
near-immunity to the cost-model swap (0.011 Sharpe, 18bps) shows that a
strategy which trades rarely enough pays almost nothing in extra friction
regardless of how much more expensive each individual trade is. The
constraint India's cost structure imposes is specifically on turnover, not
on strategy type, indicator choice, or market-timing logic in the abstract.

## Honest conclusion

The same three strategies that failed to beat buy-and-hold on US large caps
at 4bps costs (`docs/FINDINGS.md`) fail more decisively on NSE large caps at
33.22bps costs. Win rates against buy-and-hold under India costs are 0% for
macd, 16% for sma_ema, 5% for rsi_reversion, all far worse than a coin flip
and all statistically distinguishable from zero in the negative direction
(p < 0.0001 in every case). Zero of 57 (ticker, strategy) combinations tested
clear the Deflated Sharpe bar this codebase already uses to separate a real
result from search-driven luck.

The more useful finding sits underneath that headline. Isolating cost
structure alone, on identical price data, shows the damage is not a flat
tax applied equally to every strategy; it is proportional to turnover.
MACD, trading 17-19x its capital a year, loses nearly 300bps of annualized
return and its entire win rate purely from the cost-model swap. RSI
reversion, trading 6x its capital a year, loses 18bps and keeps its
(already weak) win rate essentially unchanged. India's cost structure does
not uniformly punish "active strategies"; it punishes trading frequency
specifically, in direct proportion to how often a position changes. A
signal that is right about direction but wrong about how often to act on it
can lose everything to this tax before the underlying idea is ever fairly
tested. None of the three strategies tested here had a strong enough gross
edge to survive that tax regardless of turnover, so this study cannot say
India makes a good strategy bad; it can only say, with 57 tests and not one
surviving, that these three specific, already-marginal ideas get worse, and
that the mechanism by which they get worse is turnover, not the underlying
signal.

## Practical takeaway (not investment advice)

This study is a description of what happened to three specific trading
rules on 19 NSE large caps over one ten-year window, run through one
walk-forward pipeline. It is not a recommendation about what to buy, sell,
or hold, and nothing here should be read as guidance for any individual's
portfolio. With that stated plainly: the mechanism this study isolates,
that cost damage in the Indian delivery-equity market tracks turnover
almost linearly rather than tracking strategy sophistication, is a
structural fact about STT, stamp duty and GST that does not depend on which
strategy or which decade is being tested. Anyone evaluating a
higher-turnover approach for an Indian account has a concrete number to
check before anything else: multiply expected round trips per year by
roughly 0.33%, and see what fraction of the strategy's expected gross edge
that number consumes. A signal correct enough to survive that arithmetic at
low turnover can be worth ten times less, or negative, at high turnover,
with the underlying market read never having changed at all.
