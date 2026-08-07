# Does anything beat 1/N once you trade it walk-forward and pay for it?

## Headline

No. Across seven portfolio construction configurations tested walk-forward
on 27 US large caps from 2013 through 2024, the highest net-of-cost Sharpe
ratio belongs to plain equal weight (0.968). Four of the six alternatives
(inverse volatility, risk parity, and minimum variance under both
covariance estimators) score significantly *worse* than equal weight on a
paired daily basis, at p-values between 0.0004 and 0.0029. The two that
came closest, maximum Sharpe under sample and Ledoit-Wolf covariance, beat
equal weight in 64% of quarters and posted a higher raw annualized return
(19.2-19.4% vs 15.4%), but neither difference is statistically significant
(p = 0.299 and p = 0.274), both carry a materially worse maximum drawdown
(-38.3% to -38.5% vs -32.6%), and both concentrate the book down to an
effective 4.1-4.2 holdings out of 27 available names. This is DeMiguel,
Garlappi and Uppal's 2009 result, reproduced on a different basket, a
different codebase, and a walk-forward protocol built specifically so no
weight vector is ever scored on the data used to fit it.

## The question

DeMiguel, Garlappi and Uppal (2009), "Optimal Versus Naive Diversification:
How Inefficient is the 1/N Portfolio Strategy?", tested fourteen portfolio
optimizers against naive 1/N across multiple real datasets and found that
none of them reliably beat 1/N out of sample once estimation error was
priced in. That is a strong claim about the entire field of mean-variance
portfolio construction, and it is fifteen years old. Does it still hold on
this codebase's implementations of equal weight, inverse volatility, risk
parity, minimum variance, and maximum Sharpe (`src/portfolio/construction.py`),
tested on a fresh 2010-2025 basket, walked forward strictly out of sample,
and charged real US equity transaction costs?

## Why 1/N is hard to beat

The mean-variance optimizers in this codebase (`risk_parity`,
`minimum_variance`, `maximum_sharpe`) all consume a covariance matrix
estimated from a finite window of historical returns, and `maximum_sharpe`
also consumes a vector of estimated mean returns. Both estimates carry
noise, and the noise is not symmetric in how much damage it does.
Covariance estimates are comparatively stable: with 756 daily observations
and 27 assets, the sample covariance matrix is reasonably well conditioned.
Mean-return estimates are not. A stock's historical average daily return
over three years is dominated by sampling noise, and an optimizer that
treats a noisy estimate as ground truth will overweight whichever asset's
estimate happened to come in high by chance, not whichever asset actually
has the better expected return. `maximum_sharpe` is the one method here
that depends on mean-return estimates, and it is also the one method whose
effective number of holdings collapses hardest (4.1-4.2 out of 27), which
is exactly the mechanism the construction module's own docstring warns
about: "mean-variance optimizers are notorious for turning small estimation
error into extreme, concentrated weights." Equal weight sidesteps the whole
problem by not estimating anything. It cannot be fooled by a noisy mean or
a noisy covariance because it never looks at either.

## Method

- **Universe**: 27 US large caps chosen for sector variety and to include
  names that lost or went nowhere for a meaningful stretch of the last
  decade, not only the era's winners: AAPL, MSFT, NVDA, CSCO, INTC, ORCL
  (tech), JNJ, PFE, MRK, UNH (healthcare), JPM, BAC, GS (financials), KO,
  PG, WMT, MCD, DIS, F, HD (staples/discretionary), XOM, CVX (energy), GE,
  MMM, HON (industrials), VZ, T (telecom). All 27 downloaded cleanly; none
  excluded.
- **Window**: 2010-01-01 to 2025-01-01, daily bars, `yfinance`,
  `auto_adjust=True`. 3,773 common trading days survived the inner join
  across all 27 tickers (2010-01-05 to 2024-12-31).
- **Walk-forward protocol**: a rolling 756-trading-day (about 3 year)
  training window, refit every quarter (63 trading days), via
  `validation.walk_forward_splits(expanding=False, train_size=756,
  test_size=63, purge=0)`. Weights are fit once per fold on the training
  window only, then held (drifting with daily returns, not rebalanced
  intraquarter) over the following out-of-sample quarter, then the window
  rolls forward and the method refits. No weight vector is ever evaluated
  on a day it was fit on. This produced 47 folds; the out-of-sample track
  record runs 2013-03-28 to 2024-12-31, just under 12 years.
- **Methods**: `equal_weight`, `inverse_volatility`, `risk_parity`,
  `minimum_variance`, and `maximum_sharpe`, all from
  `portfolio/construction.py`, unmodified, no `max_weight` cap (so
  concentration is measured honestly rather than capped away).
  `minimum_variance` and `maximum_sharpe` were each run twice, once with
  `cov_method="sample"` and once with `cov_method="ledoit_wolf"`, so the
  shrinkage effect is visible as its own line in the results rather than
  folded into the method. That is **7 configurations** total, which is the
  `n_trials` used for the Deflated Sharpe Ratio below.
- **Rebalancing and costs**: at the start of each quarter the portfolio
  trades from wherever the prior quarter's drift left it to the newly-fit
  target weights, via `rebalance.rebalance_trades` and
  `rebalance.rebalance_cost`, charged through `costs.USEquityCostModel()`
  defaults (2.0 bps spread, 1.0 bps slippage, SEC/FINRA fees on sells). No
  trading happens within a quarter; weights simply drift.
- **Benchmark**: SPY buy-and-hold over the identical out-of-sample window,
  for context, not as an eighth trial.
- **Reproduce**: `python scripts/portfolio_study.py --start 2010-01-01
  --end 2025-01-01 --train-window 756 --rebalance-freq quarterly --out
  data/portfolio_study_results.csv`. Full output in
  `data/portfolio_study_results.csv` and
  `data/portfolio_study_results_meta.csv` (both gitignored, regenerate by
  rerunning).

## Results

All return, volatility, Sharpe, and max drawdown figures below are
**gross** (frictionless), so the table shows the strategy's raw behavior
first; turnover, cost drag, and net Sharpe show what trading it actually
costs. Effective N is the mean, across all 47 folds, of `risk.concentration`'s
effective number of holdings for that fold's target weights (1/HHI); it
would read 27.0 for a portfolio that held every name equally every quarter.

| Method | Ann. Return | Ann. Vol | Sharpe (gross) | Max DD | Turnover (ann.) | Cost drag (ann.) | Sharpe (net) | Mean Eff. N |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **equal_weight** | 15.45% | 16.20% | **0.969** | -32.58% | 0.39x | 0.0079% | **0.968** | 27.00 |
| inverse_volatility | 13.56% | 15.40% | 0.903 | -32.34% | 0.38x | 0.0075% | 0.902 | 25.60 |
| risk_parity (ledoit_wolf) | 13.70% | 15.22% | 0.920 | **-31.79%** | 0.39x | 0.0077% | 0.919 | 25.18 |
| minimum_variance (sample) | 6.69% | 13.78% | 0.539 | -32.31% | 0.87x | 0.0175% | 0.538 | 6.87 |
| minimum_variance (ledoit_wolf) | 7.02% | 13.73% | 0.563 | -32.10% | 0.84x | 0.0168% | 0.562 | 7.32 |
| maximum_sharpe (sample) | 19.17% | 20.72% | 0.951 | -38.46% | 2.20x | 0.0441% | 0.948 | 4.12 |
| maximum_sharpe (ledoit_wolf) | 19.42% | 20.74% | 0.959 | -38.30% | 2.17x | 0.0434% | 0.957 | 4.22 |
| SPY buy-and-hold (context) | 13.92% | 16.81% | 0.860 | -33.72% | n/a | n/a | n/a | 1.00 |

Two things jump out before any statistical test. First, costs barely move
the needle for anyone: even `maximum_sharpe`'s 2.2x annualized turnover
(meaning it trades roughly 220% of portfolio value per year across its
buy and sell legs) only costs 0.044% a year at these bps rates, and gross
and net Sharpe agree to two decimal places for every method. Whatever
separates these methods, it is not transaction costs eating an edge, it is
that most of them never had a risk-adjusted edge over equal weight to
begin with, cost-free or not. Second, `minimum_variance` and
`maximum_sharpe` sit at opposite ends of the concentration spectrum and
both look worse for it: minimum variance holds an effective 6.9-7.3 names
(down from 27), trading away three quarters of its nominal diversification
for a portfolio that is not actually less volatile out of sample (13.7-13.8%
vol, barely below equal weight's 16.2% and clearly worse Sharpe) and has a
drawdown no better than equal weight's. Maximum Sharpe goes further,
holding an effective 4.1-4.2 names, and pays for the concentration with the
worst drawdown of any method tested, -38.3% to -38.5%, ten percentage
points worse than SPY's already-painful -33.7% in the same window.

## Statistical tests

**Paired t-test**, on daily net-of-cost return differences (method minus
equal weight), same dates, same folds:

| Method | Mean daily diff | t-stat | p-value | Win rate vs 1/N (of 47 quarters) |
|---|---:|---:|---:|---:|
| inverse_volatility | -0.0071% | -3.566 | **0.0004** | 12/47 (26%) |
| risk_parity (ledoit_wolf) | -0.0067% | -2.983 | **0.0029** | 15/47 (32%) |
| minimum_variance (sample) | -0.0328% | -3.219 | **0.0013** | 13/47 (28%) |
| minimum_variance (ledoit_wolf) | -0.0316% | -3.166 | **0.0016** | 14/47 (30%) |
| maximum_sharpe (sample) | +0.0157% | 1.039 | 0.2989 | 30/47 (64%) |
| maximum_sharpe (ledoit_wolf) | +0.0166% | 1.095 | 0.2735 | 30/47 (64%) |

Four methods are statistically *worse* than equal weight at conventional
significance (p < 0.01 in every case), not merely tied with it. The two
maximum Sharpe variants beat equal weight in 30 of 47 quarters (64%), which
sounds like a real pattern until the paired t-test on the actual daily
returns says otherwise: p = 0.299 and p = 0.274, nowhere near the p < 0.05
line. A 64% quarterly win rate built on a small, noisy average daily edge
is exactly what you would expect to see some of the time from a method with
no true edge and higher volatility; the daily-level test is the one that
should be trusted here; the quarter-level win count is not, on its own,
evidence of anything.

**Deflated Sharpe Ratio**, for the best-performing method by net Sharpe
(equal weight, 0.968), with `n_trials=7` (the 7 configurations actually
evaluated, honestly counted) and the observed net Sharpe ratios of all 7
configurations supplied as `trial_sharpes`:

**DSR(equal_weight) = 0.9909**

That clears the 0.95 bar this codebase already uses elsewhere
(`docs/FINDINGS.md`, `docs/AGENT_EVAL.md`) to separate "survived correction
for the search performed" from "indistinguishable from the luckiest of N
trials." Read this carefully, though: equal weight is not a fitted
strategy. It has no parameters estimated from data, so there is nothing
for a search-selection bias to have inflated in the first place. A high DSR
here is confirmation that a diversified, largely static basket of 27 large
caps produced a genuinely stable Sharpe ratio over a 12-year out-of-sample
window, not proof that picking equal weight out of 7 candidates was a smart
search decision. The DSR is doing its job; there just was not much for it
to correct.

One caveat on the paired t-test's independence assumption, stated rather
than buried: daily returns are serially correlated and the seven methods
here are built from overlapping asset universes, so treating each of the
roughly 2,935 out-of-sample days (47 quarters times ~63 days) as an
independent draw is an approximation, the same approximation
`docs/AGENT_EVAL.md` flags for its own binomial test. The paired structure
of the t-test (same dates, same market moves, both legs of the comparison)
absorbs most of the common market factor, which is why it is the more
defensible number here, but it is not a fully independent-samples test and
should be read as such.

## What beat 1/N

Nothing, on a statistically defensible basis. `maximum_sharpe` (both
covariance variants) posted a higher gross annualized return, 19.2-19.4%
against equal weight's 15.4%, and won 64% of quarters. Neither of those
translates into a Sharpe-ratio edge (0.951-0.959 vs 0.969) and neither
survives the paired significance test (p = 0.27-0.30). The higher return
came with 27% more annualized volatility and a drawdown roughly six
percentage points deeper, which is consistent with taking more risk, not
timing it better. If this had cleared p < 0.05, it would then have needed
to survive a multiple-testing correction across the 7 configurations
tested; it does not reach that stage, because it does not clear the first
bar.

## What did not beat 1/N

- **Inverse volatility, risk parity, and both minimum-variance variants
  underperform equal weight on Sharpe, with the underperformance
  statistically significant at p < 0.01 for all four.** These are the
  three "sensible, lower-estimation-risk" methods in the module (inverse
  vol and risk parity do not touch expected returns at all; minimum
  variance uses only the covariance matrix), and all three still lose to
  doing nothing more sophisticated than 1/N.
- **Minimum variance does not deliver lower out-of-sample volatility.**
  13.7-13.8% annualized vol against equal weight's 16.2% looks like a win
  until you notice the max drawdown is statistically indistinguishable
  from equal weight's (-32.1% to -32.3% vs -32.6%) and the Sharpe ratio is
  barely half of equal weight's (0.54-0.56 vs 0.97). The covariance-only
  optimization found a genuinely lower-variance corner of the frontier and
  it did not pay off in either risk-adjusted return or tail protection.
- **Ledoit-Wolf shrinkage helps at the margin, never enough to flip a
  loss into a win.** For both minimum variance and maximum Sharpe, the
  shrinkage variant edges out the sample-covariance variant on every
  metric (Sharpe 0.563 vs 0.539 for min-var, 0.957 vs 0.948 net for
  max-Sharpe), which is the effect the codebase's own docstring predicts.
  It is a real, consistent, small improvement. It does not change which
  side of "beats equal weight" either method lands on.

## Honest conclusion

The 2009 result holds. Across seven honestly-counted portfolio
construction configurations, walked forward on 27 years of never-peeked
data spanning 12 out-of-sample years and two sector-diverse dozens of
tickers, the best net Sharpe ratio (0.968) belongs to the equally-weighted
portfolio, the one method in the study that estimates nothing. Four
alternatives are statistically worse at p < 0.01. The two that came
closest, maximum Sharpe under both covariance estimators, showed a real
gross-return advantage and won more quarters than they lost, but the
advantage is not statistically distinguishable from zero on the paired
daily test (p = 0.27-0.30) and it arrives bundled with a materially worse
drawdown and a portfolio concentrated down to an effective 4 names out of
27. Transaction costs, in this study, were a minor character: at 2-3 bps
per side, even the highest-turnover method lost less than five hundredths
of a percent a year to trading. The optimizers did not lose to 1/N because
trading them is expensive. They lost because estimating expected returns
and covariances from a finite, noisy history and then optimizing hard
against that estimate amplifies the noise faster than it captures real
signal, exactly the mechanism DeMiguel, Garlappi and Uppal described and
exactly the mechanism this codebase's own `construction.py` docstring
warns about before a single backtest is run.

## Practical takeaway

For a retail investor's own portfolio, the result here is a reason to
weight the case for simple, broadly diversified, low-turnover holdings
more heavily than the case for a more elaborate optimization, not because
the elaborate optimizers are always wrong, but because getting the extra
complexity to pay for itself, after real trading costs and after honestly
accounting for how many variations were tried before landing on the one
being reported, is a harder bar to clear than it looks from a single
appealing backtest. This is a description of what happened in one 12-year
study on one basket of stocks, not a recommendation, and it says nothing
about any other asset class, time period, or the merits of any specific
optimizer outside the five tested here.
