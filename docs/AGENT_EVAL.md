# Does any agent analyst beat the base rate?

## The question

`src/agent/` can generate a structured, falsifiable directional thesis for
any ticker on any date, from five analysts: a coin flip, a fixed "always
up" rule, a momentum rule, a mean-reversion rule, and a deterministic
pseudo-LLM that reads real indicator values but has no actual forecasting
model behind it. A pipeline that runs cleanly end to end (context
construction, thesis generation, append-only logging, outcome resolution)
is a plumbing result. It says nothing about whether any of these five
analysts can predict which way a stock is about to move.

The bar that matters is not 50%. US equities drift upward across most
multi-year windows, so an analyst that always says "up" will be right more
than half the time by construction, with zero market insight. Comparing an
analyst to a coin flip and calling the gap "edge" is the same mistake the
original AAPL/MACD study made before the generalization check in
`FINDINGS.md`: it credits a strategy for riding a trend it did nothing to
identify. The only honest comparison is against `AlwaysUpAnalyst`, which
encodes the long-run upward drift and nothing else. This document measures
the actual up-rate in the data sampled, at the horizon actually predicted,
and reports every analyst against that measured number, not against 50%.

## Method

- **Basket**: AAPL, MSFT, JNJ, XOM, KO, JPM, PG, V, HD, PFE. Ten large-cap
  names spanning tech, healthcare, energy, staples, financials, and
  consumer discretionary, none hand-picked for having performed unusually
  well (contrast with the single-stock AAPL study `FINDINGS.md` already
  flags as an anecdote). All ten downloaded cleanly; none excluded.
- **Window**: downloaded 2015-01-01 to 2024-12-31, `yfinance`,
  `auto_adjust=True`. As-of dates were sampled weekly and snapped to the
  nearest trading day at or before each candidate, running 2015-01-02 to
  2024-12-27 (522 as-of dates per ticker).
- **Horizon**: 5 trading days. Each thesis is scored against the
  close-to-close return from its as-of date to 5 trading days later.
- **Analysts**: `RandomAnalyst`, `AlwaysUpAnalyst`, `MomentumAnalyst`,
  `MeanReversionAnalyst`, `MockLLMAnalyst`, all from `src/agent/analysts.py`,
  unmodified. Every analyst was run on the identical (ticker, as-of date)
  grid, seeing the identical point-in-time `Context` built by
  `agent.context.build_context` for each call, so every comparison below is
  paired rather than a comparison of different samples.
- **`ClaudeAnalyst` was not run.** No `ANTHROPIC_API_KEY` is configured and
  the `anthropic` package is not installed in this environment; calling it
  correctly raises `ImportError` with an actionable message, exactly as
  `analysts.py` documents it should. Its performance on this basket is
  **untested**, not poor and not good. Nothing in this document should be
  read as a claim about it either way.
- **Pipeline**: `scripts/agent_eval.py` generates one thesis per (analyst,
  ticker, as-of date) via `agent.runner.generate_theses`, logs every
  thesis to a single append-only SQLite store (`agent.store`), resolves
  every thesis whose 5-day horizon has elapsed against realized forward
  returns (`agent.scorer.resolve_all`), and scores the result with
  `agent.evaluate`.
- **Volume**: 522 dates x 10 tickers x 5 analysts = 26,100 theses logged;
  26,050 resolved. The remaining 50 (10 per analyst, the last couple of
  as-of dates per ticker) fall too close to the end of the downloaded data
  for a full 5-day horizon and were correctly left unresolved by
  `realized_outcome` rather than scored against a partial or fabricated
  return.
- **Costs**: `costs.USEquityCostModel()` defaults for the economic-value
  section, no favorable treatment for any analyst.

Full CLI: `python scripts/agent_eval.py --tickers AAPL MSFT JNJ XOM KO JPM
PG V HD PFE --start 2015-01-01 --end 2024-12-31 --horizon-days 5 --freq
weekly --db data/agent_eval.db`. Reproduce by re-running it; the SQLite log
(`data/agent_eval.db`) is gitignored, not checked in.

## The measured base rate

Over this basket, this window, and this horizon, `AlwaysUpAnalyst` -- which
predicts "up" on every single call with no ticker-specific information at
all -- was correct **55.60%** of the time (2,896 of 5,210 resolved
predictions). That is the real bar. Every number below is judged against
55.60%, not 50%.

## Results table

| Analyst | n | Accuracy | Brier | Calib. error | IC | IC p-value | Econ. Sharpe | Econ. ann. return |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AlwaysUpAnalyst | 5,210 | **0.5560** | **0.2469** | 0.0060 | n/a | n/a | 0.9328 | **15.11%** |
| MockLLMAnalyst | 5,210 | 0.5088 | 0.2984 | 0.1909 | -0.0076 | 0.5841 | 0.9454 | 7.47% |
| MomentumAnalyst | 5,210 | 0.5036 | 0.2780 | 0.1372 | -0.0325 | 0.0188 | 0.6399 | 5.13% |
| RandomAnalyst | 5,210 | 0.5004 | 0.2500 | 0.0004 | n/a | n/a | n/a | 0.00% |
| MeanReversionAnalyst | 5,210 | 0.4962 | 0.2779 | 0.1325 | +0.0292 | 0.0352 | 0.7674 | 9.16% |

(`n/a` for IC means `expected_move_pct` never varies for that analyst --
`RandomAnalyst` always states 0.0, `AlwaysUpAnalyst` always states a fixed
value proportional to the horizon -- so a rank correlation is undefined,
not zero. `n/a` for `RandomAnalyst`'s economic Sharpe means its position
series never went long even once: its confidence is fixed at exactly 0.5,
so `prob_up > 0.5` is never true, the book stays flat for ten years, and
Sharpe on a constant-zero return series is undefined by the same
zero-volatility rule `metrics.sharpe_ratio` uses everywhere else in this
codebase.)

`AlwaysUpAnalyst` has the best accuracy, the best (lowest) Brier score, and
the best (lowest) calibration error of all five analysts. That is the
headline. Nothing beat it.

## Significance vs the baseline that matters

Binomial test of each analyst's directional accuracy against the measured
base rate (0.5560), plus a paired McNemar test and a paired bootstrap on
the Brier-score difference, both against `AlwaysUpAnalyst` directly on the
identical (ticker, as-of) predictions:

| Analyst | Observed accuracy | Binomial p (vs 0.5560) | McNemar p (paired vs baseline) | Brier diff vs baseline | 95% CI |
|---|---:|---:|---:|---:|---:|
| RandomAnalyst | 0.5004 | <0.0001 | <0.0001 | +0.0031 | [+0.0018, +0.0045] |
| MomentumAnalyst | 0.5036 | <0.0001 | <0.0001 | +0.0311 | [+0.0263, +0.0361] |
| MeanReversionAnalyst | 0.4962 | <0.0001 | <0.0001 | +0.0310 | [+0.0261, +0.0360] |
| MockLLMAnalyst | 0.5088 | <0.0001 | <0.0001 | +0.0515 | [+0.0452, +0.0579] |

Every p-value is effectively zero and every Brier difference is positive
(worse than baseline), with confidence intervals that stay entirely above
zero. This is not a marginal call the way the pooled MACD result in
`FINDINGS.md` was (p = 0.0445, barely under the line). At n = 5,210 paired
predictions, all four non-baseline analysts are significantly *worse* than
"always predict up" on both accuracy and calibration, not statistically
indistinguishable from it and not better.

On the McNemar counts specifically: `MeanReversionAnalyst` was right while
`AlwaysUpAnalyst` was wrong 1,414 times, but wrong while `AlwaysUpAnalyst`
was right 1,726 times -- a real, consistent disadvantage, not noise in
either direction. The pattern is the same in sign for all four analysts:
more losses-to-baseline than wins-against-it.

A caveat on independence, stated rather than hidden: the binomial test
treats each resolved thesis as an independent Bernoulli trial, which is an
approximation. Ten tickers sampled on the same weekly as-of dates are not
fully independent of each other, since a market-wide move (a Fed
announcement, a broad selloff) pushes many of them the same direction on
the same day. The McNemar and bootstrap results are the more defensible
numbers here precisely because they only compare the two analysts' calls
on the identical predictions, so whatever correlation exists in the
underlying market data affects both sides of the comparison equally and
cancels out of the paired statistic. Both routes agree with each other.

On `MomentumAnalyst`'s and `MeanReversionAnalyst`'s IC p-values (0.0188 and
0.0352, both "significant" at p < 0.05): with n = 5,210, an information
coefficient of -0.0325 or +0.0292 clears the conventional significance bar
easily while explaining almost nothing. An IC of 0.03 in a Spearman rank
correlation means the analyst's stated expected-move ranking and the
realized-return ranking agree only marginally more than chance across a
huge sample. This is the textbook case of statistical significance without
practical significance: large samples make tiny effects detectable, but
tiny effects are still tiny. Momentum and MeanReversion are mirror-image
rules by construction (`MeanReversionAnalyst`'s direction is literally the
opposite of `MomentumAnalyst`'s on the same trend signal), so their
near-equal-and-opposite IC values are exactly what that construction
predicts, not two independent discoveries of weak edge.

## Economic value: would following any of these have made money?

`AlwaysUpAnalyst` produced the highest annualized return (15.11%) of any
analyst, essentially because staying long a basket of large caps
continuously through 2015-2024 captures most of a historic decade-plus
bull market. That is beta, not stock-picking skill, and it is the same
distinction `FINDINGS.md`'s "On beta" section makes about the MACD
backtest.

`MockLLMAnalyst` shows a marginally higher raw Sharpe (0.9454) than
`AlwaysUpAnalyst` (0.9328) despite a much lower annualized return (7.47%
vs 15.11%). That is not evidence MockLLM traded better. All five analysts
here are long/flat only -- a "down" call means flat, never short -- and
MockLLM's direction calls split close to evenly between up and down,
so its book is out of the market roughly half the time. Being flat half
the time mechanically lowers both return and volatility; Sharpe, being a
ratio, can come out flat-to-higher even when the analyst is contributing
no timing skill and is measurably worse on every accuracy and calibration
metric above. This is the identical mechanism `FINDINGS.md` describes for
long/flat indicator strategies (mean strategy beta 0.32-0.50 against
buy-and-hold beta 0.87): reduced market exposure inflates Sharpe on its
own, independent of whether the exposure was reduced at the right time.
None of the four active analysts produced a higher annualized return than
simply staying long, and the one with a nominally better Sharpe got there
by being invested less, not by calling direction better.

## What survived

- **The pipeline itself works correctly.** Point-in-time context
  construction, append-only logging, horizon-aware resolution (including
  correctly leaving 50 theses unresolved rather than fabricating a
  return), and every scoring statistic behave as designed, confirmed by
  33 passing tests in `tests/test_agent_eval.py` covering perfect and
  always-wrong forecasters, calibration edge cases, paired significance
  tests, and the full generate-log-resolve-evaluate pipeline end to end.
- **`AlwaysUpAnalyst` is a real, nontrivial baseline, not a strawman.**
  55.60% accuracy and a 0.2469 Brier score with a well-calibrated
  reliability curve (calibration error 0.0060) reflect a genuine, honest
  encoding of equity drift, and nothing tested here beat it on any
  scoring dimension.

## What did not survive

- **No analyst's directional accuracy beat the measured base rate.** All
  four non-baseline analysts scored below 55.60%, and the gap is
  statistically decisive (McNemar p < 0.0001 against the baseline for
  every one of them), not a coin flip that happened to land the wrong way
  this time.
- **No analyst's Brier score beat the baseline's.** Being right about
  direction and being honest about confidence are both worse for every
  active analyst than simply stating "up, 55% confident" on every call.
- **No analyst's economic return beat simply staying long.** The
  apparent Sharpe advantage of `MockLLMAnalyst` is a lower-exposure
  artifact, not a timing edge, the same mechanical effect already
  documented for indicator-based strategies in `FINDINGS.md`.
- **The two IC results that cleared p < 0.05 (Momentum, MeanReversion)
  are too small to matter.** |IC| under 0.033 on a sample of 5,210 is a
  demonstration of statistical power, not of forecasting skill.

## Honest conclusion

None of the five analysts implemented in `src/agent/analysts.py` beat the
one baseline that actually matters. `AlwaysUpAnalyst`, a rule with zero
ticker-specific information, was more accurate, better calibrated, and
more profitable than a momentum rule, a mean-reversion rule, and a
deterministic pseudo-LLM that reads real RSI, MACD, and price-level data
before making its call. Every one of those three, plus a plain coin flip,
scored significantly worse than the baseline on both accuracy (McNemar
p < 0.0001 against the baseline in every case) and calibration (Brier
score confidence intervals entirely above zero, meaning worse, in every
case). The one Sharpe ratio that nominally edged out the baseline did so
by being out of the market, not by timing it.

This is a negative result, and it is the correct one to report as the
headline rather than mine the table for the one flattering number. MACD
and mean-reversion technical rules encode real, well-known patterns; that
they add nothing on top of "stocks go up" over this basket and window is
consistent with `FINDINGS.md`'s finding that those same rules do not
generalize beyond a hand-picked ticker either. `MockLLMAnalyst` was never
expected to forecast anything -- it is a deterministic hash-seeded stand-in
built explicitly to exercise the pipeline, not a model -- and its result
here (worse than every other analyst on accuracy and Brier, both
non-baseline and baseline) is exactly what a pipeline-test fixture with no
actual forecasting model should produce. The one analyst this study cannot
speak to at all is `ClaudeAnalyst`: no key, no SDK, no data, and this
document draws no conclusion about it in either direction. If it is ever
run on this identical basket and grid, the honest comparison is already
built: does it beat 55.60%, and does it survive a paired McNemar test
against `AlwaysUpAnalyst` the same way nothing else here did.
