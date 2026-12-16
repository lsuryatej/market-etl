# Quantitative Finance Concepts, As Implemented In This Repo

This document explains the ideas behind `src/metrics.py`, `src/validation.py`,
`src/costs.py`, and `src/backtest.py`, and why each one exists. It is not a
general finance primer. It is a walkthrough of the specific failure modes
this codebase was built to catch, using this codebase's own numbers as
evidence.

The code snippets below assume you are running from the `src/` directory (or
have it on your `PYTHONPATH`), matching how the modules import each other.

## Table of contents

1. [What a backtest actually claims](#what-a-backtest-actually-claims)
2. [Look-ahead bias](#look-ahead-bias)
3. [Survivorship and selection bias](#survivorship-and-selection-bias)
4. [Transaction costs and turnover](#transaction-costs-and-turnover)
5. [Why the Sharpe ratio misleads](#why-the-sharpe-ratio-misleads)
6. [Alpha vs beta](#alpha-vs-beta)
7. [Drawdown: the metric that governs behavior](#drawdown-the-metric-that-governs-behavior)
8. [Time-series cross-validation](#time-series-cross-validation)
9. [In-sample vs out-of-sample](#in-sample-vs-out-of-sample)
10. [What this all implies](#what-this-all-implies)
11. [Further reading](#further-reading)

---

## What a backtest actually claims

A backtest is a claim of the form: "if I had run this exact procedure on
this exact historical data, here is the return series I would have
produced." That is a narrower claim than it sounds. It is not a claim about
the future, and it is not even really a claim about the past, because the
"exact procedure" typically includes decisions you made *after* seeing the
data (which parameters to use, which stock to test, when to stop tuning).
Every one of those after-the-fact decisions is a place where information
from the future leaks backward into a number that is supposed to describe
the past honestly.

There are four ways this leakage happens repeatedly, in every quant shop and
every retail strategy notebook, and this repo has a module aimed at each
one:

| Failure mode | What goes wrong | Where this repo addresses it |
|---|---|---|
| Look-ahead bias | The strategy trades on information it could not have had yet | `backtest.py`, the one-period execution shift |
| Survivorship / selection bias | The test set was chosen because it already looked good | Discussed below; partly addressed by testing on random walks and by walk-forward evaluation |
| Ignoring transaction costs | Costs are zero in the model, nonzero in reality, and they scale with exactly the behavior (frequent trading) that produces the best-looking raw returns | `costs.py` |
| Statistical overconfidence | A Sharpe ratio is reported as if it were the *only* number computed, when in fact it was the best of many, or it assumes returns are close to normal, or the sample is too short to mean anything | `metrics.py` (PSR, DSR, MinTRL) |

None of these four are exotic. They are the default outcome of writing a
backtest without deliberately guarding against each one. The rest of this
document works through them in order, with the code that guards against
them.

---

## Look-ahead bias

Look-ahead bias is trading on information you would not actually have had
at the time. The most common and most consequential form of it in retail
backtesting is timing: computing a signal from a bar and then acting on
that same bar, as if the decision and the execution happened
simultaneously.

They do not. If you compute a MACD crossover from Monday's closing price,
you know about it only after Monday's close. The earliest you can actually
trade is Tuesday. A backtest that lets Monday's signal earn Monday's return
is quietly assuming you had a time machine. This single bug, more than any
other, is what turns an unprofitable strategy into a profitable-looking one
on paper.

`backtest.py` handles this with one line, and it is worth reading closely
because the fix is genuinely this simple:

```python
raw_positions = generate_positions(df, strategy, **params)
# A signal formed at the close of day t can only be traded from day t+1.
positions = raw_positions.shift(1).fillna(0.0)
```

The repo includes a fixture built specifically to show how large this bug
is. Compare two signals on the *same* synthetic random-walk price series:

```python
from backtest import backtest

# Deliberately cheating: knows tomorrow's direction today.
# signal = (df["Close"].shift(-1) > df["Close"]).astype(float)

# Honest: MACD crossover, properly shifted before trading.
result = backtest(df, "macd")
```

On random-walk data, which by construction contains no exploitable pattern,
the cheating signal (`Close.shift(-1) > Close`, i.e. "buy today if tomorrow
closes higher") scores a Sharpe ratio of **10.9**. That is not a strategy;
that is an oracle. The honest MACD signal, evaluated on the same data with
the same cost model, scores **0.05**, indistinguishable from noise, which
is exactly what it should score on data with no edge in it. The 200x gap
between those two numbers is entirely look-ahead bias. Nothing else changed.

This is why "the single biggest bug" framing is not hyperbole. A strategy
that peeks one bar into the future does not produce a slightly-too-good
number; it produces a number that is unrelated to anything you could
actually trade. And it is easy to introduce by accident: computing an
indicator and a return over the same row index, using `.iloc[i]` for both
the signal and the fill price, or building a "signal today, filled today"
vectorized backtest without thinking about it as an execution problem at
all. Any time a backtest looks too good, check the execution timing first.

---

## Survivorship and selection bias

This one has two faces, and they are worth separating because they feel
different even though the mechanism is the same: the sample you are testing
on was chosen using information that would not have been available, or
available in that form, at decision time.

**Survivorship bias, index-level.** If you backtest "the S&P 500" using
today's constituent list applied to the last twenty years, you have quietly
deleted every company that was in the index and got removed for
underperforming, going bankrupt, or being acquired at a loss. The index you
are testing is not the index that existed; it is a hindsight-curated,
better-performing version of it. This inflates every strategy's returns
uniformly, including buy-and-hold, so it is easy to miss because your
strategy still beats the (also inflated) benchmark.

**Selection bias, ticker-level.** This is the one that is harder to admit
to, because it does not require any coding error at all. If you decide to
backtest a strategy specifically on AAPL because you already know AAPL went
up a lot over your test window, you have contaminated the result before
writing a single line of code. You picked the stock using the outcome you
were supposed to be testing for.

The honest move here is to look directly at this repo's own AAPL result and
treat it as a self-indictment rather than a success story. MACD on AAPL,
2015 to 2024, out-of-sample:

| Metric | Value |
|---|---|
| Strategy Sharpe (out-of-sample) | 1.28 |
| Buy-and-hold Sharpe | 0.96 |
| Alpha (annualized) | 17.3% |
| Beta | 0.38 |
| Deflated Sharpe (135 trials) | 0.856 |

That Sharpe of 1.28 beating buy-and-hold's 0.96 looks like a real result,
and the walk-forward structure (train on the past, test on the unseen
next slice) means it is not contaminated by *parameter* look-ahead the way
a plain in-sample fit would be. But the choice of *ticker* is doing
unaccounted-for work. AAPL was chosen for this repo because it is a
familiar, liquid, actively-traded name, which is another way of saying it
was chosen partly because of how its story played out. A genuinely clean
test would evaluate the strategy across a basis of tickers selected before
knowing their outcomes, or would specify the selection rule (all Nasdaq-100
members as of 2015, say) and abide by it regardless of which names
underperformed.

The Deflated Sharpe of 0.856 is the number that partially disciplines this.
It corrects for the 135 parameter combinations tried during the walk-forward
search (3 fast periods x 3 slow periods x 3 signal periods x 5 folds), and
it lands below the conventional 0.95 confidence bar. Read plainly: after
accounting for the search that produced it, this result is suggestive, not
proven. That correction does not touch ticker-selection bias at all, which
is a separate, unmeasured discount on top of it. Both biases point the same
direction: the honest strength of this specific result is weaker than the
headline Sharpe and alpha numbers suggest.

The practical defense against both faces of this bias is the same: decide
your universe and your selection rule *before* looking at outcomes, and
prefer results that hold up across many tickers and many random seeds over
results that look great on one hand-picked name.

---

## Transaction costs and turnover

A backtest with zero transaction costs is not a conservative approximation
of a live account; it is a description of a different, frictionless market
that does not exist. This matters more than it sounds like it should,
because the effect of costs is not uniform across strategies. It is
concentrated almost entirely on the strategies that look best before you
apply it.

Here is the mechanism. Cost in `costs.py` is charged proportionally to
*turnover*, not to how long a position is held:

```python
turnover = positions.diff().abs().fillna(0.0)
return -turnover * cost_bps_per_side * BPS
```

A strategy that goes flat-to-long once and holds for a year pays for one
side of one round trip, spread across 252 days. A strategy that flips
position 100 times a year pays for 100 round trips. Both might show the
same *average daily* cost if you didn't look at turnover, but the annual
drag is roughly proportional to trade count, and fast mean-reversion or
crossover strategies with frequent flips are exactly the ones with the
highest trade counts. The strategies most likely to look good on a
zero-cost backtest (frequent signals, quick to react) are the strategies
costs punish hardest. This is not a coincidence: both effects come from the
same source, high sensitivity to short-term price movement.

Concretely: a US liquid large-cap round trip in this repo's default
`USEquityCostModel` costs about **4 basis points** total (roughly 1bp
spread per side plus 1bp slippage per side, commission near zero at most
retail brokers since 2019). At 100 round trips a year, that is 4% of
notional handed to friction annually, before even asking whether the
strategy has positive gross alpha to spend that 4% out of.

India is structurally different, not just quantitatively worse:

```python
from costs import USEquityCostModel, IndiaEquityCostModel

us = USEquityCostModel()
india = IndiaEquityCostModel()
print(us.round_trip_bps())      # ~4 bps
print(india.round_trip_bps())   # ~33 bps
```

Indian delivery equity costs roughly **33 basis points** round trip, about
**8x** the US figure. The single largest contributor is the Securities
Transaction Tax (STT) at 0.1%, charged on *both* the buy and the sell side
for delivery trades, not just on exit like the US regulatory fees. Add
stamp duty (buy side only), exchange transaction charges, SEBI turnover
fees, and GST on top of brokerage and exchange charges, and you get a cost
structure where STT alone is close to the entire US round-trip cost.

The consequence is not just "returns are lower in India," it is that the
same strategy can be *structurally* viable in one market and impossible in
the other purely on cost grounds. A strategy earning 6% gross annualized
alpha at 20 round trips a year survives comfortably against 4bps US costs
(0.8% annual drag) but is roughly halved against 33bps Indian costs (6.6%
annual drag, wiping out essentially all of the edge). Turnover that is
cheap to run in one market can be unprofitable to run in the other with no
change to the signal at all. If you are evaluating a strategy for the
Indian market, check `IndiaEquityCostModel().round_trip_bps()` against your
expected turnover before you check the Sharpe ratio; it will save time.

One more cost that lives outside both models: if you are funding a US
brokerage account from India under the LRS, the forex conversion markup
(commonly 0.5% to 1.0%) applies to *capital deployed*, not to turnover.
It does not show up in either cost model above because it is not a
per-trade cost, but it belongs in the arithmetic when deciding whether a US
strategy is worth running from an Indian account: a single 0.75% markup
can exceed a full year of US trading friction for a low-turnover strategy.

Finally, always report turnover next to returns. `turnover_stats()` gives
you annualized turnover and trade count directly from the position series;
a strategy's sensitivity to cost assumptions is visible immediately once
you see how often it trades, well before you need to argue about basis
points.

---

## Why the Sharpe ratio misleads

The Sharpe ratio, mean excess return divided by standard deviation of
returns, is the default one-number summary of a strategy, and three
separate things can make it lie, each requiring a different fix.

### 1. Non-normality: skew and kurtosis

Sharpe implicitly treats volatility as symmetric and thin-tailed, because
that is what standard deviation actually measures cleanly. Real strategy
returns are frequently neither. A strategy that sells insurance-like risk
(short volatility, mean reversion that occasionally meets a regime break,
carry trades) tends to produce many small gains and rare, large losses:
negative skew, fat tails (excess kurtosis). Sharpe reads the long run of
small gains as low volatility and rewards it, while barely registering the
tail risk that is the actual danger.

Two strategies can post an identical 1.5 Sharpe while having very different
odds of blowing up, purely because one has that negative-skew, fat-tail
shape and the other does not. The Probabilistic Sharpe Ratio (PSR) corrects
for this directly, using the sample skewness and kurtosis in its variance
term:

```python
from metrics import probabilistic_sharpe_ratio

psr = probabilistic_sharpe_ratio(returns, benchmark_sharpe=0.0)
```

Read PSR as a confidence level, not a ratio. PSR of 0.95 means "95%
confident the true Sharpe exceeds the benchmark, given the shape of this
sample's return distribution." Negative skew and excess kurtosis both
*reduce* PSR relative to what raw Sharpe alone would suggest, because both
mean the observed track record understates how bad the realized outcomes
can get. This is the correction to reach for whenever a strategy's return
distribution looks lopsided.

### 2. Multiple testing: how many things did you try?

This is the most common and the most invisible failure, because it usually
requires no error at all, just an incomplete disclosure. If you test 100
independent random strategies against data with zero real edge, the best
one, by chance, will show a good Sharpe ratio. Reporting only that winner,
without disclosing how many losers you threw away first, silently converts
"I got lucky with parameter number 73" into "I found an edge."

This repo has a single number that makes the point better than any
explanation could. Take one fixed return series with a raw Sharpe ratio of
**1.27**, and ask the Deflated Sharpe Ratio (DSR) the same question at
different trial counts:

```python
from metrics import deflated_sharpe_ratio

deflated_sharpe_ratio(returns, n_trials=1)     # 0.90
deflated_sharpe_ratio(returns, n_trials=20)    # 0.26
deflated_sharpe_ratio(returns, n_trials=500)   # 0.04
```

Same returns. Same 1.27 Sharpe. The DSR falls from 0.90 (a result that
would clear most confidence bars) to 0.26 (well below it) to 0.04 (almost
certainly noise), purely as a function of how many other configurations
were searched before landing on this one. Nothing about the strategy
changed. What changed is how surprising a Sharpe of 1.27 is, given that you
would expect *something* that good to turn up eventually just from running
enough trials against pure noise.

The mechanism behind this is `expected_max_sharpe`, which computes what
Sharpe ratio you should expect from the *best* of N trials of a strategy
that has no real edge at all. This is the null hypothesis DSR tests
against. It grows with N (slowly, roughly logarithmically, but it grows),
which is exactly why searching harder over the same noise produces
better-looking winners without producing any actual edge.

The discipline this implies: count your trials honestly. Every parameter
you swept, every indicator combination you tried and discarded, every
ticker you tested before settling on the one you report, counts. `n_trials`
in this codebase's `compare_strategies` and `walk_forward_optimize`
functions is computed automatically from the number of strategies or
parameter combinations actually evaluated, specifically so this number
cannot be quietly understated.

### 3. Sample size: how long is long enough?

A Sharpe of 2.0 measured over three months is close to meaningless; a
Sharpe of 2.0 measured over ten years is a business. Sharpe by itself
carries no information about how much data supports it. The Minimum Track
Record Length (MinTRL) answers the direct question: given the Sharpe you
observed and its distributional shape, how many periods of data would you
need before you are statistically entitled to believe the edge is real (at
some confidence level, default 95%)?

```python
from metrics import minimum_track_record_length

minimum_track_record_length(returns, benchmark_sharpe=0.0, confidence=0.95)
```

If this number comes back larger than the data you actually have, your
backtest is suggestive at best, no matter how good the headline Sharpe
looks. This is the check to run before telling yourself a two-year backtest
has "proven" anything: ask how many periods MinTRL says you would need, and
compare it honestly to how many you have.

### Summary table

| Problem | Symptom | Fix | What it answers |
|---|---|---|---|
| Non-normal returns | Skew and fat tails hidden inside a single volatility number | PSR | Given this return shape, how confident am I the true Sharpe beats a benchmark? |
| Multiple testing | Best of many trials reported as if it were the only trial | DSR | Given N trials, is my winner distinguishable from the best of N draws from noise? |
| Insufficient sample | Short track record, impressive headline number | MinTRL | How much data would I need before this Sharpe is statistically believable? |

All three correction functions share an interpretation: they output a
probability (PSR, DSR) or a period count (MinTRL), not a "better Sharpe."
They are honesty checks on a Sharpe you already computed, not replacements
for it.

---

## Alpha vs beta

Beta measures how much of a strategy's movement is just the market moving.
Alpha is whatever performance is left over after beta is accounted for,
the part attributable to the strategy itself rather than to holding market
exposure.

This distinction decides whether a result means anything. Take a strategy
returning 15% annualized with a beta of 1.5, against a market that returned
10%. Naive comparison says "beat the market by 5 points, that's skill." It
is not. At beta 1.5, the strategy's expected return from market exposure
alone is 1.5 x 10% = 15%. The strategy produced exactly what leverage on
the index would have produced, no more. Its alpha is zero. You could have
replicated the entire result with a margin account and no strategy at all.

`alpha_beta()` implements this as the standard CAPM regression: strategy
excess returns regressed on benchmark excess returns, beta as the slope,
alpha as the annualized intercept:

```python
from metrics import alpha_beta

result = alpha_beta(strategy_returns, benchmark_returns)
# {"alpha": ..., "beta": ..., "r_squared": ..., "n_observations": ...}
```

The AAPL MACD result from earlier is the useful worked example precisely
because it looks good and is still worth scrutinizing on this axis: alpha
17.3%, beta 0.38. The low beta is doing real interpretive work here, and in
two directions worth separating.

First, the good direction: at beta 0.38, the strategy was exposed to only
about a third of AAPL's market risk while still capturing meaningfully
positive alpha. That is a genuinely different risk profile from
buy-and-hold, not just a scaled-down copy of it.

Second, the direction to watch: a long/flat strategy is out of the market a
meaningful fraction of the time by construction (it holds cash whenever the
signal is off), and being out of the market during a period that included
drawdowns mechanically lowers both its volatility and its beta relative to
a fully-invested benchmark. Lower volatility inflates the Sharpe ratio's
denominator advantage even when the underlying signal quality is unchanged.
A strategy can look more skillful than it is simply by being invested less
often during volatile stretches, sitting out the worst days by construction
rather than by prediction. This is why beta needs to be read alongside
alpha, not as a substitute for judgment about whether "being out of the
market some of the time" reflects genuine signal or just structural
underexposure that happened to line up well with this particular sample.

The information ratio (`information_ratio()`) is the related metric for
when the honest alternative to your strategy is simply holding the
benchmark: it divides annualized *active* return (strategy minus
benchmark) by tracking error, rather than dividing total return by total
volatility.

---

## Drawdown: the metric that governs behavior

Every metric so far describes a return distribution. Drawdown describes an
experience, and it is the one that actually determines whether a person
keeps running a strategy long enough for its long-run statistics to matter
at all.

Maximum drawdown is the largest peak-to-trough decline in the equity curve.
The arithmetic of recovering from one is unforgiving and non-linear, which
is easy to state and consistently underestimated in practice:

| Drawdown | Gain required to recover |
|---|---|
| 10% | 11.1% |
| 25% | 33.3% |
| 40% | 66.7% |
| 60% | 150% |
| 80% | 400% |

A 60% drawdown is not "a rough patch." It requires a 150% gain on the
remaining capital just to get back to even, and that gain has to happen
*after* the emotional and financial damage of watching 60% disappear. In
practice, most people do not wait for the 150% gain. They abandon the
system somewhere in the decline, often near the bottom, which converts a
paper drawdown into a realized, permanent loss and also means they miss the
recovery even when one eventually comes.

This is why `max_drawdown()` and `calmar_ratio()` (annualized return
divided by absolute max drawdown, return per unit of worst-case pain rather
than per unit of average variability) matter independently of Sharpe. A
strategy can have an excellent Sharpe ratio built on a return distribution
that is mostly calm with one severe episode, and Sharpe will underweight
that episode relative to how much it would actually hurt to live through
it. Look at max drawdown as a separate, first-class question: not "is the
average risk-adjusted return good," but "could I have stayed invested
through the worst thing that happened in this sample," because the answer
to the second question is what determines whether the first number was
ever realized by an actual account.

---

## Time-series cross-validation

### Why K-fold is wrong here

Standard K-fold cross-validation shuffles rows randomly into folds, trains
on some folds, and tests on the held-out fold. This works when rows are
exchangeable, which is the assumption underlying nearly all of
`scikit-learn`'s default validation tooling. Price data violates that
assumption by construction: today's price is a function of yesterday's, and
a model trained partly on Thursday and Friday and tested on Wednesday is
not being asked to predict the future. It is being asked to interpolate,
using information that, in a live deployment, would not exist yet.

The scale of the problem is not subtle once you measure it directly. On a
1,000-row series split into 5 folds, `sklearn.model_selection.KFold`
with shuffling pulls **3,961** training rows from inside the test period,
out of a dataset that only has 1,000 rows total (rows get double-counted
across folds, but the point stands: the large majority of "training" data
touching any given test fold postdates or overlaps it). A model validated
this way is not being tested against the future; it is being tested
against a scrambled version of its own training set, and it will score
brilliantly, and it will fail the moment it meets an actual, ordered
stream of new data.

### The fix has three parts

**1. Respect the arrow of time.** `walk_forward_splits()` trains only on
data that precedes the test window and rolls forward:

```python
from validation import walk_forward_splits

for train_idx, test_idx in walk_forward_splits(len(df), n_splits=5):
    ...  # train_idx entirely precedes test_idx
```

With `expanding=True` (the default), the training window grows with each
fold, keeping all history. With `expanding=False`, it slides at fixed
length, deliberately forgetting old regimes, which can help in markets
where the underlying dynamics genuinely shift over time. This also mirrors
how you would actually deploy the strategy: refit periodically on
everything known so far, trade the period immediately ahead, repeat.

**2. Purge overlapping labels.** This is the part almost everyone skips,
and it is subtle enough to be worth a concrete worked number. Suppose your
label is a 5-period-forward return: the label at row *t* is built from
prices through *t + 5*. Now suppose your test fold starts at row 100. A
training row at *t = 99* has a label that reaches all the way to *t = 104*,
four rows *inside* the test set. That training example was constructed
using test-period information, and the model saw the future through the
label, not through the feature.

Measured directly in this repo: with a 5-period label horizon and
`purge=0`, **25** training rows have labels that leak into the test
period. With `purge=5`, exactly **0** do. The fix, `purge`, simply drops
training rows near the boundary whose label windows reach into the test
fold, and the right value is mechanical: set it to your label horizon.

```python
from validation import walk_forward_splits, detect_leakage

splits = list(walk_forward_splits(len(df), n_splits=5, purge=5))
train_idx, test_idx = splits[0]
report = detect_leakage(train_idx, test_idx, label_horizon=5)
assert report["is_clean"]
```

**3. Embargo the boundary.** Purging handles labels that explicitly look
forward. Embargo handles a subtler channel: serial correlation. Financial
returns are autocorrelated, and features built from rolling windows (a
20-day moving average, a volatility estimate) smear information across
adjacent days even without any explicit forward-looking label. A training
row that sits immediately *after* the test set can still carry information
correlated with what just happened in the test period, because its own
rolling-window features were computed using data adjacent to the test
window. Embargo drops a small buffer of rows immediately following each
test fold to cut this channel too.

`purged_kfold_splits()` implements purge and embargo together, for the case
where you want test folds that can sit in the middle of the sample (using
data from both before and after the test window for training) rather than
only at the end, which uses the data more efficiently than pure walk-forward
but requires being deliberate about which use case you actually need:

```python
from validation import purged_kfold_splits

for train_idx, test_idx in purged_kfold_splits(
    len(df), n_splits=5, purge=5, embargo=2
):
    ...
```

Use `walk_forward_splits` when you want the evaluation to mirror a real
deployment exactly, testing only ever on data that comes after everything
the model was trained on. Use `purged_kfold_splits` when you are willing to
train on data that postdates some test data (for example, evaluating
feature quality broadly across a sample rather than simulating a specific
deployment sequence) in exchange for using the full dataset more
efficiently.

### What leakage costs, concretely

Leakage is not a source of slightly-too-optimistic numbers. It routinely
turns a strategy with genuinely no edge into one that appears to classify
market direction with 60 to 70 percent accuracy, more than enough to
convince a reasonable person to trade it with real money. It fails
silently, in the sense that nothing in the validation code errors or warns
you; it simply reports a number that is wrong, and the failure shows up
later, in a brokerage statement rather than in a stack trace. This is the
entire reason `detect_leakage()` exists as a function you can assert
against in a test suite: making leakage a check that runs automatically,
rather than something you would only notice by suspecting the result was
too good.

---

## In-sample vs out-of-sample

In-sample performance answers "how well does this strategy, with these
parameters, fit the historical data it was tuned on." Out-of-sample
performance answers "what would this strategy have earned running forward,
without access to the data used to pick its parameters." These are
different questions, and the gap between their answers is the most direct
available measure of how much of a strategy's apparent edge is real pattern
versus fitting.

`sweep_parameters()` exists specifically to make the in-sample side of this
visible and uncomfortable: it evaluates every combination in a parameter
grid on the same data and reports the full spread.

```python
from backtest import sweep_parameters

table = sweep_parameters(df, "macd")
print(table["sharpe_ratio"].max())     # best combination
print(table["sharpe_ratio"].median())  # typical combination
```

The gap between the best and the median combination in that table is
parameter mining, not edge. A strategy family with a tight spread between
best and median is telling you the signal is somewhat robust to parameter
choice; a family with a huge spread is telling you the best result is
mostly a product of having searched a lot of options, which is precisely
the situation `n_trials` and the Deflated Sharpe Ratio exist to price in.

`walk_forward_optimize()` is the function that produces the number that
actually matters: it selects parameters using *only* training data within
each fold, evaluates that selection on the following unseen slice, and
stitches the out-of-sample slices from every fold into one continuous
track record.

```python
from backtest import walk_forward_optimize

result = walk_forward_optimize(df, "macd", n_splits=5)
is_mean = sum(f["in_sample_sharpe"] for f in result["folds"]) / len(result["folds"])
oos_mean = sum(f["out_of_sample_sharpe"] for f in result["folds"]) / len(result["folds"])
print("overfitting gap:", is_mean - oos_mean)
```

A large gap between mean in-sample Sharpe and mean out-of-sample Sharpe is
the direct, working definition of overfitting used throughout this
codebase: the model (or the parameter choice) captured something specific
to the training window that did not generalize to the next one. A small
gap does not prove the strategy is good; it is consistent with the
strategy being bad in a *consistent* way across both windows. But a large
gap is close to dispositive evidence of overfitting, because it shows the
result depends on which slice of data you happened to fit against.

The cleanest sanity check available in this repo ties this back to
selection bias from earlier: run the same walk-forward procedure across
many independent random-walk seeds, where the correct answer is known in
advance to be "no edge." Across 20 random-walk seeds, no strategy in this
codebase produced a mean out-of-sample Sharpe above **0.36**. That is
exactly the expected behavior. A random walk contains no exploitable
structure by construction, so any validation procedure that is working
correctly should return numbers clustered near zero, with some spread from
sampling noise, and nothing far above it. If a strategy scored a Sharpe of
1.5 on random-walk data through this same pipeline, that would be the
signal that the pipeline itself has a leak, not that the strategy has an
edge on noise.

---

## What this all implies

It is worth saying plainly what all of this points toward, rather than
leaving it implicit: at the daily horizon, using price-derived features
(moving averages, oscillators, MACD, Bollinger bands, the entire technical
indicator toolkit), US and Indian large-cap equity markets are close to
efficient. This is not a rhetorical concession; it is what the numbers in
this repo actually show. Twenty random-walk seeds cap out under a 0.36
Sharpe, which is what "no edge" looks like when measured honestly. The
AAPL MACD result, one of the stronger results this codebase has produced on
real data, drops from a Sharpe of 1.28 to a Deflated Sharpe of 0.856 once
the parameter search behind it is priced in, landing just under the
conventional confidence bar. None of the standard technical strategies in
this repo, MACD, SMA crossovers, RSI reversion, Bollinger reversion, have
produced an out-of-sample result on real data that clears every check at
once: statistically significant after deflation, positive alpha rather
than disguised beta, and low enough turnover to survive realistic costs
particularly in the Indian market.

This is a genuinely contested area, and it is worth being honest about the
disagreement rather than pretending the matter is settled. The efficient
market view says technical patterns in liquid, widely-traded names should
not persist, because if they did, capital would flow in and arbitrage them
away; the numbers above are broadly consistent with that view. The
counter-view, associated with more sophisticated systematic and
statistical arbitrage practice, is that edges do exist but live in places
this kind of analysis does not reach: shorter horizons (microstructure,
order flow), less liquid or less-followed names, alternative data,
cross-sectional and relative-value construction rather than single-asset
directional bets, or genuinely novel features rather than the standard
public-domain indicator set. Nothing in this repo tests any of those, so
nothing here should be read as a claim that all quantitative edge is
illusory, only that the easy, well-known, single-asset technical signals
tested here do not clear a rigorous bar on this data.

Given that, the practical value of building this pipeline honestly is not
"finding an edge." It is closer to the opposite: having a process that
correctly tells you when you have *not* found one, so you do not deploy
real capital against a backtest that was never real. A strategy that looks
good only because of an unshifted signal, an unpurged validation split, an
undisclosed parameter search, or a cherry-picked ticker will lose money in
exactly the way its backtest never predicted, because the backtest was
answering a different, easier question than "would this have worked live."
Most of what separates a durable trading process from an expensive lesson
is not finding a better signal. It is refusing to believe a number until
it has survived every check in this document, and most numbers do not.

---

## Further reading

- Lopez de Prado, M. (2018). *Advances in Financial Machine Learning.*
  Wiley. Chapter 7 covers purging and embargo in cross-validation directly;
  the book more broadly is the source for most of the validation
  methodology in `validation.py`.
- Bailey, D. and Lopez de Prado, M. (2014). "The Deflated Sharpe Ratio:
  Correcting for Selection Bias, Backtest Overfitting and Non-Normality."
  *Journal of Portfolio Management.* The source for `deflated_sharpe_ratio`
  and `expected_max_sharpe` in `metrics.py`.
- Bailey, D. and Lopez de Prado, M. (2012). "The Sharpe Ratio Efficient
  Frontier." *Journal of Risk.* The source for `probabilistic_sharpe_ratio`
  and `minimum_track_record_length` in `metrics.py`.
