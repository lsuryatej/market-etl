# market-etl

[![tests](https://github.com/lsuryatej/market-etl/actions/workflows/tests.yml/badge.svg)](https://github.com/lsuryatej/market-etl/actions/workflows/tests.yml)

A quantitative research platform for US and Indian equities, built to answer one question honestly: **does this strategy actually work, or does it just look like it does?**

Most retail backtesting projects are built to find edge. This one is built to destroy it. Every component exists to strip away a specific way a backtest can flatter itself, and the headline results below are negative because that is what the data said.

```bash
pip install -r requirements.txt
python -m pytest              # 342 tests
python src/backtest.py --data data/aapl.parquet --benchmark data/spy.parquet --mode walk-forward
```

---

## What it found

Four studies, all negative, all documented in full.

**A promising strategy did not survive contact with a basket it did not choose.** MACD walk-forward optimized on AAPL returned out-of-sample Sharpe 1.28 against buy-and-hold's 1.11, with 17.3% annualized alpha. That looked like a discovery until it was run on 16 large caps deliberately stacked with decade losers. Win rate against buy-and-hold fell to 7/16. Pooled across three strategies and 48 combinations, the mean Sharpe edge of **-0.091 is significant at p=0.045, in the wrong direction**. Zero of 48 cleared a Deflated Sharpe of 0.95. Full writeup in [`docs/FINDINGS.md`](docs/FINDINGS.md).

**No forecasting analyst beat a baseline that always says "up" — including a real LLM.** Across 26,050 resolved predictions on 10 tickers over a decade, the measured up-day base rate was **55.60%**; the best non-baseline analyst managed 50.88%, and paired McNemar tests put all four significantly *worse*. A later pilot with a live Claude analyst landed at **48.47% against a 57.97% baseline** (p=0.035), losing because it reads momentum oscillators and calls mean reversion. Full writeup in [`docs/AGENT_EVAL.md`](docs/AGENT_EVAL.md).

**No portfolio optimizer beat naive equal weighting.** 27 large caps, 15 years, 47 out-of-sample folds, costs charged. Best net Sharpe belonged to the method that estimates nothing: **equal weight at 0.968**. Inverse volatility, risk parity, and both minimum variance variants were all significantly *worse* (p between 0.0004 and 0.003). Maximum Sharpe returned more but took more volatility to do it, missed significance at p=0.27, drew down six points deeper, and quietly collapsed 27 holdings into an effective 4.2. Full writeup in [`docs/PORTFOLIO.md`](docs/PORTFOLIO.md).

**Indian transaction costs destroy the same strategies outright.** 19 NSE large caps, same walk-forward method. MACD beat buy-and-hold on **0 of 19** tickers. Running identical price data through both cost models isolates friction: MACD loses **298 basis points** of annualized return moving from US to Indian costs, and its win rate falls from 36.8% to zero. But rsi_reversion loses only 18 basis points, because it trades 6.0x a year against MACD's 17.2x. **Cost damage scales with turnover, not with which signal you picked.** Full writeup in [`docs/INDIA.md`](docs/INDIA.md).

None of these is a failed project. Detecting that an edge is not real, before funding it, is the useful output.

---

## Why the negative results are the point

Three specific traps, each with a measured demonstration in this repo:

**Multiple testing.** Take one return series with Sharpe 1.27. Its Deflated Sharpe Ratio reads 0.90 if you tested one strategy, 0.26 if you tested twenty, 0.04 if you tested five hundred. Identical returns; the only thing that changed is how honestly you counted your search. Every parameter tweak is a trial, and almost nobody counts them.

**Selection bias in the asset, not just the strategy.** AAPL was the best-performing US large cap of its decade. Finding a strategy that works on it proves close to nothing, and removing it from the basket barely moved the average, meaning the result was one lucky draw from a distribution already centered below zero.

**Beta suppression masquerading as skill.** A long/flat strategy sits in cash much of the time. Mean strategy beta here was 0.42 against buy-and-hold's 0.87. That mechanically lowers measured volatility and inflates Sharpe with no timing skill whatsoever. Low volatility from being absent is not low volatility from being smart.

The concepts behind all of this are taught, with worked examples, in [`docs/CONCEPTS.md`](docs/CONCEPTS.md).

---

## Architecture

```
src/
├── data_loader.py    Download OHLCV via yfinance, retry logic, Parquet output
├── preprocess.py     Timezone normalization, missing values, resampling
├── indicators.py     SMA, EMA, RSI, Bollinger, VWAP, MACD, Stochastic
├── costs.py          Transaction costs: US and Indian equity structures
├── metrics.py        Sharpe, Sortino, Calmar, VaR/CVaR, alpha/beta,
│                     Probabilistic + Deflated Sharpe, Min Track Record Length
├── validation.py     Walk-forward and purged K-fold with embargo, leakage detector
├── backtest.py       Execution timing, turnover costs, walk-forward optimization
├── compare.py        Multi-symbol performance and correlation
├── predict.py        ML return prediction, walk-forward and leakage-checked
├── db.py             SQLite storage for OHLCV
├── live_stream.py    Polling-based near-real-time prices
├── brief.py          Daily brief content, standardized moves, near-trigger signals
├── brief_render.py   Markdown and terminal rendering
├── agent/
│   ├── schema.py     Thesis: a structured, falsifiable prediction
│   ├── context.py    Strictly point-in-time evidence packet
│   ├── analysts.py   Baseline roster plus optional Claude analyst
│   ├── store.py      Append-only prediction log
│   ├── scorer.py     Resolve predictions against realized outcomes
│   ├── evaluate.py   Accuracy, Brier, calibration, IC, paired significance
│   └── runner.py     Orchestration and CLI
└── portfolio/
    ├── sizing.py       Fixed-fractional, volatility targeting, Kelly
    ├── construction.py Equal weight, inverse vol, risk parity, min variance,
    │                   max Sharpe, Ledoit-Wolf shrinkage
    ├── risk.py         Risk contributions, concentration, correlation, beta
    ├── rebalance.py    Calendar and band rebalancing with costs
    └── currency.py     USD/INR translation and attribution for Indian residents
```

### The four corrections in the backtest engine

| Correction | What it prevents |
|---|---|
| Signals trade one period late | Acting on information you did not have yet |
| Costs charged on turnover | Fast strategies looking free when they are not |
| Parameters fit in-sample, scored out-of-sample | Reporting curve-fit as discovery |
| Deflated Sharpe and benchmark-relative alpha | Confusing luck and market exposure with skill |

### Transaction costs are structural, not a detail

A liquid US large cap round-trips at roughly **4 basis points**. The Indian delivery equivalent costs about **33 basis points**, driven mostly by Securities Transaction Tax charged on both sides. Both models are in `costs.py`, and [`docs/INDIA.md`](docs/INDIA.md) measures what that difference actually does.

The hurdle it creates, at 33.22 bps a round trip:

| Annualized turnover | Annual cost drag |
|---|---|
| 1x | 0.33% |
| 5x | 1.66% |
| 10x | 3.32% |
| 20x | 6.64% |

At MACD's measured 17.2x turnover that is roughly **5.7% of gross annual edge consumed before anything reaches the account**. A 2% gross edge cannot survive five round trips a year.

---

## The agent layer

An analyst produces a structured `Thesis`: a direction, a confidence, a horizon, and the claims and risks behind it. Predictions are logged immutably and scored later against what actually happened.

The design commitments that make the measurement mean something:

- **`AlwaysUpAnalyst` is the baseline that counts.** Equities drift upward, so beating a coin flip is not evidence of anything. Comparing against 50% instead of the measured base rate is how results quietly overstate themselves.
- **Calibration is reported alongside accuracy.** A forecaster claiming 90% confidence and landing 60% scores worse on Brier than one claiming 60% and landing 60%, despite identical accuracy. Only the second gives you confidence you could size a position from.
- **Comparisons are paired.** Two analysts predicting the same ticker on the same day are not independent samples, so McNemar's test on discordant pairs is the correct instrument.
- **Context is strictly point-in-time.** Verified by poisoning every future row with 1000x prices and confirming no context field moved.

`ClaudeAnalyst` has now run. It lost, and how it lost is the useful part: **48.47% accuracy against a 57.97% always-up baseline**, significantly worse on the paired test (p=0.035). It called "down" on 55.6% of days in a rising market, and the reason is measurable — mean RSI was 57.1 when it predicted a decline versus 45.6 when it predicted a rise (p<0.0001). It reads momentum oscillators and calls mean reversion, which is competent textbook technical analysis, and the technique does not work. On overbought days it called "down" 74.5% of the time and was right 45.9% of the time.

Worth noting: it is *better calibrated* than analysts that beat it on accuracy. A system sizing positions from its stated confidence would size them sensibly and point them the wrong way.

Running it requires an API key and the optional `anthropic` package. Every other analyst is deterministic, so the pipeline is fully runnable and testable with no API access, and the test suite never touches the network.

---

## The portfolio layer

Sizing, construction, risk attribution, rebalancing, and currency translation. Three things in here are worth knowing even if you never run the code:

**Full Kelly is a trap.** It maximizes long-run growth only if your edge estimate is exact. Overestimate by 2x and bet full Kelly and you are at 2x optimal, which is where expected growth turns negative. Even a correct estimate produces routine 50% drawdowns. `fractional_kelly` exists because a quarter to a half is what survives estimation error.

**Effective number of holdings, not position count.** A 70/10/10/10 book holds four positions and an effective 1.92. `risk.concentration` reports it, and it is the fastest way to catch yourself mistaking count for diversification.

**Covariance estimation matters more than the objective.** Sample covariance is badly conditioned when assets approach observations in number, and optimizers amplify that error into extreme weights. On 40 assets over 60 observations, Ledoit-Wolf shrinkage improved the condition number 51x. Fixing inputs beats fixing optimizers.

For Indian residents holding US equities, `currency.py` handles the translation properly: returns compound multiplicatively, so a 10% dollar gain with a 5% rupee depreciation is 15.5% and not 15%. Attribution separates the asset move from the currency move, since the rupee's long slide has been an unhedged bet most investors did not consciously choose.

---

## Usage

```bash
# Download data
python src/data_loader.py --symbol AAPL --start 2015-01-01 --end 2025-01-01 --out data/aapl.parquet

# Rank strategies with costs, benchmark alpha, and deflated Sharpe
python src/backtest.py --data data/aapl.parquet --benchmark data/spy.parquet --mode compare

# See how much of an "edge" is parameter mining
python src/backtest.py --data data/aapl.parquet --mode sweep --strategy macd

# The number that actually matters
python src/backtest.py --data data/aapl.parquet --mode walk-forward --strategy macd

# What friction removes
python src/backtest.py --data data/aapl.parquet --mode cost-impact --strategy macd

# Does it generalize beyond the ticker you picked?
python scripts/generalization_study.py --strategies macd sma_ema

# Score analysts against the always-up baseline
python scripts/agent_eval.py --tickers AAPL MSFT JNJ --start 2015-01-01 --end 2025-01-01

# Can any optimizer beat 1/N out of sample?
python scripts/portfolio_study.py

# Morning brief: what moved, what is near a signal, where risk sits
python scripts/daily_brief.py --tickers AAPL MSFT SPY --format markdown
```

Explore interactively in `notebooks/eda.ipynb`.

---

## Testing

```bash
python -m pytest              # 342 tests
```

The suite protects statistical invariants rather than chasing coverage. Two tests carry most of the weight:

- **No-edge test.** Across ten random-walk seeds, no strategy may produce mean Sharpe above 0.35. The engine must not manufacture returns from noise.
- **Look-ahead test.** A signal that peeks at tomorrow must score above Sharpe 5, proving the engine would catch the bug if it were ever reintroduced. On the same data, honest MACD scores 0.05.

Closed-form anchors are checked exactly: Sharpe to 1e-9, beta against self of 1.0, injected alpha recovered precisely, a constant 0.5 forecaster scoring Brier 0.25, and sklearn's shuffled `KFold` failing the leakage detector on 3,961 rows.

---

## Documentation

| Document | Contents |
|---|---|
| [`docs/CONCEPTS.md`](docs/CONCEPTS.md) | The finance, taught through this repo's own measured numbers |
| [`docs/FINDINGS.md`](docs/FINDINGS.md) | Whether the MACD edge generalizes. It does not. |
| [`docs/AGENT_EVAL.md`](docs/AGENT_EVAL.md) | Whether any analyst beats always-up. None did. |
| [`docs/PORTFOLIO.md`](docs/PORTFOLIO.md) | Whether any optimizer beats 1/N. None did. |
| [`docs/INDIA.md`](docs/INDIA.md) | What 33bps does to strategies that already failed at 4bps. |

---

## What this is not

It does not place orders and has no broker integration, by deliberate choice. It is a research and signals tool.

It does not use point-in-time index constituents, so the basket studies retain some survivorship bias even though decade losers were included on purpose. It models retail order sizes in liquid names, so the cost estimates understate impact for large orders or thin tickers. Results cover US large caps from 2015 to 2024, a period containing exactly one sustained bull market and two brief crashes, which is not enough regime variety to generalize confidently.

Nothing here is investment advice.

---

## License

Open source, for educational and research purposes.
