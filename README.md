# Market Data ETL & Analysis Pipeline

A Python pipeline for fetching, cleaning, analyzing, and backtesting stock market data. It downloads historical OHLCV data, computes technical indicators, visualizes them in an interactive notebook, and includes a small toolkit for backtesting, multi-stock comparison, a baseline ML predictor, near-real-time price polling, and local storage in SQLite.

It's built as a learning project for data engineering and quantitative finance basics — every module is short, readable, and meant to be extended.

## Overview

The pipeline is organized into independent stages, each usable on its own or chained together:

1. **Download** historical OHLCV (Open, High, Low, Close, Volume) data for any symbol yfinance supports
2. **Clean** it — timezone normalization, missing-value handling, optional resampling
3. **Compute indicators** — SMA, EMA, RSI, Bollinger Bands, VWAP, MACD, Stochastic Oscillator
4. **Explore** the result in an interactive Jupyter notebook (candlesticks, indicator overlays, correlation analysis, written insights)
5. **Backtest** simple crossover strategies against a buy-and-hold baseline
6. **Compare** multiple symbols side by side (returns, volatility, correlation)
7. **Predict** next-day returns with a baseline ML model (and see honestly how hard that is to do well)
8. **Store** everything in a local SQLite database instead of re-downloading each time
9. **Poll** near-real-time prices between market updates

## Project Structure

```
market-etl/
├── src/
│   ├── data_loader.py   # Download OHLCV data via yfinance, save as Parquet
│   ├── preprocess.py    # Timezone handling, fill missing values, resampling
│   ├── indicators.py    # SMA, EMA, RSI, Bollinger Bands, VWAP, MACD, Stochastic
│   ├── backtest.py      # Crossover strategy backtesting vs. buy-and-hold
│   ├── compare.py       # Multi-symbol performance & correlation comparison
│   ├── predict.py       # Baseline ML next-day return prediction
│   ├── db.py            # SQLite storage for OHLCV data
│   └── live_stream.py   # Polling-based near-real-time price capture
├── notebooks/
│   └── eda.ipynb        # Exploratory analysis with charts and written insights
├── data/                # Downloaded data and local databases (git-ignored)
├── requirements.txt
├── README.md            # This file
├── PROJECT_SUMMARY.md   # Status, testing history, deliverables checklist
└── info.md              # A blog-style write-up of how the pipeline works
```

## Quick Start

### Installation

```bash
git clone <repository-url>
cd market-etl
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 1. Download data

```bash
python src/data_loader.py \
    --symbol RELIANCE.NS \
    --start 2020-01-01 \
    --end 2025-01-01 \
    --out data/reliance.parquet
```

`--symbol` accepts anything yfinance resolves — Indian tickers like `RELIANCE.NS`, `TCS.NS`, `INFY.NS`, or US tickers like `AAPL`, `TSLA`. Downloads retry automatically on network failure and are saved to Parquet for fast reloading.

### 2. Explore in the notebook

```bash
jupyter notebook notebooks/eda.ipynb
```

Loads the data, computes all seven indicators, and renders:
- A candlestick chart with SMA/EMA/Bollinger Band overlays, volume, and RSI
- A separate MACD + Stochastic Oscillator panel
- A correlation heatmap across all indicators
- Written insights grounded in the actual numbers computed from the data

### 3. Backtest a strategy

```bash
python src/backtest.py --data data/reliance.parquet --strategy macd
```

Simulates going long whenever MACD is above its signal line (or, with `--strategy sma_ema`, whenever EMA is above SMA) and reports total return, CAGR, max drawdown, Sharpe ratio, and win rate against a buy-and-hold baseline over the same period. Signals only trade on the day *after* they form, since real trading can't act on a signal before it exists.

### 4. Compare multiple stocks

```bash
python src/compare.py --symbols RELIANCE.NS,TCS.NS,INFY.NS --start 2020-01-01 --end 2025-01-01
```

Downloads each symbol, then prints a per-symbol summary (total return, annualized volatility, Sharpe ratio, max drawdown) and a return-correlation matrix. Pass `--out summary.csv` to save the table.

### 5. Predict next-day returns (baseline model)

```bash
python src/predict.py --data data/reliance.parquet --model random_forest
```

Trains a model (`random_forest` or `linear`) on lagged returns and indicator values to predict the next trading day's *return*, evaluated on a strictly later, held-out time slice (no shuffling, no lookahead). It's compared against a naive "no change" baseline.

**Be honest about what this shows**: on real data, this baseline typically comes close to — or slightly underperforms — the naive baseline, with directional accuracy near 50%. That's not a bug. It's a hands-on demonstration of market efficiency: daily returns from lagged price-derived features alone are close to unpredictable. Treat this as a template for feature engineering experiments, not a trading signal.

### 6. Store data locally instead of re-downloading

```bash
python src/db.py --db data/market.db --symbol RELIANCE.NS --data data/reliance.parquet --show
```

Upserts OHLCV rows into a local SQLite database (safe to re-run — rows for the same symbol/date are overwritten, not duplicated). Query it back with `load_ohlcv()` or list everything stored with `list_symbols()`.

### 7. Poll near-real-time prices

```bash
python src/live_stream.py --symbol AAPL --out data/aapl_stream.csv --interval 5 --duration 60
```

yfinance has no push/websocket feed on the free tier, so this polls the latest price every `--interval` seconds and appends it to a CSV. Omit `--duration` to run until you press Ctrl+C.

## Technical Indicators

| Indicator | What it measures | Function |
|---|---|---|
| SMA | Trend, smoothed | `compute_sma` |
| EMA | Trend, weighted toward recent prices | `compute_ema` |
| RSI | Momentum, overbought/oversold (0–100) | `compute_rsi` |
| Bollinger Bands | Volatility, support/resistance | `compute_bollinger_bands` |
| VWAP | Institutional reference price | `compute_vwap` |
| MACD | Trend strength via EMA crossovers | `compute_macd` |
| Stochastic Oscillator | Momentum vs. recent high/low range | `compute_stochastic` |

```python
from src.indicators import add_all_indicators

df_with_indicators = add_all_indicators(df)  # adds all seven at once
```

Or compute any one individually:

```python
from src.indicators import compute_rsi, compute_macd, compute_stochastic

rsi = compute_rsi(df['Close'], window=14)
macd_line, signal_line, histogram = compute_macd(df['Close'])
percent_k, percent_d = compute_stochastic(df)
```

## Data Pipeline Features

- **Retry logic**: automatic retry with delay for network issues in `data_loader.py`
- **Data integrity**: forward/backward fill missing values in `preprocess.py`
- **Timezone handling**: automatic UTC normalization
- **Resampling**: optional weekly/monthly aggregation
- **Storage**: Parquet for archival, SQLite for queryable local storage

## Testing

```bash
python src/data_loader.py --symbol RELIANCE.NS --start 2020-01-01 --end 2025-01-01 --out data/reliance.parquet
python src/backtest.py --data data/reliance.parquet --strategy macd
python src/predict.py --data data/reliance.parquet --model linear
```

See `PROJECT_SUMMARY.md` for the full testing history and results.

## Cost

Free — Yahoo Finance data and all computation run locally. No paid API keys required.

## Contributing

Contributions are welcome:
- Add more technical indicators
- Extend the backtester with more strategies or position sizing
- Add richer features to the ML baseline (cross-asset signals, macro data)
- Swap SQLite for a hosted database if you outgrow local storage

## License

Open source, for educational and research purposes.
