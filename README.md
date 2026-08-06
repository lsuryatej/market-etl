# Market Data ETL & Analysis Pipeline

A production-ready Python pipeline for fetching, cleaning, and analyzing stock market data. This project provides a reliable foundation for technical analysis with built-in support for common indicators, visualization tools, and exploratory data analysis.

## 🎯 Overview

This project implements a complete end-to-end pipeline for:
- Downloading historical OHLCV (Open, High, Low, Close, Volume) data
- Cleaning and preprocessing time series data
- Computing technical indicators (SMA, EMA, RSI, Bollinger Bands, VWAP)
- Generating interactive visualizations and insights

Perfect for beginners learning data engineering and quantitative finance, or as a starting point for algorithmic trading research.

## 📁 Project Structure

```
market-etl/
├── src/                    # Source code modules
│   ├── data_loader.py     # Download market data from yfinance
│   ├── preprocess.py      # Data cleaning and resampling
│   └── indicators.py      # Technical indicator calculations
├── notebooks/             # Jupyter notebooks for analysis
│   └── eda.ipynb         # Exploratory data analysis
├── data/                  # Downloaded data (Git ignored)
├── requirements.txt       # Python dependencies
├── README.md             # This file
└── BLOG_POST.md          # Blog post about the project
```

## 🚀 Quick Start

### Installation

1. Clone this repository:
```bash
git clone <repository-url>
cd market-etl
```

2. Create a virtual environment and install dependencies:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Running the Pipeline

#### Step 1: Fetch Market Data

Download historical data for a stock (using Reliance as an example):

```bash
python src/data_loader.py \
    --symbol RELIANCE.NS \
    --start 2020-01-01 \
    --end 2025-01-01 \
    --out data/reliance.parquet
```

**Parameters:**
- `--symbol`: Stock symbol (e.g., "RELIANCE.NS", "TCS.NS", "AAPL")
- `--start`: Start date in YYYY-MM-DD format
- `--end`: End date in YYYY-MM-DD format
- `--out`: Output file path

**Example with other symbols:**
```bash
# Nifty 50 stocks
python src/data_loader.py --symbol INFY.NS --start 2020-01-01 --end 2025-01-01 --out data/infy.parquet

# US stocks
python src/data_loader.py --symbol AAPL --start 2020-01-01 --end 2025-01-01 --out data/aapl.parquet
```

#### Step 2: Run Exploratory Analysis

Launch Jupyter Notebook and open the EDA notebook:

```bash
jupyter notebook notebooks/eda.ipynb
```

The notebook will:
1. Load and preprocess the downloaded data
2. Compute all technical indicators
3. Generate interactive visualizations using Plotly
4. Provide actionable insights on:
   - RSI overbought/oversold conditions
   - Bollinger Band volatility analysis
   - SMA/EMA crossover signals

## 📊 Features

### Technical Indicators Included

- **SMA (Simple Moving Average)**: Trend identification
- **EMA (Exponential Moving Average)**: Recent price emphasis
- **RSI (Relative Strength Index)**: Momentum and overbought/oversold conditions
- **Bollinger Bands**: Volatility and support/resistance levels
- **VWAP (Volume Weighted Average Price)**: Institutional price reference
- **MACD (Moving Average Convergence Divergence)**: Trend strength and momentum shifts via fast/slow EMA crossovers
- **Stochastic Oscillator (%K/%D)**: Momentum measured against the recent high-low range

### Data Pipeline Features

- **Retry Logic**: Automatic retry with exponential backoff for network issues
- **Data Integrity**: Forward/backward fill missing values
- **Timezone Handling**: Automatic timezone normalization
- **Resampling**: Support for weekly/monthly aggregations
- **Storage**: Efficient Parquet format for fast I/O

## 🔧 Usage Examples

### Using the Preprocessing Module

```python
from src.preprocess import preprocess_data
import pandas as pd

df = pd.read_parquet('data/reliance.parquet')
df_cleaned = preprocess_data(df, resample_freq='W')  # Resample to weekly
```

### Computing Individual Indicators

```python
from src.indicators import compute_rsi, compute_bollinger_bands, compute_macd, compute_stochastic

rsi = compute_rsi(df['Close'], window=14)
bb_middle, bb_upper, bb_lower = compute_bollinger_bands(df['Close'], window=20)
macd_line, signal_line, histogram = compute_macd(df['Close'])
percent_k, percent_d = compute_stochastic(df)
```

### Adding All Indicators at Once

```python
from src.indicators import add_all_indicators

df_with_indicators = add_all_indicators(df)
```

## 📈 Key Insights from Analysis

Based on the EDA notebook, this pipeline typically reveals:

1. **RSI Extremes**: Overbought conditions (RSI > 70) often coincide with price peaks, while oversold conditions (RSI < 30) may signal buying opportunities.

2. **Volatility Squeezes**: Periods of low Bollinger Band width often precede significant price movements.

3. **Trend Signals**: EMA crossing above SMA (Golden Cross) can indicate bullish momentum, while the opposite (Death Cross) may signal bearish trends.

## 🧪 Testing Checklist

- [x] Data loader handles 500+ rows and network failures
- [x] All indicators produce mathematically correct results
- [x] Notebook runs from scratch in <5 minutes
- [x] End-to-end pipeline executes without manual intervention

## 💰 Cost

- **Free**: All data sources (Yahoo Finance) and computation run locally
- **Optional**: Premium data APIs available if needed (₹0–₹4,000/month)

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Add more technical indicators
- Implement additional data sources
- Improve visualization capabilities
- Optimize performance

## 📝 License

This project is open source and available for educational and research purposes.

## 🙏 Acknowledgments

- yfinance for free market data access
- Plotly for interactive visualizations
- The open-source Python data science community

## 📧 Contact

For questions or feedback, please open an issue on GitHub.

---

**Built with ❤️ for learning quantitative finance and data engineering**
