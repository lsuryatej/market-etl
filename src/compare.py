"""
Multi-Stock Comparison Module
Loads several symbols side by side and compares their performance.
"""

import argparse

import numpy as np
import pandas as pd

from data_loader import download_data
from preprocess import preprocess_data


def load_multiple(symbols, start_date, end_date):
    """
    Download and preprocess data for multiple symbols.

    Args:
        symbols: List of stock symbols (e.g., ['RELIANCE.NS', 'TCS.NS'])
        start_date: Start date in 'YYYY-MM-DD' format
        end_date: End date in 'YYYY-MM-DD' format

    Returns:
        Dict mapping symbol -> preprocessed DataFrame
    """
    data = {}
    for symbol in symbols:
        df = download_data(symbol, start_date, end_date)
        data[symbol] = preprocess_data(df)
    return data


def normalized_close(data):
    """
    Build a DataFrame of each symbol's Close price rebased to 100 at the
    start of the overlapping date range, so relative performance is
    directly comparable regardless of price scale.

    Args:
        data: Dict mapping symbol -> DataFrame with a Close column

    Returns:
        DataFrame with one column per symbol, indexed by date
    """
    closes = pd.DataFrame({symbol: df["Close"] for symbol, df in data.items()})
    closes = closes.dropna(how="any")
    return 100 * closes / closes.iloc[0]


def summary_table(data, periods_per_year=252):
    """
    Compute a per-symbol comparison table.

    Args:
        data: Dict mapping symbol -> DataFrame with a Close column
        periods_per_year: Trading periods per year, used to annualize

    Returns:
        DataFrame indexed by symbol with total_return, annualized_volatility,
        sharpe_ratio, and max_drawdown columns
    """
    rows = {}
    for symbol, df in data.items():
        close = df["Close"].dropna()
        returns = close.pct_change().dropna()

        total_return = close.iloc[-1] / close.iloc[0] - 1
        annualized_vol = returns.std() * np.sqrt(periods_per_year)
        sharpe = (
            (returns.mean() * periods_per_year) / annualized_vol
            if annualized_vol > 0
            else np.nan
        )

        running_max = close.cummax()
        max_drawdown = (close / running_max - 1).min()

        rows[symbol] = {
            "total_return": total_return,
            "annualized_volatility": annualized_vol,
            "sharpe_ratio": sharpe,
            "max_drawdown": max_drawdown,
        }

    return pd.DataFrame(rows).T


def correlation_matrix(data):
    """
    Compute the pairwise correlation of daily returns across symbols.

    Args:
        data: Dict mapping symbol -> DataFrame with a Close column

    Returns:
        DataFrame correlation matrix indexed and columned by symbol
    """
    returns = pd.DataFrame(
        {symbol: df["Close"].pct_change() for symbol, df in data.items()}
    )
    return returns.corr()


def main():
    """CLI entry point for comparing multiple symbols."""
    parser = argparse.ArgumentParser(
        description="Download and compare multiple stock symbols"
    )
    parser.add_argument(
        "--symbols",
        type=str,
        required=True,
        help="Comma-separated list of symbols, e.g. RELIANCE.NS,TCS.NS,INFY.NS",
    )
    parser.add_argument("--start", type=str, required=True, help="Start date YYYY-MM-DD")
    parser.add_argument("--end", type=str, required=True, help="End date YYYY-MM-DD")
    parser.add_argument(
        "--out", type=str, default=None, help="Optional CSV path to save the summary table"
    )

    args = parser.parse_args()
    symbols = [s.strip() for s in args.symbols.split(",")]

    data = load_multiple(symbols, args.start, args.end)
    summary = summary_table(data)
    corr = correlation_matrix(data)

    print("Performance summary:")
    print(summary.to_string(float_format=lambda x: f"{x:.4f}"))
    print()
    print("Return correlation matrix:")
    print(corr.to_string(float_format=lambda x: f"{x:.2f}"))

    if args.out:
        summary.to_csv(args.out)
        print(f"\nSummary saved to {args.out}")


if __name__ == "__main__":
    main()
