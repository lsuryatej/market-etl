"""
Backtesting Module
Simulates simple crossover strategies against historical OHLCV data and
compares performance to a buy-and-hold baseline.
"""

import argparse

import numpy as np
import pandas as pd

from indicators import add_all_indicators


def generate_signals(df, strategy="macd"):
    """
    Generate long/flat position signals for a strategy.

    Args:
        df: DataFrame that already has indicator columns from add_all_indicators
        strategy: One of "macd" (MACD line crosses above/below signal line)
            or "sma_ema" (EMA crosses above/below SMA)

    Returns:
        Series of positions: 1 while long, 0 while flat, indexed like df
    """
    if strategy == "macd":
        long_condition = df["MACD"] > df["MACD_Signal"]
    elif strategy == "sma_ema":
        long_condition = df["EMA"] > df["SMA"]
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    return long_condition.astype(int)


def run_backtest(df, strategy="macd", initial_capital=100_000.0):
    """
    Run a crossover strategy backtest against a buy-and-hold baseline.

    Args:
        df: DataFrame with OHLCV columns (indicators are computed internally)
        strategy: Strategy name, see generate_signals()
        initial_capital: Starting portfolio value

    Returns:
        DataFrame indexed like df with columns:
            position, strategy_return, strategy_equity, buy_hold_equity
    """
    df = add_all_indicators(df.copy())

    position = generate_signals(df, strategy)
    # Trade on the day after a signal fires, since the signal is only known
    # at the close of the day it forms.
    position = position.shift(1).fillna(0)

    daily_return = df["Close"].pct_change().fillna(0)

    strategy_return = daily_return * position
    strategy_equity = initial_capital * (1 + strategy_return).cumprod()
    buy_hold_equity = initial_capital * (1 + daily_return).cumprod()

    result = pd.DataFrame(
        {
            "position": position,
            "strategy_return": strategy_return,
            "strategy_equity": strategy_equity,
            "buy_hold_equity": buy_hold_equity,
        },
        index=df.index,
    )

    return result


def compute_metrics(result, periods_per_year=252):
    """
    Compute performance metrics for a backtest result.

    Args:
        result: DataFrame produced by run_backtest()
        periods_per_year: Trading periods per year, used to annualize returns

    Returns:
        Dict of metrics for both the strategy and buy-and-hold baseline
    """
    def _metrics(equity, returns):
        total_return = equity.iloc[-1] / equity.iloc[0] - 1
        n_periods = len(equity)
        years = n_periods / periods_per_year
        cagr = (equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1 if years > 0 else np.nan

        running_max = equity.cummax()
        drawdown = equity / running_max - 1
        max_drawdown = drawdown.min()

        vol = returns.std() * np.sqrt(periods_per_year)
        sharpe = (returns.mean() * periods_per_year) / vol if vol > 0 else np.nan

        winning_days = (returns > 0).sum()
        active_days = (returns != 0).sum()
        win_rate = winning_days / active_days if active_days > 0 else np.nan

        return {
            "total_return": total_return,
            "cagr": cagr,
            "max_drawdown": max_drawdown,
            "sharpe_ratio": sharpe,
            "win_rate": win_rate,
        }

    buy_hold_returns = result["buy_hold_equity"].pct_change().fillna(0)

    return {
        "strategy": _metrics(result["strategy_equity"], result["strategy_return"]),
        "buy_and_hold": _metrics(result["buy_hold_equity"], buy_hold_returns),
    }


def main():
    """CLI entry point for running a backtest against a saved Parquet file."""
    parser = argparse.ArgumentParser(
        description="Backtest a crossover strategy against historical OHLCV data"
    )
    parser.add_argument("--data", type=str, required=True, help="Path to input Parquet file")
    parser.add_argument(
        "--strategy",
        type=str,
        default="macd",
        choices=["macd", "sma_ema"],
        help="Strategy to backtest",
    )
    parser.add_argument(
        "--capital", type=float, default=100_000.0, help="Initial capital"
    )

    args = parser.parse_args()

    df = pd.read_parquet(args.data)
    result = run_backtest(df, strategy=args.strategy, initial_capital=args.capital)
    metrics = compute_metrics(result)

    print(f"Backtest: {args.strategy} strategy on {args.data}")
    print(f"Period: {result.index[0].date()} to {result.index[-1].date()} ({len(result)} rows)")
    print()
    for label, m in metrics.items():
        print(f"[{label}]")
        print(f"  Total return:  {m['total_return']:.2%}")
        print(f"  CAGR:          {m['cagr']:.2%}")
        print(f"  Max drawdown:  {m['max_drawdown']:.2%}")
        print(f"  Sharpe ratio:  {m['sharpe_ratio']:.2f}")
        print(f"  Win rate:      {m['win_rate']:.2%}")
        print()


if __name__ == "__main__":
    main()
