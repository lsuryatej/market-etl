"""
Backtesting Engine
==================

What this module does differently from a naive backtest
-------------------------------------------------------
Four things, each of which typically moves results from "promising" to
"honest":

**1. Signals trade one period late.** A signal computed from Monday's close
cannot be traded at Monday's close -- you learn it after the bell. Every
position series here is shifted forward one period before it earns anything.
Skipping this shift is the single most common bug in retail backtests and it
manufactures returns out of nothing.

**2. Costs are charged on turnover.** See `costs.py`. Strategies pay every
time they change position.

**3. Parameters are chosen in-sample and evaluated out-of-sample.**
`walk_forward_optimize` picks the best parameters using only training data,
then applies them to the following unseen period, and stitches those
out-of-sample slices into one track record. The gap between in-sample and
out-of-sample performance is the honest measure of how much of your result
was pattern and how much was fitting.

**4. Results are reported against a benchmark and deflated for search.**
Beating buy-and-hold on one stock is not evidence of skill if you had to try
forty variants to find it, and it is not evidence of alpha if you were simply
holding more market risk. `metrics.py` handles both corrections.

Positions
---------
A position is a fraction of capital: 0.0 is flat, 1.0 is fully long. This
engine is long/flat by default because that matches a research-only,
cash-account workflow. Shorting is expressible (negative positions) but
carries borrow costs this module does not model.
"""

import argparse
import itertools

import numpy as np
import pandas as pd

from costs import USEquityCostModel, apply_costs_to_positions, turnover_stats
from indicators import add_all_indicators
from metrics import TRADING_DAYS_PER_YEAR, format_summary, summarize


# ---------------------------------------------------------------------------
# Signal generation
# ---------------------------------------------------------------------------

def signal_macd(df, fast=12, slow=26, signal=9):
    """Long while the MACD line is above its signal line."""
    from indicators import compute_macd
    macd_line, signal_line, _ = compute_macd(df["Close"], fast, slow, signal)
    return (macd_line > signal_line).astype(float)


def signal_sma_ema(df, sma_window=20, ema_window=20):
    """Long while the EMA is above the SMA."""
    from indicators import compute_ema, compute_sma
    sma = compute_sma(df["Close"], sma_window)
    ema = compute_ema(df["Close"], ema_window)
    return (ema > sma).astype(float)


def signal_sma_cross(df, fast=50, slow=200):
    """Classic golden/death cross: long while the fast SMA exceeds the slow SMA."""
    from indicators import compute_sma
    return (compute_sma(df["Close"], fast) > compute_sma(df["Close"], slow)).astype(float)


def signal_rsi_reversion(df, window=14, oversold=30, overbought=70):
    """
    Mean reversion: buy when RSI drops below `oversold`, exit when it rises
    above `overbought`. Holds the position in between rather than flipping
    every day, which keeps turnover (and therefore cost) manageable.
    """
    from indicators import compute_rsi
    rsi = compute_rsi(df["Close"], window)

    position = pd.Series(np.nan, index=df.index)
    position[rsi < oversold] = 1.0
    position[rsi > overbought] = 0.0
    return position.ffill().fillna(0.0)


def signal_bollinger_reversion(df, window=20, std_dev=2.0):
    """Buy when price closes below the lower band, exit at the midline."""
    from indicators import compute_bollinger_bands
    middle, _, lower = compute_bollinger_bands(df["Close"], window, std_dev)

    position = pd.Series(np.nan, index=df.index)
    position[df["Close"] < lower] = 1.0
    position[df["Close"] > middle] = 0.0
    return position.ffill().fillna(0.0)


def signal_buy_and_hold(df):
    """Always fully invested. The benchmark every strategy must actually beat."""
    return pd.Series(1.0, index=df.index)


STRATEGIES = {
    "macd": signal_macd,
    "sma_ema": signal_sma_ema,
    "sma_cross": signal_sma_cross,
    "rsi_reversion": signal_rsi_reversion,
    "bollinger_reversion": signal_bollinger_reversion,
    "buy_and_hold": signal_buy_and_hold,
}

# Parameter grids used by the sweep and walk-forward optimizer. Every
# combination here counts as a trial for the deflated Sharpe ratio.
PARAM_GRIDS = {
    "macd": {"fast": [8, 12, 16], "slow": [21, 26, 34], "signal": [7, 9, 11]},
    "sma_ema": {"sma_window": [10, 20, 50], "ema_window": [10, 20, 50]},
    "sma_cross": {"fast": [20, 50], "slow": [100, 200]},
    "rsi_reversion": {"window": [7, 14, 21], "oversold": [20, 30], "overbought": [65, 70, 80]},
    "bollinger_reversion": {"window": [10, 20, 30], "std_dev": [1.5, 2.0, 2.5]},
    "buy_and_hold": {},
}


def generate_positions(df, strategy, **params):
    """
    Produce a raw (not yet time-shifted) position series for a strategy.

    Args:
        df: DataFrame with OHLCV columns
        strategy: Key into STRATEGIES
        **params: Strategy-specific parameters

    Returns:
        Series of target positions as fractions of capital

    Raises:
        ValueError: If the strategy name is unknown
    """
    if strategy not in STRATEGIES:
        raise ValueError(
            f"Unknown strategy {strategy!r}. Available: {sorted(STRATEGIES)}"
        )
    return STRATEGIES[strategy](df, **params)


# ---------------------------------------------------------------------------
# Core backtest
# ---------------------------------------------------------------------------

def backtest(df, strategy, cost_model=None, initial_capital=100_000.0, **params):
    """
    Run a single backtest with realistic execution timing and costs.

    Args:
        df: DataFrame with OHLCV columns and a DatetimeIndex
        strategy: Key into STRATEGIES
        cost_model: Cost model exposing cost_bps_per_side(). Defaults to
            USEquityCostModel(). Pass None explicitly via
            `cost_model=ZERO_COST` to see the fantasy version.
        initial_capital: Starting portfolio value
        **params: Strategy-specific parameters

    Returns:
        DataFrame indexed like df with columns:
            position: the position actually held that period (already shifted)
            gross_return: return before costs
            cost: cost drag for the period (negative or zero)
            net_return: return after costs
            equity: compounded net equity curve
    """
    if cost_model is None:
        cost_model = USEquityCostModel()

    raw_positions = generate_positions(df, strategy, **params)

    # A signal formed at the close of day t can only be traded from day t+1.
    positions = raw_positions.shift(1).fillna(0.0)

    asset_return = df["Close"].pct_change().fillna(0.0)
    gross_return = positions * asset_return

    cost_bps = cost_model.cost_bps_per_side() if cost_model else 0.0
    cost = apply_costs_to_positions(positions, cost_bps)

    net_return = gross_return + cost

    return pd.DataFrame({
        "position": positions,
        "gross_return": gross_return,
        "cost": cost,
        "net_return": net_return,
        "equity": initial_capital * (1 + net_return).cumprod(),
    }, index=df.index)


class _ZeroCostModel:
    """A cost model that charges nothing, for demonstrating what costs hide."""

    def cost_bps_per_side(self):
        return 0.0


ZERO_COST = _ZeroCostModel()


# ---------------------------------------------------------------------------
# Parameter sweeps and walk-forward optimization
# ---------------------------------------------------------------------------

def _param_combinations(grid):
    """Expand a parameter grid dict into a list of kwargs dicts."""
    if not grid:
        return [{}]
    keys = sorted(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))]


def sweep_parameters(df, strategy, grid=None, cost_model=None,
                     periods_per_year=TRADING_DAYS_PER_YEAR):
    """
    Evaluate every parameter combination in-sample.

    This function exists to make overfitting visible. Run it, look at how
    much better the best combination is than the median, and you have a
    direct read on how much of the "edge" is parameter mining. The count it
    returns feeds the deflated Sharpe ratio.

    Args:
        df: DataFrame with OHLCV columns
        strategy: Key into STRATEGIES
        grid: Parameter grid dict. Defaults to PARAM_GRIDS[strategy].
        cost_model: Cost model, defaults to USEquityCostModel()
        periods_per_year: Trading periods per year

    Returns:
        DataFrame sorted by Sharpe descending, one row per combination
    """
    grid = PARAM_GRIDS.get(strategy, {}) if grid is None else grid

    rows = []
    for params in _param_combinations(grid):
        result = backtest(df, strategy, cost_model, **params)
        stats = summarize(result["net_return"], periods_per_year=periods_per_year)
        rows.append({
            **params,
            "sharpe_ratio": stats["sharpe_ratio"],
            "annualized_return": stats["annualized_return"],
            "max_drawdown": stats["max_drawdown"],
        })

    return pd.DataFrame(rows).sort_values("sharpe_ratio", ascending=False).reset_index(drop=True)


def walk_forward_optimize(df, strategy, grid=None, n_splits=5, cost_model=None,
                          purge=1, periods_per_year=TRADING_DAYS_PER_YEAR):
    """
    Select parameters on training data and evaluate them on the next unseen
    slice, repeatedly, then stitch the out-of-sample slices together.

    This is the number that matters. In-sample Sharpe tells you how well you
    fit the past; this tells you what you would have earned running the
    process forward without knowing the future. A large gap between them is
    the definition of overfitting.

    Args:
        df: DataFrame with OHLCV columns
        strategy: Key into STRATEGIES
        grid: Parameter grid. Defaults to PARAM_GRIDS[strategy].
        n_splits: Number of walk-forward folds
        cost_model: Cost model, defaults to USEquityCostModel()
        purge: Periods to drop from the end of each training window
        periods_per_year: Trading periods per year

    Returns:
        Dict with:
            oos_returns: stitched out-of-sample net return series
            folds: list of per-fold records (chosen params, IS and OOS Sharpe)
            n_trials: total parameter evaluations performed
    """
    from validation import walk_forward_splits

    grid = PARAM_GRIDS.get(strategy, {}) if grid is None else grid
    combinations = _param_combinations(grid)

    oos_pieces = []
    folds = []
    n_trials = 0

    for fold, (train_idx, test_idx) in enumerate(
        walk_forward_splits(len(df), n_splits=n_splits, purge=purge)
    ):
        train_df = df.iloc[train_idx]
        # Include trailing training rows so indicators are warmed up before
        # the test window starts; only test-window returns are kept.
        warmup = min(train_idx[-1] + 1, 250)
        test_slice = slice(max(0, test_idx[0] - warmup), test_idx[-1] + 1)
        test_df = df.iloc[test_slice]

        best_params, best_sharpe = None, -np.inf
        for params in combinations:
            n_trials += 1
            is_result = backtest(train_df, strategy, cost_model, **params)
            sharpe = summarize(
                is_result["net_return"], periods_per_year=periods_per_year
            )["sharpe_ratio"]
            if not np.isnan(sharpe) and sharpe > best_sharpe:
                best_sharpe, best_params = sharpe, params

        if best_params is None:
            continue

        oos_result = backtest(test_df, strategy, cost_model, **best_params)
        oos_returns = oos_result["net_return"].loc[df.index[test_idx]]
        oos_pieces.append(oos_returns)

        folds.append({
            "fold": fold,
            "params": best_params,
            "in_sample_sharpe": best_sharpe,
            "out_of_sample_sharpe": summarize(
                oos_returns, periods_per_year=periods_per_year
            )["sharpe_ratio"],
            "n_train": len(train_idx),
            "n_test": len(test_idx),
        })

    stitched = pd.concat(oos_pieces) if oos_pieces else pd.Series(dtype=float)

    return {"oos_returns": stitched, "folds": folds, "n_trials": n_trials}


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def load_benchmark(path, index):
    """
    Load a benchmark price file and align its returns to a strategy's index.

    Args:
        path: Path to a Parquet file with a Close column
        index: Index to align to

    Returns:
        Series of benchmark returns, or None if path is falsy
    """
    if not path:
        return None
    bench = pd.read_parquet(path)
    return bench["Close"].pct_change().reindex(index).fillna(0.0)


def compare_strategies(df, benchmark_returns=None, cost_model=None,
                       strategies=None, periods_per_year=TRADING_DAYS_PER_YEAR):
    """
    Backtest every strategy at its default parameters and rank them.

    Args:
        df: DataFrame with OHLCV columns
        benchmark_returns: Optional benchmark return series
        cost_model: Cost model, defaults to USEquityCostModel()
        strategies: Iterable of strategy names. Defaults to all of them.
        periods_per_year: Trading periods per year

    Returns:
        DataFrame of metrics, one row per strategy, sorted by Sharpe
    """
    strategies = list(STRATEGIES) if strategies is None else list(strategies)
    n_trials = len(strategies)

    rows = {}
    for name in strategies:
        result = backtest(df, name, cost_model)
        stats = summarize(
            result["net_return"],
            benchmark_returns=benchmark_returns,
            n_trials=n_trials,
            periods_per_year=periods_per_year,
        )
        stats.update(turnover_stats(result["position"], periods_per_year))
        stats["total_cost_drag"] = float(result["cost"].sum())
        rows[name] = stats

    table = pd.DataFrame(rows).T
    return table.sort_values("sharpe_ratio", ascending=False)


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Backtest strategies with realistic costs and honest statistics"
    )
    parser.add_argument("--data", required=True, help="Path to OHLCV Parquet file")
    parser.add_argument("--benchmark", default=None, help="Path to benchmark Parquet file")
    parser.add_argument(
        "--strategy", default=None, choices=sorted(STRATEGIES),
        help="Single strategy to analyze in depth. Omit to compare all."
    )
    parser.add_argument(
        "--mode", default="compare",
        choices=["compare", "sweep", "walk-forward", "cost-impact"],
        help="compare: rank strategies | sweep: parameter grid in-sample | "
             "walk-forward: honest out-of-sample | cost-impact: with vs without costs"
    )
    parser.add_argument("--splits", type=int, default=5, help="Walk-forward folds")
    parser.add_argument("--spread-bps", type=float, default=2.0, help="Quoted spread in bps")
    parser.add_argument("--slippage-bps", type=float, default=1.0, help="Slippage per side in bps")

    args = parser.parse_args()

    df = pd.read_parquet(args.data)
    benchmark = load_benchmark(args.benchmark, df.index)
    cost_model = USEquityCostModel(
        spread_bps=args.spread_bps, slippage_bps=args.slippage_bps
    )

    print(f"Data: {args.data}  ({len(df)} rows, "
          f"{df.index[0].date()} to {df.index[-1].date()})")
    print(f"Costs: {cost_model.round_trip_bps():.1f} bps per round trip\n")

    if args.mode == "compare":
        table = compare_strategies(df, benchmark, cost_model)
        cols = ["annualized_return", "sharpe_ratio", "max_drawdown",
                "deflated_sharpe", "annualized_turnover", "total_cost_drag"]
        if benchmark is not None:
            cols.insert(3, "alpha")
            cols.insert(4, "beta")
        print(table[cols].to_string(float_format=lambda x: f"{x:>10.4f}"))
        print("\nDeflated Sharpe corrects for having tested "
              f"{len(STRATEGIES)} strategies. Below ~0.95 means the result is "
              "not distinguishable from luck.")

    elif args.mode == "sweep":
        strategy = args.strategy or "macd"
        table = sweep_parameters(df, strategy, cost_model=cost_model)
        print(f"Parameter sweep: {strategy}  ({len(table)} combinations, in-sample)\n")
        print(table.head(10).to_string(float_format=lambda x: f"{x:>10.4f}"))
        print(f"\nBest Sharpe:   {table['sharpe_ratio'].max():.3f}")
        print(f"Median Sharpe: {table['sharpe_ratio'].median():.3f}")
        print(f"Worst Sharpe:  {table['sharpe_ratio'].min():.3f}")
        print("\nThe spread between best and median is parameter mining, not edge.")

    elif args.mode == "walk-forward":
        strategy = args.strategy or "macd"
        result = walk_forward_optimize(
            df, strategy, n_splits=args.splits, cost_model=cost_model
        )
        print(f"Walk-forward: {strategy}  ({result['n_trials']} parameter "
              f"evaluations across {len(result['folds'])} folds)\n")
        for f in result["folds"]:
            params = ", ".join(f"{k}={v}" for k, v in sorted(f["params"].items()))
            print(f"  fold {f['fold']}: IS Sharpe {f['in_sample_sharpe']:>7.3f}  "
                  f"OOS Sharpe {f['out_of_sample_sharpe']:>7.3f}   [{params}]")

        is_mean = np.nanmean([f["in_sample_sharpe"] for f in result["folds"]])
        oos_mean = np.nanmean([f["out_of_sample_sharpe"] for f in result["folds"]])
        print(f"\n  mean in-sample Sharpe:     {is_mean:>7.3f}")
        print(f"  mean out-of-sample Sharpe: {oos_mean:>7.3f}")
        print(f"  overfitting gap:           {is_mean - oos_mean:>7.3f}")

        bench_oos = (benchmark.reindex(result["oos_returns"].index)
                     if benchmark is not None else None)
        stats = summarize(
            result["oos_returns"], benchmark_returns=bench_oos,
            n_trials=result["n_trials"],
        )
        print("\n" + format_summary(stats, "Stitched out-of-sample performance"))

    elif args.mode == "cost-impact":
        strategy = args.strategy or "macd"
        with_costs = backtest(df, strategy, cost_model)
        without = backtest(df, strategy, ZERO_COST)

        free = summarize(without["net_return"])
        real = summarize(with_costs["net_return"])
        turn = turnover_stats(with_costs["position"])

        print(f"Strategy: {strategy}")
        print(f"Annualized turnover: {turn['annualized_turnover']:.1f}x  "
              f"({turn['n_trades']} position changes)\n")
        print(f"{'Metric':<26}{'No costs':>12}{'With costs':>12}{'Delta':>12}")
        print("-" * 62)
        for key, label, pct in [
            ("annualized_return", "Annualized return", True),
            ("sharpe_ratio", "Sharpe ratio", False),
            ("max_drawdown", "Max drawdown", True),
        ]:
            a, b = free[key], real[key]
            fmt = (lambda v: f"{v:>11.2%}") if pct else (lambda v: f"{v:>11.3f}")
            print(f"{label:<26}{fmt(a)}{fmt(b)}{fmt(b - a)}")
        print(f"\nTotal cost drag: {with_costs['cost'].sum():.2%} of capital")


if __name__ == "__main__":
    main()
