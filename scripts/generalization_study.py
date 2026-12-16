"""
Generalization Study: does a strategy's edge survive off the one stock we picked?
===================================================================================

The problem this script exists to answer
-----------------------------------------
A single-ticker backtest answers a narrow question: "did this strategy work
on this stock, over this window?" It cannot answer the question that
actually matters for deploying money: "does this strategy have edge, or did
I get lucky picking the ticker?"

AAPL 2015-2024 is a famous example of the trap. It was the best-performing
US mega-cap of the decade. Any strategy that stays long AAPL more often than
it is short (or flat) during a decade-long bull run inherits AAPL's own
returns almost for free, walk-forward optimization or not. A single Sharpe
number on AAPL cannot distinguish "this strategy has an edge" from "AAPL
went up a lot and the strategy was usually invested."

The fix is not a cleverer metric on AAPL. It is running the identical
pipeline, unmodified, across a basket of stocks that were NOT selected for
having done well, including names that were flat or lost money for a decade
(GE, INTC, T, WBA, F, IBM, VZ, XOM, KO). If the edge is real, it should show
up broadly, not just on the one name the world already knows was a winner.

What this script does
----------------------
For each (strategy, ticker) pair:
  1. Run backtest.walk_forward_optimize -- parameters are chosen in-sample
     per fold and evaluated out-of-sample, exactly as in the single-ticker
     study. No parameter or ticker cherry-picking happens after the fact.
  2. Compare the stitched out-of-sample return series against that same
     ticker's own buy-and-hold, over the identical out-of-sample dates
     (not the full history -- the strategy only traded during OOS windows).
  3. Compute alpha and beta against SPY over those same OOS dates.

Then it aggregates across the basket: win rate (Sharpe edge > 0), mean and
median edge with and without AAPL, a one-sample t-test of edge against zero,
the count of tickers clearing Deflated Sharpe > 0.95, and mean beta (a
long/flat strategy that is out of the market part of the time will show
suppressed beta almost mechanically, which inflates Sharpe without implying
skill -- see docs/FINDINGS.md for the full discussion).

Usage
-----
    python scripts/generalization_study.py
    python scripts/generalization_study.py --strategies macd sma_ema rsi_reversion
    python scripts/generalization_study.py --tickers AAPL MSFT GE F --n-splits 5
"""

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from scipy import stats as scipy_stats

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import backtest as B  # noqa: E402
from costs import USEquityCostModel  # noqa: E402
from metrics import summarize  # noqa: E402

warnings.filterwarnings("ignore")

DEFAULT_TICKERS = [
    "AAPL", "MSFT", "JNJ", "XOM", "KO", "INTC", "T", "WBA",
    "GE", "F", "PFE", "CSCO", "IBM", "VZ", "DIS", "MMM", "MRK",
]
DEFAULT_STRATEGIES = ["macd", "sma_ema", "rsi_reversion"]
DEFAULT_START = "2015-01-01"
DEFAULT_END = "2025-01-01"
MIN_ROWS = 1500  # roughly 6 years of trading days; below this a fold is too thin to trust
DSR_BAR = 0.95


def download_with_retry(tickers, start, end, max_retries=4, retry_delay=8):
    """
    Download OHLCV data for one or more tickers, retrying on transient
    yfinance/network failures.

    Args:
        tickers: list of ticker strings, or a single ticker string
        start, end: date strings
        max_retries: number of attempts before giving up
        retry_delay: seconds between attempts

    Returns:
        Raw DataFrame as returned by yf.download (may have MultiIndex
        columns if `tickers` has more than one symbol)

    Raises:
        RuntimeError: if every attempt fails or returns empty data
    """
    last_error = None
    for attempt in range(1, max_retries + 1):
        try:
            df = yf.download(
                tickers, start=start, end=end, auto_adjust=True,
                progress=False, group_by="column", threads=True,
            )
            if df is None or df.empty:
                raise ValueError("empty response")
            return df
        except Exception as exc:  # yfinance raises a variety of things
            last_error = exc
            print(f"  download attempt {attempt}/{max_retries} failed: {exc}")
            if attempt < max_retries:
                time.sleep(retry_delay)
    raise RuntimeError(f"download failed after {max_retries} attempts: {last_error}")


def extract_ticker_frame(raw, ticker, min_rows=MIN_ROWS):
    """
    Pull one ticker's OHLCV columns out of a multi-ticker yfinance download.

    Args:
        raw: DataFrame from yf.download with MultiIndex columns
             (field, ticker), as produced by group_by="column"
        ticker: symbol to extract
        min_rows: minimum row count after dropna to accept the ticker

    Returns:
        Clean single-ticker OHLCV DataFrame, or None if the ticker is
        missing or has too little history (delisted, IPO'd late, etc.)
    """
    fields = ["Open", "High", "Low", "Close", "Volume"]
    try:
        df = pd.DataFrame({f: raw[f][ticker] for f in fields}).dropna()
    except KeyError:
        return None
    if len(df) < min_rows:
        return None
    return df


def evaluate_ticker(ticker, df, spy_returns, strategy, n_splits, cost_model):
    """
    Run walk-forward optimization for one (ticker, strategy) pair and
    compare against that ticker's own buy-and-hold and against SPY.

    Args:
        ticker: symbol, used only for the returned row's label
        df: clean OHLCV DataFrame for this ticker
        spy_returns: SPY daily return series, any date range covering df
        strategy: key into backtest.STRATEGIES
        n_splits: walk-forward folds
        cost_model: cost model instance

    Returns:
        Dict of per-ticker results, or None if walk-forward produced no
        out-of-sample data (can happen if a fold's best Sharpe is all-NaN)
    """
    result = B.walk_forward_optimize(
        df, strategy, n_splits=n_splits, cost_model=cost_model
    )
    oos = result["oos_returns"]
    if oos.empty:
        return None

    # Buy-and-hold and SPY, evaluated over the SAME out-of-sample dates the
    # strategy actually traded -- not the full history. This is the fair
    # comparison: what would a passive investor have earned across the exact
    # calendar stretches the strategy was being tested on.
    bh_returns = df["Close"].pct_change().reindex(oos.index)
    bench_returns = spy_returns.reindex(oos.index).fillna(0.0)

    strat_stats = summarize(
        oos, benchmark_returns=bench_returns, n_trials=result["n_trials"]
    )
    bh_stats = summarize(bh_returns, benchmark_returns=bench_returns)

    return {
        "ticker": ticker,
        "n_oos_periods": strat_stats["n_periods"],
        "oos_sharpe": strat_stats["sharpe_ratio"],
        "bh_sharpe": bh_stats["sharpe_ratio"],
        "sharpe_edge": strat_stats["sharpe_ratio"] - bh_stats["sharpe_ratio"],
        "oos_annualized_return": strat_stats["annualized_return"],
        "bh_annualized_return": bh_stats["annualized_return"],
        "return_edge": strat_stats["annualized_return"] - bh_stats["annualized_return"],
        "alpha": strat_stats.get("alpha", np.nan),
        "beta": strat_stats.get("beta", np.nan),
        "bh_beta": bh_stats.get("beta", np.nan),
        "deflated_sharpe": strat_stats["deflated_sharpe"],
        "max_drawdown": strat_stats["max_drawdown"],
        "bh_max_drawdown": bh_stats["max_drawdown"],
        "n_trials": result["n_trials"],
        "n_folds": len(result["folds"]),
    }


def run_strategy_basket(tickers, strategy, start, end, n_splits, cost_model,
                        raw_prices, spy_returns):
    """
    Run evaluate_ticker across a whole basket for one strategy.

    Returns:
        (results_df, excluded) tuple. results_df is indexed by ticker.
        excluded is a list of (ticker, reason) for tickers dropped.
    """
    rows = []
    excluded = []
    print(f"\n--- strategy: {strategy} ---")
    for ticker in tickers:
        df = extract_ticker_frame(raw_prices, ticker)
        if df is None:
            excluded.append((ticker, "insufficient history or missing from download"))
            print(f"  {ticker:<6} excluded: insufficient history or missing from download")
            continue
        try:
            row = evaluate_ticker(ticker, df, spy_returns, strategy, n_splits, cost_model)
        except Exception as exc:
            excluded.append((ticker, f"walk-forward failed: {exc}"))
            print(f"  {ticker:<6} excluded: walk-forward failed: {exc}")
            continue
        if row is None:
            excluded.append((ticker, "no out-of-sample data produced"))
            print(f"  {ticker:<6} excluded: no out-of-sample data produced")
            continue
        rows.append(row)
        print(f"  {ticker:<6} OOS Sharpe {row['oos_sharpe']:>6.3f}  "
              f"B&H Sharpe {row['bh_sharpe']:>6.3f}  edge {row['sharpe_edge']:>+6.3f}  "
              f"DSR {row['deflated_sharpe']:>5.3f}  beta {row['beta']:>5.3f}")

    if not rows:
        return pd.DataFrame(), excluded
    return pd.DataFrame(rows).set_index("ticker"), excluded


def aggregate(results, strategy, anchor_ticker="AAPL"):
    """
    Compute the basket-level statistics: win rate, mean/median edge with and
    without the anchor ticker, a t-test of edge vs zero, DSR pass rate, and
    mean beta.

    Args:
        results: DataFrame indexed by ticker, from run_strategy_basket
        strategy: name, used only for the printed label
        anchor_ticker: the originally hand-picked ticker to isolate

    Returns:
        Dict of aggregate statistics
    """
    n = len(results)
    edge = results["sharpe_edge"].dropna()
    wins = int((edge > 0).sum())

    has_anchor = anchor_ticker in results.index
    edge_ex_anchor = results.drop(index=anchor_ticker, errors="ignore")["sharpe_edge"].dropna()

    if len(edge) >= 2:
        tstat, pval = scipy_stats.ttest_1samp(edge, 0.0)
    else:
        tstat, pval = np.nan, np.nan

    if len(edge_ex_anchor) >= 2:
        tstat_ex, pval_ex = scipy_stats.ttest_1samp(edge_ex_anchor, 0.0)
    else:
        tstat_ex, pval_ex = np.nan, np.nan

    return {
        "strategy": strategy,
        "n_tickers": n,
        "win_rate": wins / n if n else np.nan,
        "wins": wins,
        "mean_edge_all": edge.mean() if len(edge) else np.nan,
        "median_edge_all": edge.median() if len(edge) else np.nan,
        "mean_edge_ex_anchor": edge_ex_anchor.mean() if len(edge_ex_anchor) else np.nan,
        "median_edge_ex_anchor": edge_ex_anchor.median() if len(edge_ex_anchor) else np.nan,
        "anchor_edge": results.loc[anchor_ticker, "sharpe_edge"] if has_anchor else np.nan,
        "tstat_all": tstat,
        "pval_all": pval,
        "tstat_ex_anchor": tstat_ex,
        "pval_ex_anchor": pval_ex,
        "n_dsr_above_bar": int((results["deflated_sharpe"] > DSR_BAR).sum()),
        "mean_beta": results["beta"].mean(),
        "mean_bh_beta": results["bh_beta"].mean(),
        "mean_alpha": results["alpha"].mean(),
    }


def print_aggregate(agg):
    print(f"\n{'=' * 78}")
    print(f"AGGREGATE: {agg['strategy']}")
    print("=" * 78)
    print(f"  Win rate (beat B&H on Sharpe):        {agg['wins']}/{agg['n_tickers']}"
          f"  ({agg['win_rate']:.0%})")
    print(f"  Mean edge, full basket:                {agg['mean_edge_all']:>+7.3f}")
    print(f"  Median edge, full basket:              {agg['median_edge_all']:>+7.3f}")
    print(f"  Mean edge, ex-AAPL:                     {agg['mean_edge_ex_anchor']:>+7.3f}")
    print(f"  Median edge, ex-AAPL:                   {agg['median_edge_ex_anchor']:>+7.3f}")
    print(f"  AAPL's own edge:                        {agg['anchor_edge']:>+7.3f}")
    print(f"  t-test (full basket) vs 0:   t={agg['tstat_all']:.3f}  p={agg['pval_all']:.4f}"
          f"  {'[significant p<0.05]' if agg['pval_all'] < 0.05 else '[NOT significant]'}")
    print(f"  t-test (ex-AAPL) vs 0:       t={agg['tstat_ex_anchor']:.3f}  "
          f"p={agg['pval_ex_anchor']:.4f}  "
          f"{'[significant p<0.05]' if agg['pval_ex_anchor'] < 0.05 else '[NOT significant]'}")
    print(f"  Tickers with DSR > {DSR_BAR}:              "
          f"{agg['n_dsr_above_bar']}/{agg['n_tickers']}")
    print(f"  Mean beta (strategy):                  {agg['mean_beta']:>7.3f}")
    print(f"  Mean beta (buy-and-hold, for context): {agg['mean_bh_beta']:>7.3f}")
    print(f"  Mean annualized alpha:                 {agg['mean_alpha']:>7.2%}")


def main():
    parser = argparse.ArgumentParser(
        description="Test whether a strategy's edge generalizes beyond a hand-picked ticker."
    )
    parser.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS,
                        help="Basket of tickers to test")
    parser.add_argument("--strategies", nargs="+", default=DEFAULT_STRATEGIES,
                        help="Strategies to test (keys in backtest.STRATEGIES)")
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end", default=DEFAULT_END)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--anchor-ticker", default="AAPL",
                        help="The originally hand-picked ticker to isolate in the "
                             "with/without comparison")
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "data"),
                        help="Directory to write per-strategy result CSVs")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cost_model = USEquityCostModel()

    print(f"Downloading {len(args.tickers)} tickers + SPY, {args.start} to {args.end} ...")
    raw_prices = download_with_retry(args.tickers, args.start, args.end)
    spy_raw = download_with_retry("SPY", args.start, args.end)
    if isinstance(spy_raw.columns, pd.MultiIndex):
        spy_raw.columns = spy_raw.columns.get_level_values(0)
    spy_returns = spy_raw["Close"].pct_change()

    all_aggregates = []
    for strategy in args.strategies:
        results, excluded = run_strategy_basket(
            args.tickers, strategy, args.start, args.end,
            args.n_splits, cost_model, raw_prices, spy_returns,
        )
        if results.empty:
            print(f"  no usable tickers for strategy {strategy}, skipping")
            continue

        csv_path = out_dir / f"generalization_{strategy}.csv"
        results.to_csv(csv_path)
        print(f"  saved {csv_path}")

        agg = aggregate(results, strategy, anchor_ticker=args.anchor_ticker)
        agg["excluded"] = excluded
        agg["n_excluded"] = len(excluded)
        all_aggregates.append(agg)
        print_aggregate(agg)
        if excluded:
            print(f"  Excluded tickers: {', '.join(t for t, _ in excluded)}")

    print(f"\n{'=' * 78}")
    print("SUMMARY ACROSS STRATEGIES")
    print("=" * 78)
    summary_rows = []
    for agg in all_aggregates:
        summary_rows.append({
            "strategy": agg["strategy"],
            "win_rate": agg["win_rate"],
            "mean_edge_all": agg["mean_edge_all"],
            "mean_edge_ex_anchor": agg["mean_edge_ex_anchor"],
            "pval_all": agg["pval_all"],
            "pval_ex_anchor": agg["pval_ex_anchor"],
            "n_dsr_above_bar": agg["n_dsr_above_bar"],
            "n_tickers": agg["n_tickers"],
            "mean_beta": agg["mean_beta"],
        })
    summary_df = pd.DataFrame(summary_rows).set_index("strategy")
    print(summary_df.to_string(float_format=lambda x: f"{x:>8.4f}"))
    summary_df.to_csv(out_dir / "generalization_summary.csv")
    print(f"\nSaved summary to {out_dir / 'generalization_summary.csv'}")


if __name__ == "__main__":
    main()
