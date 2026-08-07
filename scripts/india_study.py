"""
India Cost Study: what does an 8x friction multiplier do to the same three
strategies that already failed to beat buy-and-hold in the US?
============================================================================

The question
-------------
`docs/FINDINGS.md` and `docs/generalization` work already found that macd,
sma_ema and rsi_reversion do not reliably beat buy-and-hold out of sample on
US large caps, even at US costs (`USEquityCostModel`, roughly 4bps round
trip). That study never had to reckon with cost structure as an explanation,
because US costs are close to negligible for these turnover levels.

Indian delivery-equity trading is a different animal. `costs.py`'s
`IndiaEquityCostModel` charges Securities Transaction Tax on *both* legs of a
round trip (0.1% buy, 0.1% sell), stamp duty on the buy leg, GST on
brokerage and exchange charges, and a wider assumed spread -- roughly 33bps
round trip against the US model's ~4bps, an 8x multiplier. This script asks
two separate questions with one experiment:

  1. Run the identical walk-forward pipeline, unmodified, on NSE large caps
     under India costs. Do the same three strategies do any better or worse
     here than they did in the US, on their own terms (edge vs local
     buy-and-hold, win rate, DSR)?

  2. Isolate the cost structure by itself: run the SAME strategy, on the
     SAME Indian price data, once under `IndiaEquityCostModel()` and once
     under `USEquityCostModel()`. Whatever differs between those two runs is
     attributable entirely to cost structure, not to anything about Indian
     market behavior, volatility, or trend persistence. This answers "is
     the cost structure alone enough to make an otherwise-viable strategy
     impossible?" -- separate from "does this strategy have edge at all."

Method
------
For each (strategy, ticker) pair, `backtest.walk_forward_optimize` picks
parameters in-sample per fold (5 folds, unchanged from the US study) and
evaluates out-of-sample on the following unseen slice, stitching OOS slices
into one track record. That track record is compared against the SAME
ticker's own buy-and-hold over the SAME out-of-sample dates, and against
NIFTY 50 (^NSEI) for alpha/beta. This is run twice per (strategy, ticker):
once with IndiaEquityCostModel, once with USEquityCostModel, on identical
price data and identical walk-forward splits (parameter selection uses
net-of-cost in-sample Sharpe, so the chosen parameters can differ slightly
between the two cost runs -- that is intentional; a real trader living under
India costs will select different parameters than one living under US
costs, and this script wants the *realistic* comparison, not an artificially
matched-parameter one).

Usage
-----
    python scripts/india_study.py
    python scripts/india_study.py --strategies macd sma_ema
    python scripts/india_study.py --tickers RELIANCE.NS TCS.NS --n-splits 5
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
from costs import IndiaEquityCostModel, USEquityCostModel, turnover_stats  # noqa: E402
from metrics import summarize  # noqa: E402

warnings.filterwarnings("ignore")

DEFAULT_TICKERS = [
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS",
    "HINDUNILVR.NS", "ITC.NS", "SBIN.NS", "BHARTIARTL.NS", "KOTAKBANK.NS",
    "LT.NS", "AXISBANK.NS", "MARUTI.NS", "SUNPHARMA.NS", "WIPRO.NS",
    "TITAN.NS",
    # Decade laggards / mixed performers, so the basket is not all winners.
    "TATAMOTORS.NS", "ONGC.NS", "COALINDIA.NS", "NTPC.NS",
]
BENCHMARK_TICKER = "^NSEI"
DEFAULT_STRATEGIES = ["macd", "sma_ema", "rsi_reversion"]
DEFAULT_START = "2015-01-01"
DEFAULT_END = "2025-01-01"
MIN_ROWS = 1500  # roughly 6 years of trading days; below this we drop the ticker
DSR_BAR = 0.95
COST_MODELS = {"india": IndiaEquityCostModel, "us": USEquityCostModel}


# ---------------------------------------------------------------------------
# Data acquisition
# ---------------------------------------------------------------------------

def download_with_retry(tickers, start, end, max_retries=4, retry_delay=8):
    """
    Download OHLCV data for one or more tickers, retrying on transient
    yfinance/network failures.

    Returns:
        Raw DataFrame as returned by yf.download (MultiIndex columns when
        more than one symbol is requested)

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

    Returns:
        Clean single-ticker OHLCV DataFrame, or None if the ticker is
        missing or has too little history (delisted, IPO'd late, thinly
        covered by Yahoo for NSE, etc.)
    """
    fields = ["Open", "High", "Low", "Close", "Volume"]
    try:
        df = pd.DataFrame({f: raw[f][ticker] for f in fields}).dropna()
    except KeyError:
        return None
    if len(df) < min_rows:
        return None
    return df


# ---------------------------------------------------------------------------
# Per-ticker evaluation
# ---------------------------------------------------------------------------

def evaluate_ticker(ticker, df, benchmark_returns, strategy, n_splits, cost_model):
    """
    Run walk-forward optimization for one (ticker, strategy, cost model)
    combination and compare against that ticker's own buy-and-hold and
    against NIFTY 50, both over the identical out-of-sample dates.

    Returns:
        Dict of per-ticker results, or None if walk-forward produced no
        out-of-sample data.
    """
    result = B.walk_forward_optimize(
        df, strategy, n_splits=n_splits, cost_model=cost_model
    )
    oos = result["oos_returns"]
    if oos.empty:
        return None

    bh_returns = df["Close"].pct_change().reindex(oos.index)
    bench_returns = benchmark_returns.reindex(oos.index).fillna(0.0)

    strat_stats = summarize(
        oos, benchmark_returns=bench_returns, n_trials=result["n_trials"]
    )
    bh_stats = summarize(bh_returns, benchmark_returns=bench_returns)

    # Turnover and cost drag from a single full-sample backtest at whatever
    # parameters the LAST fold chose -- a reasonable stand-in for "how this
    # strategy trades in its most recently fit form." Folds can pick
    # different parameters; this reports the final, most current one rather
    # than an artificial blend.
    last_params = result["folds"][-1]["params"] if result["folds"] else {}
    full_bt = B.backtest(df, strategy, cost_model, **last_params)
    turn = turnover_stats(full_bt["position"])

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
        "annualized_turnover": turn["annualized_turnover"],
        "n_trades": turn["n_trades"],
        "total_cost_drag": float(full_bt["cost"].sum()),
        "n_trials": result["n_trials"],
        "n_folds": len(result["folds"]),
    }


def run_strategy_basket(tickers, strategy, n_splits, cost_model, raw_prices,
                        benchmark_returns, cost_label):
    """
    Run evaluate_ticker across a whole basket for one (strategy, cost model)
    combination.

    Returns:
        (results_df, excluded) tuple. results_df is indexed by ticker.
        excluded is a list of (ticker, reason) for tickers dropped.
    """
    rows = []
    excluded = []
    print(f"\n--- strategy: {strategy}  |  costs: {cost_label} ---")
    for ticker in tickers:
        df = extract_ticker_frame(raw_prices, ticker)
        if df is None:
            excluded.append((ticker, "insufficient history or missing from download"))
            print(f"  {ticker:<14} excluded: insufficient history or missing from download")
            continue
        try:
            row = evaluate_ticker(
                ticker, df, benchmark_returns, strategy, n_splits, cost_model
            )
        except Exception as exc:
            excluded.append((ticker, f"walk-forward failed: {exc}"))
            print(f"  {ticker:<14} excluded: walk-forward failed: {exc}")
            continue
        if row is None:
            excluded.append((ticker, "no out-of-sample data produced"))
            print(f"  {ticker:<14} excluded: no out-of-sample data produced")
            continue
        rows.append(row)
        print(f"  {ticker:<14} OOS Sharpe {row['oos_sharpe']:>6.3f}  "
              f"B&H Sharpe {row['bh_sharpe']:>6.3f}  edge {row['sharpe_edge']:>+6.3f}  "
              f"DSR {row['deflated_sharpe']:>5.3f}  turnover {row['annualized_turnover']:>5.2f}x  "
              f"cost drag {row['total_cost_drag']:>+7.2%}")

    if not rows:
        return pd.DataFrame(), excluded
    return pd.DataFrame(rows).set_index("ticker"), excluded


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def aggregate(results, strategy, cost_label):
    """Compute basket-level statistics: win rate, mean/median edge, t-test, DSR pass rate."""
    n = len(results)
    edge = results["sharpe_edge"].dropna()
    wins = int((edge > 0).sum())

    if len(edge) >= 2:
        tstat, pval = scipy_stats.ttest_1samp(edge, 0.0)
    else:
        tstat, pval = np.nan, np.nan

    return {
        "strategy": strategy,
        "cost_model": cost_label,
        "n_tickers": n,
        "win_rate": wins / n if n else np.nan,
        "wins": wins,
        "mean_edge": edge.mean() if len(edge) else np.nan,
        "median_edge": edge.median() if len(edge) else np.nan,
        "tstat": tstat,
        "pval": pval,
        "n_dsr_above_bar": int((results["deflated_sharpe"] > DSR_BAR).sum()),
        "mean_beta": results["beta"].mean(),
        "mean_bh_beta": results["bh_beta"].mean(),
        "mean_alpha": results["alpha"].mean(),
        "mean_annualized_turnover": results["annualized_turnover"].mean(),
        "mean_total_cost_drag": results["total_cost_drag"].mean(),
        "mean_oos_annualized_return": results["oos_annualized_return"].mean(),
    }


def print_aggregate(agg):
    print(f"\n{'=' * 78}")
    print(f"AGGREGATE: {agg['strategy']}  |  costs: {agg['cost_model']}")
    print("=" * 78)
    print(f"  Win rate (beat B&H on Sharpe):   {agg['wins']}/{agg['n_tickers']} ({agg['win_rate']:.0%})")
    print(f"  Mean edge:                       {agg['mean_edge']:>+7.3f}")
    print(f"  Median edge:                     {agg['median_edge']:>+7.3f}")
    print(f"  t-test vs 0:                     t={agg['tstat']:.3f}  p={agg['pval']:.4f}  "
          f"{'[significant p<0.05]' if agg['pval'] < 0.05 else '[NOT significant]'}")
    print(f"  Tickers with DSR > {DSR_BAR}:         {agg['n_dsr_above_bar']}/{agg['n_tickers']}")
    print(f"  Mean beta / B&H beta:            {agg['mean_beta']:.3f} / {agg['mean_bh_beta']:.3f}")
    print(f"  Mean annualized alpha:           {agg['mean_alpha']:.2%}")
    print(f"  Mean annualized turnover:        {agg['mean_annualized_turnover']:.2f}x")
    print(f"  Mean total cost drag (OOS span): {agg['mean_total_cost_drag']:.2%}")


def cost_isolation_table(all_results, strategies):
    """
    For each strategy, compare India-cost vs US-cost results on the SAME
    tickers and SAME price data. Reports the Sharpe delta and the
    annualized-return delta attributable purely to cost structure.
    """
    rows = []
    for strategy in strategies:
        india = all_results.get((strategy, "india"))
        us = all_results.get((strategy, "us"))
        if india is None or us is None or india.empty or us.empty:
            continue
        common = india.index.intersection(us.index)
        if len(common) == 0:
            continue
        ind = india.loc[common]
        usm = us.loc[common]
        rows.append({
            "strategy": strategy,
            "n_tickers": len(common),
            "india_mean_sharpe": ind["oos_sharpe"].mean(),
            "us_mean_sharpe": usm["oos_sharpe"].mean(),
            "sharpe_delta": (ind["oos_sharpe"] - usm["oos_sharpe"]).mean(),
            "india_mean_ann_return": ind["oos_annualized_return"].mean(),
            "us_mean_ann_return": usm["oos_annualized_return"].mean(),
            "ann_return_delta_bps": (ind["oos_annualized_return"] - usm["oos_annualized_return"]).mean() * 1e4,
            "india_mean_cost_drag": ind["total_cost_drag"].mean(),
            "us_mean_cost_drag": usm["total_cost_drag"].mean(),
            "india_win_rate": (ind["sharpe_edge"] > 0).mean(),
            "us_win_rate": (usm["sharpe_edge"] > 0).mean(),
        })
    return pd.DataFrame(rows)


def breakeven_turnover_table(india_cost_bps, gross_edges=(0.02, 0.05, 0.10),
                             turnovers=(0.5, 1, 2, 5, 10, 20, 50, 100)):
    """
    At `india_cost_bps` per round trip, how much of a given gross annual
    edge does a strategy have left at each annualized turnover level?

    Cost drag at turnover T (round trips per year, expressed as "x" of
    capital traded per year in the same units turnover_stats reports,
    i.e. one full buy+sell cycle of 100% of capital = 1.0x annualized
    turnover) is approximately T * round_trip_bps. This is the same
    linear relationship apply_costs_to_positions uses: cost scales with
    how much of the portfolio changes hands, not with how long it is held.

    Returns:
        DataFrame: rows are turnover levels, columns are net edge remaining
        (as a fraction) for each gross edge scenario, plus the cost drag
        itself.
    """
    rows = []
    for t in turnovers:
        annual_cost = t * india_cost_bps * 1e-4
        row = {"annualized_turnover": t, "annual_cost_drag": annual_cost}
        for g in gross_edges:
            row[f"net_edge_at_{g:.0%}_gross"] = g - annual_cost
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Test macd/sma_ema/rsi_reversion on NSE large caps, "
                     "isolating India vs US cost structure."
    )
    parser.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS,
                        help="NSE tickers (with .NS suffix)")
    parser.add_argument("--strategies", nargs="+", default=DEFAULT_STRATEGIES,
                        help="Strategies to test (keys in backtest.STRATEGIES)")
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end", default=DEFAULT_END)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--cost-models", nargs="+", default=["india", "us"],
                        choices=list(COST_MODELS),
                        help="Which cost models to run (default: both, for isolation)")
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "data"),
                        help="Directory to write result CSVs")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_tickers = args.tickers + [BENCHMARK_TICKER]
    print(f"Downloading {len(args.tickers)} NSE tickers + {BENCHMARK_TICKER}, "
          f"{args.start} to {args.end} ...")
    raw_prices = download_with_retry(all_tickers, args.start, args.end)

    bench_df = extract_ticker_frame(raw_prices, BENCHMARK_TICKER, min_rows=1)
    if bench_df is None:
        raise RuntimeError(f"benchmark {BENCHMARK_TICKER} failed to download")
    benchmark_returns = bench_df["Close"].pct_change()
    print(f"  {BENCHMARK_TICKER} (NIFTY 50): {len(bench_df)} rows")

    india_cost = IndiaEquityCostModel()
    us_cost = USEquityCostModel()
    print(f"\nIndia round-trip cost:  {india_cost.round_trip_bps():.2f} bps")
    print(f"US round-trip cost:     {us_cost.round_trip_bps():.2f} bps")
    print(f"Multiplier:             {india_cost.round_trip_bps() / us_cost.round_trip_bps():.1f}x")

    all_results = {}       # (strategy, cost_label) -> results df
    all_aggregates = []
    all_excluded = {}

    for cost_label in args.cost_models:
        cost_model = COST_MODELS[cost_label]()
        for strategy in args.strategies:
            results, excluded = run_strategy_basket(
                args.tickers, strategy, args.n_splits, cost_model,
                raw_prices, benchmark_returns, cost_label,
            )
            all_excluded[(strategy, cost_label)] = excluded
            if results.empty:
                print(f"  no usable tickers for {strategy}/{cost_label}, skipping")
                continue

            csv_path = out_dir / f"india_study_{strategy}_{cost_label}.csv"
            results.to_csv(csv_path)
            print(f"  saved {csv_path}")

            all_results[(strategy, cost_label)] = results
            agg = aggregate(results, strategy, cost_label)
            agg["excluded"] = excluded
            agg["n_excluded"] = len(excluded)
            all_aggregates.append(agg)
            print_aggregate(agg)
            if excluded:
                print(f"  Excluded tickers: {', '.join(t for t, _ in excluded)}")

    print(f"\n{'=' * 78}")
    print("SUMMARY ACROSS STRATEGIES / COST MODELS")
    print("=" * 78)
    summary_rows = []
    for agg in all_aggregates:
        summary_rows.append({
            "strategy": agg["strategy"],
            "cost_model": agg["cost_model"],
            "win_rate": agg["win_rate"],
            "mean_edge": agg["mean_edge"],
            "median_edge": agg["median_edge"],
            "pval": agg["pval"],
            "n_dsr_above_bar": agg["n_dsr_above_bar"],
            "n_tickers": agg["n_tickers"],
            "mean_beta": agg["mean_beta"],
            "mean_annualized_turnover": agg["mean_annualized_turnover"],
            "mean_total_cost_drag": agg["mean_total_cost_drag"],
        })
    summary_df = pd.DataFrame(summary_rows).set_index(["strategy", "cost_model"])
    print(summary_df.to_string(float_format=lambda x: f"{x:>8.4f}"))
    summary_df.to_csv(out_dir / "india_study_summary.csv")
    print(f"\nSaved summary to {out_dir / 'india_study_summary.csv'}")

    if "india" in args.cost_models and "us" in args.cost_models:
        print(f"\n{'=' * 78}")
        print("COST ISOLATION: same tickers, same price data, India costs vs US costs")
        print("=" * 78)
        iso = cost_isolation_table(all_results, args.strategies)
        print(iso.to_string(index=False, float_format=lambda x: f"{x:>10.4f}"))
        iso.to_csv(out_dir / "india_study_cost_isolation.csv", index=False)
        print(f"\nSaved cost isolation table to {out_dir / 'india_study_cost_isolation.csv'}")

    print(f"\n{'=' * 78}")
    print(f"BREAK-EVEN TURNOVER: India round trip cost = {india_cost.round_trip_bps():.2f} bps")
    print("=" * 78)
    be = breakeven_turnover_table(india_cost.round_trip_bps())
    print(be.to_string(index=False, float_format=lambda x: f"{x:>10.4f}"))
    be.to_csv(out_dir / "india_study_breakeven_turnover.csv", index=False)
    print(f"\nSaved break-even turnover table to "
          f"{out_dir / 'india_study_breakeven_turnover.csv'}")


if __name__ == "__main__":
    main()
