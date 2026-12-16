"""
Agent Evaluation: does any analyst beat the base rate?
========================================================

The problem this script exists to answer
-----------------------------------------
src/agent/ can generate a directional thesis for any ticker, on any date,
from five different analysts (a coin flip, a fixed "always up" rule, a
momentum rule, a mean-reversion rule, and a deterministic pseudo-LLM). None
of that is evidence of anything by itself. A thesis-generation pipeline
that runs cleanly is a plumbing result, not a forecasting one.

This script is the plumbing turned into an experiment: run every analyst
over the identical set of (ticker, as-of date) pairs, so every comparison
between analysts is paired rather than an apples-to-oranges comparison of
different samples; resolve every thesis against real forward returns;
score accuracy, calibration, rank correlation, and economic value; and
test whether any analyst's edge is distinguishable from noise.

The bar that matters
---------------------
US equities drift upward over most multi-year windows. That means beating
RandomAnalyst (a 50/50 coin flip) proves nothing -- a stopped clock beats a
coin flip if the true rate is 55%. The bar every analyst has to clear is
AlwaysUpAnalyst, which encodes exactly that drift and nothing else. This
script measures the actual up-rate at the sampled horizon in the data it
downloads and reports every analyst against that measured rate, not
against 50%. See analysts.py's module docstring for the same point made at
the code level.

Usage
-----
    python -m scripts.agent_eval --tickers AAPL MSFT ... --start 2015-01-01 \\
        --end 2024-01-01 --horizon-days 5 --freq weekly

Or, since this script is not a package member:
    python scripts/agent_eval.py --tickers AAPL MSFT --start 2015-01-01 --end 2024-01-01
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from agent import evaluate, scorer, store  # noqa: E402
from agent.analysts import (  # noqa: E402
    AlwaysUpAnalyst,
    ClaudeAnalyst,
    MeanReversionAnalyst,
    MockLLMAnalyst,
    MomentumAnalyst,
    RandomAnalyst,
)
from agent.runner import generate_theses, sample_dates  # noqa: E402
from costs import USEquityCostModel  # noqa: E402
from metrics import summarize  # noqa: E402

warnings.filterwarnings("ignore")

DEFAULT_TICKERS = [
    "AAPL", "MSFT", "JNJ", "XOM", "KO", "JPM", "PG", "V", "HD", "PFE",
]
DEFAULT_START = "2015-01-01"
DEFAULT_END = "2024-12-31"
MIN_ROWS = 500  # below this a ticker's history is too thin to sample sensibly

# Every deterministic analyst. ClaudeAnalyst is deliberately excluded from
# this default set: it requires the `anthropic` package and a live API key,
# neither of which is available in this environment (see analysts.py). It
# can still be requested with --include-claude, in which case the script
# reports the exact failure rather than silently skipping it.
DEFAULT_ANALYST_BUILDERS = {
    "RandomAnalyst": lambda seed: RandomAnalyst(seed=seed),
    "AlwaysUpAnalyst": lambda seed: AlwaysUpAnalyst(),
    "MomentumAnalyst": lambda seed: MomentumAnalyst(),
    "MeanReversionAnalyst": lambda seed: MeanReversionAnalyst(),
    "MockLLMAnalyst": lambda seed: MockLLMAnalyst(),
}

BASELINE_ANALYST = "AlwaysUpAnalyst"


def download_with_retry(tickers, start, end, max_retries=4, retry_delay=8):
    """
    Download OHLCV data for a list of tickers, retrying on transient
    yfinance/network failures. Mirrors scripts/generalization_study.py's
    downloader so both studies fail the same honest way instead of two
    slightly different ones.

    Args:
        tickers: List of ticker symbols.
        start, end: Date strings.
        max_retries: Attempts before giving up.
        retry_delay: Seconds between attempts.

    Returns:
        Raw DataFrame as returned by yf.download, with MultiIndex columns
        (field, ticker).

    Raises:
        RuntimeError: If every attempt fails or returns an empty frame.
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
    Pull one ticker's clean OHLCV columns out of a multi-ticker download.

    Args:
        raw: DataFrame from yf.download with MultiIndex columns
            (field, ticker), as produced by group_by="column".
        ticker: Symbol to extract.
        min_rows: Minimum row count after dropna to accept the ticker.

    Returns:
        Clean single-ticker OHLCV DataFrame, or None if the ticker is
        missing from the download or has too little history (a late IPO,
        a delisting, a symbol yfinance quietly failed to resolve).
    """
    fields = ["Open", "High", "Low", "Close", "Volume"]
    try:
        df = pd.DataFrame({f: raw[f][ticker] for f in fields}).dropna()
    except KeyError:
        return None
    if len(df) < min_rows:
        return None
    return df


def run_sweep(price_data, tickers, analyst_names, analyst_builders, start, end,
               horizon_days, freq, seed, db_path):
    """
    Generate theses for every (analyst, ticker) pair over the identical
    sampled as-of dates for that ticker, log everything to one SQLite
    store, then resolve every thesis that can be resolved.

    Running every analyst over the same dates for the same ticker (not
    independently sampled dates per analyst) is what makes every later
    comparison paired -- see evaluate.mcnemar_test's docstring for why
    that matters.

    Args:
        price_data: Dict of ticker -> clean OHLCV DataFrame.
        tickers: Ordered list of tickers actually available in price_data.
        analyst_names: Names to run, in the order to print progress for.
        analyst_builders: Dict of name -> zero/one-arg callable building a
            fresh analyst instance (a fresh instance per ticker keeps
            RandomAnalyst's per-call seeding independent of run order).
        start, end: Date range for as-of sampling.
        horizon_days: Prediction horizon in trading days.
        freq: Sampling frequency ("daily", "weekly", "monthly").
        seed: Seed passed to RandomAnalyst.
        db_path: Where to open/create the SQLite prediction log.

    Returns:
        (conn, dates_by_ticker, resolve_summary) tuple. conn is left open
        for the caller to query and close.
    """
    conn = store.get_connection(str(db_path))
    dates_by_ticker = {}

    for ticker in tickers:
        df = price_data[ticker]
        dates = sample_dates(df.index, start, end, freq)
        dates_by_ticker[ticker] = dates
        if not dates:
            print(f"  {ticker}: no sampled dates in range, skipping")
            continue

        for name in analyst_names:
            analyst = analyst_builders[name](seed)
            generate_theses(df, analyst, dates, horizon_days, ticker, conn=conn)
        print(f"  {ticker}: logged {len(dates)} as-of dates x {len(analyst_names)} analysts "
              f"({dates[0]} to {dates[-1]}, {freq})")

    print("\nResolving theses against realized forward returns...")
    resolve_summary = scorer.resolve_all(conn, price_data)
    print(f"  resolved: {resolve_summary['resolved']}  "
          f"pending (horizon not yet elapsed in data): {resolve_summary['skipped_horizon_pending']}  "
          f"no price data: {resolve_summary['skipped_no_data']}")

    return conn, dates_by_ticker, resolve_summary


def combined_portfolio_returns(theses_by_ticker, price_data, cost_model, periods_per_year=252):
    """
    Combine one analyst's per-ticker net-return series into a single
    equal-weight portfolio return series, so economic value can be reported
    as one Sharpe across the whole basket rather than N separate ones.

    Args:
        theses_by_ticker: Dict of ticker -> list of that analyst's resolved
            thesis rows for that ticker.
        price_data: Dict of ticker -> OHLCV DataFrame.
        cost_model: Cost model passed through to evaluate.economic_value.
        periods_per_year: Trading periods per year.

    Returns:
        (portfolio_returns, per_ticker_stats) where portfolio_returns is a
        daily Series (mean across tickers active that day; a ticker with no
        theses at all contributes a flat 0.0 series, exactly like an
        unfunded sleeve) and per_ticker_stats is a dict of ticker ->
        evaluate.economic_value's stats dict (net_return series excluded).
    """
    per_ticker_returns = {}
    per_ticker_stats = {}
    for ticker, theses in theses_by_ticker.items():
        df = price_data[ticker]
        result = evaluate.economic_value(
            theses, df, cost_model=cost_model, periods_per_year=periods_per_year
        )
        per_ticker_returns[ticker] = result.pop("net_return")
        per_ticker_stats[ticker] = result

    combined = pd.DataFrame(per_ticker_returns).fillna(0.0).mean(axis=1)
    return combined, per_ticker_stats


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Score src/agent/'s analysts against realized outcomes and each other."
    )
    parser.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS,
                        help="Basket of tickers to test")
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end", default=DEFAULT_END)
    parser.add_argument("--horizon-days", type=int, default=5,
                        help="Prediction horizon in trading days (default: 5)")
    parser.add_argument("--freq", choices=("daily", "weekly", "monthly"), default="weekly",
                        help="As-of date sampling frequency (default: weekly)")
    parser.add_argument("--db", default=str(REPO_ROOT / "data" / "agent_eval.db"),
                        help="SQLite path for the prediction log")
    parser.add_argument("--seed", type=int, default=0,
                        help="Seed for RandomAnalyst (default: 0)")
    parser.add_argument("--spread-bps", type=float, default=2.0)
    parser.add_argument("--slippage-bps", type=float, default=1.0)
    parser.add_argument(
        "--include-claude", action="store_true",
        help="Also run ClaudeAnalyst. Requires the `anthropic` package and a "
             "live ANTHROPIC_API_KEY, and costs real money: one API call per "
             "ticker per as-of date. Size the grid before enabling it.",
    )
    parser.add_argument(
        "--claude-model", default="claude-haiku-4-5",
        help="Model for ClaudeAnalyst (default: claude-haiku-4-5, the cheapest "
             "option that still supports structured outputs).",
    )
    parser.add_argument("--fresh-db", action="store_true",
                        help="Delete any existing DB at --db before running, "
                             "for a clean repeated run rather than accumulating rows")
    return parser


def main(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    db_path = Path(args.db)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if args.fresh_db and db_path.exists():
        db_path.unlink()

    print(f"Downloading {len(args.tickers)} tickers, {args.start} to {args.end} "
          f"(auto_adjust=True) ...")
    raw = download_with_retry(args.tickers, args.start, args.end)

    price_data = {}
    excluded = []
    for ticker in args.tickers:
        df = extract_ticker_frame(raw, ticker)
        if df is None:
            excluded.append(ticker)
            continue
        price_data[ticker] = df
    if excluded:
        print(f"Excluded (missing or insufficient history): {', '.join(excluded)}")
    tickers = list(price_data)
    if not tickers:
        print("No usable tickers downloaded, aborting.", file=sys.stderr)
        return 1
    print(f"Using {len(tickers)} tickers: {', '.join(tickers)}\n")

    builders = dict(DEFAULT_ANALYST_BUILDERS)
    if args.include_claude:
        # Bound to the same (ticker, as_of) grid as every other analyst, so
        # the paired tests stay valid and the call count is knowable in
        # advance rather than discovered on the invoice.
        builders["ClaudeAnalyst"] = (
            lambda seed, model=args.claude_model: ClaudeAnalyst(model=model)
        )
        print(f"ClaudeAnalyst enabled on {args.claude_model}: this makes one "
              f"live API call per ticker per as-of date.")

    analyst_names = list(builders)
    print(f"Generating theses for {len(analyst_names)} analysts: {', '.join(analyst_names)}")
    conn, dates_by_ticker, _ = run_sweep(
        price_data, tickers, analyst_names, builders,
        args.start, args.end, args.horizon_days, args.freq, args.seed, db_path,
    )

    try:
        results_by_analyst = {
            name: store.get_theses(conn, analyst_name=name, resolved=True)
            for name in analyst_names
        }

        n_resolved = {name: len(rows) for name, rows in results_by_analyst.items()}
        print("\nResolved predictions per analyst:")
        for name, n in n_resolved.items():
            print(f"  {name:<22}{n}")

        baseline_rows = results_by_analyst[BASELINE_ANALYST]
        base_rate = evaluate.directional_accuracy(baseline_rows)
        print(f"\nMeasured up-rate at horizon={args.horizon_days}d over the sampled "
              f"set (= AlwaysUpAnalyst's own accuracy, since it always predicts "
              f"up on the identical set): {base_rate:.4f}")

        cost_model = USEquityCostModel(spread_bps=args.spread_bps, slippage_bps=args.slippage_bps)

        econ_by_analyst = {}
        for name in analyst_names:
            theses_by_ticker = {}
            for ticker in tickers:
                theses_by_ticker[ticker] = store.get_theses(
                    conn, ticker=ticker, analyst_name=name, resolved=True
                )
            portfolio_returns, _ = combined_portfolio_returns(theses_by_ticker, price_data, cost_model)
            econ_by_analyst[name] = summarize(portfolio_returns)

        print("\n" + "=" * 100)
        print("RESULTS TABLE")
        print("=" * 100)
        compare_table = evaluate.compare_analysts(results_by_analyst)
        compare_table["economic_sharpe"] = [
            econ_by_analyst[name]["sharpe_ratio"] for name in compare_table.index
        ]
        compare_table["economic_ann_return"] = [
            econ_by_analyst[name]["annualized_return"] for name in compare_table.index
        ]
        print(compare_table.to_string(float_format=lambda x: f"{x:>10.4f}"))

        print("\n" + "=" * 100)
        print(f"SIGNIFICANCE vs baseline ({BASELINE_ANALYST}, measured up-rate {base_rate:.4f})")
        print("=" * 100)
        for name in analyst_names:
            rows = results_by_analyst[name]
            binom = evaluate.binomial_test_vs_baseline(rows, base_rate)
            print(f"  {name:<22}n={binom['n']:<5}observed={binom['observed_rate']:.4f}  "
                  f"p (vs {base_rate:.4f} baseline) = {binom['p_value']:.4f}")
            if name == BASELINE_ANALYST:
                continue
            try:
                mc = evaluate.mcnemar_test(rows, baseline_rows)
                boot = evaluate.bootstrap_brier_difference(rows, baseline_rows, n_boot=5000, seed=args.seed)
                print(f"    McNemar vs {BASELINE_ANALYST}: n_paired={mc['n_paired']}  "
                      f"{name}-right/{BASELINE_ANALYST}-wrong={mc['a_correct_b_incorrect']}  "
                      f"{name}-wrong/{BASELINE_ANALYST}-right={mc['a_incorrect_b_correct']}  "
                      f"p={mc['p_value']:.4f}")
                print(f"    Brier diff ({name} - {BASELINE_ANALYST}): {boot['brier_diff']:+.4f}  "
                      f"95% CI [{boot['ci_low']:+.4f}, {boot['ci_high']:+.4f}]")
            except ValueError as exc:
                print(f"    paired tests unavailable: {exc}")

        print(f"\nPrediction log: {db_path}")
    finally:
        conn.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
