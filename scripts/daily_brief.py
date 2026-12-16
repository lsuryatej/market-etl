"""
Daily Portfolio Brief CLI
==========================

Downloads fresh OHLCV data for a watchlist (plus, optionally, portfolio
holdings, a benchmark, and an agent prediction store), builds a brief with
brief.generate_brief, and writes it out as markdown or plain text.

This script owns exactly the one thing brief.py deliberately does not:
talking to the network. All of the analysis happens in src/brief.py against
plain DataFrames, so it can be unit tested without touching yfinance; this
script is the thin, network-dependent layer that supplies real data to it.

Usage
-----
    python scripts/daily_brief.py --tickers AAPL MSFT NVDA SPY
    python scripts/daily_brief.py --tickers AAPL MSFT --weights portfolio.json \\
        --benchmark SPY --db data/agent_eval.db --output brief.md

This is a research and signals tool. Nothing it prints is a recommendation
to buy or sell anything -- see the standing note at the foot of every brief.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from agent import store as agent_store  # noqa: E402
from brief import generate_brief  # noqa: E402
from brief_render import render_markdown, render_text  # noqa: E402


def download_with_retry(tickers, start, end, max_retries=4, retry_delay=8):
    """
    Download OHLCV data for one or more tickers, retrying transient
    yfinance/network failures. Mirrors the retry shape used by
    scripts/agent_eval.py and scripts/generalization_study.py so every
    downloader in this repo fails the same honest way instead of several
    slightly different ones.

    Args:
        tickers: List of ticker symbols.
        start, end: Date strings.
        max_retries: Attempts before giving up.
        retry_delay: Seconds between attempts.

    Returns:
        Raw DataFrame as returned by yf.download.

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
            print(f"  download attempt {attempt}/{max_retries} failed: {exc}", file=sys.stderr)
            if attempt < max_retries:
                time.sleep(retry_delay)
    raise RuntimeError(f"download failed after {max_retries} attempts: {last_error}")


def extract_ticker_frame(raw, ticker, single):
    """
    Pull one ticker's clean OHLCV columns out of a yf.download result.

    Args:
        raw: DataFrame from yf.download. With a single ticker and
            group_by="column", columns are a flat Index of fields; with
            multiple tickers they are a MultiIndex of (field, ticker).
        ticker: Symbol to extract.
        single: Whether `raw` was downloaded for exactly one ticker.

    Returns:
        Clean single-ticker OHLCV DataFrame with NaN rows dropped, or None
        if the ticker's columns are not present.
    """
    fields = ["Open", "High", "Low", "Close", "Volume"]
    try:
        if single:
            return pd.DataFrame({f: raw[f] for f in fields}).dropna()
        return pd.DataFrame({f: raw[f][ticker] for f in fields}).dropna()
    except KeyError:
        return None


def load_weights(path):
    """
    Load portfolio weights from a JSON object ({"AAPL": 0.4, ...}) or a
    two-column CSV (ticker,weight; an optional header row is tolerated).

    Args:
        path: Path to the weights file, or falsy for no portfolio.

    Returns:
        pandas Series indexed by ticker, or None if `path` is falsy.

    Raises:
        ValueError: If the file extension is not .json or .csv.
    """
    if not path:
        return None

    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".json":
        data = json.loads(path.read_text())
        return pd.Series(data, dtype=float)

    if suffix == ".csv":
        weights = {}
        with path.open(newline="") as f:
            for row in csv.reader(f):
                if not row or len(row) < 2:
                    continue
                ticker, value = row[0].strip(), row[1].strip()
                if ticker.lower() == "ticker":
                    continue  # tolerate a header row
                weights[ticker] = float(value)
        return pd.Series(weights, dtype=float)

    raise ValueError(f"unsupported weights file type {suffix!r}; use .json or .csv")


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Generate a daily research brief for a watchlist and, "
                     "optionally, a portfolio and an agent prediction store. "
                     "This is a research and signals tool: nothing it "
                     "produces is a recommendation to buy or sell anything."
    )
    parser.add_argument(
        "--tickers", nargs="+", required=True,
        help="Watchlist tickers to scan for movers and near-trigger signals, "
             "e.g. --tickers AAPL MSFT SPY",
    )
    parser.add_argument(
        "--weights", default=None,
        help="Optional path to a JSON or CSV file of portfolio weights "
             "(ticker -> fraction of capital). Tickers here are downloaded "
             "even if they are not also in --tickers.",
    )
    parser.add_argument(
        "--db", default=None,
        help="Optional path to the agent prediction store (SQLite) to "
             "report open theses from",
    )
    parser.add_argument(
        "--benchmark", default=None,
        help="Optional benchmark ticker, e.g. SPY, used for portfolio beta",
    )
    parser.add_argument(
        "--output", default=None,
        help="Output file path. Defaults to stdout.",
    )
    parser.add_argument(
        "--format", choices=("markdown", "text"), default="markdown",
        help="Rendering format (default: markdown)",
    )
    parser.add_argument(
        "--lookback-years", type=float, default=2.0,
        help="Years of history to download, enough to warm up indicators "
             "and estimate volatility (default: 2)",
    )
    parser.add_argument(
        "--move-lookback-days", type=int, default=1,
        dest="move_lookback_days",
        help="Move window for the movers section, in trading days (default: 1)",
    )
    parser.add_argument(
        "--threshold", type=float, default=0.1,
        help="Distance threshold for the signals-near-trigger section (default: 0.1)",
    )
    return parser


def main(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    weights = load_weights(args.weights)

    all_tickers = list(dict.fromkeys(
        list(args.tickers)
        + (list(weights.index) if weights is not None else [])
        + ([args.benchmark] if args.benchmark else [])
    ))

    end = date.today()
    start = end - timedelta(days=int(args.lookback_years * 365) + 30)

    print(f"Downloading {len(all_tickers)} tickers, {start} to {end} "
          "(auto_adjust=True) ...", file=sys.stderr)
    raw = download_with_retry(all_tickers, start.isoformat(), end.isoformat())
    single = len(all_tickers) == 1

    price_data = {}
    missing = []
    for ticker in all_tickers:
        df = extract_ticker_frame(raw, ticker, single)
        if df is None or df.empty:
            missing.append(ticker)
            continue
        price_data[ticker] = df
    if missing:
        print(f"Missing or empty data, excluded: {', '.join(missing)}", file=sys.stderr)

    if not any(t in price_data for t in args.tickers):
        print("No usable price data for any watchlist ticker.", file=sys.stderr)
        return 1

    as_of = max(df.index[-1] for df in price_data.values()).date()

    benchmark_returns = None
    if args.benchmark and args.benchmark in price_data:
        benchmark_returns = price_data[args.benchmark]["Close"].pct_change()

    portfolio_weights = None
    if weights is not None:
        usable = [t for t in weights.index if t in price_data]
        missing_w = [t for t in weights.index if t not in price_data]
        if missing_w:
            print(f"Weights reference tickers with no price data, excluded: "
                  f"{', '.join(missing_w)}", file=sys.stderr)
        if usable:
            portfolio_weights = weights.loc[usable]
            portfolio_weights = portfolio_weights / portfolio_weights.sum()
        else:
            print("No portfolio tickers had usable price data; skipping "
                  "the portfolio section.", file=sys.stderr)

    conn = None
    if args.db:
        conn = agent_store.get_connection(args.db)

    try:
        brief = generate_brief(
            price_data, as_of,
            weights=portfolio_weights,
            benchmark_returns=benchmark_returns,
            conn=conn,
            lookback_days=args.move_lookback_days,
            threshold=args.threshold,
        )
    finally:
        if conn is not None:
            conn.close()

    rendered = render_markdown(brief) if args.format == "markdown" else render_text(brief)

    if args.output:
        Path(args.output).write_text(rendered)
        print(f"Brief written to {args.output}", file=sys.stderr)
    else:
        print(rendered)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
