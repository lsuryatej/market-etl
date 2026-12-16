"""
Thesis Generation Runner
=========================

Orchestrates the mechanical part of running an analyst over history: walk a
list of as-of dates, build a strictly point-in-time context at each one
(see context.py), hand it to an analyst, and optionally log the result to
the append-only prediction store (see store.py).

This module deliberately contains no scoring or comparison logic -- that
belongs to the eval harness, which reads back from the store once outcomes
are known. `generate_theses` only produces predictions; it never looks at
what actually happened.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import pandas as pd

from . import store
from .analysts import (
    AlwaysUpAnalyst,
    BaseAnalyst,
    ClaudeAnalyst,
    MeanReversionAnalyst,
    MockLLMAnalyst,
    MomentumAnalyst,
    RandomAnalyst,
)
from .context import build_context

ANALYST_REGISTRY = {
    "random": RandomAnalyst,
    "always_up": AlwaysUpAnalyst,
    "momentum": MomentumAnalyst,
    "mean_reversion": MeanReversionAnalyst,
    "mock_llm": MockLLMAnalyst,
    "claude": ClaudeAnalyst,
}

_FREQ_ALIASES = {
    "daily": "B",       # business days
    "weekly": "W-FRI",  # once a week, Friday-anchored
    "monthly": "ME",    # month end
}


def generate_theses(
    df: pd.DataFrame,
    analyst: BaseAnalyst,
    dates,
    horizon_days: int,
    ticker: str,
    conn=None,
    news=None,
    lookback_days: int = 252,
) -> list:
    """
    Walk a list of as-of dates, build a point-in-time context at each, run
    the analyst, and (if a store connection is given) log every thesis.

    Args:
        df: OHLCV DataFrame with a DatetimeIndex, covering at least up to
            the last date in `dates`. Data after any given as-of date is
            never seen by that date's context -- see context.build_context.
        analyst: Any BaseAnalyst instance.
        dates: Iterable of as-of dates (str, date, datetime, or Timestamp).
        horizon_days: Prediction horizon passed to every context.
        ticker: Symbol being analyzed.
        conn: Optional sqlite3.Connection from store.get_connection(). If
            given, every generated thesis is appended to the log as it is
            produced (not batched at the end), so a crash partway through
            a long run still leaves the completed predictions durable.
        news: Optional news feed passed through to build_context at every
            date (already point-in-time filtered per date, not per run).
        lookback_days: Passed through to build_context.

    Returns:
        List of generated Thesis objects, in the same order as `dates`.
    """
    theses = []
    for as_of in dates:
        context = build_context(
            df,
            ticker=ticker,
            as_of=as_of,
            horizon_days=horizon_days,
            news=news,
            lookback_days=lookback_days,
        )
        thesis = analyst.analyze(context)
        if conn is not None:
            store.log_thesis(conn, thesis)
        theses.append(thesis)
    return theses


def sample_dates(index: pd.DatetimeIndex, start, end, freq: str) -> list[date]:
    """
    Pick as-of dates at a given sampling frequency, snapped to the nearest
    available trading day on or before each candidate date.

    Args:
        index: DatetimeIndex of available trading days (e.g. df.index).
        start: Range start (str or date-like).
        end: Range end (str or date-like).
        freq: One of "daily", "weekly", "monthly".

    Returns:
        Sorted, de-duplicated list of dates, each guaranteed to be present
        in `index`.

    Raises:
        ValueError: If `freq` is not a recognized frequency label.
    """
    if freq not in _FREQ_ALIASES:
        raise ValueError(
            f"freq must be one of {sorted(_FREQ_ALIASES)}, got {freq!r}"
        )

    index = index.sort_values()
    candidates = pd.date_range(start=start, end=end, freq=_FREQ_ALIASES[freq])

    picked = []
    for candidate in candidates:
        # Snap to the most recent trading day at or before the candidate --
        # a calendar-week/month boundary is rarely itself a trading day.
        position = index.searchsorted(candidate, side="right") - 1
        if position < 0:
            continue
        picked.append(index[position].date())

    return sorted(set(picked))


def _build_analyst(name: str, args: argparse.Namespace) -> BaseAnalyst:
    cls = ANALYST_REGISTRY[name]
    if name == "random":
        return cls(seed=args.seed)
    if name == "claude":
        return cls(model=args.claude_model)
    return cls()


def _load_price_data(data_dir: Path, ticker: str) -> pd.DataFrame:
    path = data_dir / f"{ticker.lower()}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"no price data found for {ticker!r} at {path} "
            f"(expected a Parquet file named '{ticker.lower()}.parquet')"
        )
    df = pd.read_parquet(path)
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError(f"{path} does not have a DatetimeIndex")
    return df


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Walk a date range, build point-in-time context at each "
            "sampled date, run an analyst, and log every thesis to the "
            "append-only prediction store."
        )
    )
    parser.add_argument(
        "--tickers", nargs="+", required=True,
        help="One or more ticker symbols, e.g. --tickers AAPL SPY",
    )
    parser.add_argument(
        "--analyst", choices=sorted(ANALYST_REGISTRY), default="mock_llm",
        help="Which analyst to run (default: mock_llm, needs no API key)",
    )
    parser.add_argument("--start", required=True, help="Range start, YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="Range end, YYYY-MM-DD")
    parser.add_argument(
        "--horizon-days", type=int, default=5,
        help="Prediction horizon in trading days (default: 5)",
    )
    parser.add_argument(
        "--freq", choices=("daily", "weekly", "monthly"), default="weekly",
        help="Sampling frequency of as-of dates (default: weekly)",
    )
    parser.add_argument(
        "--data-dir", type=Path, default=Path("data"),
        help="Directory containing '<ticker>.parquet' files (default: data)",
    )
    parser.add_argument(
        "--db", type=Path, default=Path("predictions.db"),
        help="SQLite database to log predictions to (default: predictions.db)",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Seed for RandomAnalyst (ignored by other analysts)",
    )
    parser.add_argument(
        "--claude-model", default=ClaudeAnalyst.DEFAULT_MODEL,
        help=f"Model id for --analyst claude (default: {ClaudeAnalyst.DEFAULT_MODEL})",
    )
    return parser


def main(argv=None) -> int:
    """CLI entry point."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    conn = store.get_connection(str(args.db))
    analyst = _build_analyst(args.analyst, args)

    total = 0
    try:
        for ticker in args.tickers:
            df = _load_price_data(args.data_dir, ticker)
            dates = sample_dates(df.index, args.start, args.end, args.freq)
            if not dates:
                print(f"{ticker}: no trading days in range, skipping", file=sys.stderr)
                continue

            theses = generate_theses(
                df, analyst, dates, args.horizon_days, ticker, conn=conn,
            )
            total += len(theses)
            print(f"{ticker}: logged {len(theses)} theses "
                  f"({dates[0]} to {dates[-1]}, {args.freq})")
    finally:
        conn.close()

    print(f"Done. {total} theses logged to {args.db}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
