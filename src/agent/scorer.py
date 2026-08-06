"""
Outcome Resolution
===================

A thesis is a claim about the future. It cannot be scored the moment it is
made, only later, once the horizon it named has actually elapsed. This
module is the bridge between the append-only prediction log (store.py) and
realized price history: it answers "what actually happened" for a given
(ticker, as_of, horizon_days), and writes that answer back to the log
exactly once per thesis.

The one rule this module exists to enforce: never fabricate an outcome.
If a thesis's horizon runs past the last bar of available data, there is no
honest forward return to compute. `realized_outcome` returns None in that
case rather than a partial return (which would silently understate the
horizon) or a forward-filled/interpolated guess (which would silently
invent data). Every caller of this module has to handle "not yet
resolvable" as a real, distinct outcome from "resolved and wrong."

The other rule is that scoring never touches a thesis's own content.
`resolve_all` reads unresolved rows, computes their outcome, and writes it
through `store.mark_resolved`, which (see store.py) refuses to overwrite an
outcome once set. This module has no function that could quietly change a
prediction after the fact.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime

import pandas as pd

from . import store
from .schema import Thesis


def _to_date(value) -> date:
    """Coerce a str/datetime/date/pandas Timestamp into a plain date.

    Mirrors context._to_date so the two modules that reason about
    point-in-time dates (context construction and outcome resolution) treat
    every date-like input identically.
    """
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, pd.Timestamp):
        return value.date()
    if isinstance(value, str):
        return date.fromisoformat(value)
    raise TypeError(f"cannot coerce {value!r} of type {type(value)} to a date")


@dataclass
class RealizedOutcome:
    """
    What actually happened over one thesis's horizon.

    Attributes:
        ticker: Symbol the outcome describes.
        as_of: The date the prediction was made (may fall on a non-trading
            day; entry_date is the trading day it snapped to).
        entry_date: Actual trading day the forward return is measured from,
            the most recent trading day on or before as_of.
        exit_date: Actual trading day the forward return is measured to,
            horizon_days trading bars after entry_date.
        horizon_days: Number of trading days between entry and exit.
        realized_return: Fractional close-to-close return from entry to
            exit (e.g. 0.032 for +3.2%).
        up: Whether realized_return > 0. Strictly positive, not
            non-negative, so a flat (exactly zero) move counts as "not up"
            rather than silently agreeing with an "up" call that got lucky
            on a rounding boundary.
    """

    ticker: str
    as_of: date
    entry_date: date
    exit_date: date
    horizon_days: int
    realized_return: float
    up: bool


def realized_outcome(df: pd.DataFrame, ticker: str, as_of, horizon_days: int):
    """
    Compute the forward return from as_of over horizon_days trading days.

    Args:
        df: OHLCV DataFrame for `ticker` with a DatetimeIndex and a Close
            column. May extend arbitrarily far into the future relative to
            as_of; only used to look up the entry and exit closes.
        ticker: Symbol being scored (carried through to the result, not
            used to select columns; caller is responsible for passing the
            right df for the right ticker).
        as_of: Date the prediction was made.
        horizon_days: Number of trading days after as_of the prediction
            resolves over.

    Returns:
        A RealizedOutcome, or None if entry_pos + horizon_days runs past
        the last row of df. That is the honest answer when the future
        needed to resolve the thesis has not happened yet (or was never
        downloaded) -- there is no partial-horizon return that would not
        be fabricated, so None is returned instead of a number.

    Raises:
        TypeError: If df does not have a DatetimeIndex.
        ValueError: If df has no data on or before as_of at all.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("df must have a DatetimeIndex")

    as_of_date = _to_date(as_of)
    cutoff = pd.Timestamp(as_of_date)
    idx = df.index

    # Snap to the most recent trading day at or before as_of, exactly like
    # context.build_context does -- a thesis dated on a weekend or holiday
    # still resolves from the last real trading bar, not a fabricated one.
    entry_pos = idx.searchsorted(cutoff, side="right") - 1
    if entry_pos < 0:
        raise ValueError(
            f"no data for {ticker!r} on or before {as_of_date.isoformat()}"
        )

    exit_pos = entry_pos + horizon_days
    if exit_pos >= len(idx):
        return None

    entry_close = float(df["Close"].iloc[entry_pos])
    exit_close = float(df["Close"].iloc[exit_pos])
    realized_return = exit_close / entry_close - 1.0

    return RealizedOutcome(
        ticker=ticker,
        as_of=as_of_date,
        entry_date=idx[entry_pos].date(),
        exit_date=idx[exit_pos].date(),
        horizon_days=horizon_days,
        realized_return=realized_return,
        up=realized_return > 0,
    )


@dataclass
class ThesisScore:
    """
    A single thesis graded against what actually happened.

    Attributes:
        correct: Whether the thesis's direction call matched the realized
            outcome.
        realized_return: Fractional forward return over the thesis's
            horizon.
        brier_component: (prob_up - actual_up)^2 for this one prediction --
            the per-prediction term that evaluate.brier_score averages
            across a set. Kept here so callers scoring one thesis at a time
            (e.g. a live dashboard) do not need to reconstruct it.
        outcome: The underlying RealizedOutcome this score was computed
            from.
    """

    correct: bool
    realized_return: float
    brier_component: float
    outcome: RealizedOutcome


def score_thesis(thesis, df: pd.DataFrame):
    """
    Grade one thesis against realized price data.

    Args:
        thesis: A schema.Thesis, or a dict accepted by Thesis.from_dict
            (e.g. a row from store.get_theses()).
        df: OHLCV DataFrame for thesis.ticker.

    Returns:
        A ThesisScore, or None if the thesis's horizon has not yet elapsed
        in df (see realized_outcome).
    """
    if isinstance(thesis, dict):
        thesis = Thesis.from_dict(thesis)

    outcome = realized_outcome(df, thesis.ticker, thesis.as_of, thesis.horizon_days)
    if outcome is None:
        return None

    predicted_up = thesis.direction == "up"
    correct = predicted_up == outcome.up
    brier_component = (thesis.prob_up - float(outcome.up)) ** 2

    return ThesisScore(
        correct=correct,
        realized_return=outcome.realized_return,
        brier_component=brier_component,
        outcome=outcome,
    )


def resolve_all(conn, price_data: dict) -> dict:
    """
    Walk every unresolved thesis in the store, score the ones whose horizon
    has elapsed, and write their outcomes back via store.mark_resolved.

    This is the only function in the package that is meant to be called
    repeatedly over time on a growing log: run it today, and every thesis
    whose horizon happens to have elapsed since the last run gets resolved;
    everything else is left untouched (not re-checked, not partially
    scored) until its own horizon arrives.

    Args:
        conn: sqlite3 connection from store.get_connection().
        price_data: Dict of ticker -> OHLCV DataFrame with a DatetimeIndex.
            A ticker missing from this dict is skipped rather than raising,
            since a prediction sweep in progress commonly has price data
            for only some of its tickers downloaded so far.

    Returns:
        Dict with three counts: "resolved" (theses newly scored and
        written this call), "skipped_no_data" (theses for a ticker not
        present in price_data), and "skipped_horizon_pending" (theses whose
        horizon has not elapsed yet in the data that is present).
    """
    unresolved = store.get_theses(conn, resolved=False)

    resolved_count = 0
    skipped_no_data = 0
    skipped_pending = 0

    for row in unresolved:
        df = price_data.get(row["ticker"])
        if df is None:
            skipped_no_data += 1
            continue

        thesis = Thesis.from_dict(row)
        score = score_thesis(thesis, df)
        if score is None:
            skipped_pending += 1
            continue

        store.mark_resolved(
            conn,
            row["id"],
            realized_return=score.realized_return,
            correct=score.correct,
        )
        resolved_count += 1

    return {
        "resolved": resolved_count,
        "skipped_no_data": skipped_no_data,
        "skipped_horizon_pending": skipped_pending,
    }
