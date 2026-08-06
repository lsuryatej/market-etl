"""
Point-in-Time Context Construction
===================================

This is the most important file in the agent package. Everything else --
the analyst's cleverness, the store's bookkeeping, the eval harness's
statistics -- is worthless if the context an analyst sees was built with
information from the future. A backtest that lets tomorrow's close leak into
today's prompt will make every analyst look prescient and every conclusion
false.

The rule enforced here is simple to state and easy to violate by accident:
a context built "as of" date D must contain zero information dated after D.
That means slicing the price DataFrame by date *before* computing a single
indicator -- not computing indicators on the full history and then reading
off a row, which looks identical in a spot check but silently uses centered
or trailing windows that reach past D in edge cases, and more importantly
trains a habit that eventually does leak.

Concretely:
    1. Truncate the DataFrame to rows with index <= as_of.
    2. Compute every indicator on the truncated frame only.
    3. Read off the latest values.
    4. Call `assert_no_lookahead` before returning, so a mistake fails loudly
       here rather than surfacing as an inflated backtest Sharpe three files
       away.

`build_context(df, ..., as_of=D)` on the full history must be byte-for-byte
identical to `build_context(df.loc[:D], ..., as_of=D)` on a frame truncated
before the call. That equivalence is the leakage test in tests/test_agent.py,
and it is deliberately the single most important test in this codebase's
agent layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime

import numpy as np
import pandas as pd

from indicators import add_all_indicators
from metrics import annualized_volatility, max_drawdown

RETURN_WINDOWS = {"1d": 1, "5d": 5, "21d": 21, "63d": 63}
DEFAULT_LOOKBACK_DAYS = 252


def _to_date(value) -> date:
    """Coerce a str/datetime/date/pandas Timestamp into a plain date."""
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, pd.Timestamp):
        return value.date()
    if isinstance(value, str):
        return date.fromisoformat(value)
    raise TypeError(f"cannot coerce {value!r} of type {type(value)} to a date")


def _round_or_none(value, ndigits=4):
    """Round a float, or return None for NaN/missing -- keeps the prompt
    text and to_dict() output free of the literal string 'nan', which reads
    as a real (if bizarre) value to a downstream reader or model."""
    if value is None:
        return None
    value = float(value)
    if np.isnan(value):
        return None
    return round(value, ndigits)


@dataclass
class Context:
    """
    A point-in-time evidence packet: everything an analyst is allowed to see
    when producing a thesis dated `as_of`.

    Attributes:
        ticker: Symbol this context describes.
        as_of: The date this context is truncated to. No field on this
            object may reflect information dated after this.
        last_price_date: The actual date of the most recent bar used to
            build this context (<= as_of; earlier if `as_of` fell on a
            non-trading day).
        horizon_days: The prediction horizon this context is being built
            for. Carried along purely for the prompt text -- the context
            itself does not change shape based on horizon.
        last_close: Most recent closing price.
        recent_returns: Dict of window label ("1d", "5d", "21d", "63d") to
            percentage return over that trailing window, or None if there
            is not enough history.
        indicators: Latest value of every indicator in indicators.py
            (SMA, EMA, RSI, Bollinger Bands, VWAP, MACD, Stochastic), or
            None for any indicator still warming up.
        realized_vol_21d: Annualized realized volatility over the trailing
            21 trading days (roughly one month), as a percentage.
        realized_vol_63d: Same, over the trailing 63 trading days (roughly
            one quarter).
        high_52w: Highest High over the lookback window (~52 weeks).
        low_52w: Lowest Low over the lookback window.
        pct_from_52w_high: Percent distance of last_close below high_52w
            (negative unless the stock is at a new high).
        pct_from_52w_low: Percent distance of last_close above low_52w.
        recent_drawdown_pct: Worst peak-to-trough decline in the trailing
            21 trading days, as a negative percentage. Distinct from
            pct_from_52w_high, which compares against the full lookback
            window's peak rather than a recent one.
        news: Filtered news items, each a dict with "headline" and "date"
            (date may be None for items with no associated date). Every
            item with a date has date <= as_of.
    """

    ticker: str
    as_of: date
    last_price_date: date
    horizon_days: int
    last_close: float
    recent_returns: dict = field(default_factory=dict)
    indicators: dict = field(default_factory=dict)
    realized_vol_21d: float | None = None
    realized_vol_63d: float | None = None
    high_52w: float | None = None
    low_52w: float | None = None
    pct_from_52w_high: float | None = None
    pct_from_52w_low: float | None = None
    recent_drawdown_pct: float | None = None
    news: list = field(default_factory=list)

    def to_dict(self) -> dict:
        """Serialize to a plain, JSON-safe dict."""
        data = {
            "ticker": self.ticker,
            "as_of": self.as_of.isoformat(),
            "last_price_date": self.last_price_date.isoformat(),
            "horizon_days": self.horizon_days,
            "last_close": self.last_close,
            "recent_returns": self.recent_returns,
            "indicators": self.indicators,
            "realized_vol_21d": self.realized_vol_21d,
            "realized_vol_63d": self.realized_vol_63d,
            "high_52w": self.high_52w,
            "low_52w": self.low_52w,
            "pct_from_52w_high": self.pct_from_52w_high,
            "pct_from_52w_low": self.pct_from_52w_low,
            "recent_drawdown_pct": self.recent_drawdown_pct,
            "news": [
                {**item, "date": item["date"].isoformat() if item.get("date") else None}
                for item in self.news
            ],
        }
        return data

    def to_prompt_text(self) -> str:
        """
        Render this context as readable text suitable for an LLM prompt.

        Kept as plain, labeled lines rather than JSON: an LLM reads prose
        and simple key/value lines more reliably than nested JSON when the
        task is "reason about this," and the analyst's own structured
        *output* is where JSON belongs (see schema.Thesis).

        Returns:
            Multi-line string describing the context.
        """
        lines = [
            f"Ticker: {self.ticker}",
            f"As of: {self.as_of.isoformat()} (last trading data: "
            f"{self.last_price_date.isoformat()})",
            f"Prediction horizon: {self.horizon_days} trading days",
            "",
            f"Last close: {self.last_close:.2f}",
            "",
            "Recent price action:",
        ]
        for label, value in self.recent_returns.items():
            rendered = "n/a" if value is None else f"{value:+.2f}%"
            lines.append(f"  {label} return: {rendered}")

        lines.append("")
        lines.append("Volatility and range:")
        lines.append(
            f"  Realized volatility (21d, annualized): "
            f"{'n/a' if self.realized_vol_21d is None else f'{self.realized_vol_21d:.2f}%'}"
        )
        lines.append(
            f"  Realized volatility (63d, annualized): "
            f"{'n/a' if self.realized_vol_63d is None else f'{self.realized_vol_63d:.2f}%'}"
        )
        lines.append(
            f"  52-week high: {'n/a' if self.high_52w is None else f'{self.high_52w:.2f}'} "
            f"({'n/a' if self.pct_from_52w_high is None else f'{self.pct_from_52w_high:+.2f}%'} from current)"
        )
        lines.append(
            f"  52-week low: {'n/a' if self.low_52w is None else f'{self.low_52w:.2f}'} "
            f"({'n/a' if self.pct_from_52w_low is None else f'{self.pct_from_52w_low:+.2f}%'} from current)"
        )
        lines.append(
            f"  Recent drawdown (trailing 21d): "
            f"{'n/a' if self.recent_drawdown_pct is None else f'{self.recent_drawdown_pct:.2f}%'}"
        )

        lines.append("")
        lines.append("Technical indicators:")
        for name, value in self.indicators.items():
            rendered = "n/a" if value is None else f"{value:.4f}"
            lines.append(f"  {name}: {rendered}")

        lines.append("")
        if self.news:
            lines.append("Recent news (all dated on or before the as-of date):")
            for item in self.news:
                date_str = item["date"].isoformat() if item.get("date") else "undated"
                lines.append(f"  [{date_str}] {item['headline']}")
        else:
            lines.append("Recent news: none provided")

        return "\n".join(lines)


def assert_no_lookahead(context: Context, as_of: date) -> None:
    """
    Verify a context contains no information dated after `as_of`.

    This is the load-bearing safety check for the whole module. It is
    called internally by `build_context` on every construction, and is
    exposed publicly so tests can also call it directly against contexts
    built by hand.

    Args:
        context: The context to check.
        as_of: The date the context is supposed to be truncated to.

    Raises:
        AssertionError: If the context's `as_of` doesn't match, if its
            underlying price data is dated after `as_of`, or if any news
            item is dated after `as_of`.
    """
    if context.as_of != as_of:
        raise AssertionError(
            f"context.as_of ({context.as_of}) does not match the requested "
            f"as_of ({as_of})"
        )
    if context.last_price_date > as_of:
        raise AssertionError(
            f"context uses price data from {context.last_price_date}, which "
            f"is after as_of ({as_of}) -- this is look-ahead bias"
        )
    for item in context.news:
        item_date = item.get("date")
        if item_date is not None and item_date > as_of:
            raise AssertionError(
                f"context includes a news item dated {item_date}, which is "
                f"after as_of ({as_of}) -- this is look-ahead bias"
            )


def _clean_news(news, as_of: date) -> list[dict]:
    """
    Filter a raw news list down to items known on or before `as_of`.

    Args:
        news: Iterable of either plain strings (treated as undated,
            evergreen context) or dicts with a "headline" and a "date".
        as_of: Cutoff date.

    Returns:
        List of dicts with "headline" and "date" (a `date` or None), sorted
        by date with undated items first.

    Raises:
        ValueError: If a dict item is missing "date" or "headline".
    """
    cleaned = []
    for item in news or []:
        if isinstance(item, str):
            cleaned.append({"headline": item, "date": None})
            continue
        if "headline" not in item:
            raise ValueError(f"news item {item!r} is missing a 'headline'")
        if "date" not in item:
            raise ValueError(
                "news items provided as dicts must carry a 'date' so "
                "point-in-time filtering can be enforced; pass a plain "
                "string instead if the item is genuinely undated"
            )
        item_date = _to_date(item["date"])
        if item_date > as_of:
            # Never fetch news dated after as_of -- silently dropped, not
            # an error, since the caller may have passed a wider news feed
            # than a single as-of date needs.
            continue
        cleaned.append({"headline": item["headline"], "date": item_date})

    cleaned.sort(key=lambda x: (x["date"] is None, x["date"]))
    return cleaned


INDICATOR_COLUMNS = (
    "SMA", "EMA", "RSI", "BB_Upper", "BB_Middle", "BB_Lower", "VWAP",
    "MACD", "MACD_Signal", "MACD_Histogram", "Stoch_K", "Stoch_D",
)


def build_context(
    df: pd.DataFrame,
    ticker: str,
    as_of,
    horizon_days: int = 5,
    news=None,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
) -> Context:
    """
    Build a strictly point-in-time evidence packet for `ticker` as of
    `as_of`.

    The single rule this function exists to enforce: truncate first,
    compute second. `df` is sliced down to rows with index <= as_of before
    any indicator, return, or volatility figure is touched, so nothing
    downstream can observe the future even by accident.

    Args:
        df: OHLCV DataFrame with a DatetimeIndex. May contain rows after
            as_of -- they are dropped before anything else happens. Passing
            the full history vs. a pre-truncated frame must produce an
            identical context; that equivalence is what makes this
            function auditable.
        ticker: Symbol being analyzed.
        as_of: Date the prediction is being made (str, date, datetime, or
            pandas Timestamp).
        horizon_days: Prediction horizon in trading days. Only affects the
            recorded metadata and prompt text, not what data is visible.
        news: Optional iterable of news items (plain strings, or dicts with
            "headline" and "date"). Items dated after as_of are dropped.
        lookback_days: Trading days of history to use for 52-week
            high/low and volatility figures. Defaults to ~252 (one
            trading year).

    Returns:
        A validated, point-in-time Context.

    Raises:
        ValueError: If `df` has no rows on or before `as_of`, or if a news
            item is malformed.
        TypeError: If `df` does not have a DatetimeIndex.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("df must have a DatetimeIndex")

    as_of_date = _to_date(as_of)
    cutoff = pd.Timestamp(as_of_date)

    # Step 1: truncate. Everything below this line only ever touches
    # `truncated`, never the original `df`.
    truncated = df.loc[df.index <= cutoff].copy()
    if truncated.empty:
        raise ValueError(
            f"no data for {ticker!r} on or before {as_of_date.isoformat()}"
        )

    last_price_date = truncated.index[-1].date()

    # Step 2: compute indicators on the truncated frame only.
    with_indicators = add_all_indicators(truncated)

    last_row = with_indicators.iloc[-1]
    last_close = float(last_row["Close"])

    indicators = {
        col: _round_or_none(last_row[col]) for col in INDICATOR_COLUMNS if col in with_indicators
    }

    close = with_indicators["Close"]
    recent_returns = {}
    for label, window in RETURN_WINDOWS.items():
        if len(close) > window:
            past = close.iloc[-1 - window]
            recent_returns[label] = _round_or_none((last_close / past - 1) * 100)
        else:
            recent_returns[label] = None

    window_frame = with_indicators.tail(lookback_days)
    daily_returns = window_frame["Close"].pct_change().dropna()

    realized_vol_21d = None
    realized_vol_63d = None
    if len(daily_returns) >= 2:
        tail_21 = daily_returns.tail(21)
        tail_63 = daily_returns.tail(63)
        if len(tail_21) >= 2:
            realized_vol_21d = _round_or_none(annualized_volatility(tail_21) * 100)
        if len(tail_63) >= 2:
            realized_vol_63d = _round_or_none(annualized_volatility(tail_63) * 100)

    high_col = window_frame["High"] if "High" in window_frame else window_frame["Close"]
    low_col = window_frame["Low"] if "Low" in window_frame else window_frame["Close"]
    high_52w = float(high_col.max())
    low_52w = float(low_col.min())
    pct_from_52w_high = _round_or_none((last_close - high_52w) / high_52w * 100)
    pct_from_52w_low = _round_or_none((last_close - low_52w) / low_52w * 100)

    recent_drawdown_pct = None
    tail_21_returns = daily_returns.tail(21)
    if len(tail_21_returns) >= 2:
        recent_drawdown_pct = _round_or_none(max_drawdown(tail_21_returns) * 100)

    cleaned_news = _clean_news(news, as_of_date)

    context = Context(
        ticker=ticker,
        as_of=as_of_date,
        last_price_date=last_price_date,
        horizon_days=horizon_days,
        last_close=round(last_close, 4),
        recent_returns=recent_returns,
        indicators=indicators,
        realized_vol_21d=realized_vol_21d,
        realized_vol_63d=realized_vol_63d,
        high_52w=round(high_52w, 4),
        low_52w=round(low_52w, 4),
        pct_from_52w_high=pct_from_52w_high,
        pct_from_52w_low=pct_from_52w_low,
        recent_drawdown_pct=recent_drawdown_pct,
        news=cleaned_news,
    )

    # Step 3: verify before handing the context to anyone. If a future
    # edit to this function introduces a leak, this is where it gets caught.
    assert_no_lookahead(context, as_of_date)

    return context
