"""
Daily Portfolio Brief: Content
================================

What this module is for
------------------------
A morning read that answers three questions in order: what moved and how
much did that actually matter, what is about to happen but has not yet, and
where does the portfolio (and the standing predictions against it) actually
stand right now. Every function here returns plain data structures (dicts
and lists), not formatted strings -- rendering to markdown or a terminal is
a separate concern, handled by brief_render.py, so the same content can
later feed a Slack message or a JSON API without this module changing at
all.

Everything below is assembled from modules that already exist and are
already tested: indicators.py for MACD/RSI/moving averages, backtest.py for
the strategy definitions, portfolio/risk.py for the portfolio risk suite,
and agent/store.py for the prediction log. This module does not reimplement
any of that math; it reframes it for "what should a person glance at this
morning."

This is a research and signals tool, not an execution system. Nothing here
should read as an instruction. A crossed MACD line is reported as
"MACD crossed above signal," not "buy" -- see brief_render.py for the
rendering-level discipline that keeps it that way, and the standing note
every rendered brief carries at the bottom.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from agent import store as agent_store
from agent.scorer import _to_date
from indicators import compute_ema, compute_macd, compute_rsi, compute_sma
from metrics import TRADING_DAYS_PER_YEAR
from portfolio import risk as portfolio_risk

DEFAULT_VOL_WINDOW = 20
DEFAULT_SIGNAL_STRATEGIES = ("macd", "rsi_reversion", "sma_ema", "sma_cross")


# ---------------------------------------------------------------------------
# Movers
# ---------------------------------------------------------------------------

def watchlist_movers(price_data, lookback_days=1, vol_window=DEFAULT_VOL_WINDOW):
    """
    Rank tickers by how many standard deviations their recent move
    represents, not by raw percent change.

    Why standardize
    ----------------
    A 3% move in a utility that typically moves half a percent a day is a
    much bigger event than a 3% move in a stock that regularly swings 4% a
    day. Ranking by raw percent return buries the first move under the
    second. Dividing each ticker's move by its own recent volatility, scaled
    to the same horizon, puts every ticker on a common scale: how unusual
    was this move, for this specific ticker.

    The volatility baseline is measured on the window immediately *before*
    the move being ranked, not including it, so a single large move cannot
    inflate its own baseline and understate how unusual it actually was.

    Args:
        price_data: Dict of ticker -> OHLCV DataFrame with a DatetimeIndex
            and a Close column, sorted ascending by date.
        lookback_days: Number of trading days the move is measured over.
            1 means "latest close vs. the previous close."
        vol_window: Number of trading days of daily returns, taken just
            before the move window, used to estimate each ticker's normal
            volatility.

    Returns:
        List of dicts sorted by the absolute standardized move descending
        (biggest surprise first). Each dict has: ticker, move_pct (the raw
        fractional move over lookback_days), daily_vol (baseline daily
        volatility), period_vol (daily_vol scaled to lookback_days), and
        std_move (the signed standardized move, move_pct / period_vol).
        A ticker without enough history to both measure the move and
        estimate a non-zero baseline volatility is omitted rather than
        given a fabricated ranking.

    Raises:
        ValueError: If lookback_days or vol_window is not positive.
    """
    if lookback_days <= 0:
        raise ValueError(f"lookback_days must be positive, got {lookback_days}")
    if vol_window <= 0:
        raise ValueError(f"vol_window must be positive, got {vol_window}")

    results = []
    for ticker, df in price_data.items():
        close = df["Close"]
        if len(close) < lookback_days + vol_window + 1:
            continue

        reference = float(close.iloc[-1 - lookback_days])
        current = float(close.iloc[-1])
        if reference == 0:
            continue
        move_pct = current / reference - 1.0

        daily_returns = close.pct_change().dropna()
        # Baseline window ends right before the move being measured.
        baseline = daily_returns.iloc[-(lookback_days + vol_window):-lookback_days]
        if len(baseline) < 2:
            continue

        daily_vol = float(baseline.std(ddof=1))
        if not np.isfinite(daily_vol) or daily_vol == 0:
            continue

        period_vol = daily_vol * np.sqrt(lookback_days)
        std_move = move_pct / period_vol

        results.append({
            "ticker": ticker,
            "move_pct": move_pct,
            "daily_vol": daily_vol,
            "period_vol": period_vol,
            "std_move": std_move,
        })

    results.sort(key=lambda r: abs(r["std_move"]), reverse=True)
    return results


# ---------------------------------------------------------------------------
# Signals near trigger
# ---------------------------------------------------------------------------

def _evaluate_macd(ticker, df, fast=12, slow=26, signal=9, hist_window=60):
    """Distance to a MACD/signal-line cross, in units of the histogram's
    own recent standard deviation."""
    close = df["Close"]
    if len(close) < slow + signal + 2:
        return None

    macd_line, signal_line, histogram = compute_macd(close, fast, slow, signal)
    recent_hist = histogram.dropna().iloc[-hist_window:]
    if len(recent_hist) < 2:
        return None

    hist_std = float(recent_hist.std(ddof=1))
    if not np.isfinite(hist_std) or hist_std == 0:
        return None

    gap = float(macd_line.iloc[-1] - signal_line.iloc[-1])
    if not np.isfinite(gap):
        return None

    distance = abs(gap) / hist_std
    above = gap > 0
    return {
        "ticker": ticker,
        "strategy": "macd",
        "distance": distance,
        "state": "macd_above_signal" if above else "macd_below_signal",
        "description": (
            f"{ticker}: MACD crossed {'above' if above else 'below'} its signal "
            f"line and the gap is {distance:.2f} recent-history standard "
            "deviations wide."
        ),
    }


def _evaluate_rsi(ticker, df, window=14, oversold=30, overbought=70):
    """Distance to the nearer RSI boundary, as a fraction of the 0-100 scale."""
    close = df["Close"]
    rsi = compute_rsi(close, window)
    if rsi.dropna().empty:
        return None

    value = float(rsi.iloc[-1])
    if not np.isfinite(value):
        return None

    dist_low = abs(value - oversold)
    dist_high = abs(value - overbought)
    nearer_points = min(dist_low, dist_high)
    distance = nearer_points / 100.0
    nearer = "oversold" if dist_low <= dist_high else "overbought"
    boundary = oversold if nearer == "oversold" else overbought

    return {
        "ticker": ticker,
        "strategy": "rsi_reversion",
        "distance": distance,
        "state": f"rsi_near_{nearer}",
        "description": (
            f"{ticker}: RSI is at {value:.1f}, {nearer_points:.1f} points from "
            f"the {nearer} boundary ({boundary})."
        ),
    }


def _evaluate_sma_ema(ticker, df, sma_window=20, ema_window=20):
    """Percentage gap between the EMA and SMA used by signal_sma_ema."""
    close = df["Close"]
    if len(close) < max(sma_window, ema_window) + 1:
        return None

    sma = compute_sma(close, sma_window)
    ema = compute_ema(close, ema_window)
    fast_val = float(ema.iloc[-1])
    slow_val = float(sma.iloc[-1])
    if not np.isfinite(fast_val) or not np.isfinite(slow_val) or slow_val == 0:
        return None

    distance = abs(fast_val - slow_val) / abs(slow_val)
    above = fast_val > slow_val
    return {
        "ticker": ticker,
        "strategy": "sma_ema",
        "distance": distance,
        "state": "ema_above_sma" if above else "ema_below_sma",
        "description": (
            f"{ticker}: {ema_window}-day EMA is {'above' if above else 'below'} "
            f"the {sma_window}-day SMA by {distance:.2%}."
        ),
    }


def _evaluate_sma_cross(ticker, df, fast=50, slow=200):
    """Percentage gap between the fast and slow SMA used by signal_sma_cross."""
    close = df["Close"]
    if len(close) < slow + 1:
        return None

    fast_sma = compute_sma(close, fast)
    slow_sma = compute_sma(close, slow)
    fast_val = float(fast_sma.iloc[-1])
    slow_val = float(slow_sma.iloc[-1])
    if not np.isfinite(fast_val) or not np.isfinite(slow_val) or slow_val == 0:
        return None

    distance = abs(fast_val - slow_val) / abs(slow_val)
    above = fast_val > slow_val
    return {
        "ticker": ticker,
        "strategy": "sma_cross",
        "distance": distance,
        "state": "fast_above_slow" if above else "fast_below_slow",
        "description": (
            f"{ticker}: {fast}-day SMA is {'above' if above else 'below'} the "
            f"{slow}-day SMA by {distance:.2%}."
        ),
    }


_SIGNAL_EVALUATORS = {
    "macd": _evaluate_macd,
    "rsi_reversion": _evaluate_rsi,
    "sma_ema": _evaluate_sma_ema,
    "sma_cross": _evaluate_sma_cross,
}


def signals_near_trigger(price_data, strategies=None, threshold=0.1,
                         macd_params=None, rsi_params=None,
                         sma_ema_params=None, sma_cross_params=None):
    """
    Identify (ticker, strategy) pairs whose signal is close to flipping,
    not just ones that already flipped.

    Why "close" and not just "changed"
    ------------------------------------
    backtest.py trades every signal one period late by design (see its
    module docstring): a cross discovered by scanning yesterday's *closed*
    signal is a signal you would already be trading a day behind. Reporting
    the distance to the trigger, not only its current state, is what lets a
    reader watch a setup develop instead of learning about it after it has
    already resolved.

    Distance definitions (smaller means closer to triggering)
    -------------------------------------------------------------
    - macd: |MACD line - signal line| divided by the standard deviation of
      the MACD histogram over its trailing window. A small value means the
      lines are unusually close together relative to how far apart they
      normally sit for this ticker.
    - rsi_reversion: distance from the nearer of the 30/70 boundary, as a
      fraction of the full 0-100 RSI scale (10 RSI points = 0.10).
    - sma_ema / sma_cross: the percentage gap between the two moving
      averages, |fast - slow| / slow.

    Args:
        price_data: Dict of ticker -> OHLCV DataFrame with a Close column.
        strategies: Iterable of strategy names to scan. Defaults to
            DEFAULT_SIGNAL_STRATEGIES. bollinger_reversion and
            buy_and_hold are intentionally not supported here:
            buy_and_hold never flips by construction, and Bollinger's
            natural "distance" (percent to the band) is a different unit
            from the other three and is a reasonable future addition
            rather than something to force into this pass.
        threshold: Maximum distance to be reported as "near." Smaller
            threshold means a stricter definition of "close."
        macd_params, rsi_params, sma_ema_params, sma_cross_params:
            Optional dicts of keyword overrides for the matching indicator
            (fast/slow/signal for macd; window/oversold/overbought for
            rsi_reversion; sma_window/ema_window for sma_ema; fast/slow for
            sma_cross).

    Returns:
        List of dicts sorted by distance ascending (closest to triggering
        first). Each dict has: ticker, strategy, distance, state (a short
        machine-readable current position), and description (a plain,
        descriptive -- not prescriptive -- sentence). A (ticker, strategy)
        pair without enough history to compute the indicator is silently
        skipped.

    Raises:
        ValueError: If `strategies` contains a name this function does not
            know how to evaluate.
    """
    strategies = list(strategies) if strategies is not None else list(DEFAULT_SIGNAL_STRATEGIES)
    unknown = set(strategies) - set(_SIGNAL_EVALUATORS)
    if unknown:
        raise ValueError(
            f"signals_near_trigger does not support: {sorted(unknown)}; "
            f"available: {sorted(_SIGNAL_EVALUATORS)}"
        )

    params_by_strategy = {
        "macd": macd_params or {},
        "rsi_reversion": rsi_params or {},
        "sma_ema": sma_ema_params or {},
        "sma_cross": sma_cross_params or {},
    }

    results = []
    for ticker, df in price_data.items():
        for strategy in strategies:
            outcome = _SIGNAL_EVALUATORS[strategy](ticker, df, **params_by_strategy[strategy])
            if outcome is None:
                continue
            if outcome["distance"] <= threshold:
                results.append(outcome)

    results.sort(key=lambda r: r["distance"])
    return results


# ---------------------------------------------------------------------------
# Portfolio snapshot
# ---------------------------------------------------------------------------

def portfolio_snapshot(weights, price_data, benchmark_returns=None,
                       periods_per_year=TRADING_DAYS_PER_YEAR, top_n=5):
    """
    Summarize current portfolio risk for the brief.

    Reuses portfolio.risk.risk_report for the core numbers (volatility,
    VaR/CVaR, concentration, correlation, marginal/component risk
    contribution) and adds two things a morning read wants that the report
    does not already surface on its own: which few positions are actually
    driving risk *right now*, ranked, and how far the portfolio sits below
    its recent peak today, as distinct from the single worst drawdown it
    has ever experienced.

    Args:
        weights: Series of portfolio weights, indexed by ticker. Should sum
            to (approximately) 1.0 for a fully invested long-only book.
        price_data: Dict of ticker -> OHLCV DataFrame with a Close column,
            covering at least every ticker in `weights`.
        benchmark_returns: Optional benchmark return Series for beta.
        periods_per_year: Trading periods per year, for annualizing
            volatility.
        top_n: How many top risk contributors to surface.

    Returns:
        Dict with every key risk.risk_report produces, plus:
            weights: the input weights as a plain dict
            current_drawdown: today's drawdown from the portfolio's own
                running peak (a fraction <= 0), distinct from max_drawdown,
                which is the worst point across the whole history
            top_risk_contributors: list of {ticker, contribution} sorted by
                component risk contribution descending, length <= top_n

    Raises:
        KeyError: If a ticker in `weights` has no entry in `price_data`.
    """
    w = pd.Series(weights).astype(float)
    returns = pd.DataFrame({
        ticker: price_data[ticker]["Close"].pct_change()
        for ticker in w.index
    })

    report = portfolio_risk.risk_report(
        w, returns, benchmark_returns=benchmark_returns,
        periods_per_year=periods_per_year,
    )

    port_ret = portfolio_risk.portfolio_returns(w, returns)
    drawdown = portfolio_risk.drawdown_series(port_ret)
    current_drawdown = float(drawdown.iloc[-1]) if not drawdown.empty else np.nan

    component = report["component_risk_contribution"].sort_values(ascending=False)
    top_contributors = [
        {"ticker": ticker, "contribution": float(value)}
        for ticker, value in component.head(top_n).items()
    ]

    report["weights"] = w.to_dict()
    report["current_drawdown"] = current_drawdown
    report["top_risk_contributors"] = top_contributors
    return report


# ---------------------------------------------------------------------------
# Open theses status
# ---------------------------------------------------------------------------

def open_theses_status(conn, price_data, as_of):
    """
    Status of every unresolved thesis in the agent prediction store, as of
    a given date.

    These numbers are explicitly provisional. A thesis mid-horizon that
    happens to be moving in the direction it called is not a win, any more
    than one moving against it is a loss -- both can still flip before the
    horizon elapses. store.py enforces append-only content and scorer.py
    only ever grades a thesis once its full horizon has passed for exactly
    this reason: reading an in-progress move as a score is the hindsight
    bias this whole package exists to prevent. Every entry this function
    returns carries `"provisional": True` so a renderer cannot drop that
    label by accident.

    Args:
        conn: Open sqlite3.Connection from agent.store.get_connection().
        price_data: Dict of ticker -> OHLCV DataFrame with a DatetimeIndex
            and a Close column.
        as_of: The brief's as-of date (str, date, or datetime). Progress is
            measured from each thesis's own as_of date up to the most
            recent trading day on or before this date.

    Returns:
        List of dicts sorted by days_remaining ascending (nearest to
        resolving first). Each dict has: thesis_id, ticker, direction,
        confidence, as_of (the thesis's own as_of, ISO string),
        horizon_days, days_elapsed, days_remaining, move_so_far (fractional
        return from the thesis's entry close to the brief's as-of close),
        tracking ("toward", "against", or "flat" -- whether move_so_far
        agrees with the thesis's called direction), and
        provisional (always True).
        A thesis is skipped, not reported with a fabricated number, when
        its ticker has no price data, or when the brief's as_of predates
        the thesis's own entry point in that data.

    Returns an empty list if the store has no unresolved theses.
    """
    unresolved = agent_store.get_theses(conn, resolved=False)
    brief_date = _to_date(as_of)
    results = []

    for row in unresolved:
        ticker = row["ticker"]
        df = price_data.get(ticker)
        if df is None or df.empty or not isinstance(df.index, pd.DatetimeIndex):
            continue

        thesis_as_of = _to_date(row["as_of"])
        idx = df.index

        entry_pos = idx.searchsorted(pd.Timestamp(thesis_as_of), side="right") - 1
        if entry_pos < 0:
            continue

        current_pos = idx.searchsorted(pd.Timestamp(brief_date), side="right") - 1
        if current_pos < entry_pos:
            # The brief's as-of date predates this thesis's own entry point
            # in the data available for its ticker; nothing honest to report.
            continue

        days_elapsed = int(current_pos - entry_pos)
        horizon_days = int(row["horizon_days"])
        days_remaining = max(horizon_days - days_elapsed, 0)

        entry_close = float(df["Close"].iloc[entry_pos])
        current_close = float(df["Close"].iloc[current_pos])
        move_so_far = (current_close / entry_close - 1.0) if entry_close else np.nan

        direction = row["direction"]
        if not np.isfinite(move_so_far) or move_so_far == 0:
            tracking = "flat"
        elif (direction == "up" and move_so_far > 0) or (direction == "down" and move_so_far < 0):
            tracking = "toward"
        else:
            tracking = "against"

        results.append({
            "thesis_id": row["id"],
            "ticker": ticker,
            "direction": direction,
            "confidence": row["confidence"],
            "as_of": thesis_as_of.isoformat(),
            "horizon_days": horizon_days,
            "days_elapsed": days_elapsed,
            "days_remaining": days_remaining,
            "move_so_far": move_so_far,
            "tracking": tracking,
            "provisional": True,
        })

    results.sort(key=lambda r: r["days_remaining"])
    return results


# ---------------------------------------------------------------------------
# Composition
# ---------------------------------------------------------------------------

def generate_brief(price_data, as_of, weights=None, benchmark_returns=None,
                   conn=None, lookback_days=1, vol_window=DEFAULT_VOL_WINDOW,
                   strategies=None, threshold=0.1, top_n=5):
    """
    Compose the full morning brief from the pieces above.

    Every section is independently optional to compute so a quiet day (no
    movers, no signals near trigger), a watchlist run with no configured
    portfolio, or a run with no prediction store still produces a complete,
    well-formed brief rather than a partial one.

    Args:
        price_data: Dict of ticker -> OHLCV DataFrame, the shared input to
            the movers, signals, and (via `weights`) portfolio sections.
        as_of: The date this brief is generated for.
        weights: Optional portfolio weights Series. If omitted, the
            portfolio section is None rather than guessed at.
        benchmark_returns: Optional benchmark return Series, passed through
            to portfolio_snapshot for beta.
        conn: Optional sqlite3.Connection to the agent prediction store. If
            omitted, the theses section is an empty list.
        lookback_days, vol_window: Passed to watchlist_movers.
        strategies, threshold: Passed to signals_near_trigger.
        top_n: Passed to portfolio_snapshot.

    Returns:
        Dict with keys: as_of (ISO string), movers, signals, portfolio,
        theses. Every key is always present; movers/signals/theses are
        lists (possibly empty) and portfolio is a dict or None.
    """
    brief = {
        "as_of": _to_date(as_of).isoformat(),
        "movers": watchlist_movers(price_data, lookback_days=lookback_days, vol_window=vol_window),
        "signals": signals_near_trigger(price_data, strategies=strategies, threshold=threshold),
        "portfolio": None,
        "theses": [],
    }

    if weights is not None and len(weights) > 0:
        brief["portfolio"] = portfolio_snapshot(
            weights, price_data, benchmark_returns=benchmark_returns, top_n=top_n,
        )

    if conn is not None:
        brief["theses"] = open_theses_status(conn, price_data, as_of)

    return brief
