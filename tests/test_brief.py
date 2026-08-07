"""
Tests for src/brief.py and src/brief_render.py -- the daily portfolio brief.

What these tests protect
-------------------------
brief.py exists to reframe numbers the rest of this repo already computes
correctly (indicators, backtest signals, portfolio risk, the agent
prediction log) into "what does a person need to glance at this morning."
The correctness risk here is not in the underlying math -- that is already
covered by test_metrics.py, test_portfolio_risk.py, and test_agent.py -- it
is in the framing:

1. **watchlist_movers must rank by standardized move, not raw percent.**
   This is the entire point of the function. A test that only checks "the
   list is sorted by some number" would pass even if that number were just
   raw percent change with extra steps; the test here constructs a case
   where the ranking would flip if the function forgot to standardize.

2. **signals_near_trigger must find near misses and reject far ones.**
   A function that reports every signal regardless of distance would still
   satisfy an assertion that only checks "the near one is somewhere in the
   output." Both directions are checked explicitly.

3. **open_theses_status must never fabricate history.** A thesis mid-
   horizon is graded on nothing -- it is described. The empty-store and
   mid-horizon cases both get direct coverage, and every entry must carry
   `"provisional": True`, since that label is the whole point.

4. **Rendering must not crash on a quiet day.** A brief with nothing to
   report (no movers, no signals, no theses, no portfolio) is a normal,
   even common, output -- not an edge case to leave untested.
"""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from agent import store as agent_store
from agent.schema import Thesis
from brief import (
    generate_brief,
    open_theses_status,
    portfolio_snapshot,
    signals_near_trigger,
    watchlist_movers,
)
from brief_render import render_markdown, render_text


# ---------------------------------------------------------------------------
# Local helpers
# ---------------------------------------------------------------------------

def _make_price_df(daily_returns, start="2020-01-01"):
    """
    Build a minimal OHLCV DataFrame from an explicit sequence of daily
    returns, so a test can control exactly how volatile and how large a
    ticker's moves are instead of hoping a random draw lands right.
    """
    daily_returns = list(daily_returns)
    close = [100.0]
    for r in daily_returns:
        close.append(close[-1] * (1.0 + r))
    close = np.array(close)
    idx = pd.bdate_range(start, periods=len(close))
    return pd.DataFrame(
        {
            "Open": close,
            "High": close * 1.001,
            "Low": close * 0.999,
            "Close": close,
            "Volume": np.full(len(close), 1_000_000.0),
        },
        index=idx,
    )


def _flat_price_df(n=20, level=100.0, start="2020-01-01"):
    """A ticker that never moves -- SMA of any window equals `level`."""
    return _make_price_df([0.0] * (n - 1), start=start)


# ---------------------------------------------------------------------------
# watchlist_movers
# ---------------------------------------------------------------------------

class TestWatchlistMovers:
    def test_standardized_move_outranks_raw_percent(self):
        """
        A 1.5% move in a quiet ticker should outrank a 3% move in a
        volatile ticker once both are expressed in units of their own
        recent volatility -- the raw percentages alone would rank the
        volatile ticker first, which is exactly the bug this function
        exists to avoid.
        """
        rng = np.random.default_rng(0)
        quiet_baseline = rng.normal(0.0, 0.003, 25).tolist()
        loud_baseline = rng.normal(0.0, 0.03, 25).tolist()

        quiet_returns = quiet_baseline + [0.015]   # +1.5% on the move day
        loud_returns = loud_baseline + [0.03]      # +3.0% on the move day

        price_data = {
            "QUIET": _make_price_df(quiet_returns),
            "LOUD": _make_price_df(loud_returns),
        }

        movers = watchlist_movers(price_data, lookback_days=1, vol_window=20)

        assert [m["ticker"] for m in movers] == ["QUIET", "LOUD"]
        # Confirm the premise: QUIET's raw move actually is the smaller one.
        assert abs(movers[0]["move_pct"]) < abs(movers[1]["move_pct"])
        # But its standardized move is larger -- that's the ranking that matters.
        assert abs(movers[0]["std_move"]) > abs(movers[1]["std_move"])

    def test_omits_tickers_with_insufficient_history(self):
        short_df = _make_price_df([0.01] * 5)
        price_data = {"SHORT": short_df}
        assert watchlist_movers(price_data, lookback_days=1, vol_window=20) == []

    def test_rejects_non_positive_windows(self):
        price_data = {"AAA": _make_price_df([0.01] * 30)}
        with pytest.raises(ValueError):
            watchlist_movers(price_data, lookback_days=0)
        with pytest.raises(ValueError):
            watchlist_movers(price_data, vol_window=0)


# ---------------------------------------------------------------------------
# signals_near_trigger
# ---------------------------------------------------------------------------

class TestSignalsNearTrigger:
    def test_finds_a_signal_just_below_threshold(self):
        """A flat price series has fast SMA == slow SMA, distance exactly 0,
        which must be reported for any positive threshold."""
        price_data = {"FLAT": _flat_price_df(n=20)}
        results = signals_near_trigger(
            price_data, strategies=["sma_cross"], threshold=0.1,
            sma_cross_params={"fast": 5, "slow": 10},
        )
        assert len(results) == 1
        assert results[0]["ticker"] == "FLAT"
        assert results[0]["strategy"] == "sma_cross"
        assert results[0]["distance"] == pytest.approx(0.0, abs=1e-9)

    def test_does_not_report_a_signal_far_from_threshold(self):
        """A strongly trending series pulls the fast SMA well away from the
        slow SMA -- that gap must exceed the threshold and be excluded."""
        trending_returns = [0.05] * 25  # +5%/day compounds into a wide gap
        price_data = {"TREND": _make_price_df(trending_returns)}
        results = signals_near_trigger(
            price_data, strategies=["sma_cross"], threshold=0.1,
            sma_cross_params={"fast": 5, "slow": 10},
        )
        assert results == []

    def test_mixed_universe_reports_only_the_near_one(self):
        price_data = {
            "FLAT": _flat_price_df(n=20),
            "TREND": _make_price_df([0.05] * 25),
        }
        results = signals_near_trigger(
            price_data, strategies=["sma_cross"], threshold=0.1,
            sma_cross_params={"fast": 5, "slow": 10},
        )
        tickers = {r["ticker"] for r in results}
        assert tickers == {"FLAT"}

    def test_unknown_strategy_raises(self):
        with pytest.raises(ValueError):
            signals_near_trigger({}, strategies=["bollinger_reversion"])


# ---------------------------------------------------------------------------
# portfolio_snapshot
# ---------------------------------------------------------------------------

class TestPortfolioSnapshot:
    def test_expected_keys_and_weights_sum_to_one(self, random_walk_ohlcv):
        price_data = {
            "AAA": random_walk_ohlcv(n=300, seed=1, daily_vol=0.01),
            "BBB": random_walk_ohlcv(n=300, seed=2, daily_vol=0.015),
            "CCC": random_walk_ohlcv(n=300, seed=3, daily_vol=0.02),
        }
        weights = pd.Series({"AAA": 0.5, "BBB": 0.3, "CCC": 0.2})

        snapshot = portfolio_snapshot(weights, price_data)

        expected_keys = {
            "n_assets", "portfolio_volatility", "annualized_volatility",
            "var", "cvar", "max_drawdown", "hhi", "effective_n",
            "mean_correlation", "median_correlation", "max_correlation",
            "max_correlation_pair", "marginal_risk_contribution",
            "component_risk_contribution", "weights", "current_drawdown",
            "top_risk_contributors",
        }
        assert expected_keys.issubset(snapshot.keys())
        assert sum(snapshot["weights"].values()) == pytest.approx(1.0)
        assert snapshot["n_assets"] == 3
        assert len(snapshot["top_risk_contributors"]) <= 5

    def test_includes_beta_with_benchmark(self, random_walk_ohlcv):
        price_data = {
            "AAA": random_walk_ohlcv(n=300, seed=1),
            "BBB": random_walk_ohlcv(n=300, seed=2),
        }
        weights = pd.Series({"AAA": 0.6, "BBB": 0.4})
        benchmark_returns = random_walk_ohlcv(n=300, seed=9)["Close"].pct_change()

        snapshot = portfolio_snapshot(weights, price_data, benchmark_returns=benchmark_returns)
        assert "beta" in snapshot


# ---------------------------------------------------------------------------
# open_theses_status
# ---------------------------------------------------------------------------

class TestOpenThesesStatus:
    def test_empty_store_returns_empty_list(self):
        conn = agent_store.get_connection(":memory:")
        try:
            result = open_theses_status(conn, {}, as_of=date(2021, 1, 8))
        finally:
            conn.close()
        assert result == []

    def test_mid_horizon_thesis_reports_elapsed_and_remaining(self):
        conn = agent_store.get_connection(":memory:")
        try:
            thesis = Thesis(
                ticker="AAA",
                as_of=date(2021, 1, 4),  # a Monday
                horizon_days=10,
                direction="up",
                confidence=0.7,
                expected_move_pct=3.0,
                key_claims=["momentum is positive"],
                risks=["reversal risk"],
                evidence=["21d return positive"],
                analyst_name="TestAnalyst",
                model="heuristic",
            )
            agent_store.log_thesis(conn, thesis)

            # Simple rising series: close[i] = 100 + i. index[0] = 2021-01-04.
            closes = [100.0 + i for i in range(30)]
            df = _series_from_closes(closes, start="2021-01-04")
            price_data = {"AAA": df}

            brief_as_of = df.index[4].date()  # 4 trading days after entry
            results = open_theses_status(conn, price_data, as_of=brief_as_of)
        finally:
            conn.close()

        assert len(results) == 1
        status = results[0]
        assert status["ticker"] == "AAA"
        assert status["days_elapsed"] == 4
        assert status["days_remaining"] == 6
        assert status["move_so_far"] == pytest.approx(104.0 / 100.0 - 1.0)
        assert status["tracking"] == "toward"
        assert status["provisional"] is True

    def test_skips_thesis_with_no_price_data(self):
        conn = agent_store.get_connection(":memory:")
        try:
            thesis = Thesis(
                ticker="NODATA", as_of=date(2021, 1, 4), horizon_days=5,
                direction="down", confidence=0.6, expected_move_pct=-2.0,
                analyst_name="TestAnalyst", model="heuristic",
            )
            agent_store.log_thesis(conn, thesis)
            results = open_theses_status(conn, {}, as_of=date(2021, 1, 8))
        finally:
            conn.close()
        assert results == []


def _series_from_closes(closes, start):
    idx = pd.bdate_range(start, periods=len(closes))
    closes = np.array(closes)
    return pd.DataFrame(
        {
            "Open": closes,
            "High": closes * 1.001,
            "Low": closes * 0.999,
            "Close": closes,
            "Volume": np.full(len(closes), 1_000_000.0),
        },
        index=idx,
    )


# ---------------------------------------------------------------------------
# generate_brief (composition)
# ---------------------------------------------------------------------------

class TestGenerateBrief:
    def test_composes_all_sections(self, random_walk_ohlcv):
        price_data = {
            "AAA": random_walk_ohlcv(n=300, seed=1),
            "BBB": random_walk_ohlcv(n=300, seed=2),
        }
        weights = pd.Series({"AAA": 0.5, "BBB": 0.5})
        as_of = price_data["AAA"].index[-1].date()

        brief = generate_brief(price_data, as_of, weights=weights)

        assert set(brief.keys()) == {"as_of", "movers", "signals", "portfolio", "theses"}
        assert brief["as_of"] == as_of.isoformat()
        assert isinstance(brief["movers"], list)
        assert isinstance(brief["signals"], list)
        assert brief["portfolio"] is not None
        assert brief["theses"] == []

    def test_no_portfolio_or_store_still_produces_valid_sections(self, random_walk_ohlcv):
        price_data = {"AAA": random_walk_ohlcv(n=300, seed=1)}
        as_of = price_data["AAA"].index[-1].date()

        brief = generate_brief(price_data, as_of)

        assert brief["portfolio"] is None
        assert brief["theses"] == []


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

class TestRenderMarkdown:
    def test_full_brief_contains_section_headers(self):
        brief = {
            "as_of": "2024-01-05",
            "movers": [
                {"ticker": "AAA", "move_pct": 0.015, "daily_vol": 0.003,
                 "period_vol": 0.003, "std_move": 5.0},
            ],
            "signals": [
                {"ticker": "BBB", "strategy": "sma_cross", "distance": 0.01,
                 "state": "fast_above_slow", "description": "BBB: near a cross."},
            ],
            "portfolio": {
                "n_assets": 2, "effective_n": 1.8, "annualized_volatility": 0.15,
                "current_drawdown": -0.03, "max_drawdown": -0.20,
                "var": 0.02, "cvar": 0.03, "mean_correlation": 0.1,
                "top_risk_contributors": [{"ticker": "AAA", "contribution": 0.05}],
            },
            "theses": [
                {"ticker": "CCC", "direction": "up", "confidence": 0.7,
                 "days_elapsed": 2, "days_remaining": 3, "move_so_far": 0.01,
                 "tracking": "toward", "provisional": True},
            ],
        }

        text = render_markdown(brief)

        assert text.strip() != ""
        for header in ("## Attention", "## Movers", "## Signals Near Trigger",
                       "## Portfolio Snapshot", "## Open Theses"):
            assert header in text
        assert "not investment advice" in text
        assert "AAA" in text and "BBB" in text and "CCC" in text

    def test_empty_brief_renders_without_crashing(self):
        empty_brief = {
            "as_of": "2024-01-05",
            "movers": [],
            "signals": [],
            "portfolio": None,
            "theses": [],
        }
        text = render_markdown(empty_brief)
        assert text.strip() != ""
        assert "No notable movers." in text
        assert "No signals near trigger." in text
        assert "No portfolio configured." in text
        assert "No open theses." in text
        assert "not investment advice" in text

    def test_missing_keys_do_not_crash(self):
        # A caller-built brief that omits keys entirely (not even None)
        # must still render -- a partial brief is not a reason to crash.
        text = render_markdown({})
        assert text.strip() != ""
        assert "not investment advice" in text


class TestRenderText:
    def test_full_brief_contains_section_headers(self):
        brief = {
            "as_of": "2024-01-05",
            "movers": [
                {"ticker": "AAA", "move_pct": 0.015, "daily_vol": 0.003,
                 "period_vol": 0.003, "std_move": 5.0},
            ],
            "signals": [],
            "portfolio": None,
            "theses": [],
        }
        text = render_text(brief)
        assert text.strip() != ""
        for header in ("ATTENTION", "MOVERS", "SIGNALS NEAR TRIGGER",
                       "PORTFOLIO SNAPSHOT", "OPEN THESES"):
            assert header in text
        assert "not investment advice" in text

    def test_empty_brief_renders_without_crashing(self):
        empty_brief = {
            "as_of": "2024-01-05",
            "movers": [],
            "signals": [],
            "portfolio": None,
            "theses": [],
        }
        text = render_text(empty_brief)
        assert text.strip() != ""
        assert "Quiet day" in text
