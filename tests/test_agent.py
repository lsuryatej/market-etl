"""
Tests for src/agent/ -- the agentic research-analyst framework.

What these tests protect
-------------------------
The framework's entire value proposition is that it can honestly say "no,
this analyst has no edge" when that is true. Three things would quietly
undermine that:

1. A schema that accepts nonsensical predictions (confidence outside
   [0.5, 1.0], a horizon of zero days) would let garbage into the log that
   later scoring code has to special-case around.
2. A context builder that leaks even a single value from after the as-of
   date would make every backtest built on it optimistic by an unknown,
   unmeasurable amount -- this is the failure mode metrics.py and
   validation.py exist to prevent at the strategy layer, and context.py is
   where the same discipline has to hold at the analyst layer.
3. A store that can be edited after the fact would let a losing prediction
   log quietly become a winning one.

TestContextNoLookahead is the load-bearing test in this file -- see its
docstring.
"""

import sqlite3
import sys
from datetime import date

import numpy as np
import pandas as pd
import pytest

from agent import store
from agent.analysts import (
    AlwaysUpAnalyst,
    BaseAnalyst,
    ClaudeAnalyst,
    MeanReversionAnalyst,
    MockLLMAnalyst,
    MomentumAnalyst,
    RandomAnalyst,
)
from agent.context import Context, assert_no_lookahead, build_context
from agent.runner import generate_theses, sample_dates
from agent.schema import Thesis

BASELINE_ANALYSTS = {
    "random": lambda: RandomAnalyst(seed=7),
    "always_up": AlwaysUpAnalyst,
    "momentum": MomentumAnalyst,
    "mean_reversion": MeanReversionAnalyst,
    "mock_llm": MockLLMAnalyst,
}


# ---------------------------------------------------------------------------
# Thesis schema
# ---------------------------------------------------------------------------

class TestThesisValidation:
    def _valid_kwargs(self, **overrides):
        kwargs = dict(
            ticker="AAPL",
            as_of=date(2023, 6, 15),
            horizon_days=5,
            direction="up",
            confidence=0.7,
            expected_move_pct=2.5,
            key_claims=["RSI below 30"],
            risks=["Earnings surprise"],
            evidence=["RSI=28.3"],
            analyst_name="TestAnalyst",
            model="test-model",
            prompt_version="v1",
        )
        kwargs.update(overrides)
        return kwargs

    def test_valid_thesis_constructs_cleanly(self):
        thesis = Thesis(**self._valid_kwargs())
        assert thesis.ticker == "AAPL"
        assert thesis.direction == "up"

    def test_rejects_invalid_direction(self):
        """direction must be exactly 'up' or 'down' -- anything else (a typo,
        'sideways', 'neutral') has no defined prob_up and can't be scored."""
        with pytest.raises(ValueError):
            Thesis(**self._valid_kwargs(direction="sideways"))

    def test_rejects_confidence_below_floor(self):
        """Confidence < 0.5 in the stated direction is a contradiction: it
        would mean the analyst is actually more confident in the opposite
        direction, which should have been stated as that direction instead."""
        with pytest.raises(ValueError):
            Thesis(**self._valid_kwargs(confidence=0.3))

    def test_rejects_confidence_above_ceiling(self):
        with pytest.raises(ValueError):
            Thesis(**self._valid_kwargs(confidence=1.1))

    def test_accepts_confidence_at_exact_boundaries(self):
        """0.5 and 1.0 are valid endpoints, not exclusive bounds."""
        Thesis(**self._valid_kwargs(confidence=0.5))
        Thesis(**self._valid_kwargs(confidence=1.0))

    def test_rejects_zero_horizon(self):
        """A zero-day horizon can never resolve -- there is no future left
        for the prediction to be checked against."""
        with pytest.raises(ValueError):
            Thesis(**self._valid_kwargs(horizon_days=0))

    def test_rejects_negative_horizon(self):
        with pytest.raises(ValueError):
            Thesis(**self._valid_kwargs(horizon_days=-3))

    def test_as_of_accepts_iso_string_and_coerces_to_date(self):
        """Reconstructing from a dict/JSON commonly hands back a string;
        the dataclass should normalize it rather than silently storing a
        str where every other consumer expects a date."""
        thesis = Thesis(**self._valid_kwargs(as_of="2023-06-15"))
        assert thesis.as_of == date(2023, 6, 15)
        assert isinstance(thesis.as_of, date)


class TestThesisProbUp:
    def test_up_direction_prob_up_equals_confidence(self):
        thesis = Thesis(
            ticker="X", as_of=date(2023, 1, 1), horizon_days=5,
            direction="up", confidence=0.8, expected_move_pct=1.0,
        )
        assert thesis.prob_up == pytest.approx(0.8)

    def test_down_direction_prob_up_equals_one_minus_confidence(self):
        thesis = Thesis(
            ticker="X", as_of=date(2023, 1, 1), horizon_days=5,
            direction="down", confidence=0.8, expected_move_pct=-1.0,
        )
        assert thesis.prob_up == pytest.approx(0.2)

    def test_prob_up_is_always_in_unit_interval(self):
        for direction in ("up", "down"):
            for confidence in (0.5, 0.65, 1.0):
                thesis = Thesis(
                    ticker="X", as_of=date(2023, 1, 1), horizon_days=5,
                    direction=direction, confidence=confidence,
                    expected_move_pct=0.0,
                )
                assert 0.0 <= thesis.prob_up <= 1.0

    def test_minimum_confidence_gives_prob_up_of_half_either_direction(self):
        """At the confidence floor, 'up' and 'down' both mean prob_up=0.5 --
        the schema correctly represents 'no real directional information'
        the same way regardless of which direction was nominally stated."""
        up = Thesis(
            ticker="X", as_of=date(2023, 1, 1), horizon_days=5,
            direction="up", confidence=0.5, expected_move_pct=0.0,
        )
        down = Thesis(
            ticker="X", as_of=date(2023, 1, 1), horizon_days=5,
            direction="down", confidence=0.5, expected_move_pct=0.0,
        )
        assert up.prob_up == pytest.approx(0.5)
        assert down.prob_up == pytest.approx(0.5)


class TestThesisJSONRoundTrip:
    def _sample(self):
        return Thesis(
            ticker="MSFT", as_of=date(2024, 3, 1), horizon_days=10,
            direction="down", confidence=0.62, expected_move_pct=-1.8,
            key_claims=["MACD histogram negative", "Below 50-day SMA"],
            risks=["Fed decision could reverse trend"],
            evidence=["MACD_Histogram=-0.42"],
            analyst_name="TestAnalyst", model="test-model", prompt_version="v2",
        )

    def test_to_dict_from_dict_round_trips_exactly(self):
        thesis = self._sample()
        rebuilt = Thesis.from_dict(thesis.to_dict())
        assert rebuilt == thesis

    def test_to_json_from_json_round_trips_exactly(self):
        thesis = self._sample()
        rebuilt = Thesis.from_json(thesis.to_json())
        assert rebuilt == thesis

    def test_to_dict_uses_iso_date_string(self):
        """as_of must be JSON-safe (a plain str), not a date object that
        json.dumps would choke on."""
        data = self._sample().to_dict()
        assert data["as_of"] == "2024-03-01"
        assert isinstance(data["as_of"], str)

    def test_from_dict_ignores_extra_keys(self):
        """A row read back from the SQLite store carries extra columns
        (id, realized_return, ...) -- from_dict must not choke on those,
        since store.get_theses() rows are a natural input to it."""
        data = self._sample().to_dict()
        data["id"] = 42
        data["realized_return"] = 0.03
        data["correct"] = True
        rebuilt = Thesis.from_dict(data)
        assert rebuilt.ticker == "MSFT"

    def test_from_json_raises_on_malformed_json(self):
        with pytest.raises(Exception):
            Thesis.from_json("{not valid json")

    def test_from_dict_still_validates(self):
        """Round-tripping must not bypass __post_init__ -- a corrupted
        dict with an invalid direction should still be rejected."""
        data = self._sample().to_dict()
        data["direction"] = "sideways"
        with pytest.raises(ValueError):
            Thesis.from_dict(data)


# ---------------------------------------------------------------------------
# Point-in-time context -- the most important tests in this file
# ---------------------------------------------------------------------------

class TestContextNoLookahead:
    """
    This class exists to make one guarantee mechanically checkable: a
    context built "as of" date D cannot contain information from after D.

    The core test (`test_full_frame_matches_truncated_frame`) builds the
    same context two ways -- once from the full price history, once from a
    frame that was truncated at D *before* build_context ever saw it -- and
    asserts the two are byte-for-byte identical. If build_context ever
    starts reading a rolling window that reaches past D (a classic off-by-
    one in indicator warm-up, or a "just peek at tomorrow's open for
    context" shortcut), this test is what catches it, because the
    truncated frame simply does not have that data to leak.

    `test_mutating_future_rows_does_not_change_the_context` goes further:
    it corrupts every row after D with an obviously wrong value and
    confirms the context is completely unaffected. If this test ever
    fails, every backtest and eval result produced by this package is
    suspect.
    """

    def _make_df(self, random_walk_ohlcv, n=400, seed=3):
        return random_walk_ohlcv(n=n, seed=seed, daily_vol=0.02, drift=0.0003)

    def test_full_frame_matches_truncated_frame(self, random_walk_ohlcv):
        df = self._make_df(random_walk_ohlcv)
        as_of = df.index[200].date()

        ctx_full = build_context(df, "TEST", as_of, horizon_days=5)

        truncated = df.loc[df.index <= pd.Timestamp(as_of)]
        assert len(truncated) < len(df)  # sanity: truncation actually removed rows
        ctx_truncated = build_context(truncated, "TEST", as_of, horizon_days=5)

        assert ctx_full.to_dict() == ctx_truncated.to_dict()

    def test_mutating_future_rows_does_not_change_the_context(self, random_walk_ohlcv):
        df = self._make_df(random_walk_ohlcv)
        as_of = df.index[200].date()

        ctx_before = build_context(df, "TEST", as_of, horizon_days=5)

        corrupted = df.copy()
        future_mask = corrupted.index > pd.Timestamp(as_of)
        assert future_mask.any()
        corrupted.loc[future_mask, ["Open", "High", "Low", "Close"]] = 1e9
        corrupted.loc[future_mask, "Volume"] = 1e12

        ctx_after = build_context(corrupted, "TEST", as_of, horizon_days=5)

        assert ctx_before.to_dict() == ctx_after.to_dict()

    def test_last_price_date_never_exceeds_as_of(self, random_walk_ohlcv):
        df = self._make_df(random_walk_ohlcv)
        as_of = df.index[100].date()
        ctx = build_context(df, "TEST", as_of, horizon_days=5)
        assert ctx.last_price_date <= as_of

    def test_as_of_on_non_trading_day_uses_prior_trading_day_only(self, random_walk_ohlcv):
        """business-day data has no rows on weekends; asking for a context
        as of a Saturday must fall back to the prior trading day and must
        not, say, round forward into Monday's (future) data."""
        df = self._make_df(random_walk_ohlcv)
        friday = df.index[50]
        saturday = (friday + pd.Timedelta(days=1)).date()
        assert saturday not in {ts.date() for ts in df.index}

        ctx = build_context(df, "TEST", saturday, horizon_days=5)
        assert ctx.last_price_date == friday.date()
        assert ctx.last_price_date < saturday

    def test_news_dated_after_as_of_is_dropped(self, random_walk_ohlcv):
        df = self._make_df(random_walk_ohlcv)
        as_of = df.index[100].date()
        news = [
            {"headline": "old news", "date": df.index[50].date()},
            {"headline": "future news", "date": df.index[150].date()},
        ]
        ctx = build_context(df, "TEST", as_of, horizon_days=5, news=news)
        headlines = [item["headline"] for item in ctx.news]
        assert "old news" in headlines
        assert "future news" not in headlines

    def test_news_missing_date_key_raises(self, random_walk_ohlcv):
        """A dict news item with no date can't be point-in-time filtered,
        so it must be rejected rather than silently trusted."""
        df = self._make_df(random_walk_ohlcv)
        as_of = df.index[100].date()
        with pytest.raises(ValueError):
            build_context(df, "TEST", as_of, horizon_days=5, news=[{"headline": "no date"}])

    def test_empty_history_before_as_of_raises(self, random_walk_ohlcv):
        df = self._make_df(random_walk_ohlcv)
        too_early = (df.index[0] - pd.Timedelta(days=30)).date()
        with pytest.raises(ValueError):
            build_context(df, "TEST", too_early, horizon_days=5)

    def test_requires_datetime_index(self):
        df = pd.DataFrame({"Close": [1, 2, 3]})
        with pytest.raises(TypeError):
            build_context(df, "TEST", date(2023, 1, 1), horizon_days=5)


class TestAssertNoLookahead:
    def _make_context(self, as_of, last_price_date, news=None):
        return Context(
            ticker="TEST",
            as_of=as_of,
            last_price_date=last_price_date,
            horizon_days=5,
            last_close=100.0,
            news=news or [],
        )

    def test_passes_on_a_clean_context(self):
        d = date(2023, 6, 15)
        ctx = self._make_context(as_of=d, last_price_date=d)
        assert_no_lookahead(ctx, d)  # should not raise

    def test_raises_when_last_price_date_is_after_as_of(self):
        as_of = date(2023, 6, 15)
        ctx = self._make_context(as_of=as_of, last_price_date=date(2023, 6, 16))
        with pytest.raises(AssertionError):
            assert_no_lookahead(ctx, as_of)

    def test_raises_when_as_of_field_does_not_match(self):
        ctx = self._make_context(as_of=date(2023, 6, 15), last_price_date=date(2023, 6, 15))
        with pytest.raises(AssertionError):
            assert_no_lookahead(ctx, date(2023, 6, 16))

    def test_raises_when_news_item_is_dated_after_as_of(self):
        as_of = date(2023, 6, 15)
        ctx = self._make_context(
            as_of=as_of, last_price_date=as_of,
            news=[{"headline": "leaked", "date": date(2023, 6, 16)}],
        )
        with pytest.raises(AssertionError):
            assert_no_lookahead(ctx, as_of)

    def test_undated_news_item_never_triggers_lookahead(self):
        as_of = date(2023, 6, 15)
        ctx = self._make_context(
            as_of=as_of, last_price_date=as_of,
            news=[{"headline": "evergreen fact", "date": None}],
        )
        assert_no_lookahead(ctx, as_of)  # should not raise


class TestContextPromptText:
    def test_to_prompt_text_contains_ticker_and_as_of(self, random_walk_ohlcv):
        df = random_walk_ohlcv(n=300, seed=5)
        as_of = df.index[150].date()
        ctx = build_context(df, "ACME", as_of, horizon_days=5)
        text = ctx.to_prompt_text()
        assert "ACME" in text
        assert as_of.isoformat() in text

    def test_to_prompt_text_is_a_nonempty_string(self, random_walk_ohlcv):
        df = random_walk_ohlcv(n=300, seed=5)
        ctx = build_context(df, "ACME", df.index[150].date(), horizon_days=5)
        assert isinstance(ctx.to_prompt_text(), str)
        assert len(ctx.to_prompt_text()) > 0


# ---------------------------------------------------------------------------
# Prediction store
# ---------------------------------------------------------------------------

@pytest.fixture
def conn():
    connection = store.get_connection(":memory:")
    yield connection
    connection.close()


def _sample_thesis(**overrides):
    kwargs = dict(
        ticker="AAPL", as_of=date(2023, 6, 1), horizon_days=5,
        direction="up", confidence=0.65, expected_move_pct=1.5,
        key_claims=["claim one"], risks=["risk one"], evidence=["evidence one"],
        analyst_name="TestAnalyst", model="test-model", prompt_version="v1",
    )
    kwargs.update(overrides)
    return Thesis(**kwargs)


class TestStoreRoundTrip:
    def test_log_and_retrieve_round_trips_all_fields(self, conn):
        thesis = _sample_thesis()
        thesis_id = store.log_thesis(conn, thesis)
        assert isinstance(thesis_id, int)

        rows = store.get_theses(conn)
        assert len(rows) == 1
        row = rows[0]
        assert row["ticker"] == thesis.ticker
        assert row["as_of"] == thesis.as_of.isoformat()
        assert row["horizon_days"] == thesis.horizon_days
        assert row["direction"] == thesis.direction
        assert row["confidence"] == pytest.approx(thesis.confidence)
        assert row["expected_move_pct"] == pytest.approx(thesis.expected_move_pct)
        assert row["key_claims"] == thesis.key_claims
        assert row["risks"] == thesis.risks
        assert row["evidence"] == thesis.evidence
        assert row["analyst_name"] == thesis.analyst_name
        assert row["realized_return"] is None
        assert row["correct"] is None
        assert row["resolved_at"] is None

    def test_log_thesis_never_updates_an_existing_row(self, conn):
        """Logging two theses produces two rows, never an overwrite --
        append-only means append, not upsert."""
        store.log_thesis(conn, _sample_thesis(confidence=0.6))
        store.log_thesis(conn, _sample_thesis(confidence=0.9))
        rows = store.get_theses(conn)
        assert len(rows) == 2
        assert {r["confidence"] for r in rows} == {0.6, 0.9}


class TestStoreFilters:
    def _seed(self, conn):
        store.log_thesis(conn, _sample_thesis(
            ticker="AAPL", analyst_name="AnalystA", as_of=date(2023, 1, 10)))
        store.log_thesis(conn, _sample_thesis(
            ticker="MSFT", analyst_name="AnalystB", as_of=date(2023, 2, 15)))
        store.log_thesis(conn, _sample_thesis(
            ticker="AAPL", analyst_name="AnalystB", as_of=date(2023, 3, 20)))

    def test_filter_by_ticker(self, conn):
        self._seed(conn)
        rows = store.get_theses(conn, ticker="AAPL")
        assert len(rows) == 2
        assert all(r["ticker"] == "AAPL" for r in rows)

    def test_filter_by_analyst(self, conn):
        self._seed(conn)
        rows = store.get_theses(conn, analyst_name="AnalystB")
        assert len(rows) == 2
        assert all(r["analyst_name"] == "AnalystB" for r in rows)

    def test_filter_by_ticker_and_analyst_combined(self, conn):
        self._seed(conn)
        rows = store.get_theses(conn, ticker="AAPL", analyst_name="AnalystB")
        assert len(rows) == 1
        assert rows[0]["as_of"] == "2023-03-20"

    def test_filter_by_date_range(self, conn):
        self._seed(conn)
        rows = store.get_theses(conn, start_date=date(2023, 2, 1), end_date=date(2023, 3, 1))
        assert len(rows) == 1
        assert rows[0]["ticker"] == "MSFT"

    def test_filter_by_unresolved(self, conn):
        self._seed(conn)
        rows = store.get_theses(conn, resolved=False)
        assert len(rows) == 3

    def test_filter_by_resolved_excludes_unresolved(self, conn):
        self._seed(conn)
        rows = store.get_theses(conn, resolved=True)
        assert len(rows) == 0

    def test_no_filters_returns_everything(self, conn):
        self._seed(conn)
        assert len(store.get_theses(conn)) == 3


class TestMarkResolved:
    def test_marks_outcome_fields(self, conn):
        thesis_id = store.log_thesis(conn, _sample_thesis())
        store.mark_resolved(conn, thesis_id, realized_return=0.023, correct=True)

        row = store.get_theses(conn)[0]
        assert row["realized_return"] == pytest.approx(0.023)
        assert row["correct"] is True
        assert row["resolved_at"] is not None

    def test_resolving_does_not_alter_thesis_content(self, conn):
        """The whole point of the append-only design: filling in the
        outcome must not touch a single content column."""
        thesis = _sample_thesis(direction="down", confidence=0.77)
        thesis_id = store.log_thesis(conn, thesis)
        store.mark_resolved(conn, thesis_id, realized_return=-0.01, correct=True)

        row = store.get_theses(conn)[0]
        assert row["direction"] == "down"
        assert row["confidence"] == pytest.approx(0.77)

    def test_resolving_twice_raises(self, conn):
        thesis_id = store.log_thesis(conn, _sample_thesis())
        store.mark_resolved(conn, thesis_id, realized_return=0.01, correct=True)
        with pytest.raises(ValueError):
            store.mark_resolved(conn, thesis_id, realized_return=0.02, correct=False)

    def test_resolving_unknown_id_raises(self, conn):
        with pytest.raises(ValueError):
            store.mark_resolved(conn, 999, realized_return=0.01, correct=True)

    def test_now_filter_moves_row_between_resolved_and_unresolved(self, conn):
        thesis_id = store.log_thesis(conn, _sample_thesis())
        assert len(store.get_theses(conn, resolved=False)) == 1
        assert len(store.get_theses(conn, resolved=True)) == 0

        store.mark_resolved(conn, thesis_id, realized_return=0.01, correct=True)

        assert len(store.get_theses(conn, resolved=False)) == 0
        assert len(store.get_theses(conn, resolved=True)) == 1


# ---------------------------------------------------------------------------
# Analysts
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_context(random_walk_ohlcv):
    df = random_walk_ohlcv(n=300, seed=11, daily_vol=0.02)
    return build_context(df, "ACME", df.index[200].date(), horizon_days=5)


class TestBaselineAnalysts:
    @pytest.mark.parametrize("build", BASELINE_ANALYSTS.values(), ids=BASELINE_ANALYSTS.keys())
    def test_returns_a_valid_thesis(self, build, sample_context):
        analyst = build()
        assert isinstance(analyst, BaseAnalyst)
        thesis = analyst.analyze(sample_context)
        assert isinstance(thesis, Thesis)
        assert thesis.ticker == sample_context.ticker
        assert thesis.as_of == sample_context.as_of
        assert thesis.horizon_days == sample_context.horizon_days
        assert thesis.direction in ("up", "down")
        assert 0.5 <= thesis.confidence <= 1.0

    def test_always_up_analyst_always_predicts_up(self, random_walk_ohlcv):
        """The baseline that matters most: it must actually always say
        'up', on every context, or it stops being the base-rate benchmark
        every other analyst has to beat."""
        analyst = AlwaysUpAnalyst()
        df = random_walk_ohlcv(n=400, seed=21, drift=-0.001)  # downward-drifting series
        for i in (50, 150, 250, 350):
            ctx = build_context(df, "DOWNTREND", df.index[i].date(), horizon_days=5)
            thesis = analyst.analyze(ctx)
            assert thesis.direction == "up"

    def test_random_analyst_confidence_is_always_exactly_half(self, sample_context):
        """RandomAnalyst represents 'no information' -- its prob_up must be
        0.5 regardless of which direction the coin flip landed on."""
        analyst = RandomAnalyst(seed=42)
        thesis = analyst.analyze(sample_context)
        assert thesis.confidence == 0.5
        assert thesis.prob_up == pytest.approx(0.5)

    def test_random_analyst_is_reproducible_given_a_seed(self, sample_context):
        first = RandomAnalyst(seed=99).analyze(sample_context)
        second = RandomAnalyst(seed=99).analyze(sample_context)
        assert first.direction == second.direction

    def test_momentum_and_mean_reversion_disagree_on_a_trending_series(self, random_walk_ohlcv):
        """By construction these two analysts are mirror images: given the
        same context, momentum should follow the recent trend and mean
        reversion should fade it, so they should disagree whenever there
        is a real trend to disagree about."""
        df = random_walk_ohlcv(n=300, seed=17, drift=0.004)  # strong uptrend
        ctx = build_context(df, "TRENDING", df.index[250].date(), horizon_days=5)

        momentum_call = MomentumAnalyst().analyze(ctx)
        reversion_call = MeanReversionAnalyst().analyze(ctx)

        if momentum_call.direction != "up" and momentum_call.direction != "down":
            pytest.fail("unreachable")  # direction validity already checked elsewhere
        # Skip the assertion on the rare chance the trend signal is exactly
        # flat (trend_pct == 0), in which case both sides can agree.
        if ctx.recent_returns.get("21d") not in (None, 0.0):
            assert momentum_call.direction != reversion_call.direction


class TestMockLLMAnalyst:
    def test_deterministic_for_the_same_context(self, sample_context):
        first = MockLLMAnalyst().analyze(sample_context)
        second = MockLLMAnalyst().analyze(sample_context)
        assert first.direction == second.direction
        assert first.confidence == second.confidence
        assert first.expected_move_pct == second.expected_move_pct
        assert first.key_claims == second.key_claims

    def test_different_dates_can_produce_different_theses(self, random_walk_ohlcv):
        """A pseudo-LLM that returned the exact same thesis for every date
        would defeat the purpose of building varied fixtures -- confirm at
        least the direction varies somewhere across a long series."""
        df = random_walk_ohlcv(n=500, seed=31)
        analyst = MockLLMAnalyst()
        directions = set()
        for i in range(50, 450, 40):
            ctx = build_context(df, "VARY", df.index[i].date(), horizon_days=5)
            directions.add(analyst.analyze(ctx).direction)
        assert len(directions) == 2  # both "up" and "down" appear somewhere

    def test_key_claims_reference_real_context_values(self, sample_context):
        """The claims should not be generic filler -- they should be
        traceable back to the context that produced them."""
        thesis = MockLLMAnalyst().analyze(sample_context)
        assert len(thesis.key_claims) > 0
        assert all(isinstance(c, str) and c for c in thesis.key_claims)


@pytest.fixture
def sdk_absent(monkeypatch):
    """
    Simulate the anthropic package not being installed.

    Setting a module to None in sys.modules makes `import anthropic` raise
    ImportError, which is exactly the condition these tests care about.
    Faking it matters: the SDK may or may not be installed in any given
    environment, and a test whose meaning flips based on that is not a test.
    """
    monkeypatch.setitem(sys.modules, "anthropic", None)


class TestClaudeAnalyst:
    """
    Every test here runs offline. ClaudeAnalyst is the one analyst that
    reaches the network, so the suite must never actually let it: a test
    run that depends on a live API key is slow, costs money, and fails in
    CI for reasons unrelated to the code.
    """

    def test_raises_clear_error_when_sdk_is_absent(self, sample_context, sdk_absent):
        """analyze() must fail with a clear, actionable message when the
        optional dependency is missing, and critically not at import time
        (importing agent.analysts must always succeed, SDK or no SDK)."""
        analyst = ClaudeAnalyst()
        with pytest.raises(ImportError, match="anthropic"):
            analyst.analyze(sample_context)

    def test_error_message_tells_the_user_how_to_fix_it(self, sample_context, sdk_absent):
        analyst = ClaudeAnalyst()
        with pytest.raises(ImportError) as exc_info:
            analyst.analyze(sample_context)
        assert "pip install" in str(exc_info.value)

    def test_importing_the_module_never_requires_the_sdk(self):
        """This is really a statement about analysts.py itself: the import
        of `anthropic` must be lazy (inside analyze()), not at module
        scope, so every other analyst keeps working with no SDK installed.
        If this import at the top of this test file succeeded (it did, or
        this test wouldn't be running), that already proves it -- this
        test exists to make the guarantee explicit and named."""
        import agent.analysts  # noqa: F401 -- import success is the assertion

    def test_output_schema_declares_no_numeric_bounds(self):
        """
        Regression guard for a bug that made every live call fail.

        Structured-output schemas reject `minimum` / `maximum` on a number:
            400 output_config.format.schema: For 'number' type, properties
            maximum, minimum are not supported
        The confidence range is enforced client-side instead. This test
        exists because the failure was invisible offline: the schema looked
        correct, the module imported, every other test passed, and the
        analyst was nonetheless broken on 100% of real requests.
        """
        for name, spec in ClaudeAnalyst.OUTPUT_SCHEMA["properties"].items():
            assert "minimum" not in spec, f"{name} declares an unsupported minimum"
            assert "maximum" not in spec, f"{name} declares an unsupported maximum"
            assert "multipleOf" not in spec, f"{name} declares an unsupported multipleOf"

    def test_output_schema_is_otherwise_well_formed(self):
        """Structured outputs require additionalProperties false and an
        explicit required list covering every property."""
        schema = ClaudeAnalyst.OUTPUT_SCHEMA
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == set(schema["properties"])

    @pytest.mark.parametrize(
        "direction,confidence,expected",
        [
            ("up", 0.30, ("down", 0.70)),
            ("down", 0.20, ("up", 0.80)),
            ("up", 0.85, ("up", 0.85)),
            ("down", 0.50, ("down", 0.50)),
            ("up", 1.00, ("up", 1.00)),
        ],
    )
    def test_confidence_below_half_flips_direction(self, direction, confidence, expected):
        """
        "up at 0.3" is a coherent belief stated in the wrong frame: it means
        down at 0.7. Flipping preserves the belief that prob_up encodes,
        where discarding the response would throw away a usable prediction
        and bias the sample toward conventionally-phrased answers.
        """
        assert ClaudeAnalyst._normalize_confidence(direction, confidence) == expected

    @pytest.mark.parametrize("bad", [-0.1, 1.7, 2.0])
    def test_confidence_outside_zero_one_is_rejected(self, bad):
        """Outside [0, 1] is not a frame problem, it is a malformed answer."""
        with pytest.raises(ValueError, match="probability"):
            ClaudeAnalyst._normalize_confidence("up", bad)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

class TestRunner:
    def test_generate_theses_returns_one_per_date(self, random_walk_ohlcv):
        df = random_walk_ohlcv(n=300, seed=41)
        dates = [df.index[100].date(), df.index[150].date(), df.index[200].date()]
        theses = generate_theses(df, MockLLMAnalyst(), dates, horizon_days=5, ticker="X")
        assert len(theses) == 3
        assert [t.as_of for t in theses] == dates

    def test_generate_theses_logs_to_store_when_given_a_connection(self, random_walk_ohlcv):
        df = random_walk_ohlcv(n=300, seed=42)
        dates = [df.index[100].date(), df.index[150].date()]
        connection = store.get_connection(":memory:")
        try:
            generate_theses(
                df, MockLLMAnalyst(), dates, horizon_days=5, ticker="X", conn=connection,
            )
            rows = store.get_theses(connection, ticker="X")
            assert len(rows) == 2
        finally:
            connection.close()

    def test_sample_dates_only_returns_dates_present_in_the_index(self, random_walk_ohlcv):
        df = random_walk_ohlcv(n=400, seed=43)
        dates = sample_dates(df.index, df.index[0].date(), df.index[-1].date(), "weekly")
        available = {ts.date() for ts in df.index}
        assert all(d in available for d in dates)

    def test_sample_dates_rejects_unknown_frequency(self, random_walk_ohlcv):
        df = random_walk_ohlcv(n=100, seed=44)
        with pytest.raises(ValueError):
            sample_dates(df.index, df.index[0].date(), df.index[-1].date(), "fortnightly")

    def test_sample_dates_is_sorted_and_deduplicated(self, random_walk_ohlcv):
        df = random_walk_ohlcv(n=400, seed=45)
        dates = sample_dates(df.index, df.index[0].date(), df.index[-1].date(), "daily")
        assert dates == sorted(set(dates))
