"""
Tests for src/agent/scorer.py and src/agent/evaluate.py -- the eval harness
that scores agent predictions against realized outcomes.

What these tests protect
-------------------------
The scoring and statistics code is the last line of defense against the
harness quietly lying about whether an analyst has skill. Three failure
modes matter most:

1. A metric that is silently wrong on the easy cases (a perfect forecaster
   should score perfectly, a coin-flip forecaster should score like a coin
   flip) would be wrong on the hard cases too, just less visibly.
2. `realized_outcome` fabricating a return for a horizon that has not
   actually elapsed would let the harness score predictions against data
   that was never real, exactly the look-ahead failure mode context.py's
   tests exist to catch at the analyst layer.
3. An unpaired significance test standing in for a paired one would call
   noise "significant" -- see evaluate.mcnemar_test's docstring for why
   pairing matters here.

Synthetic thesis rows are used throughout rather than always routing
through the SQLite store, so each test isolates the statistic under test
from store plumbing already covered by test_agent.py. A couple of
integration tests at the bottom do exercise the full
generate_theses -> log -> resolve_all -> evaluate pipeline end to end.
"""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from agent import evaluate, scorer, store
from agent.analysts import AlwaysUpAnalyst, MockLLMAnalyst, RandomAnalyst
from agent.context import build_context
from agent.runner import generate_theses


# ---------------------------------------------------------------------------
# Synthetic row builders
# ---------------------------------------------------------------------------

def _row(direction="up", confidence=0.7, correct=True, expected_move_pct=1.0,
         ticker="SYN", as_of="2020-01-01", horizon_days=5, realized_return=None):
    """Build one synthetic, already-resolved thesis row.

    `correct` drives the constructed realized_return: if correct, the
    realized direction matches `direction`; if not, it is the opposite.
    The magnitude of realized_return is fixed at 1% so tests reason only
    about direction/confidence, not about incidental magnitude, unless a
    caller overrides realized_return directly (used for the IC tests, which
    need magnitude to vary).
    """
    if realized_return is None:
        predicted_up = direction == "up"
        actual_up = predicted_up if correct else not predicted_up
        realized_return = 0.01 if actual_up else -0.01
    return {
        "ticker": ticker,
        "as_of": as_of,
        "horizon_days": horizon_days,
        "direction": direction,
        "confidence": confidence,
        "expected_move_pct": expected_move_pct,
        "realized_return": realized_return,
    }


def _perfect_set(n=20, ticker="SYN"):
    """n resolved rows, always correct, confidence 1.0."""
    rows = []
    for i in range(n):
        direction = "up" if i % 2 == 0 else "down"
        rows.append(_row(direction=direction, confidence=1.0, correct=True,
                          ticker=ticker, as_of=f"2020-01-{(i % 28) + 1:02d}"))
    return rows


def _always_wrong_set(n=20, ticker="SYN"):
    """n resolved rows, always wrong, confidence 1.0."""
    rows = []
    for i in range(n):
        direction = "up" if i % 2 == 0 else "down"
        rows.append(_row(direction=direction, confidence=1.0, correct=False,
                          ticker=ticker, as_of=f"2020-01-{(i % 28) + 1:02d}"))
    return rows


# ---------------------------------------------------------------------------
# realized_outcome / score_thesis
# ---------------------------------------------------------------------------

class TestRealizedOutcome:
    def test_returns_none_when_horizon_runs_past_data_end(self, random_walk_ohlcv):
        df = random_walk_ohlcv(n=100, seed=1)
        as_of = df.index[-3].date()  # only 2 trading days left after this
        outcome = scorer.realized_outcome(df, "X", as_of, horizon_days=5)
        assert outcome is None

    def test_returns_a_value_when_horizon_fits_inside_the_data(self, random_walk_ohlcv):
        df = random_walk_ohlcv(n=100, seed=1)
        as_of = df.index[50].date()
        outcome = scorer.realized_outcome(df, "X", as_of, horizon_days=5)
        assert outcome is not None
        assert outcome.horizon_days == 5
        assert outcome.exit_date > outcome.entry_date

    def test_realized_return_matches_hand_computed_close_to_close(self, random_walk_ohlcv):
        df = random_walk_ohlcv(n=100, seed=2)
        as_of = df.index[10].date()
        outcome = scorer.realized_outcome(df, "X", as_of, horizon_days=5)
        expected = df["Close"].iloc[15] / df["Close"].iloc[10] - 1.0
        assert outcome.realized_return == pytest.approx(expected)

    def test_up_flag_is_strictly_positive(self, random_walk_ohlcv):
        """A realized_return of exactly 0.0 must count as not-up, not up --
        strict inequality, not a rounding-friendly >=."""
        df = random_walk_ohlcv(n=50, seed=3)
        df = df.copy()
        # Force a flat move: exit close identical to entry close.
        df.iloc[15, df.columns.get_loc("Close")] = df["Close"].iloc[10]
        outcome = scorer.realized_outcome(df, "X", df.index[10].date(), horizon_days=5)
        assert outcome.realized_return == pytest.approx(0.0)
        assert outcome.up is False

    def test_raises_when_no_data_on_or_before_as_of(self, random_walk_ohlcv):
        df = random_walk_ohlcv(n=50, seed=4)
        too_early = (df.index[0] - pd.Timedelta(days=30)).date()
        with pytest.raises(ValueError):
            scorer.realized_outcome(df, "X", too_early, horizon_days=5)


class TestScoreThesis:
    def test_score_thesis_returns_none_when_horizon_pending(self, random_walk_ohlcv):
        df = random_walk_ohlcv(n=50, seed=5)
        as_of = df.index[-2].date()
        ctx = build_context(df, "X", as_of, horizon_days=5)
        thesis = AlwaysUpAnalyst().analyze(ctx)
        assert scorer.score_thesis(thesis, df) is None

    def test_score_thesis_marks_correct_when_direction_matches(self, random_walk_ohlcv):
        df = random_walk_ohlcv(n=200, seed=6, drift=0.01)  # strong uptrend
        as_of = df.index[50].date()
        ctx = build_context(df, "X", as_of, horizon_days=5)
        thesis = AlwaysUpAnalyst().analyze(ctx)
        score = scorer.score_thesis(thesis, df)
        assert score is not None
        outcome = scorer.realized_outcome(df, "X", as_of, horizon_days=5)
        assert score.correct == (outcome.up is True)
        assert score.realized_return == pytest.approx(outcome.realized_return)


# ---------------------------------------------------------------------------
# Required behavior: perfect / always-wrong analysts
# ---------------------------------------------------------------------------

class TestPerfectAndAlwaysWrong:
    def test_perfect_analyst_scores_accuracy_one_and_brier_zero(self):
        rows = _perfect_set()
        assert evaluate.directional_accuracy(rows) == pytest.approx(1.0)
        assert evaluate.brier_score(rows) == pytest.approx(0.0)

    def test_always_wrong_analyst_scores_accuracy_zero_and_brier_one(self):
        rows = _always_wrong_set()
        assert evaluate.directional_accuracy(rows) == pytest.approx(0.0)
        assert evaluate.brier_score(rows) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

class TestCalibration:
    def test_perfectly_calibrated_set_has_calibration_error_near_zero(self):
        rows = []
        day = 1
        for confidence in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
            n = 100
            n_correct = round(n * confidence)
            for i in range(n):
                rows.append(_row(
                    direction="up", confidence=confidence, correct=(i < n_correct),
                    as_of=f"2020-{(day % 12) + 1:02d}-01",
                ))
                day += 1
        error = evaluate.calibration_error(rows, n_bins=5)
        assert error == pytest.approx(0.0, abs=0.03)

    def test_overconfident_set_has_calibration_error_near_point_three(self):
        rows = [
            _row(direction="up", confidence=0.9, correct=(i < 60), as_of=f"2020-01-{(i % 28) + 1:02d}")
            for i in range(100)
        ]
        error = evaluate.calibration_error(rows, n_bins=5)
        assert error == pytest.approx(0.3, abs=0.02)

    def test_calibration_table_has_one_row_per_bin(self):
        rows = _perfect_set(n=10)
        table = evaluate.calibration_table(rows, n_bins=5)
        assert len(table) == 5
        assert set(table.columns) == {"bin_low", "bin_high", "n", "stated_confidence", "realized_accuracy"}

    def test_calibration_error_is_nan_with_no_resolved_theses(self):
        assert np.isnan(evaluate.calibration_error([]))


# ---------------------------------------------------------------------------
# Brier score edge cases
# ---------------------------------------------------------------------------

class TestBrierScore:
    def test_constant_half_forecaster_brier_is_exactly_quarter(self):
        """prob_up is 0.5 regardless of stated direction when confidence is
        0.5 -- so no matter which way the market actually moved, the
        squared error is (0.5 - {0 or 1})^2 = 0.25 every single time."""
        rows = [
            _row(direction="up", confidence=0.5, correct=True, as_of="2020-01-01"),
            _row(direction="down", confidence=0.5, correct=True, as_of="2020-01-02"),
            _row(direction="up", confidence=0.5, correct=False, as_of="2020-01-03"),
            _row(direction="down", confidence=0.5, correct=False, as_of="2020-01-04"),
        ]
        assert evaluate.brier_score(rows) == pytest.approx(0.25)

    def test_brier_score_is_nan_with_no_resolved_theses(self):
        assert np.isnan(evaluate.brier_score([]))


# ---------------------------------------------------------------------------
# Information coefficient
# ---------------------------------------------------------------------------

class TestInformationCoefficient:
    def test_perfect_rank_agreement_gives_ic_near_one(self):
        rows = [
            _row(expected_move_pct=float(i), realized_return=float(i) / 100.0,
                 as_of=f"2020-01-{(i % 28) + 1:02d}")
            for i in range(1, 21)
        ]
        result = evaluate.information_coefficient(rows)
        assert result["ic"] == pytest.approx(1.0, abs=1e-9)
        assert result["n"] == 20

    def test_perfect_rank_disagreement_gives_ic_near_negative_one(self):
        rows = [
            _row(expected_move_pct=float(i), realized_return=-float(i) / 100.0,
                 as_of=f"2020-01-{(i % 28) + 1:02d}")
            for i in range(1, 21)
        ]
        result = evaluate.information_coefficient(rows)
        assert result["ic"] == pytest.approx(-1.0, abs=1e-9)

    def test_too_few_resolved_theses_returns_nan(self):
        rows = [_row(as_of="2020-01-01"), _row(as_of="2020-01-02")]
        result = evaluate.information_coefficient(rows)
        assert np.isnan(result["ic"])
        assert result["n"] == 2


# ---------------------------------------------------------------------------
# Significance tests
# ---------------------------------------------------------------------------

class TestBinomialTestVsBaseline:
    def test_matches_scipy_binomtest_directly(self):
        rows = _perfect_set(n=10)  # 10/10 correct
        result = evaluate.binomial_test_vs_baseline(rows, baseline_rate=0.55)
        assert result["n"] == 10
        assert result["k_correct"] == 10
        assert result["observed_rate"] == pytest.approx(1.0)
        from scipy.stats import binomtest
        expected = binomtest(10, 10, 0.55, alternative="two-sided").pvalue
        assert result["p_value"] == pytest.approx(expected)

    def test_empty_input_returns_nan_without_raising(self):
        result = evaluate.binomial_test_vs_baseline([], baseline_rate=0.55)
        assert result["n"] == 0
        assert np.isnan(result["p_value"])


class TestMcNemarTest:
    def test_identical_prediction_sets_give_p_one(self):
        rows_a = _row_set_mixed()
        rows_b = [dict(r) for r in rows_a]  # identical content, same keys
        result = evaluate.mcnemar_test(rows_a, rows_b)
        assert result["p_value"] == pytest.approx(1.0)
        assert result["a_correct_b_incorrect"] == 0
        assert result["a_incorrect_b_correct"] == 0

    def test_fully_discordant_sets_give_small_p_with_enough_pairs(self):
        """A always right, B always wrong on the same 20 (ticker, as_of)
        keys -- maximally discordant, should be a strong signal."""
        keys = [f"2020-01-{(i % 28) + 1:02d}" for i in range(20)]
        rows_a = [_row(direction="up", confidence=0.9, correct=True, as_of=d) for d in keys]
        rows_b = [_row(direction="up", confidence=0.9, correct=False, as_of=d) for d in keys]
        result = evaluate.mcnemar_test(rows_a, rows_b)
        assert result["n_paired"] == 20
        assert result["a_correct_b_incorrect"] == 20
        assert result["a_incorrect_b_correct"] == 0
        assert result["p_value"] < 0.001

    def test_raises_with_no_shared_keys(self):
        rows_a = [_row(as_of="2020-01-01", ticker="A")]
        rows_b = [_row(as_of="2020-01-01", ticker="B")]
        with pytest.raises(ValueError):
            evaluate.mcnemar_test(rows_a, rows_b)


def _row_set_mixed(n=20):
    rows = []
    for i in range(n):
        rows.append(_row(
            direction="up" if i % 3 else "down",
            confidence=0.6 + 0.01 * i,
            correct=(i % 2 == 0),
            as_of=f"2020-01-{(i % 28) + 1:02d}",
        ))
    return rows


class TestBootstrapBrierDifference:
    def test_identical_sets_give_ci_containing_zero(self):
        rows_a = _row_set_mixed()
        rows_b = [dict(r) for r in rows_a]
        result = evaluate.bootstrap_brier_difference(rows_a, rows_b, n_boot=2000, seed=0)
        assert result["brier_diff"] == pytest.approx(0.0)
        assert result["ci_low"] <= 0.0 <= result["ci_high"]

    def test_uniformly_better_analyst_gives_negative_interval(self):
        """A is perfect, B is always wrong, on the same keys -- A's Brier
        should be reliably lower, so the whole CI should sit below zero."""
        keys = [f"2020-01-{(i % 28) + 1:02d}" for i in range(30)]
        rows_a = [_row(direction="up", confidence=1.0, correct=True, as_of=d) for d in keys]
        rows_b = [_row(direction="up", confidence=1.0, correct=False, as_of=d) for d in keys]
        result = evaluate.bootstrap_brier_difference(rows_a, rows_b, n_boot=2000, seed=0)
        assert result["ci_high"] < 0.0

    def test_raises_with_fewer_than_two_shared_keys(self):
        rows_a = [_row(as_of="2020-01-01")]
        rows_b = [_row(as_of="2020-01-01")]
        with pytest.raises(ValueError):
            evaluate.bootstrap_brier_difference(rows_a, rows_b)


# ---------------------------------------------------------------------------
# compare_analysts
# ---------------------------------------------------------------------------

class TestCompareAnalysts:
    def test_ranks_perfect_analyst_above_always_wrong(self):
        table = evaluate.compare_analysts({
            "perfect": _perfect_set(),
            "always_wrong": _always_wrong_set(),
        })
        assert list(table.index)[0] == "perfect"
        assert table.loc["perfect", "directional_accuracy"] == pytest.approx(1.0)
        assert table.loc["always_wrong", "directional_accuracy"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Economic value
# ---------------------------------------------------------------------------

class TestEconomicValue:
    def test_returns_expected_keys(self, random_walk_ohlcv):
        df = random_walk_ohlcv(n=300, seed=7)
        rows = [
            _row(direction="up", confidence=0.7, correct=True,
                 as_of=df.index[i].date().isoformat(), horizon_days=5)
            for i in (50, 100, 150, 200)
        ]
        result = evaluate.economic_value(rows, df)
        for key in ("sharpe_ratio", "annualized_return", "max_drawdown",
                    "total_cost_drag", "n_theses", "net_return"):
            assert key in result
        assert result["n_theses"] == 4
        assert isinstance(result["net_return"], pd.Series)
        assert len(result["net_return"]) == len(df)

    def test_flat_book_produces_zero_cost_and_zero_return(self, random_walk_ohlcv):
        """No theses at all -> the position series stays flat at 0.0
        forever -> zero turnover -> zero cost, zero return."""
        df = random_walk_ohlcv(n=100, seed=8)
        result = evaluate.economic_value([], df)
        assert result["n_theses"] == 0
        assert result["total_cost_drag"] == pytest.approx(0.0)
        assert (result["net_return"] == 0.0).all()


# ---------------------------------------------------------------------------
# Integration: generate -> log -> resolve -> evaluate, end to end
# ---------------------------------------------------------------------------

class TestEndToEndPipeline:
    def test_resolve_all_scores_theses_whose_horizon_has_elapsed(self, random_walk_ohlcv):
        df = random_walk_ohlcv(n=400, seed=9, drift=0.0005)
        dates = [df.index[i].date() for i in range(50, 350, 20)]
        conn = store.get_connection(":memory:")
        try:
            generate_theses(df, AlwaysUpAnalyst(), dates, horizon_days=5, ticker="X", conn=conn)
            summary = scorer.resolve_all(conn, {"X": df})
            # every date is far enough from the end of a 400-row series
            # (last date used is index 340) that a 5-day horizon fits.
            assert summary["resolved"] == len(dates)
            assert summary["skipped_horizon_pending"] == 0

            rows = store.get_theses(conn, ticker="X", resolved=True)
            assert len(rows) == len(dates)
            acc = evaluate.directional_accuracy(rows)
            assert 0.0 <= acc <= 1.0
        finally:
            conn.close()

    def test_resolve_all_leaves_pending_horizons_unresolved(self, random_walk_ohlcv):
        df = random_walk_ohlcv(n=100, seed=10)
        dates = [df.index[-2].date()]  # only 1 trading day left, horizon=5 can't resolve
        conn = store.get_connection(":memory:")
        try:
            generate_theses(df, MockLLMAnalyst(), dates, horizon_days=5, ticker="X", conn=conn)
            summary = scorer.resolve_all(conn, {"X": df})
            assert summary["resolved"] == 0
            assert summary["skipped_horizon_pending"] == 1
            assert len(store.get_theses(conn, resolved=False)) == 1
        finally:
            conn.close()

    def test_resolve_all_skips_tickers_with_no_price_data(self, random_walk_ohlcv):
        df = random_walk_ohlcv(n=200, seed=11)
        dates = [df.index[50].date()]
        conn = store.get_connection(":memory:")
        try:
            generate_theses(df, AlwaysUpAnalyst(), dates, horizon_days=5, ticker="X", conn=conn)
            summary = scorer.resolve_all(conn, {})  # no price data at all
            assert summary["resolved"] == 0
            assert summary["skipped_no_data"] == 1
        finally:
            conn.close()

    def test_paired_analysts_on_same_dates_can_run_mcnemar(self, random_walk_ohlcv):
        """The realistic use case mcnemar_test is built for: two analysts
        run over the identical (ticker, as_of) grid, resolved, then paired."""
        df = random_walk_ohlcv(n=400, seed=12, drift=0.0003)
        dates = [df.index[i].date() for i in range(50, 350, 15)]
        conn = store.get_connection(":memory:")
        try:
            generate_theses(df, AlwaysUpAnalyst(), dates, horizon_days=5, ticker="X", conn=conn)
            generate_theses(df, RandomAnalyst(seed=1), dates, horizon_days=5, ticker="X", conn=conn)
            scorer.resolve_all(conn, {"X": df})

            always_up_rows = store.get_theses(conn, ticker="X", analyst_name="AlwaysUpAnalyst", resolved=True)
            random_rows = store.get_theses(conn, ticker="X", analyst_name="RandomAnalyst", resolved=True)
            result = evaluate.mcnemar_test(always_up_rows, random_rows)
            assert result["n_paired"] == len(dates)
            assert 0.0 <= result["p_value"] <= 1.0
        finally:
            conn.close()
