"""
Tests for predict.py -- honest out-of-sample evaluation of a return
predictor.

What these tests protect
-------------------------
predict.py used to be the one module in this codebase that never touched
validation.py or metrics.py: a single chronological split, scored with
sklearn metrics directly, no leakage check, no cost model. The rewrite
brings it in line with backtest.py's standard, and these tests exist to
keep it there.

Four claims matter most:
1. The feature/target construction is sound: aligned, NaN-free, and the
   target is a bounded, roughly-centered return, not a price level (an
   earlier version of this module predicted price and failed badly at
   extrapolation -- see the module docstring).
2. THE NO-EDGE TEST: on data proven by construction to have no exploitable
   structure (a driftless random walk, same fixture backtest.py's no-edge
   suite uses), walk-forward directional accuracy must sit near 50%. This
   is the same style of check as test_backtest.py's no-edge suite, applied
   to a predictive model instead of a rule-based signal: if a model finds
   "signal" in pure noise, something (almost always leakage) is broken.
3. Every walk-forward fold is leak-free by construction, checked the same
   way resolve_splits() checks it internally, not re-derived by hand.
4. The economic leg actually charges costs: the same predictions must
   produce a strictly lower net return under a real cost model than under
   no costs at all, or apply_costs_to_positions isn't being called.
"""

import numpy as np
import pandas as pd
import pytest

import predict as P
from costs import USEquityCostModel
from validation import detect_leakage


# ---------------------------------------------------------------------------
# build_features
# ---------------------------------------------------------------------------

class TestBuildFeatures:
    def test_x_and_y_are_aligned_and_nan_free(self, random_walk_ohlcv):
        """X and y must share an index and contain no NaNs -- any leftover NaN (from indicator warm-up or lagging) would either crash sklearn or silently get dropped somewhere downstream, neither of which should happen inside build_features itself."""
        df = random_walk_ohlcv(n=500)
        X, y, close = P.build_features(df)
        assert list(X.index) == list(y.index) == list(close.index)
        assert not X.isna().any().any()
        assert not y.isna().any()

    def test_target_is_a_bounded_return_not_a_price_level(self, random_walk_ohlcv):
        """
        The module's whole reason for existing in its current form is that
        it predicts returns, not prices. A next-day percentage return on
        equity data should be a small number roughly centered on zero
        (this fixture uses ~1.8% daily vol, no drift), never in the
        hundreds -- which is what predicting a raw Close level would look
        like once compared against itself. This is the regression test for
        the earlier, abandoned price-prediction version of this module.
        """
        df = random_walk_ohlcv(n=500)
        _, y, _ = P.build_features(df)
        assert y.abs().max() < 1.0  # no single-day return should hit 100%
        assert abs(y.mean()) < 0.01  # roughly centered on zero, not drifting to a price scale

    def test_feature_columns_do_not_include_the_target(self, random_walk_ohlcv):
        """next_return must not leak into X as a feature column -- an easy accident when concat/dropna is involved -- or the model would be trained with the answer sitting in its own input."""
        df = random_walk_ohlcv(n=500)
        X, _, _ = P.build_features(df)
        assert "next_return" not in X.columns


# ---------------------------------------------------------------------------
# THE NO-EDGE TEST -- the most important test in this file
# ---------------------------------------------------------------------------
#
# A driftless random walk contains, by construction, nothing a model could
# legitimately learn to predict. If walk-forward directional accuracy comes
# back reliably far from 50%, the evaluation pipeline is leaking information
# from the test fold back into training.

@pytest.mark.no_edge
class TestNoEdgeOnRandomWalk:
    def test_walk_forward_directional_accuracy_near_fifty_percent(self, random_walk_ohlcv):
        """
        Run the walk-forward pipeline (leak-checked splits, refit-per-fold,
        stitched out-of-sample predictions) on a driftless random walk and
        check the resulting directional accuracy against a wide band around
        50%. The band (0.42-0.58) is deliberately loose: it needs to absorb
        ordinary sampling noise from a single seed's ~1200 out-of-sample
        predictions without being so loose it would pass a model that
        actually found spurious edge in noise.
        """
        df = random_walk_ohlcv(n=1500, seed=3)
        X, y, _ = P.build_features(df)

        splits = P.resolve_splits("walk-forward", len(X), n_splits=5, label_horizon=P.LABEL_HORIZON)
        preds = P.stitched_predictions(X, y, splits, "random_forest")
        actual = y.loc[preds.index]

        accuracy = P._directional_accuracy(actual, preds)
        assert 0.42 <= accuracy <= 0.58, (
            f"walk-forward directional accuracy {accuracy:.3f} on pure noise is "
            "outside the no-edge band; the pipeline is likely leaking test-fold "
            "information into training"
        )


# ---------------------------------------------------------------------------
# Leakage: every walk-forward fold must be clean
# ---------------------------------------------------------------------------

class TestSplitLeakage:
    def test_every_walk_forward_fold_passes_strict_leakage_check(self, random_walk_ohlcv):
        """resolve_splits() runs this exact check internally and raises if any fold fails it; this test re-derives the same check from the outside so a future refactor that quietly weakens or removes the internal check would still be caught."""
        df = random_walk_ohlcv(n=800)
        X, y, _ = P.build_features(df)
        splits = P.resolve_splits("walk-forward", len(X), n_splits=5, label_horizon=P.LABEL_HORIZON)
        assert len(splits) > 0
        for train_idx, test_idx in splits:
            check = detect_leakage(
                train_idx, test_idx, label_horizon=P.LABEL_HORIZON, strict_ordering=True
            )
            assert check["is_clean"], check

    def test_every_purged_kfold_fold_passes_leakage_check(self, random_walk_ohlcv):
        """Purged K-fold legitimately trains on rows after the test fold (see validation.py), so this checks with strict_ordering=False -- the same distinction resolve_splits() makes -- while still requiring no overlap and no label leak."""
        df = random_walk_ohlcv(n=800)
        X, y, _ = P.build_features(df)
        splits = P.resolve_splits("purged-kfold", len(X), n_splits=5, label_horizon=P.LABEL_HORIZON)
        assert len(splits) > 0
        for train_idx, test_idx in splits:
            check = detect_leakage(
                train_idx, test_idx, label_horizon=P.LABEL_HORIZON, strict_ordering=False
            )
            assert check["is_clean"], check

    def test_resolve_splits_rejects_unknown_mode(self, random_walk_ohlcv):
        """A typo'd --mode value is a caller error and should fail loudly rather than silently falling back to some default scheme."""
        df = random_walk_ohlcv(n=200)
        X, y, _ = P.build_features(df)
        with pytest.raises(ValueError):
            P.resolve_splits("not_a_real_mode", len(X), n_splits=5, label_horizon=1)


# ---------------------------------------------------------------------------
# Economic leg: costs must actually bite
# ---------------------------------------------------------------------------

class TestStrategyReturnsCosts:
    def test_net_return_is_strictly_lower_with_real_costs_than_with_none(self, random_walk_ohlcv):
        """The same predictions, priced under a real cost model vs. no cost model at all, must produce a strictly lower total net return whenever the strategy actually trades -- otherwise apply_costs_to_positions has stopped being wired in."""
        df = random_walk_ohlcv(n=500, seed=11)
        X, y, _ = P.build_features(df)
        splits = P.resolve_splits("walk-forward", len(X), n_splits=4, label_horizon=P.LABEL_HORIZON)
        preds = P.stitched_predictions(X, y, splits, "random_forest")
        actual = y.loc[preds.index]

        real_costs = P.strategy_returns(preds, actual, cost_model=USEquityCostModel())
        free = P.strategy_returns(preds, actual, cost_model=USEquityCostModel(
            spread_bps=0.0, slippage_bps=0.0, sec_fee_rate=0.0, finra_taf_per_share=0.0,
        ))

        # A strategy that flips position at all should show some negative cost drag.
        assert (real_costs["cost"] < 0).any()
        assert real_costs["net_return"].sum() < free["net_return"].sum()

    def test_zero_cost_model_leaves_gross_and_net_identical(self, random_walk_ohlcv):
        """A genuinely free cost model (every rate zeroed) should make net_return equal gross_return exactly -- the baseline sanity check that the cost arithmetic is additive and not doing anything else."""
        df = random_walk_ohlcv(n=500, seed=11)
        X, y, _ = P.build_features(df)
        splits = P.resolve_splits("walk-forward", len(X), n_splits=4, label_horizon=P.LABEL_HORIZON)
        preds = P.stitched_predictions(X, y, splits, "random_forest")
        actual = y.loc[preds.index]

        free = P.strategy_returns(preds, actual, cost_model=USEquityCostModel(
            spread_bps=0.0, slippage_bps=0.0, sec_fee_rate=0.0, finra_taf_per_share=0.0,
        ))
        pd.testing.assert_series_equal(
            free["net_return"], free["gross_return"], check_names=False
        )

    def test_positions_are_long_exactly_when_prediction_is_positive(self):
        """strategy_returns' contract is simple: position=1.0 iff predicted return > 0, else 0.0. Checked directly against a small constructed series rather than through the full pipeline."""
        idx = pd.bdate_range("2020-01-01", periods=5)
        preds = pd.Series([0.01, -0.02, 0.0, 0.005, -0.001], index=idx)
        actual = pd.Series([0.01, 0.01, -0.01, 0.02, 0.01], index=idx)
        result = P.strategy_returns(preds, actual, cost_model=USEquityCostModel())
        expected_positions = pd.Series([1.0, 0.0, 0.0, 1.0, 0.0], index=idx)
        pd.testing.assert_series_equal(result["position"], expected_positions, check_names=False)


# ---------------------------------------------------------------------------
# Baseline comparison functions
# ---------------------------------------------------------------------------

class TestBaselines:
    def test_naive_zero_forecast_is_all_zeros_of_correct_length(self):
        """naive_zero_forecast is the null hypothesis a return predictor has to beat; it should be exactly zero everywhere, not an approximation."""
        y = pd.Series([0.01, -0.02, 0.03])
        naive = P.naive_zero_forecast(y)
        assert len(naive) == 3
        assert (naive == 0.0).all()

    def test_evaluate_predictions_reports_lower_error_for_a_closer_model(self):
        """Constructed case: a model that predicts the true value exactly should show strictly lower RMSE/MAE than the naive zero forecaster whenever the true returns are not themselves all zero, and R2 should be a perfect 1.0."""
        idx = pd.bdate_range("2020-01-01", periods=6)
        y_true = pd.Series([0.01, -0.02, 0.03, -0.01, 0.02, -0.03], index=idx)
        perfect_preds = y_true.copy()

        result = P.evaluate_predictions(y_true, perfect_preds)
        assert result["model"]["rmse"] == pytest.approx(0.0, abs=1e-9)
        assert result["model"]["r2"] == pytest.approx(1.0, abs=1e-9)
        assert result["model"]["rmse"] < result["naive"]["rmse"]
        assert result["model_directional_accuracy"] == pytest.approx(1.0)

    def test_always_long_returns_holds_position_one_throughout(self):
        """always_long_returns is the buy-and-hold comparison for the economic leg: position must be 1.0 for every period, not just most of them."""
        idx = pd.bdate_range("2020-01-01", periods=4)
        actual = pd.Series([0.01, -0.01, 0.02, 0.0], index=idx)
        result = P.always_long_returns(actual, cost_model=USEquityCostModel())
        assert (result["position"] == 1.0).all()

    def test_always_long_gross_return_equals_actual_returns(self):
        """With position pinned at 1.0 throughout, gross_return (before costs) must equal actual_returns exactly -- an algebraic identity, not an approximation."""
        idx = pd.bdate_range("2020-01-01", periods=4)
        actual = pd.Series([0.01, -0.01, 0.02, 0.0], index=idx)
        result = P.always_long_returns(actual, cost_model=USEquityCostModel())
        pd.testing.assert_series_equal(result["gross_return"], actual, check_names=False)


# ---------------------------------------------------------------------------
# train_model / MODEL_CONFIGS registry
# ---------------------------------------------------------------------------

class TestModelRegistry:
    def test_unknown_model_key_raises(self, random_walk_ohlcv):
        """A typo'd --model value (or a stale reference to a removed config) is a caller error and should fail loudly."""
        df = random_walk_ohlcv(n=200)
        X, y, _ = P.build_features(df)
        with pytest.raises(ValueError):
            P.train_model(X, y, model_key="not_a_real_model")

    def test_every_config_in_registry_is_trainable(self, random_walk_ohlcv):
        """run_evaluation walk-forward-fits every entry in MODEL_CONFIGS to build an honest trial count for the deflated Sharpe; each one must actually be fittable, or that count would include configurations that silently never ran."""
        df = random_walk_ohlcv(n=200)
        X, y, _ = P.build_features(df)
        for model_key in P.MODEL_CONFIGS:
            model = P.train_model(X, y, model_key=model_key)
            preds = model.predict(X)
            assert len(preds) == len(X)


# ---------------------------------------------------------------------------
# run_evaluation: end-to-end wiring
# ---------------------------------------------------------------------------

class TestRunEvaluation:
    def test_n_trials_equals_full_model_registry_size(self, random_walk_ohlcv):
        """n_trials must equal len(MODEL_CONFIGS), the count of configurations run_evaluation actually evaluates this run -- not the count of models a user happens to select via --model -- so the deflated Sharpe correction reflects the real search performed."""
        df = random_walk_ohlcv(n=600)
        X, y, _ = P.build_features(df)
        result = P.run_evaluation(X, y, mode="walk-forward", n_splits=3, selected_model="linear")
        assert result["n_trials"] == len(P.MODEL_CONFIGS)
        assert set(result["trial_sharpes"]) == set(P.MODEL_CONFIGS)

    def test_model_and_always_long_summaries_cover_the_same_window(self, random_walk_ohlcv):
        """The model's strategy and the always-long baseline are only a fair comparison if they're scored over the exact same out-of-sample periods; this checks the two summaries report the same period count."""
        df = random_walk_ohlcv(n=600)
        X, y, _ = P.build_features(df)
        result = P.run_evaluation(X, y, mode="walk-forward", n_splits=3, selected_model="linear")
        assert result["model_summary"]["n_periods"] == result["always_long_summary"]["n_periods"]
