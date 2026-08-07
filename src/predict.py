"""
Return Prediction Module
=========================

Why returns, not prices
------------------------
This module predicts next-day percentage returns, not next-day closing
prices. An earlier version of this module predicted price directly and it
failed badly: price is a random walk with drift, so a model trained on one
price range has no principled way to extrapolate to a new one, and
tree-based models in particular cannot extrapolate past the range of values
they were trained on at all. Returns are roughly stationary regardless of
what the underlying price level is doing, which is what makes them a
learnable target in the first place.

Why this module was rewritten
------------------------------
Every other module in this codebase (`backtest.py`, `validation.py`,
`metrics.py`, `costs.py`) was built around one idea: a number is only
honest if it was produced out-of-sample, net of the costs it would actually
incur, and corrected for how much searching produced it. The original
version of this module did none of that. It computed a single chronological
train/test split, scored it with RMSE/MAE/R2 from sklearn directly, and
never touched `validation.py` or `metrics.py`. That made it the one module
in the repo whose headline number could not be trusted the way every other
number here can.

The rewrite does not change the underlying finding. Walk-forward evaluation
of a model predicting AAPL's next-day return still lands around 49%
directional accuracy, statistically indistinguishable from a coin flip.
That negative result is the correct one, not a bug to be tuned away. What
changed is that the result is now produced the same way every other claim
in this codebase is: out-of-sample, leakage-checked, and with the economic
question ("would this have made money net of costs?") asked and answered
separately from the statistical one ("did this find a directional edge?").
Those are different claims, and conflating them is exactly the kind of
mistake this codebase exists to catch.
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from costs import USEquityCostModel, apply_costs_to_positions
from indicators import add_all_indicators
from metrics import format_summary, sharpe_ratio, summarize
from validation import detect_leakage, purged_kfold_splits, walk_forward_splits

FEATURE_COLUMNS = [
    "Close", "SMA", "EMA", "RSI", "BB_Upper", "BB_Lower", "VWAP",
    "MACD", "MACD_Signal", "MACD_Histogram", "Stoch_K", "Stoch_D",
]

# The target is tomorrow's return, built from today's features. A training
# row's label reaches exactly one period past its own date, so purge and
# embargo widths are set to this everywhere a split is generated. Getting
# this wrong (e.g. leaving it at 0) is precisely the subtle leakage
# validation.py's docstring warns about.
LABEL_HORIZON = 1

# Every model type and hyperparameter configuration this module actually
# evaluates. This registry is deliberately small, but it is the *complete*
# set: run_evaluation() fits and walk-forward-scores every entry here on
# every invocation, not just the one selected via --model, so that
# len(MODEL_CONFIGS) is a true trial count rather than a number chosen to
# look honest. See metrics.deflated_sharpe_ratio's docstring: "be honest
# here, every parameter tweak counts."
MODEL_CONFIGS = {
    "linear": {},
    "random_forest": {"n_estimators": 200, "max_depth": 6, "random_state": 42},
    "random_forest_shallow": {"n_estimators": 200, "max_depth": 3, "random_state": 42},
    "random_forest_deep": {"n_estimators": 300, "max_depth": 10, "random_state": 42},
}


def build_features(df, lag_days=5):
    """
    Build a supervised learning dataset for next-day return prediction.

    Predicting the next-day percentage return rather than the raw next-day
    price keeps the target roughly stationary. Price itself is a random
    walk with drift, and tree-based models in particular cannot extrapolate
    beyond the price range seen during training, so they fail badly if
    asked to predict absolute price levels on out-of-sample data.

    Args:
        df: DataFrame with OHLCV columns
        lag_days: Number of past daily returns to include as features

    Returns:
        Tuple of (X, y, close) aligned by index, with rows containing NaN
        (from indicator warm-up or lagging) dropped. y is the next trading
        day's percentage return; close is today's Close, kept alongside for
        turning return predictions back into price predictions.
    """
    df = add_all_indicators(df.copy())

    features = df[FEATURE_COLUMNS].copy()
    for lag in range(1, lag_days + 1):
        features[f"return_lag_{lag}"] = df["Close"].pct_change(lag)

    target = df["Close"].pct_change().shift(-1).rename("next_return")

    combined = pd.concat([features, target], axis=1).dropna()
    X = combined.drop(columns=["next_return"])
    y = combined["next_return"]
    close = X["Close"]

    return X, y, close


def _directional_accuracy(y_true, y_pred):
    """Fraction of periods where the predicted return has the correct sign."""
    return float((np.sign(y_true) == np.sign(y_pred)).mean())


def _regression_metrics(y_true, y_pred):
    """RMSE, MAE, and R2 for a set of return predictions."""
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def naive_zero_forecast(y_true):
    """
    Predict no change every period: the null hypothesis a return predictor
    has to beat.

    Args:
        y_true: Target Series, used only for its length and index

    Returns:
        Array of zeros, one per row of y_true
    """
    return np.zeros(len(y_true))


def train_model(X_train, y_train, model_key="random_forest"):
    """
    Fit one of the registered model configurations.

    Args:
        X_train: Training features
        y_train: Training targets (next-period returns)
        model_key: Key into MODEL_CONFIGS

    Returns:
        Fitted scikit-learn estimator

    Raises:
        ValueError: If model_key is not a registered configuration
    """
    if model_key not in MODEL_CONFIGS:
        raise ValueError(
            f"Unknown model_key {model_key!r}. Available: {sorted(MODEL_CONFIGS)}"
        )

    params = MODEL_CONFIGS[model_key]
    if model_key == "linear":
        model = LinearRegression(**params)
    else:
        model = RandomForestRegressor(**params)

    model.fit(X_train, y_train)
    return model


def resolve_splits(mode, n_samples, n_splits, label_horizon=LABEL_HORIZON):
    """
    Build train/test splits for the requested evaluation mode and verify
    every fold is leak-free before returning them.

    Walk-forward splits are checked with strict_ordering=True: training
    must strictly precede testing, matching how this would actually be
    deployed (refit periodically, trade the following period). Purged
    K-fold splits are checked with strict_ordering=False, because that
    scheme deliberately trains on data from both sides of a test fold;
    forcing strict ordering there would flag every fold as leaky for a
    reason that has nothing to do with leakage, which is exactly what
    validation.py's `detect_leakage` docstring warns against ("leave False
    when checking K-fold, set True when checking walk-forward"). Both modes
    are checked with label_horizon set, so a training row whose label
    window reaches into the test fold is caught either way.

    Args:
        mode: "walk-forward" or "purged-kfold"
        n_samples: Number of rows in the feature matrix
        n_splits: Number of folds
        label_horizon: How many periods forward each label looks

    Returns:
        List of (train_idx, test_idx) index-array pairs, all verified clean

    Raises:
        ValueError: If mode is unrecognized, or any fold fails the leakage
            check. The evaluation is structurally unable to proceed on a
            split it cannot prove is clean.
    """
    if mode == "walk-forward":
        splits = list(
            walk_forward_splits(n_samples, n_splits=n_splits, purge=label_horizon)
        )
        strict_ordering = True
    elif mode == "purged-kfold":
        splits = list(
            purged_kfold_splits(
                n_samples, n_splits=n_splits, purge=label_horizon, embargo=label_horizon
            )
        )
        strict_ordering = False
    else:
        raise ValueError(f"Unknown mode {mode!r}. Use 'walk-forward' or 'purged-kfold'.")

    for fold, (train_idx, test_idx) in enumerate(splits):
        check = detect_leakage(
            train_idx, test_idx, label_horizon=label_horizon, strict_ordering=strict_ordering
        )
        if not check["is_clean"]:
            raise ValueError(
                f"Leaky split detected in {mode} fold {fold}: {check}. "
                "Refusing to evaluate on a split the model could see the future through."
            )

    return splits


def stitched_predictions(X, y, splits, model_key):
    """
    Refit model_key on each fold's training window and predict its test
    window, stitching the out-of-sample predictions into one Series.

    This works identically for walk-forward and purged K-fold splits: both
    are simply an iterable of (train_idx, test_idx) index pairs. The
    distinction between the two evaluation modes lives entirely in how the
    splits were generated (see resolve_splits / validation.py), not here.

    Args:
        X: Feature DataFrame
        y: Target Series, same index as X
        splits: Iterable of (train_idx, test_idx) index-array pairs
        model_key: Key into MODEL_CONFIGS

    Returns:
        Series of out-of-sample predictions, restricted to rows that
        appeared in some fold's test set (sorted back into time order)
    """
    pieces = []
    for train_idx, test_idx in splits:
        model = train_model(X.iloc[train_idx], y.iloc[train_idx], model_key)
        preds = model.predict(X.iloc[test_idx])
        pieces.append(pd.Series(preds, index=X.index[test_idx]))

    if not pieces:
        return pd.Series(dtype=float)
    return pd.concat(pieces).sort_index()


def evaluate_predictions(y_true, predictions):
    """
    Compare out-of-sample return predictions to the truth, and to a naive
    "predict zero" forecaster over the exact same rows.

    Args:
        y_true: Full target Series (will be restricted to predictions.index)
        predictions: Series of out-of-sample predicted returns

    Returns:
        Dict with "model" and "naive" regression metric dicts (rmse, mae,
        r2) and "model_directional_accuracy". The naive forecaster's own
        directional accuracy is not reported: np.sign(0.0) never equals
        np.sign of a nonzero return, so a strict sign comparison against an
        always-zero prediction reads as 0% by construction. That describes
        the scoring rule, not the naive forecaster's usefulness. 50% (a
        coin flip) is the honest "no edge" reference line the model's own
        directional accuracy should be judged against.
    """
    y_aligned = y_true.loc[predictions.index]
    naive_pred = naive_zero_forecast(y_aligned)

    return {
        "model": _regression_metrics(y_aligned, predictions),
        "naive": _regression_metrics(y_aligned, naive_pred),
        "model_directional_accuracy": _directional_accuracy(y_aligned, predictions),
    }


def strategy_returns(predictions, actual_returns, cost_model=None):
    """
    Turn return predictions into a long/flat position series and price it
    net of transaction costs.

    Going long exactly when the predicted next-period return is positive,
    and flat otherwise, is about as simple as a trading rule gets. It
    exists to answer a genuinely different question than directional
    accuracy does: predicting the sign of a return correctly slightly more
    than half the time does not automatically mean a tradeable strategy,
    because costs are paid every time the position flips. This is the
    function that prices that gap.

    No additional execution-timing shift is needed here (unlike
    `backtest.py`, which shifts signals forward one period): predictions
    are already built from features known at the close of day t, and
    actual_returns is already the return realized from day t to day t+1
    (build_features constructs the target with `.shift(-1)`), so
    position[t] * actual_returns[t] already represents "decide using only
    information available at t, realize the return that follows."

    Args:
        predictions: Series of predicted next-period returns
        actual_returns: Series of realized next-period returns, same index
        cost_model: Cost model exposing cost_bps_per_side(). Defaults to
            USEquityCostModel(); pass cost_model=None explicitly for a
            genuinely free comparison (not the default -- the default is a
            real cost model, on purpose).

    Returns:
        DataFrame indexed like actual_returns with columns: position,
        gross_return, cost, net_return
    """
    if cost_model is None:
        cost_model = USEquityCostModel()

    positions = (predictions > 0).astype(float)
    positions = positions.reindex(actual_returns.index).fillna(0.0)

    cost_bps = cost_model.cost_bps_per_side()
    cost = apply_costs_to_positions(positions, cost_bps)

    gross_return = positions * actual_returns
    net_return = gross_return + cost

    return pd.DataFrame({
        "position": positions,
        "gross_return": gross_return,
        "cost": cost,
        "net_return": net_return,
    })


def always_long_returns(actual_returns, cost_model=None):
    """
    Buy-and-hold over the same out-of-sample window as the model's
    strategy, for an apples-to-apples economic comparison.

    A model that "beats" a strategy that never traded is not impressive;
    it needs to beat simply holding the asset over the identical period.

    Args:
        actual_returns: Series of realized next-period returns
        cost_model: Cost model exposing cost_bps_per_side(). Defaults to
            USEquityCostModel().

    Returns:
        DataFrame indexed like actual_returns with columns: position,
        gross_return, cost, net_return
    """
    if cost_model is None:
        cost_model = USEquityCostModel()

    positions = pd.Series(1.0, index=actual_returns.index)
    cost_bps = cost_model.cost_bps_per_side()
    cost = apply_costs_to_positions(positions, cost_bps)

    gross_return = positions * actual_returns
    net_return = gross_return + cost

    return pd.DataFrame({
        "position": positions,
        "gross_return": gross_return,
        "cost": cost,
        "net_return": net_return,
    })


def run_evaluation(X, y, mode="walk-forward", n_splits=5, cost_model=None,
                   label_horizon=LABEL_HORIZON, selected_model="random_forest"):
    """
    Run the full evaluation: leak-checked splits, walk-forward (or purged
    K-fold) fits of every registered model configuration, and regression
    plus economic metrics for the selected configuration against explicit
    baselines.

    Args:
        X: Feature DataFrame from build_features
        y: Target Series from build_features
        mode: "walk-forward" or "purged-kfold"
        n_splits: Number of folds
        cost_model: Cost model, defaults to USEquityCostModel()
        label_horizon: How many periods forward each label looks
        selected_model: Key into MODEL_CONFIGS to report in detail

    Returns:
        Dict with:
            splits: the verified leak-free (train_idx, test_idx) pairs used
            predictions: dict of model_key -> stitched OOS prediction Series
            trial_sharpes: dict of model_key -> net-of-cost strategy Sharpe,
                the actual trial set fed to the selected model's deflated
                Sharpe (every configuration here was truly evaluated this
                run, not assumed)
            regression: evaluate_predictions() output for selected_model
            model_strategy: strategy_returns() DataFrame for selected_model
            always_long: always_long_returns() DataFrame, same OOS window
            model_summary / always_long_summary: metrics.summarize() output
            n_trials: len(MODEL_CONFIGS)
    """
    if cost_model is None:
        cost_model = USEquityCostModel()

    splits = resolve_splits(mode, len(X), n_splits, label_horizon)

    predictions = {}
    trial_sharpes = {}
    for model_key in MODEL_CONFIGS:
        preds = stitched_predictions(X, y, splits, model_key)
        predictions[model_key] = preds
        actual = y.loc[preds.index]
        result = strategy_returns(preds, actual, cost_model)
        trial_sharpes[model_key] = sharpe_ratio(result["net_return"])

    selected_preds = predictions[selected_model]
    actual = y.loc[selected_preds.index]

    regression = evaluate_predictions(y, selected_preds)
    model_strategy = strategy_returns(selected_preds, actual, cost_model)
    always_long = always_long_returns(actual, cost_model)

    n_trials = len(MODEL_CONFIGS)
    clean_trial_sharpes = [v for v in trial_sharpes.values() if not np.isnan(v)]

    model_summary = summarize(
        model_strategy["net_return"],
        n_trials=n_trials,
        trial_sharpes=clean_trial_sharpes if len(clean_trial_sharpes) > 1 else None,
    )
    always_long_summary = summarize(always_long["net_return"], n_trials=1)

    return {
        "splits": splits,
        "predictions": predictions,
        "trial_sharpes": trial_sharpes,
        "regression": regression,
        "model_strategy": model_strategy,
        "always_long": always_long,
        "model_summary": model_summary,
        "always_long_summary": always_long_summary,
        "n_trials": n_trials,
    }


def main():
    """CLI entry point for the walk-forward return prediction evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate a next-day return predictor honestly: walk-forward or "
                    "purged K-fold out-of-sample, against a naive baseline and "
                    "buy-and-hold, net of transaction costs."
    )
    parser.add_argument("--data", type=str, required=True, help="Path to input Parquet file")
    parser.add_argument(
        "--model", type=str, default="random_forest",
        choices=["random_forest", "linear"], help="Model configuration to report in detail",
    )
    parser.add_argument(
        "--mode", type=str, default="walk-forward",
        choices=["walk-forward", "purged-kfold"], help="Evaluation scheme",
    )
    parser.add_argument("--splits", type=int, default=5, help="Number of evaluation folds")

    args = parser.parse_args()

    df = pd.read_parquet(args.data)
    X, y, _ = build_features(df)

    cost_model = USEquityCostModel()
    result = run_evaluation(
        X, y, mode=args.mode, n_splits=args.splits, cost_model=cost_model,
        selected_model=args.model,
    )

    n_oos = len(result["predictions"][args.model])
    print(f"Data: {args.data}  ({len(df)} rows, {df.index[0].date()} to {df.index[-1].date()})")
    print(f"Mode: {args.mode}   Model: {args.model}   Folds: {args.splits}")
    print(f"Out-of-sample rows evaluated: {n_oos}\n")

    reg = result["regression"]
    print("Regression metrics (out-of-sample)")
    print("-" * 44)
    print(f"  {'':<22}{'model':>10}{'naive (=0)':>12}")
    for key, label in [("rmse", "RMSE"), ("mae", "MAE"), ("r2", "R2")]:
        print(f"  {label:<22}{reg['model'][key]:>10.4f}{reg['naive'][key]:>12.4f}")
    print(f"\n  Directional accuracy (model): {reg['model_directional_accuracy']:.2%}")
    print("  No-edge reference (coin flip): 50.00%\n")

    print(format_summary(result["model_summary"], f"{args.model}: long/flat strategy, net of costs"))
    print()
    print(format_summary(result["always_long_summary"], "Always-long (buy-and-hold), same window"))

    trial_str = ", ".join(f"{k}={v:.3f}" for k, v in result["trial_sharpes"].items())
    print(f"\nTrial Sharpes across {result['n_trials']} model configurations evaluated: {trial_str}")
    print(f"\nDeflated Sharpe corrects for having evaluated {result['n_trials']} model "
          "configurations. Below ~0.95 means the result is not distinguishable from luck.")
    print("\nDirectional accuracy and economic performance are separate claims: predicting "
          "the sign of a return correctly is not the same as making money net of costs, "
          "and both are reported above rather than only the flattering one.")


if __name__ == "__main__":
    main()
