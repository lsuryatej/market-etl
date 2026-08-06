"""
ML Price Prediction Module
A simple baseline model that predicts next-day closing price from lagged
returns and technical indicators. Meant as a starting point, not a
production trading signal.
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from indicators import add_all_indicators

FEATURE_COLUMNS = [
    "Close", "SMA", "EMA", "RSI", "BB_Upper", "BB_Lower", "VWAP",
    "MACD", "MACD_Signal", "MACD_Histogram", "Stoch_K", "Stoch_D",
]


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


def train_test_split_by_time(X, y, test_size=0.2):
    """
    Split time series data chronologically (no shuffling) so the test set
    is strictly later in time than the training set.

    Args:
        X: Feature DataFrame
        y: Target Series
        test_size: Fraction of rows to hold out for testing

    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    split_idx = int(len(X) * (1 - test_size))
    return X.iloc[:split_idx], X.iloc[split_idx:], y.iloc[:split_idx], y.iloc[split_idx:]


def _directional_accuracy(y_true, y_pred):
    """Fraction of test days where the predicted return has the correct sign."""
    return float((np.sign(y_true) == np.sign(y_pred)).mean())


def train_model(X_train, y_train, model_type="random_forest"):
    """
    Fit a regression model on the training set.

    Args:
        X_train: Training features
        y_train: Training targets
        model_type: "random_forest" or "linear"

    Returns:
        Fitted scikit-learn estimator
    """
    if model_type == "random_forest":
        model = RandomForestRegressor(n_estimators=200, max_depth=6, random_state=42)
    elif model_type == "linear":
        model = LinearRegression()
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    model.fit(X_train, y_train)
    return model


def evaluate(model, X_test, y_test):
    """
    Evaluate a fitted model's next-day return predictions against a naive
    "tomorrow's return = 0" (i.e. tomorrow's price = today's price) baseline.

    Args:
        model: Fitted scikit-learn estimator, trained to predict returns
        X_test: Test features
        y_test: Test targets (next day's percentage return)

    Returns:
        Dict with rmse, mae, r2, and directional_accuracy for both the
        model and the naive baseline
    """
    predictions = model.predict(X_test)
    naive_predictions = np.zeros(len(y_test))  # predict no change

    def _metrics(y_true, y_pred):
        return {
            "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
            "mae": mean_absolute_error(y_true, y_pred),
            "r2": r2_score(y_true, y_pred),
            "directional_accuracy": _directional_accuracy(y_true, y_pred),
        }

    return {
        "model": _metrics(y_test, predictions),
        "naive_baseline": _metrics(y_test, naive_predictions),
    }


def main():
    """CLI entry point for training and evaluating the prediction baseline."""
    parser = argparse.ArgumentParser(
        description="Train a baseline next-day close price predictor"
    )
    parser.add_argument("--data", type=str, required=True, help="Path to input Parquet file")
    parser.add_argument(
        "--model",
        type=str,
        default="random_forest",
        choices=["random_forest", "linear"],
        help="Model type",
    )
    parser.add_argument(
        "--test-size", type=float, default=0.2, help="Fraction of data held out for testing"
    )

    args = parser.parse_args()

    df = pd.read_parquet(args.data)
    X, y, _ = build_features(df)
    X_train, X_test, y_train, y_test = train_test_split_by_time(X, y, args.test_size)

    model = train_model(X_train, y_train, args.model)
    metrics = evaluate(model, X_test, y_test)

    print(f"Model: {args.model} (predicting next-day return)")
    print(f"Train rows: {len(X_train)}  Test rows: {len(X_test)}")
    print()
    for label, m in metrics.items():
        print(f"[{label}]")
        print(f"  RMSE:                 {m['rmse']:.4f}")
        print(f"  MAE:                  {m['mae']:.4f}")
        print(f"  R2:                   {m['r2']:.4f}")
        print(f"  Directional accuracy: {m['directional_accuracy']:.2%}")
        print()


if __name__ == "__main__":
    main()
