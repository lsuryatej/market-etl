"""
Shared fixtures for the market-etl test suite.

Why a conftest at all
----------------------
`src/` is a flat module tree, not a package meant to be imported with a
prefix -- modules inside it import each other by bare name (e.g.
`from indicators import ...` inside backtest.py). That only works if
`src/` itself is on `sys.path`. We do that insertion here, once, before
any test module imports from `src`, rather than repeating a path hack at
the top of every test file.

The two fixtures below are the ones nearly every test file needs:

- `random_walk_ohlcv`: a factory for synthetic OHLCV data that is
  deterministic (seeded) and provably free of predictable structure. This
  is the data every "does the engine manufacture edge out of nothing"
  test is built on -- see test_backtest.py's no-edge and look-ahead
  suites.
- `known_returns`: a handful of hand-checkable return series (used for
  closed-form assertions in test_metrics.py) plus a helper to force an
  arbitrary series to an exact mean/std, which several probabilistic
  Sharpe tests depend on (rescaling a random draw to a known mean beats
  hoping a random seed lands on the right side of zero).
"""

import sys
from pathlib import Path

SRC = str(Path(__file__).resolve().parent.parent / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def random_walk_ohlcv():
    """
    Factory fixture: build a synthetic OHLCV DataFrame that is a geometric
    random walk with no predictable structure.

    This is the deliberate "ground truth" for a strategy with zero edge.
    Any backtest run on this data whose Sharpe ratio comes back
    systematically positive is evidence of a bug (usually look-ahead bias)
    rather than evidence of a good strategy -- there is nothing here to
    find. Seeded so every test run sees exactly the same data.

    Returns:
        A callable ``make(n=1500, seed=0, daily_vol=0.018, drift=0.0)`` that
        returns a DataFrame with Open/High/Low/Close/Volume columns and a
        business-day DatetimeIndex.
    """

    def make(n=1500, seed=0, daily_vol=0.018, drift=0.0):
        rng = np.random.default_rng(seed)
        returns = rng.normal(drift, daily_vol, n)
        close = 100 * np.exp(np.cumsum(returns))

        intraday = np.abs(rng.normal(0, daily_vol / 2, n))
        idx = pd.bdate_range("2010-01-01", periods=n)
        return pd.DataFrame(
            {
                "Open": close * (1 + rng.normal(0, daily_vol / 4, n)),
                "High": close * (1 + intraday),
                "Low": close * (1 - intraday),
                "Close": close,
                "Volume": rng.integers(1_000_000, 10_000_000, n).astype(float),
            },
            index=idx,
        )

    return make


@pytest.fixture
def rescale():
    """
    Force an arbitrary series to an exact mean and standard deviation.

    Several PSR/DSR tests need a return series with a *known-sign* edge
    (e.g. "positive drift, more data should raise confidence"). Drawing
    from `rng.normal(positive_mean, ...)` is not enough: with a small
    sample the realized mean can still land negative by chance, which
    silently inverts the test's premise. Rescaling guarantees the moments
    the test is actually reasoning about, independent of the luck of the
    draw.
    """

    def _rescale(x, target_mean, target_std):
        x = pd.Series(x, dtype=float)
        return (x - x.mean()) / x.std(ddof=1) * target_std + target_mean

    return _rescale


@pytest.fixture
def known_returns():
    """
    A handful of small, hand-checkable return series used for closed-form
    assertions. Keeping them in one place makes it obvious which numbers
    are "the fixture" vs. "the expectation" when reading a test.
    """
    return {
        # Arbitrary but fixed daily returns; used to check Sharpe against
        # a hand-computed value.
        "hand_sharpe": pd.Series([0.01, -0.005, 0.02, 0.0, 0.015, -0.01, 0.008]),
        # +50% then -50% must compound to -25%, not 0 -- the textbook
        # demonstration that arithmetic averaging of returns is wrong.
        "geometric_pair": pd.Series([0.5, -0.5]),
        # 1.0 -> 1.2 -> 0.6 -> 0.9: peak at 1.2, trough at 0.6, so max
        # drawdown is exactly -0.5 (from 1.2 down to 0.6).
        "known_drawdown_path": pd.Series([0.2, -0.5, 0.5]),
    }
