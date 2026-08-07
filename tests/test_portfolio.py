"""
Tests for src/portfolio/ -- position sizing and portfolio construction.

What these tests protect
-------------------------
Two failure modes matter most for this module and get dedicated coverage:

1. **A "risk parity" that is actually inverse-vol wearing a costume.** The
   whole reason `risk_parity` exists as a separate, numerically-solved
   function is that it accounts for correlation and inverse-vol does not.
   `TestRiskParity.test_risk_contributions_equal_at_solution` is the
   definitional test: if the solver's output does not equalize risk
   contributions, the function has no reason to exist.
2. **An optimizer that silently returns garbage on non-convergence or bad
   input.** `TestValidation` and `TestMaxWeightCap` check that infeasible
   or malformed input raises rather than returning a plausible-looking but
   meaningless weight vector, and that a concentration cap is actually
   enforced rather than merely accepted as a parameter.

The minimum-variance analytical case
(`TestMinimumVariance::test_two_uncorrelated_assets_known_solution`)
constructs two return series that are *exactly* uncorrelated with *exact*
target volatilities via QR orthogonalization, rather than hoping a random
draw lands close enough. This is the same "make the premise exact rather
than probable" discipline `conftest.py`'s `rescale` fixture uses for
metrics.py's PSR/DSR tests.
"""

import numpy as np
import pandas as pd
import pytest

from portfolio import construction as C
from portfolio import sizing as S


# ---------------------------------------------------------------------------
# Local fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def multi_asset_returns(random_walk_ohlcv):
    """
    Four correlated-but-distinct return series built from the shared
    random-walk fixture at different seeds and volatilities, aligned into
    one returns DataFrame. This is the generic "some real assets" input
    most constructor tests exercise against; it deliberately does not
    have a known closed-form optimum, so it is used for shape/invariant
    checks (sums to 1, non-negative, cap respected) rather than exact
    value checks.
    """
    specs = [("A", 1, 0.010), ("B", 2, 0.020), ("C", 3, 0.015), ("D", 4, 0.030)]
    cols = {}
    for name, seed, vol in specs:
        df = random_walk_ohlcv(n=400, seed=seed, daily_vol=vol)
        cols[name] = df["Close"].pct_change()
    returns = pd.DataFrame(cols).dropna()
    return returns


@pytest.fixture
def two_uncorrelated_assets():
    """
    Two return series that are *exactly* uncorrelated (sample covariance
    off-diagonal is 0 to floating-point precision) with *exact* sample
    standard deviations of 10% and 20%, built via QR orthogonalization.

    Centering the raw draws first guarantees the constant vector is
    orthogonal to their column space; since Q's columns span the same
    space, each Q column also has exact zero mean and is exactly
    orthogonal to the other. Scaling each by the target std then gives an
    exact, not approximate, two-asset covariance structure -- which is
    what makes the minimum-variance answer (0.8 / 0.2) a closed-form
    check rather than a "close enough" one.
    """
    rng = np.random.default_rng(42)
    n = 500
    raw = rng.normal(size=(n, 2))
    raw -= raw.mean(axis=0)
    q, _ = np.linalg.qr(raw)
    col_a = q[:, 0] * (0.10 * np.sqrt(n - 1))
    col_b = q[:, 1] * (0.20 * np.sqrt(n - 1))
    return pd.DataFrame({"low_vol": col_a, "high_vol": col_b})


CONSTRUCTORS = [
    ("equal_weight", C.equal_weight),
    ("inverse_volatility", C.inverse_volatility),
    ("risk_parity", C.risk_parity),
    ("minimum_variance", C.minimum_variance),
    ("maximum_sharpe", C.maximum_sharpe),
]


# ---------------------------------------------------------------------------
# Shared invariants across every constructor
# ---------------------------------------------------------------------------

class TestSharedInvariants:
    @pytest.mark.parametrize("name,fn", CONSTRUCTORS)
    def test_weights_sum_to_one_and_nonnegative(self, name, fn, multi_asset_returns):
        weights = fn(multi_asset_returns)
        assert weights.sum() == pytest.approx(1.0, abs=1e-6), name
        assert (weights >= -1e-9).all(), f"{name} produced a negative weight"

    @pytest.mark.parametrize("name,fn", CONSTRUCTORS)
    def test_weights_indexed_by_asset(self, name, fn, multi_asset_returns):
        weights = fn(multi_asset_returns)
        assert set(weights.index) == set(multi_asset_returns.columns), name


# ---------------------------------------------------------------------------
# Equal weight
# ---------------------------------------------------------------------------

class TestEqualWeight:
    def test_exact_one_over_n(self, multi_asset_returns):
        weights = C.equal_weight(multi_asset_returns)
        n = multi_asset_returns.shape[1]
        assert weights.tolist() == pytest.approx([1.0 / n] * n)

    def test_single_asset_is_fully_allocated(self, random_walk_ohlcv):
        df = random_walk_ohlcv(n=100, seed=0)
        returns = df["Close"].pct_change().dropna().to_frame("only_asset")
        weights = C.equal_weight(returns)
        assert weights["only_asset"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Inverse volatility
# ---------------------------------------------------------------------------

class TestInverseVolatility:
    def test_lower_vol_asset_gets_strictly_higher_weight(self):
        rng = np.random.default_rng(7)
        n = 300
        low_vol = rng.normal(0, 0.01, n)
        high_vol = rng.normal(0, 0.03, n)
        returns = pd.DataFrame({"low": low_vol, "high": high_vol})

        weights = C.inverse_volatility(returns)
        assert weights["low"] > weights["high"]
        assert weights["low"] > 0.5

    def test_zero_volatility_asset_raises(self):
        returns = pd.DataFrame({
            "flat": np.zeros(50),
            "normal": np.random.default_rng(0).normal(0, 0.01, 50),
        })
        with pytest.raises(ValueError):
            C.inverse_volatility(returns)


# ---------------------------------------------------------------------------
# Risk parity -- the definitional test
# ---------------------------------------------------------------------------

class TestRiskParity:
    def test_risk_contributions_equal_at_solution(self, multi_asset_returns):
        """
        This is what makes risk_parity risk parity rather than inverse-vol
        with extra steps: at the solved weights, every asset's fractional
        contribution to portfolio variance must be equal (1/N), even
        though the assets are correlated and have different volatilities.
        """
        weights = C.risk_parity(multi_asset_returns)
        cov = C.covariance_matrix(multi_asset_returns).values
        contributions = C.risk_contributions(weights.values, cov)

        n = multi_asset_returns.shape[1]
        target = 1.0 / n
        assert contributions == pytest.approx([target] * n, abs=5e-3)

    def test_differs_from_inverse_volatility_when_correlated(self, multi_asset_returns):
        """
        Risk parity and inverse-vol coincide only when all pairwise
        correlations are equal. The synthetic multi-asset fixture has no
        such structure, so the two solutions should generally differ --
        if they were numerically identical here, risk_parity would just
        be a slow, roundabout way of computing inverse-vol.
        """
        rp = C.risk_parity(multi_asset_returns)
        iv = C.inverse_volatility(multi_asset_returns)
        assert not np.allclose(rp.values, iv.values, atol=1e-3)

    def test_single_asset_raises(self, random_walk_ohlcv):
        df = random_walk_ohlcv(n=100, seed=0)
        returns = df["Close"].pct_change().dropna().to_frame("only_asset")
        with pytest.raises(ValueError):
            C.risk_parity(returns)


# ---------------------------------------------------------------------------
# Minimum variance -- analytical case
# ---------------------------------------------------------------------------

class TestMinimumVariance:
    def test_two_uncorrelated_assets_known_solution(self, two_uncorrelated_assets):
        """
        For two uncorrelated assets, the minimum-variance long-only
        portfolio weights each asset in inverse proportion to its
        variance: w_i = (1/var_i) / sum(1/var_j). With vols of 10% and
        20% (variances 0.01 and 0.04), that is 100/(100+25) = 0.8 and
        25/(100+25) = 0.2 exactly.
        """
        weights = C.minimum_variance(two_uncorrelated_assets, cov_method="sample")
        assert weights["low_vol"] == pytest.approx(0.8, abs=1e-3)
        assert weights["high_vol"] == pytest.approx(0.2, abs=1e-3)

    def test_single_asset_raises(self, random_walk_ohlcv):
        df = random_walk_ohlcv(n=100, seed=0)
        returns = df["Close"].pct_change().dropna().to_frame("only_asset")
        with pytest.raises(ValueError):
            C.minimum_variance(returns)


# ---------------------------------------------------------------------------
# Maximum Sharpe
# ---------------------------------------------------------------------------

class TestMaximumSharpe:
    def test_favors_higher_sharpe_asset(self):
        """
        Given one asset with a clearly better risk-adjusted return and one
        with a clearly worse one (same vol, different drift), the
        tangency portfolio should allocate more to the better one.
        """
        rng = np.random.default_rng(11)
        n = 400
        good = rng.normal(0.0015, 0.01, n)
        bad = rng.normal(-0.0005, 0.01, n)
        returns = pd.DataFrame({"good": good, "bad": bad})

        weights = C.maximum_sharpe(returns)
        assert weights["good"] > weights["bad"]

    def test_single_asset_raises(self, random_walk_ohlcv):
        df = random_walk_ohlcv(n=100, seed=0)
        returns = df["Close"].pct_change().dropna().to_frame("only_asset")
        with pytest.raises(ValueError):
            C.maximum_sharpe(returns)


# ---------------------------------------------------------------------------
# max_weight concentration cap
# ---------------------------------------------------------------------------

class TestMaxWeightCap:
    def test_cap_is_respected_on_analytical_case(self, two_uncorrelated_assets):
        """
        Uncapped, minimum variance puts 80% in low_vol (see
        TestMinimumVariance). Capping at 0.6 must pull that position down
        to no more than 0.6, with the rest forced into high_vol by the
        sum-to-one constraint.
        """
        weights = C.minimum_variance(two_uncorrelated_assets, cov_method="sample", max_weight=0.6)
        assert weights["low_vol"] <= 0.6 + 1e-6
        assert weights.sum() == pytest.approx(1.0, abs=1e-6)
        assert weights["low_vol"] == pytest.approx(0.6, abs=1e-3)

    @pytest.mark.parametrize("name,fn", CONSTRUCTORS[2:])  # optimizer-based only
    def test_cap_respected_on_general_case(self, name, fn, multi_asset_returns):
        weights = fn(multi_asset_returns, max_weight=0.35)
        assert (weights <= 0.35 + 1e-6).all(), name

    def test_infeasible_cap_raises(self, multi_asset_returns):
        # 4 assets, cap 0.2 each -> max achievable sum is 0.8 < 1.0
        with pytest.raises(ValueError):
            C.minimum_variance(multi_asset_returns, max_weight=0.2)


# ---------------------------------------------------------------------------
# Covariance matrix / shrinkage
# ---------------------------------------------------------------------------

class TestCovarianceMatrix:
    def test_ledoit_wolf_better_conditioned_than_sample_when_assets_outnumber_observations(self):
        """
        With more assets than observations, sample covariance is rank
        deficient (singular): its condition number is effectively
        infinite. Ledoit-Wolf shrinkage pulls the matrix toward a
        well-conditioned target, so it must be dramatically better
        conditioned on exactly this data shape -- this is the concrete,
        checkable version of the module docstring's claim.
        """
        rng = np.random.default_rng(3)
        n_obs, n_assets = 15, 20
        returns = pd.DataFrame(
            rng.normal(0, 0.01, (n_obs, n_assets)),
            columns=[f"asset_{i}" for i in range(n_assets)],
        )

        sample_cov = C.covariance_matrix(returns, method="sample")
        lw_cov = C.covariance_matrix(returns, method="ledoit_wolf")

        sample_cond = np.linalg.cond(sample_cov.values)
        lw_cond = np.linalg.cond(lw_cov.values)

        assert sample_cond > 1e10  # singular / near-singular
        assert lw_cond < sample_cond
        assert lw_cond < 1e6  # well conditioned in absolute terms too

    def test_invalid_method_raises(self, multi_asset_returns):
        with pytest.raises(ValueError):
            C.covariance_matrix(multi_asset_returns, method="not_a_method")


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

class TestValidation:
    @pytest.mark.parametrize("name,fn", CONSTRUCTORS)
    def test_empty_dataframe_raises(self, name, fn):
        with pytest.raises(ValueError):
            fn(pd.DataFrame())

    @pytest.mark.parametrize("name,fn", CONSTRUCTORS)
    def test_all_nan_column_raises(self, name, fn, multi_asset_returns):
        bad = multi_asset_returns.copy()
        bad["A"] = np.nan
        with pytest.raises(ValueError):
            fn(bad)

    @pytest.mark.parametrize("name,fn", CONSTRUCTORS[2:])  # optimizer-based only
    def test_single_asset_raises_for_optimizers(self, name, fn, random_walk_ohlcv):
        df = random_walk_ohlcv(n=100, seed=0)
        returns = df["Close"].pct_change().dropna().to_frame("only_asset")
        with pytest.raises(ValueError):
            fn(returns)

    def test_covariance_matrix_empty_raises(self):
        with pytest.raises(ValueError):
            C.covariance_matrix(pd.DataFrame())


# ---------------------------------------------------------------------------
# Sizing: fixed fractional
# ---------------------------------------------------------------------------

class TestFixedFractional:
    def test_matches_hand_calculation(self):
        """
        $100,000 capital, risk 1%, entry $50, stop $48: risk $1,000 over a
        $2 per-share distance -> 500 shares exactly.
        """
        shares = S.fixed_fractional(100_000, 0.01, 50, 48)
        assert shares == pytest.approx(500.0)

    def test_tighter_stop_buys_more_shares(self):
        wide = S.fixed_fractional(100_000, 0.01, 50, 45)
        tight = S.fixed_fractional(100_000, 0.01, 50, 49)
        assert tight > wide

    def test_zero_distance_stop_raises(self):
        with pytest.raises(ValueError):
            S.fixed_fractional(100_000, 0.01, 50, 50)

    def test_invalid_risk_fraction_raises(self):
        with pytest.raises(ValueError):
            S.fixed_fractional(100_000, 1.5, 50, 48)
        with pytest.raises(ValueError):
            S.fixed_fractional(100_000, 0.0, 50, 48)

    def test_nonpositive_capital_raises(self):
        with pytest.raises(ValueError):
            S.fixed_fractional(0, 0.01, 50, 48)


# ---------------------------------------------------------------------------
# Sizing: volatility target
# ---------------------------------------------------------------------------

class TestVolatilityTarget:
    def test_matches_hand_calculation(self):
        """10% target vol on a 30%-vol asset -> weight 1/3, so $100k*1/3."""
        position = S.volatility_target(100_000, 0.10, 0.30)
        assert position == pytest.approx(100_000 / 3)

    def test_low_vol_asset_gets_bigger_position_than_high_vol(self):
        low_vol_asset = S.volatility_target(100_000, 0.10, 0.15, max_leverage=5.0)
        high_vol_asset = S.volatility_target(100_000, 0.10, 0.60, max_leverage=5.0)
        assert low_vol_asset > high_vol_asset

    def test_max_leverage_caps_position(self):
        # target/asset vol ratio would imply 10x leverage; capped at 1.0
        position = S.volatility_target(100_000, 0.50, 0.05, max_leverage=1.0)
        assert position == pytest.approx(100_000.0)

    def test_zero_asset_vol_raises(self):
        with pytest.raises(ValueError):
            S.volatility_target(100_000, 0.10, 0.0)

    def test_nonpositive_capital_raises(self):
        with pytest.raises(ValueError):
            S.volatility_target(0, 0.10, 0.20)


# ---------------------------------------------------------------------------
# Sizing: Kelly
# ---------------------------------------------------------------------------

class TestKellyFraction:
    def test_known_closed_form_case(self):
        """p=0.6, 1:1 payoff: f* = 0.6 - 0.4/1 = 0.2 exactly."""
        assert S.kelly_fraction(0.6, 1.0) == pytest.approx(0.2)

    def test_negative_edge_returns_nonpositive(self):
        """
        p=0.3 with a 1:1 payoff is a losing bet in expectation
        (0.3*1 - 0.7*1 < 0); Kelly must reflect that with f* <= 0, not
        clamp to a false-safe positive number.
        """
        assert S.kelly_fraction(0.3, 1.0) <= 0

    def test_no_edge_coin_flip_is_zero(self):
        assert S.kelly_fraction(0.5, 1.0) == pytest.approx(0.0, abs=1e-9)

    def test_invalid_win_prob_raises(self):
        with pytest.raises(ValueError):
            S.kelly_fraction(1.5, 1.0)
        with pytest.raises(ValueError):
            S.kelly_fraction(-0.1, 1.0)

    def test_invalid_win_loss_ratio_raises(self):
        with pytest.raises(ValueError):
            S.kelly_fraction(0.6, 0.0)
        with pytest.raises(ValueError):
            S.kelly_fraction(0.6, -1.0)


class TestFractionalKelly:
    @pytest.mark.parametrize("p,b,fraction", [
        (0.6, 1.0, 0.25),
        (0.55, 2.0, 0.5),
        (0.7, 0.8, 0.1),
    ])
    def test_exactly_fraction_times_full_kelly(self, p, b, fraction):
        full = S.kelly_fraction(p, b)
        frac = S.fractional_kelly(p, b, fraction=fraction)
        assert frac == pytest.approx(fraction * full)

    def test_default_fraction_is_quarter_kelly(self):
        full = S.kelly_fraction(0.6, 1.0)
        assert S.fractional_kelly(0.6, 1.0) == pytest.approx(0.25 * full)

    def test_invalid_fraction_raises(self):
        with pytest.raises(ValueError):
            S.fractional_kelly(0.6, 1.0, fraction=0.0)
        with pytest.raises(ValueError):
            S.fractional_kelly(0.6, 1.0, fraction=1.5)


class TestKellyFromReturns:
    def test_matches_mean_variance_formula(self, known_returns):
        r = known_returns["hand_sharpe"]
        expected = r.mean() / r.var(ddof=1)
        assert S.kelly_from_returns(r) == pytest.approx(expected, abs=1e-9)

    def test_zero_variance_returns_zero(self):
        constant = pd.Series([0.01] * 20)
        assert S.kelly_from_returns(constant) == pytest.approx(0.0)

    def test_too_few_observations_returns_nan(self):
        assert np.isnan(S.kelly_from_returns(pd.Series([0.01])))
        assert np.isnan(S.kelly_from_returns(pd.Series(dtype=float)))

    def test_negative_mean_gives_negative_kelly(self):
        r = pd.Series(np.random.default_rng(0).normal(-0.01, 0.02, 200))
        assert S.kelly_from_returns(r) < 0
